# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""A pooled conflict-death forecast that starts from the reference pool (Dec 2026).

The November 2026 scoring round (calibration run 43008755005) found every
layer above the mechanical baseline made ACE/FATALITIES worse: the reference
pool (``base_rate_spd.reference_pool_spds``, the anchor Sibyl gets) scored
RPS 0.0441 on Track 1 against Fred's 0.0744. This module writes, beside the
existing aggregates and read by nothing downstream yet:

    ensemble_anchored_v1 (Track 1) / track2_anchored_v1 (Track 2)
        = w_h x member mean + (1 - w_h) x reference pool

per horizon, where the member mean is ``aggregate_spd_v2_mean`` (no flat
Dirichlet prior, unlike BayesMC) and the reference pool is computed at the
forecast's own timing. A horizon with no reference pool gets no row, counted.

``w_h`` is fitted once a month in ``compute_calibration_pythia.yml``
(``python -m pythia.tools.anchored_pool fit``) over horizon groups 1, 2 and
3-6 by minimising mean RPS on a 0.05 grid, then shrunk toward
``DEFAULT_WEIGHT`` (0.25) with a prior worth ``PRIOR_QUESTIONS`` (20)
questions. A group under 20 questions takes the shorter group's weight (the
first group takes the default). Rows go to ``anchored_pool_weights``; the
forecaster reads the newest ``as_of_month`` and uses 0.25 with no row.

Fit data: resolved, non-test ACE/FATALITIES questions of the track, forecast
of record, scored class, exact outcomes, complete-input forecasts only. The
Track 1 member mean is recomputed from the member rows, each member's
``<model>__raw`` row where one exists (so a recalibration factor is never
fitted on its own output), with equal weights: no calibration weight has been
in force for this group (it is below the 20-question floor), and none is
stored per forecast. Track 2 has one model, ``track2_flash``.

``backfill`` writes ``ensemble_anchored_v1_backfill`` / ``track2_anchored_v1_backfill``
for every past production run with stored member rows, each from the run's
own forecast date and a weight fitted only on outcomes known before that run
(an outcome month counts as known ``ACLED_SETTLE_DAYS`` after it ended), or
0.25 with none. The backfill names are separate so a backfilled score can
never be read as a live one. Idempotent: a re-run replaces its own rows.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from pythia.forecast_names import (
    ANCHORED_T1,
    ANCHORED_T2,
    is_non_member,
)

LOG = logging.getLogger(__name__)

HAZARD = "ACE"
METRIC = "FATALITIES"
DEFAULT_WEIGHT = 0.25
PRIOR_QUESTIONS = 20
MIN_QUESTIONS = 20
GRID_STEP = 0.05
HORIZON_GROUPS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("1", (1,)),
    ("2", (2,)),
    ("3-6", (3, 4, 5, 6)),
)
BACKFILL_SUFFIX = "_backfill"
TABLE = "anchored_pool_weights"
AGGREGATE_BY_TRACK = {1: ANCHORED_T1, 2: ANCHORED_T2}
#: Where the member mean comes from in the backfill: the stored aggregate the
#: live forecaster would have mixed (the calibration-weighted, recalibrated
#: member mean of that run).
BACKFILL_MEMBER_SOURCE = {1: "ensemble_mean_v2", 2: "track2_flash"}


def anchored_pool_enabled() -> bool:
    """``PYTHIA_ANCHORED_POOL`` (0/1, code default 0)."""
    return os.getenv("PYTHIA_ANCHORED_POOL", "0").strip().lower() in ("1", "true", "yes")


def group_for_horizon(h: int) -> str:
    for name, hs in HORIZON_GROUPS:
        if int(h) in hs:
            return name
    return HORIZON_GROUPS[-1][0]


def grid() -> List[float]:
    n = int(round(1.0 / GRID_STEP))
    return [round(i * GRID_STEP, 2) for i in range(n + 1)]


def snap(w: float) -> float:
    return round(round(float(w) / GRID_STEP) * GRID_STEP, 2)


def mix(member: Sequence[float], ref: Sequence[float], w: float) -> List[float]:
    """``w`` x member + (1 - w) x reference, renormalised."""
    out = [w * float(a) + (1.0 - w) * float(b) for a, b in zip(member, ref)]
    z = sum(out)
    if z <= 0:
        return list(ref)
    return [x / z for x in out]


def rps(p: Sequence[float], j: int) -> float:
    """Normalised RPS, the same formula ``compute_scores`` stores as ``crps``."""
    k = len(p)
    if k < 2:
        return 0.0
    s = 0.0
    cum = 0.0
    for i in range(k - 1):
        cum += float(p[i])
        h = 1.0 if i >= j else 0.0
        s += (cum - h) ** 2
    return s / (k - 1)


def _ym_add(ym: str, n: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7]) + n
    y += (m - 1) // 12
    m = (m - 1) % 12 + 1
    return f"{y:04d}-{m:02d}"


def _ym_end(ym: str) -> date:
    nxt = _ym_add(ym, 1)
    return date(int(nxt[:4]), int(nxt[5:7]), 1) - timedelta(days=1)


def _months_between(start_ym: str, ym: str) -> int:
    return (int(ym[:4]) - int(start_ym[:4])) * 12 + int(ym[5:7]) - int(start_ym[5:7])


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def ensure_table(con) -> None:
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            hazard_code TEXT,
            metric TEXT,
            track INTEGER,
            horizon_group TEXT,
            w DOUBLE,
            w_best DOUBLE,
            n_questions INTEGER,
            rps_at_w DOUBLE,
            rps_member_mean DOUBLE,
            rps_ref_pool DOUBLE,
            loo_month_rps DOUBLE,
            status TEXT,
            as_of_month TEXT,
            fitted_at TIMESTAMP,
            is_test BOOLEAN DEFAULT FALSE
        )
        """
    )


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def _has_column(con, table: str, column: str) -> bool:
    try:
        return any(str(r[1]) == column for r in con.execute(f"PRAGMA table_info('{table}')").fetchall())
    except Exception:  # noqa: BLE001
        return False


def load_weights(con, track: int, hazard: str = HAZARD, metric: str = METRIC) -> Dict[str, float]:
    """``{group: w}`` from the newest ``as_of_month``; DEFAULT_WEIGHT where absent."""
    out = {name: DEFAULT_WEIGHT for name, _ in HORIZON_GROUPS}
    if con is None or not _table_exists(con, TABLE):
        return out
    try:
        rows = con.execute(
            f"""
            SELECT horizon_group, w FROM {TABLE}
            WHERE upper(hazard_code) = ? AND upper(metric) = ? AND track = ?
              AND NOT COALESCE(is_test, FALSE)
              AND as_of_month = (
                  SELECT MAX(as_of_month) FROM {TABLE}
                  WHERE upper(hazard_code) = ? AND upper(metric) = ? AND track = ?
                    AND NOT COALESCE(is_test, FALSE))
            """,
            [hazard, metric, int(track), hazard, metric, int(track)],
        ).fetchall()
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[anchored] weights unreadable, using %.2f: %s", DEFAULT_WEIGHT, exc)
        return out
    for g, w in rows:
        if w is not None and str(g) in out:
            out[str(g)] = float(w)
    return out


# ---------------------------------------------------------------------------
# The forecast itself
# ---------------------------------------------------------------------------

def reference_pool_by_horizon(con, iso3: str, window_ym: str, known_at: Any) -> Dict[int, List[float]]:
    from pythia.tools.base_rate_spd import reference_pool_spds

    try:
        spds, _src, _detail = reference_pool_spds(con, iso3, window_ym, known_at=known_at)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[anchored] reference pool unavailable for %s %s: %s", iso3, window_ym, exc)
        return {}
    return {int(h): list(v) for h, v in (spds or {}).items()}


def anchored_vectors(
    member_by_horizon: Dict[int, List[float]],
    ref_by_horizon: Dict[int, List[float]],
    weights: Dict[str, float],
) -> Tuple[Dict[int, List[float]], List[int]]:
    """``({h: mixed}, missing_horizons)``. A horizon with no reference pool,
    or a reference of another length, is left out and listed."""
    out: Dict[int, List[float]] = {}
    missing: List[int] = []
    for h, vec in sorted(member_by_horizon.items()):
        ref = ref_by_horizon.get(int(h))
        if not ref or len(ref) != len(vec):
            missing.append(int(h))
            continue
        out[int(h)] = mix(vec, ref, weights.get(group_for_horizon(h), DEFAULT_WEIGHT))
    return out, missing


def anchored_for_question(
    con,
    *,
    question: Dict[str, Any],
    member_by_label: Dict[str, List[float]],
    track: int,
    known_at: Any = None,
) -> Optional[Dict[str, Any]]:
    """The spd object to write for one live question, or None.

    None when the flag is off, the question is not ACE/FATALITIES, or no
    horizon has a reference pool. ``member_by_label`` is the member mean keyed
    by month label (``YYYY-MM``), as ``aggregate_spd_v2_mean`` returns it.
    Never raises.
    """
    try:
        if not anchored_pool_enabled():
            return None
        if (question.get("hazard_code") or "").upper() != HAZARD:
            return None
        if (question.get("metric") or "").upper() != METRIC:
            return None
        iso3 = (question.get("iso3") or "").upper()
        window = str(question.get("window_start_date") or "")[:7]
        if not iso3 or len(window) != 7 or not member_by_label:
            return None
        known = known_at or os.getenv("PYTHIA_PRIOR_ANCHOR_TODAY", "").strip() or date.today().isoformat()
        by_h: Dict[int, List[float]] = {}
        label_for_h: Dict[int, str] = {}
        for label, vec in member_by_label.items():
            h = _months_between(window, str(label)[:7]) + 1
            if 1 <= h <= 6:
                by_h[h] = list(vec)
                label_for_h[h] = label
        ref = reference_pool_by_horizon(con, iso3, window, known)
        weights = load_weights(con, track)
        mixed, missing = anchored_vectors(by_h, ref, weights)
        if missing:
            LOG.info("[anchored] %s: no reference pool for horizon(s) %s; no row written for them",
                     question.get("question_id"), missing)
        if not mixed:
            return None
        return {
            "spds": {label_for_h[h]: {"probs": v} for h, v in mixed.items()},
            "anchored": {
                "weights": weights,
                "missing_horizons": missing,
                "known_at": str(known),
                "reference": "ref_pool:conflictology12_0.75+level_transition_0.25",
            },
        }
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[anchored] skipped %s: %s", question.get("question_id"), exc)
        return None


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    question_id: str
    run_id: str
    horizon: int
    member: List[float]
    ref: List[float]
    outcome: int
    target_ym: str
    forecast_date: date
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GroupFit:
    group: str
    w: float
    w_best: Optional[float]
    n_questions: int
    rps_at_w: Optional[float]
    rps_member_mean: Optional[float]
    rps_ref_pool: Optional[float]
    loo_month_rps: Optional[float]
    status: str


def _mean_rps(samples: Sequence[Sample], w: float) -> float:
    return sum(rps(mix(s.member, s.ref, w), s.outcome) for s in samples) / len(samples)


def _best_w(samples: Sequence[Sample]) -> float:
    best, best_v = DEFAULT_WEIGHT, None
    for w in grid():
        v = _mean_rps(samples, w)
        if best_v is None or v < best_v - 1e-12:
            best, best_v = w, v
    return best


def _shrunk(w_best: float, n: int) -> float:
    return snap((n * w_best + PRIOR_QUESTIONS * DEFAULT_WEIGHT) / (n + PRIOR_QUESTIONS))


def fit_groups(samples: Sequence[Sample]) -> List[GroupFit]:
    """Fit every horizon group from prepared samples (pure)."""
    fits: List[GroupFit] = []
    previous_w = DEFAULT_WEIGHT
    for name, hs in HORIZON_GROUPS:
        gs = [s for s in samples if s.horizon in hs]
        n = len({s.question_id for s in gs})
        if not gs:
            fits.append(GroupFit(name, previous_w, None, 0, None, None, None, None, "no_data"))
            continue
        w_best = _best_w(gs)
        if n < MIN_QUESTIONS:
            w = previous_w
            status = "too_few:shorter_group" if name != HORIZON_GROUPS[0][0] else "too_few:default"
        else:
            w = _shrunk(w_best, n)
            status = "fitted"
        # Leave one observed month out: each month forecast with a weight
        # fitted (and shrunk) on the others.
        loo_vals: List[float] = []
        months = sorted({s.target_ym for s in gs})
        if len(months) > 1:
            for m in months:
                train = [s for s in gs if s.target_ym != m]
                test = [s for s in gs if s.target_ym == m]
                n_train = len({s.question_id for s in train})
                w_m = _shrunk(_best_w(train), n_train) if n_train >= MIN_QUESTIONS else previous_w
                loo_vals.extend(rps(mix(s.member, s.ref, w_m), s.outcome) for s in test)
        fits.append(GroupFit(
            group=name,
            w=w,
            w_best=w_best,
            n_questions=n,
            rps_at_w=_mean_rps(gs, w),
            rps_member_mean=_mean_rps(gs, 1.0),
            rps_ref_pool=_mean_rps(gs, 0.0),
            loo_month_rps=(sum(loo_vals) / len(loo_vals)) if loo_vals else None,
            status=status,
        ))
        previous_w = w
    return fits


def _partial_input(forecast_date: date) -> Optional[bool]:
    try:
        from scripts.ai_bundle.error_attribution import input_partial_month

        flag, _basis = input_partial_month(HAZARD, forecast_date)
        return flag
    except Exception:  # noqa: BLE001
        return False if forecast_date >= date(2026, 9, 30) else None


def _member_vectors_t1(rows: Iterable[Tuple[str, int, int, float]], k: int) -> Dict[int, List[float]]:
    """Equal-weight mean of member vectors per horizon, ``<model>__raw`` preferred."""
    by: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0] * k))
    for model, h, b, p in rows:
        if 1 <= int(b) <= k:
            by[str(model)][int(h)][int(b) - 1] = float(p or 0.0)
    names = set(by)
    use: Dict[str, str] = {}
    for name in names:
        if name.endswith("__raw"):
            base = name[: -len("__raw")]
            if not is_non_member(base):
                use[base] = name
        elif not is_non_member(name):
            use.setdefault(name, name)
    out: Dict[int, List[float]] = {}
    hs = {h for name in use.values() for h in by[name]}
    for h in hs:
        vecs = [by[name][h] for name in use.values() if h in by[name] and sum(by[name][h]) > 0]
        if not vecs:
            continue
        mean = [sum(v[i] for v in vecs) / len(vecs) for i in range(k)]
        z = sum(mean)
        out[h] = [x / z for x in mean] if z > 0 else mean
    return out


def _single_model_vectors(rows: Iterable[Tuple[str, int, int, float]], model: str, k: int) -> Dict[int, List[float]]:
    out: Dict[int, List[float]] = defaultdict(lambda: [0.0] * k)
    for m, h, b, p in rows:
        if str(m) == model and 1 <= int(b) <= k:
            out[int(h)][int(b) - 1] = float(p or 0.0)
    return {h: v for h, v in out.items() if sum(v) > 0}


def _forecast_dates(con, pairs: Iterable[Tuple[str, str]]) -> Dict[Tuple[str, str], date]:
    out: Dict[Tuple[str, str], date] = {}
    if not _has_column(con, "forecasts_ensemble", "created_at"):
        return out
    rows = con.execute(
        "SELECT run_id, question_id, MIN(created_at) FROM forecasts_ensemble "
        "GROUP BY run_id, question_id"
    ).fetchall()
    want = set(pairs)
    for run, qid, ts in rows:
        if (str(run), str(qid)) in want and ts is not None:
            out[(str(run), str(qid))] = ts.date() if isinstance(ts, datetime) else ts
    return out


def load_samples(
    con,
    track: int,
    *,
    member_source: str = "members",
    all_production_runs: bool = False,
) -> List[Sample]:
    """Resolved samples for the fit (or, with ``all_production_runs``, every
    production run's samples, used by the backfill's per-run fits).

    ``member_source`` ``members`` recomputes the Track 1 member mean from
    member rows (raw preferred); a model name uses that stored row.
    """
    from pythia.buckets import n_buckets_for
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    k = n_buckets_for(METRIC)
    if not k or not _table_exists(con, "forecasts_raw") or not _table_exists(con, "resolutions"):
        return []
    track_sql = ""
    if _has_column(con, "questions", "track"):
        track_sql = " AND q.track = ?"
    params: List[Any] = [HAZARD, METRIC] + ([int(track)] if track_sql else [])
    test_sql = " AND NOT COALESCE(q.is_test, FALSE)" if _has_column(con, "questions", "is_test") else ""
    fr_test = " AND NOT COALESCE(fr.is_test, FALSE)" if _has_column(con, "forecasts_raw", "is_test") else ""
    if all_production_runs:
        run_sql = ""
    else:
        from pythia.tools.forecast_of_record import record_run_subquery

        run_sql = f" AND fr.run_id = {record_run_subquery(con, 'fr.question_id')}"
    rows = con.execute(
        f"""
        SELECT fr.run_id, q.question_id, upper(q.iso3), CAST(q.window_start_date AS VARCHAR),
               fr.model_name, fr.month_index, fr.bucket_index, fr.probability
        FROM forecasts_raw fr
        JOIN questions q ON q.question_id = fr.question_id
        WHERE upper(q.hazard_code) = ? AND upper(q.metric) = ?{track_sql}{test_sql}{fr_test}
          AND fr.month_index BETWEEN 1 AND 6 AND fr.bucket_index IS NOT NULL
          AND fr.probability IS NOT NULL{run_sql}
        """,
        params,
    ).fetchall()
    from pythia.tools.scoring_class import exact_outcome_clause, scored_only_clause

    res_rows = con.execute(
        f"SELECT r.question_id, r.horizon_m, r.value FROM resolutions r "
        f"WHERE r.value IS NOT NULL{scored_only_clause(con, 'r')}{exact_outcome_clause(con, 'r')}"
    ).fetchall()
    outcomes: Dict[Tuple[str, int], int] = {}
    for qid, h, v in res_rows:
        j = _bucket_index_for_value(float(v), METRIC)
        if j is not None:
            outcomes[(str(qid), int(h))] = j
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for run, qid, iso3, window, model, h, b, p in rows:
        key = (str(run), str(qid))
        g = grouped.setdefault(key, {"iso3": iso3, "window": str(window)[:7], "rows": []})
        g["rows"].append((str(model), int(h), int(b), float(p)))
    dates = _forecast_dates(con, grouped.keys())
    samples: List[Sample] = []
    ref_cache: Dict[Tuple[str, str, str], Dict[int, List[float]]] = {}
    for (run, qid), g in grouped.items():
        if not any((qid, h) in outcomes for h in range(1, 7)):
            continue
        fdate = dates.get((run, qid))
        if fdate is None:
            continue
        if _partial_input(fdate) is True:
            continue
        if member_source == "members":
            if track == 1:
                members = _member_vectors_t1(g["rows"], k)
            else:
                members = _single_model_vectors(g["rows"], "track2_flash", k)
        else:
            members = _single_model_vectors(g["rows"], member_source, k)
        if not members:
            continue
        ck = (g["iso3"], g["window"], fdate.isoformat())
        if ck not in ref_cache:
            ref_cache[ck] = reference_pool_by_horizon(con, g["iso3"], g["window"], fdate)
        ref = ref_cache[ck]
        for h, vec in members.items():
            j = outcomes.get((qid, h))
            r = ref.get(h)
            if j is None or not r or len(r) != len(vec):
                continue
            samples.append(Sample(
                question_id=qid, run_id=run, horizon=h, member=vec, ref=r, outcome=j,
                target_ym=_ym_add(g["window"], h - 1), forecast_date=fdate,
            ))
    return samples


def write_fits(con, track: int, fits: Sequence[GroupFit], as_of_month: str, is_test: bool = False) -> None:
    ensure_table(con)
    con.execute(
        f"DELETE FROM {TABLE} WHERE upper(hazard_code) = ? AND upper(metric) = ? AND track = ? "
        "AND as_of_month = ? AND COALESCE(is_test, FALSE) = ?",
        [HAZARD, METRIC, int(track), as_of_month, bool(is_test)],
    )
    now = datetime.utcnow()
    for f in fits:
        con.execute(
            f"INSERT INTO {TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [HAZARD, METRIC, int(track), f.group, f.w, f.w_best, f.n_questions,
             f.rps_at_w, f.rps_member_mean, f.rps_ref_pool, f.loo_month_rps,
             f.status, as_of_month, now, bool(is_test)],
        )


def fit(con, as_of_month: Optional[str] = None) -> Dict[str, Any]:
    """Fit and store both tracks. Never raises; returns a report."""
    as_of = as_of_month or date.today().strftime("%Y-%m")
    report: Dict[str, Any] = {"as_of_month": as_of, "tracks": {}}
    for track in (1, 2):
        try:
            samples = load_samples(con, track)
            fits = fit_groups(samples)
            write_fits(con, track, fits, as_of)
            report["tracks"][str(track)] = {
                "n_samples": len(samples),
                "groups": [f.__dict__ for f in fits],
            }
        except Exception as exc:  # noqa: BLE001
            LOG.warning("[anchored] fit failed for track %d: %s", track, exc)
            report["tracks"][str(track)] = {"error": str(exc)}
    return report


# ---------------------------------------------------------------------------
# Backfill
# ---------------------------------------------------------------------------

def backfill_name(track: int) -> str:
    return AGGREGATE_BY_TRACK[int(track)] + BACKFILL_SUFFIX


def _outcome_known_by(target_ym: str) -> date:
    from pythia.tools.base_rate_spd import ACLED_SETTLE_DAYS

    return _ym_end(target_ym) + timedelta(days=int(ACLED_SETTLE_DAYS))


def _write_vectors(con, run_id: str, question: Dict[str, Any], model_name: str,
                   vectors: Dict[int, List[float]], payload: Dict[str, Any], is_test: bool) -> int:
    from pythia.buckets import labels_for

    labels = labels_for(METRIC)
    con.execute("DELETE FROM forecasts_raw WHERE run_id = ? AND question_id = ? AND model_name = ?",
                [run_id, question["question_id"], model_name])
    con.execute("DELETE FROM forecasts_ensemble WHERE run_id = ? AND question_id = ? AND model_name = ?",
                [run_id, question["question_id"], model_name])
    n = 0
    spd_json = json.dumps(payload, default=str)
    for h, vec in sorted(vectors.items()):
        for b, p in enumerate(vec, start=1):
            cb = labels[b - 1] if b - 1 < len(labels) else str(b)
            con.execute(
                """
                INSERT INTO forecasts_raw (run_id, question_id, model_name, month_index, bucket_index,
                    probability, ok, status, spd_json, horizon_m, class_bin, p, is_test)
                VALUES (?, ?, ?, ?, ?, ?, TRUE, 'ok', ?, ?, ?, ?, ?)
                """,
                [run_id, question["question_id"], model_name, h, b, float(p), spd_json, h, cb, float(p), is_test],
            )
            con.execute(
                """
                INSERT INTO forecasts_ensemble (run_id, question_id, iso3, hazard_code, metric, model_name,
                    month_index, bucket_index, probability, ev_value, weights_profile, created_at,
                    status, human_explanation, is_test)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'anchored_backfill', CURRENT_TIMESTAMP,
                    'ok', 'backfilled anchored pool', ?)
                """,
                [run_id, question["question_id"], question["iso3"], HAZARD, METRIC, model_name,
                 h, b, float(p), is_test],
            )
            n += 1
    return n


def backfill(con, *, dry_run: bool = False) -> Dict[str, Any]:
    """Write the backfill aggregates for every past production run. Idempotent."""
    from pythia.buckets import n_buckets_for

    k = n_buckets_for(METRIC)
    report: Dict[str, Any] = {"tracks": {}}
    for track in (1, 2):
        source = BACKFILL_MEMBER_SOURCE[track]
        # Training samples: every production run's resolved forecasts, member
        # mean recomputed from raw members (the fit's own definition).
        train_all = load_samples(con, track, all_production_runs=True)
        # What to write: every production run's stored member mean.
        track_sql = " AND q.track = ?" if _has_column(con, "questions", "track") else ""
        params: List[Any] = [HAZARD, METRIC] + ([track] if track_sql else []) + [source]
        rows = con.execute(
            f"""
            SELECT fr.run_id, q.question_id, upper(q.iso3), CAST(q.window_start_date AS VARCHAR),
                   fr.model_name, fr.month_index, fr.bucket_index, fr.probability
            FROM forecasts_raw fr JOIN questions q ON q.question_id = fr.question_id
            WHERE upper(q.hazard_code) = ? AND upper(q.metric) = ?{track_sql}
              AND NOT COALESCE(q.is_test, FALSE) AND NOT COALESCE(fr.is_test, FALSE)
              AND fr.model_name = ? AND fr.probability IS NOT NULL
            """,
            params,
        ).fetchall()
        grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for run, qid, iso3, window, model, h, b, p in rows:
            g = grouped.setdefault((str(run), str(qid)), {"iso3": iso3, "window": str(window)[:7], "rows": []})
            g["rows"].append((str(model), int(h), int(b), float(p)))
        dates = _forecast_dates(con, grouped.keys())
        weight_cache: Dict[Tuple[str, date], Dict[str, float]] = {}
        n_written = n_missing = n_q = 0
        per_run: Dict[str, Dict[str, float]] = {}
        for (run, qid), g in sorted(grouped.items()):
            fdate = dates.get((run, qid))
            if fdate is None:
                continue
            members = _single_model_vectors(g["rows"], source, k)
            if not members:
                continue
            ck = (run, fdate)
            if ck not in weight_cache:
                train = [s for s in train_all
                         if s.run_id < run and _outcome_known_by(s.target_ym) < fdate]
                fits = fit_groups(train)
                weight_cache[ck] = {f.group: f.w for f in fits}
                per_run[run] = weight_cache[ck]
            weights = weight_cache[ck]
            ref = reference_pool_by_horizon(con, g["iso3"], g["window"], fdate)
            mixed, missing = anchored_vectors(members, ref, weights)
            n_missing += len(missing)
            if not mixed:
                continue
            n_q += 1
            if not dry_run:
                n_written += _write_vectors(
                    con, run, {"question_id": qid, "iso3": g["iso3"]}, backfill_name(track), mixed,
                    {"backfill": True, "anchored": {"weights": weights, "missing_horizons": missing,
                                                    "known_at": fdate.isoformat(),
                                                    "member_source": source}},
                    False,
                )
        report["tracks"][str(track)] = {
            "model_name": backfill_name(track),
            "questions": n_q,
            "rows_written": n_written,
            "horizons_without_reference": n_missing,
            "weights_by_run": per_run,
        }
    return report


# ---------------------------------------------------------------------------
# Comparison (for the PR report and the bundle)
# ---------------------------------------------------------------------------

def paired_comparison(con, a: str, b: str, *, score_type: str = "crps",
                      n_boot: int = 2000, seed: int = 20261002) -> Dict[str, Any]:
    """Mean of per-question ``a - b`` over shared (question, horizon), with a
    90% interval resampling questions. Reads ``scores``."""
    import random

    if not _table_exists(con, "scores"):
        return {"n_questions": 0}
    rows = con.execute(
        """
        SELECT sa.question_id, AVG(sa.value - sb.value)
        FROM scores sa JOIN scores sb
          ON sa.question_id = sb.question_id AND sa.horizon_m = sb.horizon_m
         AND sa.score_type = sb.score_type AND COALESCE(sa.run_id, '') = COALESCE(sb.run_id, '')
        WHERE sa.model_name = ? AND sb.model_name = ? AND sa.score_type = ?
        GROUP BY sa.question_id
        """,
        [a, b, score_type],
    ).fetchall()
    diffs = [float(d) for _q, d in rows if d is not None]
    if not diffs:
        return {"n_questions": 0}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        boots.append(sum(s) / len(s))
    boots.sort()
    return {
        "n_questions": len(diffs),
        "mean_diff": sum(diffs) / len(diffs),
        "lo90": boots[int(0.05 * n_boot)],
        "hi90": boots[int(0.95 * n_boot) - 1],
    }


def _connect(db_url: str):
    import duckdb

    path = db_url[len("duckdb:///"):] if db_url.startswith("duckdb:///") else db_url
    return duckdb.connect(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["fit", "backfill"])
    ap.add_argument("--db-url", default=os.getenv("PYTHIA_DB_URL", ""))
    ap.add_argument("--as-of-month", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        con = _connect(args.db_url)
    except Exception as exc:  # noqa: BLE001
        print(f"::warning title=Anchored pool::cannot open DB: {exc}")
        return 0
    try:
        if args.command == "fit":
            report = fit(con, args.as_of_month)
        else:
            report = backfill(con, dry_run=args.dry_run)
    except Exception as exc:  # noqa: BLE001
        print(f"::warning title=Anchored pool::{args.command} failed: {exc}")
        report = {"error": str(exc)}
    finally:
        con.close()
    text = json.dumps(report, indent=2, default=str)
    print(text[:20000])
    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
