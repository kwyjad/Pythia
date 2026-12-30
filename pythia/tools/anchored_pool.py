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
stored per forecast. Since 29 December 2026 the mean is taken over the
families in the present ensemble, for past runs too (``panel_families``).
Track 2 has one model, ``track2_flash``.

Since the same date a PUBLISHED anchored aggregate uses ``max(w_h, minimum)``
(``pythia/member_share.py``, ``forecaster.min_member_weight``, 0.25), applied
only where the live forecast reads its weights, and is written with an
unpublished twin, ``<name>_earned``, that uses the fitted weight alone. The fit,
the stored weights and the backfill never see the minimum.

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
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythia import member_share
from pythia.forecast_names import (
    ANCHORED_T1,
    ANCHORED_T2,
    ANCHORED_V2_T1,
    ANCHORED_V2_T2,
    is_non_member,
)

LOG = logging.getLogger(__name__)

HAZARD = "ACE"
METRIC = "FATALITIES"
DEFAULT_WEIGHT = 0.25
PRIOR_QUESTIONS = 20
#: What a fitted weight is shrunk toward, per track (Dec 2026, prompt 11
#: Part B). On Track 1 the members' best weight was 0 in every horizon group
#: and shrinking toward 0.25 held the stored weight at 0.05 to 0.10, which
#: cost RPS against the pool alone; there the target is 0, so the members
#: must earn their weight. Track 2 keeps 0.25. Read through ``shrink_target``
#: (config ``forecaster.anchored_pool.shrink_target``, held equal by a test).
SHRINK_TARGET_BY_TRACK = {1: 0.0, 2: 0.25}
MIN_QUESTIONS = 20
GRID_STEP = 0.05
HORIZON_GROUPS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("1", (1,)),
    ("2", (2,)),
    ("3-6", (3, 4, 5, 6)),
)
BACKFILL_SUFFIX = "_backfill"
#: The production fit admits forecasts that read a partial ACLED month
#: (Dec 2026); the counts of each kind are stamped on every fit row.
FIT_INCLUDES_PARTIAL = True
TABLE = "anchored_pool_weights"
AGGREGATE_BY_TRACK = {1: ANCHORED_T1, 2: ANCHORED_T2}
#: The reference pools an anchored aggregate can start from. ``v1`` is the
#: first pool (12-month shares + level transition); ``v2`` is ``ref_pool_v2``
#: (12-month shares + the size-banded count bootstrap), written in shadow
#: beside v1 with its own weights and backfill (owner decision 2026-11-30).
POOL_VERSIONS = ("v1", "v2")
AGGREGATE_BY_POOL_TRACK = {
    ("v1", 1): ANCHORED_T1, ("v1", 2): ANCHORED_T2,
    ("v2", 1): ANCHORED_V2_T1, ("v2", 2): ANCHORED_V2_T2,
}
REFERENCE_LABEL = {
    "v1": "ref_pool:conflictology12_0.75+level_transition_0.25",
    "v2": "ref_pool_v2:conflictology12_0.75+count_bootstrap_banded_0.25",
}


def aggregate_name(track: int, pool: str = "v1") -> str:
    return AGGREGATE_BY_POOL_TRACK[(str(pool), 1 if int(track) < 2 else 2)]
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
    # Added for the v2 pool (Dec 2026); a row without it is v1.
    con.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS pool_version TEXT")
    # How many of a group's questions read only complete months, and how many
    # read a partial month (Dec 2026, the production fit admits both).
    con.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS n_complete_input INTEGER")
    con.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS n_partial_input INTEGER")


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


def _pool_sql(con) -> str:
    """The pool predicate: a row with no ``pool_version`` is v1."""
    if _has_column(con, TABLE, "pool_version"):
        return " AND COALESCE(pool_version, 'v1') = ?"
    return " AND ? = 'v1'"


def load_weights(con, track: int, hazard: str = HAZARD, metric: str = METRIC,
                 pool: str = "v1") -> Dict[str, float]:
    """``{group: w}`` from the newest ``as_of_month``; DEFAULT_WEIGHT where absent."""
    return {g: d["w"] for g, d in load_weight_details(con, track, hazard, metric, pool).items()}


#: What a weight rests on: ``fitted`` (this group's own fit), ``inherited``
#: (too few questions, the shorter group's weight), ``default`` (no fit row,
#: or the first group with too few questions: DEFAULT_WEIGHT).
WEIGHT_FITTED = "fitted"
WEIGHT_INHERITED = "inherited"
WEIGHT_DEFAULT = "default"


def _weight_source(status: Any) -> str:
    s = str(status or "")
    if s == "fitted":
        return WEIGHT_FITTED
    if s == "too_few:shorter_group":
        return WEIGHT_INHERITED
    return WEIGHT_DEFAULT


def load_weight_details(con, track: int, hazard: str = HAZARD, metric: str = METRIC,
                        pool: str = "v1") -> Dict[str, Dict[str, Any]]:
    """``{group: {"w", "source", "status", "as_of_month"}}`` from the newest
    ``as_of_month``; DEFAULT_WEIGHT with source ``default`` where absent."""
    out: Dict[str, Dict[str, Any]] = {
        name: {"w": DEFAULT_WEIGHT, "source": WEIGHT_DEFAULT, "status": "no_row", "as_of_month": None}
        for name, _ in HORIZON_GROUPS}
    if con is None or not _table_exists(con, TABLE):
        return out
    try:
        psql = _pool_sql(con)
        rows = con.execute(
            f"""
            SELECT horizon_group, w, status, as_of_month FROM {TABLE}
            WHERE upper(hazard_code) = ? AND upper(metric) = ? AND track = ?
              AND NOT COALESCE(is_test, FALSE){psql}
              AND as_of_month = (
                  SELECT MAX(as_of_month) FROM {TABLE}
                  WHERE upper(hazard_code) = ? AND upper(metric) = ? AND track = ?
                    AND NOT COALESCE(is_test, FALSE){psql})
            """,
            [hazard, metric, int(track), str(pool), hazard, metric, int(track), str(pool)],
        ).fetchall()
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[anchored] weights unreadable, using %.2f: %s", DEFAULT_WEIGHT, exc)
        return out
    for g, w, status, as_of in rows:
        if w is not None and str(g) in out:
            out[str(g)] = {"w": float(w), "source": _weight_source(status), "status": status,
                           "as_of_month": as_of}
    return out


# ---------------------------------------------------------------------------
# The forecast itself
# ---------------------------------------------------------------------------

def reference_pool_by_horizon(con, iso3: str, window_ym: str, known_at: Any,
                              pool: str = "v1") -> Dict[int, List[float]]:
    from pythia.tools.base_rate_spd import reference_pool_spds, reference_pool_v2_spds

    fn = reference_pool_v2_spds if str(pool) == "v2" else reference_pool_spds
    try:
        spds, _src, _detail = fn(con, iso3, window_ym, known_at=known_at)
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
    pool: str = "v1",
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
        ref = reference_pool_by_horizon(con, iso3, window, known, pool=pool)
        details = load_weight_details(con, track, pool=pool)
        # The floor on the models' share applies to the published aggregate
        # only, and only here, where the live forecast reads its weights.
        share = member_share.apply(
            aggregate_name(track, pool), {g: d["w"] for g, d in details.items()},
            hazard=HAZARD, metric=METRIC, track=track, window=window)
        mixed, missing = anchored_vectors(by_h, ref, share.used)
        if missing or not mixed:
            # Whole question or nothing (Dec 2026): since the 13 December 2026
            # run the anchored aggregate is the published conflict forecast,
            # and a question with some horizons missing would be published
            # with holes. With no row the question falls back to the default
            # chain (pythia/primary_aggregate.py), counted per run.
            LOG.info("[anchored] %s: no reference pool for horizon(s) %s; no row written, the "
                     "question falls back to the default chain", question.get("question_id"),
                     missing or sorted(by_h))
            return None
        common = {
            "weight_sources": {g: d["source"] for g, d in details.items()},
            "missing_horizons": missing,
            "known_at": str(known),
            "reference": REFERENCE_LABEL.get(str(pool), REFERENCE_LABEL["v1"]),
            "pool_version": str(pool),
        }
        out: Dict[str, Any] = {
            "spds": {label_for_h[h]: {"probs": v} for h, v in mixed.items()},
            "anchored": {**share.payload(), **common},
        }
        if share.writes_twin:
            twin, _ = anchored_vectors(by_h, ref, share.fitted)
            out["earned"] = {
                "spds": {label_for_h[h]: {"probs": v} for h, v in twin.items()},
                "anchored": {"weights": share.fitted, **common},
            }
        return out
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
    #: Questions whose forecast read only complete ACLED months, and those
    #: that read a partial month as the last one (``include_partial``).
    n_complete_input: Optional[int] = None
    n_partial_input: Optional[int] = None


def shrink_target(track: int) -> float:
    """The weight a track's fit is shrunk toward (config, else the constant)."""
    t = 1 if int(track) < 2 else 2
    try:
        from pythia.config import load as _load_config

        cfg = ((_load_config() or {}).get("forecaster") or {}).get("anchored_pool") or {}
        val = (cfg.get("shrink_target") or {}).get(f"track{t}")
        if val is not None:
            return float(val)
    except Exception:  # noqa: BLE001
        pass
    return float(SHRINK_TARGET_BY_TRACK[t])


def _mean_rps(samples: Sequence[Sample], w: float) -> float:
    return sum(rps(mix(s.member, s.ref, w), s.outcome) for s in samples) / len(samples)


def _best_w(samples: Sequence[Sample], start: float = DEFAULT_WEIGHT) -> float:
    best, best_v = start, None
    for w in grid():
        v = _mean_rps(samples, w)
        if best_v is None or v < best_v - 1e-12:
            best, best_v = w, v
    return best


def _shrunk(w_best: float, n: int, target: float = DEFAULT_WEIGHT) -> float:
    return snap((n * w_best + PRIOR_QUESTIONS * target) / (n + PRIOR_QUESTIONS))


def fit_groups(samples: Sequence[Sample], target: float = DEFAULT_WEIGHT) -> List[GroupFit]:
    """Fit every horizon group from prepared samples (pure). ``target`` is
    the weight the fit is shrunk toward and the weight of a first group with
    too few questions (``shrink_target(track)`` in production)."""
    fits: List[GroupFit] = []
    previous_w = float(target)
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
            w = _shrunk(w_best, n, target)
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
                w_m = _shrunk(_best_w(train), n_train, target) if n_train >= MIN_QUESTIONS else previous_w
                loo_vals.extend(rps(mix(s.member, s.ref, w_m), s.outcome) for s in test)
        partial_q = {s.question_id for s in gs if s.extra.get("partial_input") is True}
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
            n_complete_input=n - len(partial_q),
            n_partial_input=len(partial_q),
        ))
        previous_w = w
    return fits


def loo_per_sample(samples: Sequence[Sample], target: float) -> List[Tuple[Sample, float]]:
    """Leave one observed month out, per horizon group: every sample scored
    with the weight fitted (and shrunk toward ``target``) on the other
    months. Pure; the same rule ``fit_groups`` reports as ``loo_month_rps``."""
    out: List[Tuple[Sample, float]] = []
    previous_w = float(target)
    for _name, hs in HORIZON_GROUPS:
        gs = [s for s in samples if s.horizon in hs]
        if not gs:
            continue
        n = len({s.question_id for s in gs})
        months = sorted({s.target_ym for s in gs})
        for m in months:
            train = [s for s in gs if s.target_ym != m]
            n_train = len({s.question_id for s in train})
            w_m = (_shrunk(_best_w(train), n_train, target)
                   if train and n_train >= MIN_QUESTIONS else previous_w)
            out.extend((s, rps(mix(s.member, s.ref, w_m), s.outcome)) for s in gs if s.target_ym == m)
        previous_w = _shrunk(_best_w(gs), n, target) if n >= MIN_QUESTIONS else previous_w
    return out


def target_comparison(con, *, new_targets: Optional[Mapping[int, float]] = None,
                      old_target: float = DEFAULT_WEIGHT, pool: str = "v2",
                      samples_by_track: Optional[Mapping[int, Sequence[Sample]]] = None) -> Dict[str, Any]:
    """Leave-one-month-out RPS of the anchored aggregate under the old
    shrinkage target (0.25) and each track's new one, on the fit's own
    samples, over all months and over break months (a month whose bucket
    differs from the level month's). Paired per question with a 90% interval
    resampling questions. ``adopt`` is the rule: the new target is no worse
    (point estimate) on all months and on breaks. Never raises."""
    from pythia.tools import conflict_breaks as cb

    targets = dict(new_targets or {1: shrink_target(1), 2: shrink_target(2)})
    report: Dict[str, Any] = {"pool": pool, "old_target": old_target, "tracks": {}}
    cache: Dict[Tuple[str, str, str], Optional[int]] = {}
    for track in (1, 2):
        new_t = float(targets.get(track, old_target))
        try:
            if samples_by_track is not None:
                samples = list(samples_by_track.get(track) or [])
            else:
                samples = load_samples(con, track, pool=pool, include_partial=FIT_INCLUDES_PARTIAL,
                                       panel=panel_families())
                samples, _pop = routing_population(samples)
            old = loo_per_sample(samples, old_target)
            new = loo_per_sample(samples, new_t)
            new_by = {id(s): v for s, v in new}
            tagged: Dict[str, list] = {}
            sums = {"old": {"all": [], "break": []}, "new": {"all": [], "break": []}}
            for smp, v_old in old:
                v_new = new_by.get(id(smp))
                if v_new is None:
                    continue
                cls = smp.extra.get("class") if smp.extra else None
                if cls is None and con is not None:
                    lb = cb.level_bucket(con, smp.extra.get("iso3"), smp.extra.get("window"),
                                         smp.forecast_date, cache)
                    cls = cb.classify(lb, smp.outcome)
                tagged.setdefault(smp.question_id, []).append((v_new - v_old, cls))
                for key, val in (("old", v_old), ("new", v_new)):
                    sums[key]["all"].append(val)
                    if cls == cb.BREAK:
                        sums[key]["break"].append(val)
            mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
            split = cb.split_paired(tagged)
            m = {k: {c: mean(v) for c, v in d.items()} for k, d in sums.items()}
            adopt = bool(
                split["all"]["n_pairs"] and split["all"]["mean"] is not None and split["all"]["mean"] <= 1e-12
                and (split["break"]["mean"] is None or split["break"]["mean"] <= 1e-12)
            )
            report["tracks"][str(track)] = {
                "old_target": old_target, "new_target": new_t,
                "n_samples": len(samples), "n_questions": len({s.question_id for s in samples}),
                "loo_rps_old": m["old"], "loo_rps_new": m["new"],
                "new_minus_old": split,
                "adopt_new_target": adopt if new_t != old_target else None,
            }
        except Exception as exc:  # noqa: BLE001
            report["tracks"][str(track)] = {"error": f"{type(exc).__name__}: {exc}"}
    return report


def render_target_comparison(rep: Mapping[str, Any]) -> str:
    from pythia.tools.conflict_breaks import format_split

    lines = ["## Shrinkage target: leave-one-month-out RPS", "",
             f"Pool {rep.get('pool')}. New target minus old (0.25); negative means the new target is better.",
             "", "| track | old | new | questions | old LOO RPS all / breaks | new LOO RPS all / breaks | "
             "new minus old, all | new minus old, breaks | adopt |", "|---|---|---|---|---|---|---|---|---|"]
    f4 = lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else "n/a"  # noqa: E731
    for track, t in sorted((rep.get("tracks") or {}).items()):
        if "error" in t:
            lines.append(f"| {track} | error: {t['error']} |")
            continue
        d = t["new_minus_old"]
        lines.append(
            f"| {track} | {t['old_target']:.2f} | {t['new_target']:.2f} | {t['n_questions']} | "
            f"{f4(t['loo_rps_old']['all'])} / {f4(t['loo_rps_old']['break'])} | "
            f"{f4(t['loo_rps_new']['all'])} / {f4(t['loo_rps_new']['break'])} | "
            f"{format_split(d['all'])} | {format_split(d['break'])} | {t['adopt_new_target']} |")
    return "\n".join(lines) + "\n"


def _partial_input(forecast_date: date) -> Optional[bool]:
    try:
        from scripts.ai_bundle.error_attribution import input_partial_month

        flag, _basis = input_partial_month(HAZARD, forecast_date)
        return flag
    except Exception:  # noqa: BLE001
        return False if forecast_date >= date(2026, 9, 30) else None


def panel_families() -> Optional[frozenset]:
    """The model families (and unregistered ids) voting in the present
    ensemble; None when the config cannot be read, which keeps every member."""
    try:
        from pythia.llm_profiles import model_family, voting_ensemble_model_ids

        keys = {model_family(m) or m for m in voting_ensemble_model_ids()}
    except Exception:  # noqa: BLE001
        return None
    return frozenset(keys) or None


def in_panel(member: str, panel: Optional[frozenset]) -> bool:
    """Whether a member row's model belongs to a family in ``panel``. A name
    no family lists (an ad-hoc override run) counts only as itself."""
    if panel is None:
        return True
    from pythia.llm_profiles import model_family

    return (model_family(member) or member) in panel


def _member_vectors_t1(rows: Iterable[Tuple[str, int, int, float]], k: int,
                       panel: Optional[frozenset] = None,
                       prefer_raw: bool = True) -> Dict[int, List[float]]:
    """Equal-weight mean of member vectors per horizon, ``<model>__raw``
    preferred (``prefer_raw``; else the row that was pooled), over the
    families in ``panel`` (every member with None)."""
    by: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0] * k))
    for model, h, b, p in rows:
        if 1 <= int(b) <= k:
            by[str(model)][int(h)][int(b) - 1] = float(p or 0.0)
    names = set(by)
    use: Dict[str, str] = {}
    for name in names:
        if name.endswith("__raw"):
            base = name[: -len("__raw")]
            if prefer_raw and not is_non_member(base) and in_panel(base, panel):
                use[base] = name
        elif not is_non_member(name) and in_panel(name, panel):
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
    pool: str = "v1",
    include_partial: bool = False,
    panel: Optional[frozenset] = None,
) -> List[Sample]:
    """Resolved samples for the fit (or, with ``all_production_runs``, every
    production run's samples, used by the backfill's per-run fits).

    ``member_source`` ``members`` recomputes the Track 1 member mean from
    member rows (raw preferred); a model name uses that stored row.
    ``panel`` keeps the member mean to those model families, for past runs
    too: the live fit passes the present ensemble's (``panel_families``), so
    the weight describes the panel that will use it. The backfill passes None
    and keeps the weights it was written with.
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
        partial = _partial_input(fdate) is True
        if partial and not include_partial:
            continue
        if member_source == "members":
            if track == 1:
                members = _member_vectors_t1(g["rows"], k, panel)
            else:
                members = _single_model_vectors(g["rows"], "track2_flash", k)
        else:
            members = _single_model_vectors(g["rows"], member_source, k)
        if not members:
            continue
        ck = (g["iso3"], g["window"], fdate.isoformat())
        if ck not in ref_cache:
            ref_cache[ck] = reference_pool_by_horizon(con, g["iso3"], g["window"], fdate, pool=pool)
        ref = ref_cache[ck]
        for h, vec in members.items():
            j = outcomes.get((qid, h))
            r = ref.get(h)
            if j is None or not r or len(r) != len(vec):
                continue
            samples.append(Sample(
                question_id=qid, run_id=run, horizon=h, member=vec, ref=r, outcome=j,
                target_ym=_ym_add(g["window"], h - 1), forecast_date=fdate,
                extra={"iso3": g["iso3"], "window": g["window"], "partial_input": partial},
            ))
    return samples


#: Resolved questions of the uncertainty-routed population a track needs before
#: the fit reads that population alone (Dec 2026, prompt 7 Part D).
ROUTED_MIN_QUESTIONS = 20


def routing_population(samples: Sequence[Sample]) -> Tuple[List[Sample], str]:
    """Keep the fit to ONE routed population. From the date gate
    (``ace_routing.routing_from``) Track 1 holds the questions where the
    reference pool is least sure, not the ones the regime-change flag chose,
    and Track 2 the rest; a weight fitted on a mix would describe neither. The
    fit reads the routed questions alone once a track has
    ``ROUTED_MIN_QUESTIONS`` of them resolved, and until then the questions
    routed by the flag alone (the weights the first routed runs use)."""
    try:
        from pythia.tools.ace_routing import routed_by_uncertainty
    except Exception:  # noqa: BLE001
        return list(samples), "unsplit"
    routed = [x for x in samples if routed_by_uncertainty((x.extra or {}).get("window"))]
    if not routed:
        return list(samples), "rc_routed"
    if len({x.question_id for x in routed}) >= ROUTED_MIN_QUESTIONS:
        return routed, "uncertainty_routed"
    ids = {id(x) for x in routed}
    return [x for x in samples if id(x) not in ids], "rc_routed_until_routed_has_enough"


def write_fits(con, track: int, fits: Sequence[GroupFit], as_of_month: str, is_test: bool = False,
               pool: str = "v1") -> None:
    ensure_table(con)
    con.execute(
        f"DELETE FROM {TABLE} WHERE upper(hazard_code) = ? AND upper(metric) = ? AND track = ? "
        "AND as_of_month = ? AND COALESCE(is_test, FALSE) = ? AND COALESCE(pool_version, 'v1') = ?",
        [HAZARD, METRIC, int(track), as_of_month, bool(is_test), str(pool)],
    )
    now = datetime.utcnow()
    for f in fits:
        con.execute(
            f"""INSERT INTO {TABLE} (hazard_code, metric, track, horizon_group, w, w_best, n_questions,
                rps_at_w, rps_member_mean, rps_ref_pool, loo_month_rps, status, as_of_month, fitted_at,
                is_test, pool_version, n_complete_input, n_partial_input)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [HAZARD, METRIC, int(track), f.group, f.w, f.w_best, f.n_questions,
             f.rps_at_w, f.rps_member_mean, f.rps_ref_pool, f.loo_month_rps,
             f.status, as_of_month, now, bool(is_test), str(pool),
             f.n_complete_input, f.n_partial_input],
        )


def fit(con, as_of_month: Optional[str] = None, pools: Sequence[str] = POOL_VERSIONS) -> Dict[str, Any]:
    """Fit and store both tracks for every pool. Never raises; returns a report
    (``tracks`` is v1, kept in its old shape; ``pools`` carries every pool)."""
    as_of = as_of_month or date.today().strftime("%Y-%m")
    report: Dict[str, Any] = {"as_of_month": as_of, "tracks": {}, "pools": {}}
    for pool in pools:
        per: Dict[str, Any] = {}
        for track in (1, 2):
            try:
                # Partial-input forecasts are admitted (Dec 2026): complete-input
                # ones alone left 16 questions a track, under the floor, so every
                # pair took the default. A partial month handicapped the members,
                # so admitting them can only UNDERSTATE the member weight.
                samples = load_samples(con, track, pool=pool, include_partial=FIT_INCLUDES_PARTIAL,
                                       panel=panel_families())
                samples, population = routing_population(samples)
                fits = fit_groups(samples, shrink_target(track))
                write_fits(con, track, fits, as_of, pool=pool)
                per[str(track)] = {
                    "n_samples": len(samples), "routing_population": population,
                    "groups": [f.__dict__ for f in fits],
                }
            except Exception as exc:  # noqa: BLE001
                LOG.warning("[anchored] fit failed for %s track %d: %s", pool, track, exc)
                per[str(track)] = {"error": str(exc)}
        report["pools"][pool] = per
        if pool == "v1":
            report["tracks"] = per
    return report


# ---------------------------------------------------------------------------
# Backfill
# ---------------------------------------------------------------------------

def backfill_name(track: int, pool: str = "v1") -> str:
    return aggregate_name(track, pool) + BACKFILL_SUFFIX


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


def _weight_sources(fits: Sequence[GroupFit]) -> Dict[str, str]:
    """Per group, where its weight came from: ``fitted`` (its own fit),
    ``inherited`` (a shorter group's fitted weight) or ``default`` (nothing
    was known yet, so DEFAULT_WEIGHT)."""
    out: Dict[str, str] = {}
    previous = "default"
    for f in fits:
        if f.status == "fitted":
            out[f.group] = "fitted"
            previous = "inherited"
        else:
            out[f.group] = previous
    return out


@dataclass
class BackfillPair:
    """One backfilled (run, question, horizon): what was written and the
    vectors it was built from, for the report."""
    run_id: str
    question_id: str
    iso3: str
    window: str
    horizon: int
    forecast_date: date
    track: int
    pool: str
    member: List[float]
    ref: List[float]
    anchored: List[float]
    w: float
    w_source: str


def backfill(con, *, dry_run: bool = False, pools: Sequence[str] = POOL_VERSIONS,
             collect: Optional[List[BackfillPair]] = None) -> Dict[str, Any]:
    """Write the backfill aggregates for every past production run, for every
    pool. Idempotent. Each run's weights are fitted only on outcomes known
    before that run (an outcome month counts ``ACLED_SETTLE_DAYS`` after it
    ended); with nothing known the weight is DEFAULT_WEIGHT and the pair is
    marked ``w_source = default``. ``collect`` receives every pair built."""
    from pythia.buckets import n_buckets_for

    k = n_buckets_for(METRIC)
    report: Dict[str, Any] = {"tracks": {}, "pools": {}}
    for pool in pools:
        per_pool: Dict[str, Any] = {}
        for track in (1, 2):
            source = BACKFILL_MEMBER_SOURCE[track]
            # Training samples: every production run's resolved forecasts,
            # member mean recomputed from raw members (the fit's own definition),
            # admitting partial-input forecasts exactly as the live fit does
            # (FIT_INCLUDES_PARTIAL). Until Dec 2026 the backfill left them out
            # while the live fit took them in, so every backfill pair carried the
            # default weight and none carried the weight the published figure uses.
            train_all = load_samples(con, track, all_production_runs=True, pool=pool,
                                     include_partial=FIT_INCLUDES_PARTIAL)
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
                g = grouped.setdefault((str(run), str(qid)),
                                       {"iso3": iso3, "window": str(window)[:7], "rows": []})
                g["rows"].append((str(model), int(h), int(b), float(p)))
            dates = _forecast_dates(con, grouped.keys())
            fit_cache: Dict[Tuple[str, date], List[GroupFit]] = {}
            n_written = n_missing = n_q = n_pairs = n_default = 0
            per_run: Dict[str, Dict[str, float]] = {}
            for (run, qid), g in sorted(grouped.items()):
                fdate = dates.get((run, qid))
                if fdate is None:
                    continue
                members = _single_model_vectors(g["rows"], source, k)
                if not members:
                    continue
                ck = (run, fdate)
                if ck not in fit_cache:
                    train = [s for s in train_all
                             if s.run_id < run and _outcome_known_by(s.target_ym) < fdate]
                    fit_cache[ck] = fit_groups(train, shrink_target(track))
                    per_run[run] = {f.group: f.w for f in fit_cache[ck]}
                fits = fit_cache[ck]
                weights = {f.group: f.w for f in fits}
                sources = _weight_sources(fits)
                ref = reference_pool_by_horizon(con, g["iso3"], g["window"], fdate, pool=pool)
                mixed, missing = anchored_vectors(members, ref, weights)
                n_missing += len(missing)
                if not mixed:
                    continue
                n_q += 1
                for h, vec in mixed.items():
                    grp = group_for_horizon(h)
                    n_pairs += 1
                    if sources.get(grp) == "default":
                        n_default += 1
                    if collect is not None:
                        collect.append(BackfillPair(
                            run_id=run, question_id=qid, iso3=str(g["iso3"]), window=g["window"],
                            horizon=int(h), forecast_date=fdate, track=track, pool=pool,
                            member=list(members[h]), ref=list(ref[h]), anchored=list(vec),
                            w=float(weights.get(grp, shrink_target(track))),
                            w_source=sources.get(grp, "default"),
                        ))
                if not dry_run:
                    n_written += _write_vectors(
                        con, run, {"question_id": qid, "iso3": g["iso3"]}, backfill_name(track, pool),
                        mixed,
                        {"backfill": True, "anchored": {"weights": weights, "weight_sources": sources,
                                                        "missing_horizons": missing,
                                                        "known_at": fdate.isoformat(),
                                                        "member_source": source,
                                                        "pool_version": pool,
                                                        "reference": REFERENCE_LABEL[pool]}},
                        False,
                    )
            per_pool[str(track)] = {
                "model_name": backfill_name(track, pool),
                "questions": n_q,
                "horizons": n_pairs,
                "horizons_with_default_weight": n_default,
                "rows_written": n_written,
                "horizons_without_reference": n_missing,
                "weights_by_run": per_run,
            }
        report["pools"][pool] = per_pool
        if pool == "v1":
            report["tracks"] = per_pool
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


# ---------------------------------------------------------------------------
# Backfill report (pre-13 December follow-up, Part A)
# ---------------------------------------------------------------------------

#: The aggregate a track published before any switch, and the plain member
#: mean (Track 2 has one model, so its member mean IS the published row).
OLD_PRIMARY = {1: "ensemble_bayesmc_v2", 2: "track2_flash"}
REPORT_FILE_MD = "anchored_pool_backfill.md"
REPORT_FILE_JSON = "anchored_pool_backfill.json"


def _outcomes(con) -> Dict[Tuple[str, int], int]:
    from pythia.tools.base_rate_spd import _bucket_index_for_value
    from pythia.tools.scoring_class import exact_outcome_clause, scored_only_clause

    out: Dict[Tuple[str, int], int] = {}
    if not _table_exists(con, "resolutions"):
        return out
    for qid, h, v in con.execute(
        f"SELECT r.question_id, r.horizon_m, r.value FROM resolutions r "
        f"WHERE r.value IS NOT NULL{scored_only_clause(con, 'r')}{exact_outcome_clause(con, 'r')}"
    ).fetchall():
        j = _bucket_index_for_value(float(v), METRIC)
        if j is not None:
            out[(str(qid), int(h))] = j
    return out


def _stored_vectors(con, model: str, keys: Iterable[Tuple[str, str]], k: int
                    ) -> Dict[Tuple[str, str, int], List[float]]:
    want = set(keys)
    out: Dict[Tuple[str, str, int], List[float]] = defaultdict(lambda: [0.0] * k)
    for run, qid, h, b, p in con.execute(
        "SELECT run_id, question_id, month_index, bucket_index, probability FROM forecasts_raw "
        "WHERE model_name = ? AND probability IS NOT NULL AND month_index BETWEEN 1 AND 6",
        [model],
    ).fetchall():
        if (str(run), str(qid)) in want and 1 <= int(b) <= k:
            out[(str(run), str(qid), int(h))][int(b) - 1] = float(p)
    return {key: v for key, v in out.items() if sum(v) > 0}


def score_backfill(con, pairs: Sequence[BackfillPair]) -> Dict[str, int]:
    """Write Brier / log / RPS (``crps``) for every backfilled pair with an
    exact, scored outcome, under its backfill name and run, as compute_scores
    would. Idempotent: the backfill names' rows are replaced."""
    from pythia.tools.compute_scores import _brier, _log_score, _rps
    from pythia.tools.score_baselines import ensure_baseline_tables

    ensure_baseline_tables(con)
    outcomes = _outcomes(con)
    names = sorted({backfill_name(p.track, p.pool) for p in pairs})
    for name in names:
        con.execute("DELETE FROM scores WHERE model_name = ?", [name])
    now = datetime.utcnow()
    written: Dict[str, int] = defaultdict(int)
    rows = []
    for p in pairs:
        j = outcomes.get((p.question_id, p.horizon))
        if j is None:
            continue
        name = backfill_name(p.track, p.pool)
        for st, val in (("brier", _brier(p.anchored, j)), ("log", _log_score(p.anchored, j)),
                        ("crps", _rps(p.anchored, j))):
            rows.append((p.question_id, p.horizon, METRIC, st, name, float(val), p.run_id, now, False))
        written[name] += 3
    if rows:
        con.executemany(
            "INSERT INTO scores (question_id, horizon_m, metric, score_type, model_name, value, run_id, "
            "created_at, is_test) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return dict(written)


def _record_runs_by_question(pairs: Sequence[BackfillPair]) -> Dict[str, str]:
    """The forecast of record per question: its latest production run."""
    out: Dict[str, str] = {}
    for p in pairs:
        if p.run_id > out.get(p.question_id, ""):
            out[p.question_id] = p.run_id
    return out


def backfill_report(con, pairs: Sequence[BackfillPair]) -> Dict[str, Any]:
    """The Part A tables per track, on one paired set of question-horizons.

    Paired set: the forecast of record of each resolved question, horizons
    where both anchored aggregates, the old primary and an exact outcome
    exist. Every difference is paired per question with a 90% interval that
    resamples questions, all months / breaks only / stays only.
    """
    from pythia.buckets import n_buckets_for
    from pythia.tools import conflict_breaks as cb
    from scripts.ai_bundle.error_attribution import _cluster_mean_ci

    k = n_buckets_for(METRIC)
    outcomes = _outcomes(con)
    level_cache: Dict[Tuple[str, str, str], Optional[int]] = {}
    report: Dict[str, Any] = {"tracks": {}}
    for track in (1, 2):
        tp = [p for p in pairs if p.track == track]
        record = _record_runs_by_question(tp)
        by_key: Dict[Tuple[str, int], Dict[str, BackfillPair]] = {}
        for p in tp:
            if record.get(p.question_id) == p.run_id:
                by_key.setdefault((p.question_id, p.horizon), {})[p.pool] = p
        primary = _stored_vectors(con, OLD_PRIMARY[track],
                                  {(record[q], q) for q in record}, k)
        cells = []
        for (qid, h), per in sorted(by_key.items()):
            if "v1" not in per or "v2" not in per:
                continue
            j = outcomes.get((qid, h))
            run = per["v1"].run_id
            pv = primary.get((run, qid, h))
            if j is None or pv is None:
                continue
            a = per["v1"]
            lb = cb.level_bucket(con, a.iso3, a.window, a.forecast_date, level_cache)
            cells.append({
                "qid": qid, "h": h, "cls": cb.classify(lb, j),
                "default": "default" in (per["v1"].w_source, per["v2"].w_source),
                "rps": {
                    "anchored_v1": rps(per["v1"].anchored, j),
                    "anchored_v2": rps(per["v2"].anchored, j),
                    "old_primary": rps(pv, j),
                    "member_mean": rps(per["v1"].member, j),
                    "ref_pool": rps(per["v1"].ref, j),
                    "ref_pool_v2": rps(per["v2"].ref, j),
                },
            })

        def tables(cs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            means: Dict[str, Any] = {}
            for name in ("anchored_v1", "anchored_v2", "old_primary", "member_mean", "ref_pool", "ref_pool_v2"):
                vals = [c["rps"][name] for c in cs]
                means[name] = (sum(vals) / len(vals)) if vals else None
            diffs: Dict[str, Any] = {}
            for label, a, b in (
                ("anchored_v1_minus_old_primary", "anchored_v1", "old_primary"),
                ("anchored_v1_minus_ref_pool", "anchored_v1", "ref_pool"),
                ("anchored_v2_minus_old_primary", "anchored_v2", "old_primary"),
                ("anchored_v2_minus_ref_pool_v2", "anchored_v2", "ref_pool_v2"),
                ("ref_pool_v2_minus_ref_pool", "ref_pool_v2", "ref_pool"),
            ):
                tagged: Dict[str, list] = {}
                for c in cs:
                    tagged.setdefault(c["qid"], []).append((c["rps"][a] - c["rps"][b], c["cls"]))
                diffs[label] = cb.split_paired(tagged, ci=_cluster_mean_ci)
            return {
                "n_pairs": len(cs),
                "n_questions": len({c["qid"] for c in cs}),
                "n_breaks": sum(1 for c in cs if c["cls"] == cb.BREAK),
                "n_stays": sum(1 for c in cs if c["cls"] == cb.STAY),
                "mean_rps": means,
                "diffs": diffs,
            }

        fits_now: Dict[str, Any] = {}
        fits_partial: Dict[str, Any] = {}
        for pool in POOL_VERSIONS:
            try:
                # The live fit's own rule (FIT_INCLUDES_PARTIAL).
                fits_now[pool] = [f.__dict__ for f in fit_groups(
                    load_samples(con, track, pool=pool, include_partial=FIT_INCLUDES_PARTIAL,
                                 panel=panel_families()),
                    shrink_target(track))]
                # Sensitivity only: the fit on complete-input forecasts alone.
                fits_partial[pool] = [f.__dict__ for f in fit_groups(
                    load_samples(con, track, pool=pool, include_partial=False, panel=panel_families()),
                    shrink_target(track))]
            except Exception as exc:  # noqa: BLE001
                fits_now[pool] = {"error": str(exc)}
        report["tracks"][str(track)] = {
            "old_primary": OLD_PRIMARY[track],
            "member_mean": BACKFILL_MEMBER_SOURCE[track],
            "all": tables(cells),
            "without_default_weight": tables([c for c in cells if not c["default"]]),
            "pairs_with_default_weight": sum(1 for c in cells if c["default"]),
            "fits_now": fits_now,
            "fits_complete_input_only": fits_partial,
            "reading": _weight_reading(fits_now),
            "reading_complete_input_only": _weight_reading(fits_partial),
        }
    return report


def _weight_reading(fits_now: Mapping[str, Any]) -> List[str]:
    """Plain sentences on what the fitted member weights say."""
    out: List[str] = []
    for pool, fits in fits_now.items():
        if not isinstance(fits, list):
            continue
        for f in fits:
            wb, n = f.get("w_best"), int(f.get("n_questions") or 0)
            if wb is None:
                out.append(f"{pool} horizon {f['group']}: no resolved samples.")
                continue
            if wb <= 0.1:
                what = "the members add nothing to the reference pool on these questions"
            elif wb >= 0.5:
                what = "the members carry at least as much as the reference pool"
            else:
                what = "the members add a little to the reference pool"
            out.append(f"{pool} horizon {f['group']}: best member weight {wb:.2f} on {n} questions "
                       f"(stored {f['w']:.2f}, {f['status']}): {what}.")
    return out


def render_backfill_report(report: Mapping[str, Any]) -> str:
    from pythia.tools.conflict_breaks import format_split

    lines = ["# Anchored pool backfill", "",
             "RPS on the forecast of record of each resolved ACE/FATALITIES question, paired on the "
             "same question-horizons. Differences are first minus second (negative: first better), "
             "with a 90% interval resampling questions. A break is a month whose bucket differs from "
             "the level month's; under ten pairs a split is never called.", ""]
    names = (("anchored_v1", "anchored v1"), ("anchored_v2", "anchored v2"), ("old_primary", "old primary"),
             ("member_mean", "member mean"), ("ref_pool", "ref pool"), ("ref_pool_v2", "ref pool v2"))
    for track, t in sorted((report.get("tracks") or {}).items()):
        lines.append(f"## Track {track} (old primary `{t['old_primary']}`, member mean `{t['member_mean']}`)")
        for label, key in (("All pairs", "all"), ("Without default-weight pairs", "without_default_weight")):
            tb = t.get(key) or {}
            lines += ["", f"### {label}: {tb.get('n_pairs', 0)} pairs, {tb.get('n_questions', 0)} questions "
                      f"({tb.get('n_breaks', 0)} breaks, {tb.get('n_stays', 0)} stays)", "",
                      "| " + " | ".join(n for _, n in names) + " |",
                      "|" + "---|" * len(names)]
            m = tb.get("mean_rps") or {}
            lines.append("| " + " | ".join(f"{m[k]:.4f}" if m.get(k) is not None else "n/a"
                                           for k, _ in names) + " |")
            lines += ["", "| difference | all months | breaks only | stays only |", "|---|---|---|---|"]
            for dname, d in (tb.get("diffs") or {}).items():
                lines.append(f"| {dname.replace('_', ' ')} | {format_split(d['all'])} | "
                             f"{format_split(d['break'])} | {format_split(d['stay'])} |")
        lines += ["", f"Pairs whose weight was the default 0.25 because nothing was known yet: "
                      f"{t.get('pairs_with_default_weight', 0)}.", "", "### Fitted weights now", "",
                  "| pool | horizon group | stored w | best w | questions | status | RPS at w | "
                  "member mean | ref pool | leave-one-month-out |", "|---|---|---|---|---|---|---|---|---|---|"]
        f2 = lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else "n/a"  # noqa: E731
        for pool, fits in (t.get("fits_now") or {}).items():
            if not isinstance(fits, list):
                continue
            for f in fits:
                wb = f.get("w_best")
                lines.append(f"| {pool} | {f['group']} | {f['w']:.2f} | "
                             f"{(f'{wb:.2f}' if wb is not None else 'n/a')} | {f['n_questions']} | "
                             f"{f['status']} | {f2(f.get('rps_at_w'))} | {f2(f.get('rps_member_mean'))} | "
                             f"{f2(f.get('rps_ref_pool'))} | {f2(f.get('loo_month_rps'))} |")
        lines += [""] + [f"- {r}" for r in t.get("reading") or []]
        lines += ["", "Sensitivity, the fit on complete-input forecasts alone:", ""]
        lines += [f"- {r}" for r in t.get("reading_complete_input_only") or []] + [""]
    return "\n".join(lines) + "\n"


def run_report(con, out_dir: str, *, write: bool = True) -> Dict[str, Any]:
    """Backfill both pools, score the backfilled rows, and write the report
    (``anchored_pool_backfill.md`` / ``.json``). ``write`` False builds the
    pairs and report without touching forecasts_raw or scores."""
    from pathlib import Path

    pairs: List[BackfillPair] = []
    bf = backfill(con, dry_run=not write, collect=pairs)
    scored = score_backfill(con, pairs) if write else {}
    rep = backfill_report(con, pairs)
    rep["backfill"] = {pool: {t: {k: v for k, v in d.items() if k != "weights_by_run"}
                              for t, d in per.items()} for pool, per in bf.get("pools", {}).items()}
    rep["scores_written"] = scored
    rep["shrink_target"] = target_comparison(con)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT_FILE_JSON).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    (out / REPORT_FILE_MD).write_text(
        render_backfill_report(rep) + "\n" + render_target_comparison(rep["shrink_target"]), encoding="utf-8")
    return rep


def _connect(db_url: str):
    import duckdb

    path = db_url[len("duckdb:///"):] if db_url.startswith("duckdb:///") else db_url
    return duckdb.connect(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["fit", "backfill", "report", "targets"])
    ap.add_argument("--db-url", default=os.getenv("PYTHIA_DB_URL", ""))
    ap.add_argument("--as-of-month", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-json", default=None)
    ap.add_argument("--out-dir", default="diagnostics/anchored_pool",
                    help="report: where anchored_pool_backfill.md/.json go")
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
        elif args.command == "report":
            report = run_report(con, args.out_dir, write=not args.dry_run)
        elif args.command == "targets":
            report = target_comparison(con)
            print(render_target_comparison(report))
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


def weight_sources_for_run(con, run_id: str) -> Dict[str, Dict[str, Any]]:
    """``{model_name: {"weights": {...}, "sources": {...}, "n_questions": n}}``
    for the anchored aggregates a forecast run wrote, read from the stored
    rows (``spd_json.anchored``). A group whose source is ``default`` used
    DEFAULT_WEIGHT, which the cycle summary says. Never raises."""
    out: Dict[str, Dict[str, Any]] = {}
    try:
        from pythia.forecast_names import ANCHORED_AGGREGATES

        names = sorted(ANCHORED_AGGREGATES)
        rows = con.execute(
            f"SELECT model_name, question_id, ANY_VALUE(spd_json) FROM forecasts_raw "
            f"WHERE run_id = ? AND model_name IN ({', '.join('?' for _ in names)}) GROUP BY 1, 2",
            [run_id, *names]).fetchall()
    except Exception as exc:  # noqa: BLE001
        LOG.debug("[anchored] weight sources unreadable for %s: %s", run_id, exc)
        return out
    for model, _qid, raw in rows:
        try:
            block = (json.loads(raw) if isinstance(raw, str) else (raw or {})).get("anchored") or {}
        except Exception:  # noqa: BLE001
            block = {}
        d = out.setdefault(str(model), {"weights": block.get("weights") or {},
                                        "sources": block.get("weight_sources") or {},
                                        "n_questions": 0})
        d["n_questions"] += 1
    return out


def default_weight_groups(con, run_id: str) -> List[str]:
    """``["<aggregate>:<group>", ...]`` where a run's anchored aggregate used
    DEFAULT_WEIGHT (no fit, or too few questions in the first group). Rows
    written before ``weight_sources`` existed say nothing and are skipped."""
    out: List[str] = []
    for model, d in sorted(weight_sources_for_run(con, run_id).items()):
        for g, src in sorted((d.get("sources") or {}).items()):
            if src == WEIGHT_DEFAULT:
                out.append(f"{model}:{g}")
    return out
