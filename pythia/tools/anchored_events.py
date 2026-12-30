# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Anchored aggregates for drought and cyclone events and drought Phase 3+
(Dec 2026, prompt 11 Part F).

What worked for conflict deaths, a statistical reference the models must earn
weight against, applied to the questions now at the bottom of Fred's record:

``ensemble_anchored_bin_v1`` (Track 1) / ``track2_anchored_bin_v1`` (Track 2)
    DR and TC EVENT_OCCURRENCE: ``w x members + (1 - w) x reference``, the
    members as today's binary primary combines them (the stored primary
    aggregate: BayesMC, else the mean, else ``track2_flash``), the reference
    ``__ext_dr_event_ref`` / ``__ext_tc_event_ref``
    (``pythia/tools/event_reference.py``). A beta-transformed form, a
    logistic recalibration of the blend fitted on the same rows
    (``sigmoid(a + b x logit(blend))``), is fitted beside it; the form with
    the lower leave-one-month-out Brier is the one written, named in the row's
    payload (a linear blend of calibrated forecasts loses sharpness, which is
    what the recalibration can restore).
``ensemble_anchored_p3_v1`` / ``track2_anchored_p3_v1``
    DR PHASE3PLUS_IN_NEED: the conflict anchored pool's code
    (``anchored_pool.fit_groups``, ``mix``, ``rps``) with ``__ext_phase3_proj``
    as the reference.

A yes/no forecast is carried as the two-band vector ``[P(yes), P(no)]``:
RPS on two bands is the Brier score, so the conflict pool's fit, grid and
leave-one-month-out code apply unchanged. Weights are fitted per (hazard,
metric, track, horizon group 1 | 2 | 3-6) with the shrinkage target 0 and a
prior worth 20 questions, so the models earn their weight
(``SHRINK_TARGET``). Stored in ``anchored_event_weights``, refitted monthly in
the calibration chain (``fit``).

``backfill`` writes ``<name>_backfill`` rows for every past production run
whose primary rows are stored, each from a reference built on outcomes known
before the run (``event_reference.model_as_of``) and weights fitted only on
outcomes known before it; ``score_backfill`` scores them (Brier for events,
Brier / log / RPS for Phase 3+). ``rule`` applies Part F's second half:
the anchored aggregate against the current primary on resolved production
questions, paired, with a 90% interval resampling questions.

Nothing here changes a published forecast. Which aggregate is published is
``pythia/primary_aggregate.py``'s map; a switch is a date-gated override
there. Never in member weights, advice or recalibration
(``pythia.forecast_names``).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythia import member_share
from pythia.forecast_names import EARNED_SUFFIX
from pythia.tools import anchored_pool as ap

LOG = logging.getLogger(__name__)

BIN_T1 = "ensemble_anchored_bin_v1"
BIN_T2 = "track2_anchored_bin_v1"
P3_T1 = "ensemble_anchored_p3_v1"
P3_T2 = "track2_anchored_p3_v1"
GROUPS: Tuple[Tuple[str, str], ...] = (("DR", "EVENT_OCCURRENCE"), ("TC", "EVENT_OCCURRENCE"),
                                       ("DR", "PHASE3PLUS_IN_NEED"))
SHRINK_TARGET = 0.0
TABLE = "anchored_event_weights"
BACKFILL_SUFFIX = "_backfill"
REFERENCE_NAMES = {("DR", "EVENT_OCCURRENCE"): "__ext_dr_event_ref",
                   ("TC", "EVENT_OCCURRENCE"): "__ext_tc_event_ref",
                   ("DR", "PHASE3PLUS_IN_NEED"): "__ext_phase3_proj"}
MIN_PAIRS = 10
#: Switches the owner has turned down. The monthly rule still reports whether
#: the group passes; it says this beside the answer and proposes nothing.
OWNER_CANCELLED = {
    "TC/EVENT_OCCURRENCE/1": "the owner cancelled this switch on 29 December 2026, before its first run "
                             "(the purpose of Fred is to use the models)",
}
FLAG_ENV = "PYTHIA_EVENT_ANCHORED"


def is_binary(metric: str) -> bool:
    return str(metric).upper() == "EVENT_OCCURRENCE"


def aggregate_name(metric: str, track: int) -> str:
    t1 = int(track or 1) < 2
    if is_binary(metric):
        return BIN_T1 if t1 else BIN_T2
    return P3_T1 if t1 else P3_T2


def backfill_name(metric: str, track: int) -> str:
    return aggregate_name(metric, track) + BACKFILL_SUFFIX


def enabled() -> bool:
    """Live writing, read env first, then config ``forecaster.event_anchored``."""
    v = os.getenv(FLAG_ENV, "").strip().lower()
    if v:
        return v in ("1", "true", "yes", "on")
    try:
        from pythia.config import load

        return bool(((load() or {}).get("forecaster") or {}).get("event_anchored"))
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------

#: Backfills read the GDACS rows as the database held them on the forecast
#: date (``created_at``): many drought alerts for a level month were first
#: written after the forecast, and the reference leans on the level month's
#: state. ``PYTHIA_EVENT_ANCHORED_ASOF=0`` reads today's rows instead.
def _asof_enabled() -> bool:
    return os.getenv("PYTHIA_EVENT_ANCHORED_ASOF", "1").strip() not in ("0", "false", "no")


def reference_vectors(con, hazard: str, metric: str, iso3: str, window_ym: str,
                      written_before: Optional[datetime] = None) -> Dict[int, List[float]]:
    """``{horizon: vector}``: ``[p, 1 - p]`` for events, the bucket vector for Phase 3+."""
    if is_binary(metric):
        from pythia.tools.event_reference import reference_probs

        return {h: [p, 1.0 - p] for h, p in reference_probs(
            con, iso3, hazard, window_ym, written_before=written_before).items()}
    from pythia.tools.phase3_reference import reference_spds

    return reference_spds(con, iso3, window_ym, written_before)


# ---------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------

def _primary_rows(con, hazard: str, metric: str, track: int) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Per (run, question): the stored primary aggregate's vectors by horizon,
    chosen by today's default chain (what was published before any switch)."""
    from pythia.primary_aggregate import default_chain

    chain = list(default_chain())
    qs = ", ".join("'" + c + "'" for c in chain)
    track_sql = " AND q.track = ?" if ap._has_column(con, "questions", "track") else ""
    params: List[Any] = [hazard, metric] + ([int(track)] if track_sql else [])
    rows = con.execute(
        f"""
        SELECT fe.run_id, q.question_id, upper(q.iso3), CAST(q.window_start_date AS VARCHAR), fe.model_name,
               fe.month_index, fe.bucket_index, fe.probability
        FROM forecasts_ensemble fe JOIN questions q ON q.question_id = fe.question_id
        WHERE upper(q.hazard_code) = ? AND upper(q.metric) = ?{track_sql}
          AND NOT COALESCE(q.is_test, FALSE) AND NOT COALESCE(fe.is_test, FALSE)
          AND fe.model_name IN ({qs}) AND fe.probability IS NOT NULL
          AND fe.month_index BETWEEN 1 AND 6
        """,
        params,
    ).fetchall()
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for run, qid, iso3, window, model, h, b, p in rows:
        g = grouped.setdefault((str(run), str(qid)), {"iso3": iso3, "window": str(window)[:7], "by_model": {}})
        g["by_model"].setdefault(str(model), {}).setdefault(int(h), {})[int(b)] = float(p)
    k = None if is_binary(metric) else _k(metric)
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for key, g in grouped.items():
        model = next((m for m in chain if m in g["by_model"]), None)
        if model is None:
            continue
        vecs: Dict[int, List[float]] = {}
        for h, bk in g["by_model"][model].items():
            if is_binary(metric):
                p = bk.get(1)
                if p is not None:
                    vecs[h] = [float(p), 1.0 - float(p)]
            else:
                v = [bk.get(i, 0.0) for i in range(1, k + 1)]
                z = sum(v)
                if z > 0:
                    vecs[h] = [x / z for x in v]
        if vecs:
            out[key] = {"iso3": g["iso3"], "window": g["window"], "member": vecs, "source": model}
    return out


def _written_before(fdate: Any) -> Optional[datetime]:
    if not _asof_enabled() or fdate is None:
        return None
    d = fdate if isinstance(fdate, date) else date.fromisoformat(str(fdate)[:10])
    return datetime(d.year, d.month, d.day, 23, 59, 59)


def _k(metric: str) -> int:
    from pythia.buckets import n_buckets_for

    return int(n_buckets_for(metric))


def _outcomes(con, metric: str) -> Dict[Tuple[str, int], int]:
    from pythia.tools.scoring_class import exact_outcome_clause, scored_only_clause

    rows = con.execute(
        f"SELECT r.question_id, r.horizon_m, r.value FROM resolutions r JOIN questions q "
        f"ON q.question_id = r.question_id WHERE upper(q.metric) = ? AND r.value IS NOT NULL"
        f"{scored_only_clause(con, 'r')}{exact_outcome_clause(con, 'r')}",
        [metric.upper()],
    ).fetchall()
    out: Dict[Tuple[str, int], int] = {}
    if is_binary(metric):
        for qid, h, v in rows:
            out[(str(qid), int(h))] = 0 if float(v) >= 1 else 1
        return out
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    for qid, h, v in rows:
        j = _bucket_index_for_value(float(v), metric)
        if j is not None:
            out[(str(qid), int(h))] = int(j)
    return out


def _panel_member_vectors(con, metric: str, keys: Iterable[Tuple[str, str]], panel: Optional[frozenset]
                          ) -> Dict[Tuple[str, str], Dict[int, List[float]]]:
    """Track 1 member mean per (run, question) over the families in ``panel``,
    rebuilt from the member rows as they were pooled (equal weights)."""
    want = set(keys)
    k = 2 if is_binary(metric) else _k(metric)
    by: Dict[Tuple[str, str], List[Tuple[str, int, int, float]]] = defaultdict(list)
    for run, qid, model, h, b, p in con.execute(
        """SELECT fr.run_id, fr.question_id, fr.model_name, fr.month_index, fr.bucket_index, fr.probability
           FROM forecasts_raw fr JOIN questions q ON q.question_id = fr.question_id
           WHERE upper(q.metric) = ? AND q.track = 1 AND NOT COALESCE(fr.is_test, FALSE)
             AND fr.month_index BETWEEN 1 AND 6 AND fr.bucket_index IS NOT NULL
             AND fr.probability IS NOT NULL""", [metric.upper()]).fetchall():
        if (str(run), str(qid)) in want:
            by[(str(run), str(qid))].append((str(model), int(h), int(b), float(p)))
    return {key: ap._member_vectors_t1(rows, k, panel, prefer_raw=False) for key, rows in by.items()}


def load_samples(con, hazard: str, metric: str, track: int, *,
                 record_only: bool = True, panel: Optional[frozenset] = None) -> List[ap.Sample]:
    """Resolved samples: the primary's vector, the reference at the run's own
    timing, the outcome. ``record_only`` keeps each question's forecast of
    record (the fit); False keeps every production run (the backfill).

    ``panel`` (the fit passes the present ensemble's families) rebuilds the
    Track 1 member mean from the member rows over those families, for past
    runs too. Where the member rows do not cover every horizon the stored
    POOLED row is read as it is, whatever panel made it: that is every event
    forecast before 29 September 2026, when binary members began to be stored.
    Track 2 is one model. With no ``panel`` (the backfill) every row is the
    stored pooled one, so backfills keep the weights they had."""
    prim = _primary_rows(con, hazard, metric, track)
    if record_only:
        from pythia.tools.forecast_of_record import record_runs

        try:
            rec = record_runs(con)
        except Exception:  # noqa: BLE001
            rec = {}
        prim = {k: v for k, v in prim.items() if rec.get(k[1], k[0]) == k[0]}
    if panel is not None and int(track) < 2 and ap._has_column(con, "questions", "track"):
        rebuilt = _panel_member_vectors(con, metric, prim.keys(), panel)
        for key, g in prim.items():
            vecs = rebuilt.get(key) or {}
            if set(vecs) >= set(g["member"]):
                g["member"] = {h: vecs[h] for h in g["member"]}
                g["source"] = "members"
    outcomes = _outcomes(con, metric)
    dates = ap._forecast_dates(con, prim.keys())
    ref_cache: Dict[Tuple[str, str], Dict[int, List[float]]] = {}
    samples: List[ap.Sample] = []
    for (run, qid), g in sorted(prim.items()):
        if not any((qid, h) in outcomes for h in g["member"]):
            continue
        fdate = dates.get((run, qid)) or date(int(g["window"][:4]), int(g["window"][5:7]), 1)
        wb = _written_before(fdate)
        ck = (g["iso3"], g["window"], wb.isoformat() if wb else None)
        if ck not in ref_cache:
            ref_cache[ck] = reference_vectors(con, hazard, metric, g["iso3"], g["window"], wb)
        ref = ref_cache[ck]
        for h, vec in g["member"].items():
            j = outcomes.get((qid, h))
            r = ref.get(h)
            if j is None or not r or len(r) != len(vec):
                continue
            samples.append(ap.Sample(
                question_id=qid, run_id=run, horizon=int(h), member=list(vec), ref=list(r), outcome=j,
                target_ym=ap._ym_add(g["window"], int(h) - 1), forecast_date=fdate,
                extra={"iso3": g["iso3"], "window": g["window"], "source": g["source"]},
            ))
    return samples


# ---------------------------------------------------------------------------
# The beta-transformed blend
# ---------------------------------------------------------------------------

def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def fit_beta(samples: Sequence[ap.Sample], weights: Mapping[str, float]) -> Tuple[float, float]:
    """``(a, b)`` of ``sigmoid(a + b x logit(blend))`` on binary samples."""
    import numpy as np

    from pythia.tools.event_reference import _fit_logistic

    if len(samples) < 20:
        return 0.0, 1.0
    z = np.array([[_logit(ap.mix(s.member, s.ref, weights.get(ap.group_for_horizon(s.horizon), 0.0))[0])]
                  for s in samples])
    y = np.array([1.0 if s.outcome == 0 else 0.0 for s in samples])
    w = _fit_logistic(z, y, 1.0)
    return float(w[0]), float(w[1])


def apply_beta(p: float, ab: Tuple[float, float]) -> float:
    a, b = ab
    v = 1.0 / (1.0 + math.exp(-(a + b * _logit(p))))
    return min(max(v, 0.001), 0.999)


def _brier_yes(p_yes: float, j: int) -> float:
    return (p_yes - (1.0 if j == 0 else 0.0)) ** 2


def loo_forms(samples: Sequence[ap.Sample]) -> Dict[str, Optional[float]]:
    """Leave one observed month out: mean Brier of the linear blend and of
    the beta-transformed blend (binary only)."""
    months = sorted({s.target_ym for s in samples})
    lin: List[float] = []
    beta: List[float] = []
    if len(months) < 2:
        return {"linear": None, "beta": None, "n": len(samples)}
    for m in months:
        train = [s for s in samples if s.target_ym != m]
        test = [s for s in samples if s.target_ym == m]
        fits = ap.fit_groups(train, SHRINK_TARGET)
        w = {f.group: f.w for f in fits}
        ab = fit_beta(train, w)
        for s in test:
            p = ap.mix(s.member, s.ref, w.get(ap.group_for_horizon(s.horizon), SHRINK_TARGET))[0]
            lin.append(_brier_yes(p, s.outcome))
            beta.append(_brier_yes(apply_beta(p, ab), s.outcome))
    return {"linear": sum(lin) / len(lin) if lin else None, "beta": sum(beta) / len(beta) if beta else None,
            "n": len(lin)}


# ---------------------------------------------------------------------------
# Fit and store
# ---------------------------------------------------------------------------

@dataclass
class GroupFitResult:
    hazard: str
    metric: str
    track: int
    fits: List[ap.GroupFit]
    form: str = "linear"
    beta: Tuple[float, float] = (0.0, 1.0)
    loo: Dict[str, Optional[float]] = field(default_factory=dict)
    n_samples: int = 0


def fit_group(samples: Sequence[ap.Sample], hazard: str, metric: str, track: int) -> GroupFitResult:
    fits = ap.fit_groups(samples, SHRINK_TARGET)
    res = GroupFitResult(hazard, metric, int(track), fits, n_samples=len(samples))
    if is_binary(metric) and samples:
        res.loo = loo_forms(samples)
        w = {f.group: f.w for f in fits}
        res.beta = fit_beta(samples, w)
        lin, bet = res.loo.get("linear"), res.loo.get("beta")
        res.form = "beta" if (lin is not None and bet is not None and bet < lin - 1e-12) else "linear"
    return res


def ensure_table(con) -> None:
    con.execute(
        f"""CREATE TABLE IF NOT EXISTS {TABLE} (
            hazard_code TEXT, metric TEXT, track INTEGER, horizon_group TEXT,
            w DOUBLE, w_best DOUBLE, n_questions INTEGER, status TEXT,
            form TEXT, beta_a DOUBLE, beta_b DOUBLE, loo_linear DOUBLE, loo_beta DOUBLE,
            rps_at_w DOUBLE, rps_member DOUBLE, rps_reference DOUBLE,
            as_of_month TEXT, fitted_at TIMESTAMP, is_test BOOLEAN DEFAULT FALSE
        )"""
    )


def write_fit(con, res: GroupFitResult, as_of_month: str) -> None:
    ensure_table(con)
    con.execute(f"DELETE FROM {TABLE} WHERE hazard_code = ? AND metric = ? AND track = ? AND as_of_month = ?",
                [res.hazard, res.metric, res.track, as_of_month])
    now = datetime.now()
    for f in res.fits:
        con.execute(
            f"""INSERT INTO {TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, FALSE)""",
            [res.hazard, res.metric, res.track, f.group, f.w, f.w_best, f.n_questions, f.status,
             res.form, res.beta[0], res.beta[1], res.loo.get("linear"), res.loo.get("beta"),
             f.rps_at_w, f.rps_member_mean, f.rps_ref_pool, as_of_month, now],
        )


def load_fit(con, hazard: str, metric: str, track: int) -> Dict[str, Any]:
    """``{"weights": {group: w}, "form", "beta"}`` from the newest
    ``as_of_month``; weight 0 (the reference alone) with no row."""
    out = {"weights": {g: SHRINK_TARGET for g, _ in ap.HORIZON_GROUPS}, "form": "linear",
           "beta": (0.0, 1.0), "as_of_month": None}
    if not ap._table_exists(con, TABLE):
        return out
    try:
        rows = con.execute(
            f"""SELECT horizon_group, w, form, beta_a, beta_b, as_of_month FROM {TABLE}
                WHERE hazard_code = ? AND metric = ? AND track = ? AND NOT COALESCE(is_test, FALSE)
                  AND as_of_month = (SELECT MAX(as_of_month) FROM {TABLE} WHERE hazard_code = ?
                                     AND metric = ? AND track = ? AND NOT COALESCE(is_test, FALSE))""",
            [hazard, metric, int(track), hazard, metric, int(track)],
        ).fetchall()
    except Exception:  # noqa: BLE001
        return out
    for g, w, form, a, b, as_of in rows:
        if w is not None:
            out["weights"][str(g)] = float(w)
        out["form"] = form or "linear"
        out["beta"] = (float(a or 0.0), float(b if b is not None else 1.0))
        out["as_of_month"] = as_of
    return out


def fit(con, as_of_month: Optional[str] = None) -> Dict[str, Any]:
    """Fit and store every group and track. Never raises."""
    as_of = as_of_month or date.today().strftime("%Y-%m")
    report: Dict[str, Any] = {"as_of_month": as_of, "groups": {}}
    for hz, met in GROUPS:
        for track in (1, 2):
            key = f"{hz}/{met}/{track}"
            try:
                res = fit_group(load_samples(con, hz, met, track, panel=ap.panel_families()), hz, met, track)
                write_fit(con, res, as_of)
                report["groups"][key] = {"n_samples": res.n_samples, "form": res.form, "loo": res.loo,
                                         "beta": res.beta, "fits": [f.__dict__ for f in res.fits]}
            except Exception as exc:  # noqa: BLE001
                LOG.warning("[anchored_events] fit failed for %s: %s", key, exc)
                report["groups"][key] = {"error": str(exc)}
    return report


# ---------------------------------------------------------------------------
# Live
# ---------------------------------------------------------------------------

def anchored_vectors(member: Mapping[int, Sequence[float]], ref: Mapping[int, Sequence[float]],
                     fit_: Mapping[str, Any], metric: str) -> Tuple[Dict[int, List[float]], List[int]]:
    mixed, missing = ap.anchored_vectors({int(h): list(v) for h, v in member.items()},
                                         {int(h): list(v) for h, v in ref.items()}, dict(fit_["weights"]))
    if is_binary(metric) and fit_.get("form") == "beta":
        mixed = {h: [apply_beta(v[0], tuple(fit_["beta"])), 1.0 - apply_beta(v[0], tuple(fit_["beta"]))]
                 for h, v in mixed.items()}
    return mixed, missing


def anchored_for_question(con, *, question: Mapping[str, Any], member_by_h: Mapping[int, Sequence[float]],
                          track: int) -> Optional[Dict[str, Any]]:
    """The live anchored aggregate for one question, whole or nothing. Never raises."""
    try:
        if not enabled():
            return None
        hz = str(question.get("hazard_code") or "").upper()
        met = str(question.get("metric") or "").upper()
        if (hz, met) not in GROUPS:
            return None
        window = str(question.get("window_start_date") or "")[:7]
        ref = reference_vectors(con, hz, met, str(question.get("iso3") or ""), window)
        f = load_fit(con, hz, met, track)
        name = aggregate_name(met, track)
        # A floor on the models' share for a published aggregate only
        # (pythia/member_share.py), applied where the live forecast reads its
        # weights; the stored fit and the backfill never see it.
        share = member_share.apply(name, f["weights"], hazard=hz, metric=met, track=track, window=window)
        mixed, missing = anchored_vectors(member_by_h, ref, {**f, "weights": share.used}, met)
        if missing or not mixed:
            return None
        common = {"form": f["form"], "beta": list(f["beta"]), "as_of_month": f["as_of_month"],
                  "reference": REFERENCE_NAMES[(hz, met)]}
        out: Dict[str, Any] = {"vectors": mixed, "name": name,
                               "payload": {"anchored_event": {**share.payload(), **common}}}
        if share.writes_twin:
            twin, _ = anchored_vectors(member_by_h, ref, f, met)
            out["earned"] = {"vectors": twin, "name": name + EARNED_SUFFIX,
                             "payload": {"anchored_event": {"weights": share.fitted, **common}}}
        return out
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[anchored_events] %s: %s", question.get("question_id"), exc)
        return None


def write_live(con, run_id: str, question: Mapping[str, Any], track: int, is_test: bool = False) -> Optional[str]:
    """After a question's pooled rows are written: read the run's stored
    primary (the default chain, as the backfill does), mix it with the
    reference and write the anchored aggregate beside it. Returns the name
    written, or None. Never raises."""
    try:
        if not enabled():
            return None
        hz = str(question.get("hazard_code") or "").upper()
        met = str(question.get("metric") or "").upper()
        if (hz, met) not in GROUPS:
            return None
        from pythia.primary_aggregate import default_chain

        rows = con.execute(
            "SELECT model_name, month_index, bucket_index, probability FROM forecasts_ensemble "
            "WHERE run_id = ? AND question_id = ? AND probability IS NOT NULL",
            [run_id, question["question_id"]],
        ).fetchall()
        by_model: Dict[str, Dict[int, Dict[int, float]]] = {}
        for m, h, b, p in rows:
            by_model.setdefault(str(m), {}).setdefault(int(h), {})[int(b)] = float(p)
        model = next((m for m in default_chain() if m in by_model), None)
        if model is None:
            return None
        member: Dict[int, List[float]] = {}
        for h, bk in by_model[model].items():
            if is_binary(met):
                if 1 in bk:
                    member[h] = [bk[1], 1.0 - bk[1]]
            else:
                v = [bk.get(i, 0.0) for i in range(1, _k(met) + 1)]
                z = sum(v)
                if z > 0:
                    member[h] = [x / z for x in v]
        obj = anchored_for_question(con, question=question, member_by_h=member, track=track)
        if not obj:
            return None
        for part in (obj, obj.get("earned")):
            if not part:
                continue
            payload = dict(part["payload"])
            payload["anchored_event"]["member_source"] = model
            write_rows(con, run_id, question, part["name"], part["vectors"], payload, is_test)
        return obj["name"]
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[anchored_events] live write failed for %s: %s", question.get("question_id"), exc)
        return None


def write_rows(con, run_id: str, question: Mapping[str, Any], model_name: str,
               vectors: Mapping[int, Sequence[float]], payload: Mapping[str, Any], is_test: bool,
               profile: str = "anchored_event") -> int:
    """Write an anchored aggregate under ``model_name``: binary vectors in the
    binary convention (bucket 1 = P(yes), bucket 2 = P(no), buckets 3-5 = 0),
    SPD vectors as they are."""
    met = str(question.get("metric") or "").upper()
    qid = question["question_id"]
    for table in ("forecasts_raw", "forecasts_ensemble"):
        con.execute(f"DELETE FROM {table} WHERE run_id = ? AND question_id = ? AND model_name = ?",
                    [run_id, qid, model_name])
    spd_json = json.dumps(dict(payload), default=str)
    n = 0
    for h, vec in sorted(vectors.items()):
        vals = list(vec) + ([0.0, 0.0, 0.0] if is_binary(met) else [])
        for b, p in enumerate(vals, start=1):
            # forecasts_raw is what compute_scores and compute_deviation read.
            con.execute(
                """INSERT INTO forecasts_raw (run_id, question_id, model_name, month_index, bucket_index,
                       probability, ok, status, spd_json, horizon_m, class_bin, p, is_test)
                   VALUES (?, ?, ?, ?, ?, ?, TRUE, 'ok', ?, ?, ?, ?, ?)""",
                [run_id, qid, model_name, int(h), b, float(p), spd_json, int(h), f"bucket_{b}", float(p),
                 bool(is_test)],
            )
            con.execute(
                """INSERT INTO forecasts_ensemble (run_id, question_id, iso3, hazard_code, metric, model_name,
                       month_index, bucket_index, probability, ev_value, weights_profile, created_at,
                       status, human_explanation, is_test)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, CURRENT_TIMESTAMP, 'ok', ?, ?)""",
                [run_id, qid, question.get("iso3"), question.get("hazard_code"), met, model_name,
                 int(h), b, float(p), profile, spd_json[:4000], bool(is_test)],
            )
            n += 1
    return n


# ---------------------------------------------------------------------------
# Backfill, scores, rule
# ---------------------------------------------------------------------------

@dataclass
class Pair:
    run_id: str
    question_id: str
    track: int
    hazard: str
    metric: str
    horizon: int
    anchored: List[float]
    member: List[float]
    ref: List[float]
    source: str


def backfill(con, *, write: bool = True) -> Tuple[List[Pair], Dict[str, Any]]:
    """Backfilled anchored rows for every past production run. Weights from
    outcomes known before the run (a target month counts as known once it
    ended before the run's forecast month)."""
    pairs: List[Pair] = []
    report: Dict[str, Any] = {}
    for hz, met in GROUPS:
        for track in (1, 2):
            key = f"{hz}/{met}/{track}"
            try:
                all_s = load_samples(con, hz, met, track, record_only=False)
                prim = _primary_rows(con, hz, met, track)
                dates = ap._forecast_dates(con, prim.keys())
                fit_cache: Dict[str, Tuple[Dict[str, float], str, Tuple[float, float]]] = {}
                n_q = 0
                for (run, qid), g in sorted(prim.items()):
                    window = g["window"]
                    M = ap._ym_add(window, -1)
                    if M not in fit_cache:
                        train = [s for s in all_s if s.run_id < run and s.target_ym < M]
                        res = fit_group(train, hz, met, track)
                        fit_cache[M] = ({f.group: f.w for f in res.fits}, res.form, res.beta)
                    w, form, beta = fit_cache[M]
                    ref = reference_vectors(con, hz, met, g["iso3"], window, _written_before(dates.get((run, qid))))
                    mixed, missing = anchored_vectors(g["member"], ref, {"weights": w, "form": form, "beta": beta},
                                                      met)
                    if missing or not mixed:
                        continue
                    n_q += 1
                    for h, v in mixed.items():
                        pairs.append(Pair(run, qid, track, hz, met, int(h), list(v), list(g["member"][h]),
                                          list(ref[h]), g["source"]))
                    if write:
                        write_rows(con, run, {"question_id": qid, "iso3": g["iso3"], "hazard_code": hz,
                                              "metric": met}, backfill_name(met, track), mixed,
                                   {"backfill": True, "anchored_event": {"weights": w, "form": form,
                                                                         "beta": list(beta)}},
                                   False, profile="anchored_event_backfill")
                report[key] = {"questions": n_q, "forms_by_month": {m: v[1] for m, v in fit_cache.items()},
                               "weights_by_month": {m: v[0] for m, v in fit_cache.items()}}
            except Exception as exc:  # noqa: BLE001
                LOG.warning("[anchored_events] backfill failed for %s: %s", key, exc)
                report[key] = {"error": str(exc)}
    return pairs, report


def score_backfill(con, pairs: Sequence[Pair]) -> Dict[str, int]:
    from pythia.tools.compute_scores import _brier, _log_score, _rps
    from pythia.tools.score_baselines import ensure_baseline_tables

    ensure_baseline_tables(con)
    names = sorted({backfill_name(p.metric, p.track) for p in pairs})
    for n in names:
        con.execute("DELETE FROM scores WHERE model_name = ?", [n])
    outcomes = {met: _outcomes(con, met) for _hz, met in GROUPS}
    now = datetime.now()
    rows = []
    written: Dict[str, int] = defaultdict(int)
    for p in pairs:
        j = outcomes[p.metric].get((p.question_id, p.horizon))
        if j is None:
            continue
        name = backfill_name(p.metric, p.track)
        if is_binary(p.metric):
            rows.append((p.question_id, p.horizon, p.metric, "brier", name, _brier_yes(p.anchored[0], j),
                         p.run_id, now, False))
            written[name] += 1
        else:
            for st, val in (("brier", _brier(p.anchored, j)), ("log", _log_score(p.anchored, j)),
                            ("crps", _rps(p.anchored, j))):
                rows.append((p.question_id, p.horizon, p.metric, st, name, float(val), p.run_id, now, False))
            written[name] += 3
    if rows:
        con.executemany("INSERT INTO scores (question_id, horizon_m, metric, score_type, model_name, value, "
                        "run_id, created_at, is_test) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return dict(written)


def rule(con, pairs: Sequence[Pair], reference_passes: Mapping[str, bool]) -> Dict[str, Any]:
    """Part F rule per (hazard, metric, track) on each question's forecast of
    record: anchored minus the current primary (Brier for events, RPS for
    Phase 3+), and anchored minus the reference alone; 90% interval
    resampling questions. ``switch`` when the reference is not worse than
    climatology on its own test period (prompt 12: the interval of reference
    minus climatology includes zero or lies below it) and the anchored
    interval against the published primary is entirely below zero."""
    from pythia.tools.forecast_of_record import record_runs
    from scripts.ai_bundle.error_attribution import _cluster_mean_ci

    try:
        rec = record_runs(con)
    except Exception:  # noqa: BLE001
        rec = {}
    outcomes = {met: _outcomes(con, met) for _hz, met in GROUPS}
    out: Dict[str, Any] = {}
    for hz, met in GROUPS:
        for track in (1, 2):
            key = f"{hz}/{met}/{track}"
            sel = [p for p in pairs if p.hazard == hz and p.metric == met and p.track == track
                   and rec.get(p.question_id, p.run_id) == p.run_id]
            diffs: Dict[str, List[float]] = {}
            vs_ref: Dict[str, List[float]] = {}
            sums = {"anchored": [], "primary": [], "reference": []}
            for p in sel:
                j = outcomes[met].get((p.question_id, p.horizon))
                if j is None:
                    continue
                sc = (lambda v: _brier_yes(v[0], j)) if is_binary(met) else (lambda v: ap.rps(v, j))
                a, m_, r = sc(p.anchored), sc(p.member), sc(p.ref)
                diffs.setdefault(p.question_id, []).append(a - m_)
                vs_ref.setdefault(p.question_id, []).append(a - r)
                sums["anchored"].append(a)
                sums["primary"].append(m_)
                sums["reference"].append(r)
            n = sum(len(v) for v in diffs.values())
            m, lo, hi = _cluster_mean_ci(diffs) if n else (None, None, None)
            mr, lor, hir = _cluster_mean_ci(vs_ref) if n else (None, None, None)
            ref_ok = bool(reference_passes.get(f"{hz}/{met}"))
            switch = bool(ref_ok and n >= MIN_PAIRS and hi is not None and hi < 0)
            why = []
            if not ref_ok:
                why.append("the reference is worse than climatology on its test period (interval entirely above zero)")
            if n < MIN_PAIRS:
                why.append(f"only {n} paired forecasts")
            elif hi is None or hi >= 0:
                why.append("the anchored aggregate does not beat the current primary with the interval clear of zero")
            cancelled = OWNER_CANCELLED.get(key)
            out[key] = {
                "passes_rule": switch, "owner_cancelled": cancelled,
                "score": "brier" if is_binary(met) else "rps", "n_pairs": n, "n_questions": len(diffs),
                "mean": {k: (sum(v) / len(v) if v else None) for k, v in sums.items()},
                "anchored_minus_primary": {"mean": m, "lo90": lo, "hi90": hi},
                "anchored_minus_reference": {"mean": mr, "lo90": lor, "hi90": hir},
                "reference_passes": ref_ok, "switch": switch and not cancelled,
                "why_not": why + ([cancelled] if cancelled else []),
            }
    return out


def _switch_words(r: Mapping[str, Any]) -> str:
    if r["switch"]:
        return "yes"
    lead = "passes the rule, but " if r.get("passes_rule") else "no: "
    return lead + "; ".join(r["why_not"])


def render(rule_report: Mapping[str, Any], backfill_report: Mapping[str, Any]) -> str:
    f4 = lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else "n/a"  # noqa: E731
    lines = ["## Anchored aggregates for drought and cyclone events and Phase 3+", "",
             "Each question's forecast of record, paired on the same resolved horizons. Brier for events, "
             "RPS for Phase 3+; first minus second, negative means the anchored aggregate is better, 90% "
             "interval resampling questions. Weights shrunk toward 0 with a 20-question prior, fitted only on "
             "outcomes known before each run.", "",
             "| group | pairs (questions) | anchored | primary | reference | anchored minus primary | "
             "anchored minus reference | switch |", "|---|---|---|---|---|---|---|---|"]
    for key, r in rule_report.items():
        d, dr = r["anchored_minus_primary"], r["anchored_minus_reference"]
        fmt = lambda x: (f"{x['mean']:+.4f} [{x['lo90']:+.4f}, {x['hi90']:+.4f}]" if x.get("mean") is not None  # noqa: E731
                         and x.get("lo90") is not None else "n/a")
        lines.append(f"| {key} | {r['n_pairs']} ({r['n_questions']}) | {f4(r['mean']['anchored'])} | "
                     f"{f4(r['mean']['primary'])} | {f4(r['mean']['reference'])} | {fmt(d)} | {fmt(dr)} | "
                     f"{_switch_words(r)} |")
    lines += ["", "Forms chosen (linear blend or beta-transformed) by forecast month, from leave-one-month-out Brier:", ""]
    for key, b in backfill_report.items():
        if isinstance(b, dict) and b.get("forms_by_month"):
            forms = defaultdict(int)
            for f in b["forms_by_month"].values():
                forms[f] += 1
            last_m = max(b["weights_by_month"]) if b.get("weights_by_month") else None
            lines.append(f"- {key}: {dict(forms)}; newest weights ({last_m}): "
                         f"{b['weights_by_month'].get(last_m) if last_m else 'n/a'}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap_ = argparse.ArgumentParser(description="Anchored aggregates for DR/TC events and Phase 3+ (prompt 11 F).")
    ap_.add_argument("command", choices=["fit", "report"])
    ap_.add_argument("--db-url", default=os.getenv("PYTHIA_DB_URL", ""))
    ap_.add_argument("--out-dir", default="diagnostics/anchored_events")
    ap_.add_argument("--dry-run", action="store_true")
    ap_.add_argument("--report-json", default=None)
    args = ap_.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    import duckdb

    path = args.db_url[len("duckdb:///"):] if args.db_url.startswith("duckdb:///") else args.db_url
    try:
        con = duckdb.connect(path, read_only=False)
    except Exception as exc:  # noqa: BLE001
        print(f"::warning title=Anchored events::cannot open DB: {exc}")
        return 0
    try:
        if args.command == "fit":
            rep: Dict[str, Any] = fit(con)
        else:
            from pythia.tools import event_reference as er
            from pythia.tools import phase3_reference as p3

            bt = {hz: er.backtest(con, hz, versions=(1,)) for hz in ("DR", "TC")}
            p3r = p3.backtest(con)
            # Since prompt 12 (Dec 2026) the reference has to be NOT WORSE
            # than climatology; ``beats`` is reported beside it.
            # Drought reference version 3 (prompt 12 Part C) is judged on its
            # own as-of backtest (drought_known), not on today's data.
            from pythia.tools import drought_known as dk

            dkr = dk.backtest(con) if er.DEFAULT_VERSION.get("DR") == 3 else None
            dr_not_worse = (dk.not_worse(dkr) if dkr is not None else er.not_worse(bt["DR"], rolling=True))
            ref_pass = {"DR/EVENT_OCCURRENCE": dr_not_worse,
                        "TC/EVENT_OCCURRENCE": er.not_worse(bt["TC"], rolling=True),
                        "DR/PHASE3PLUS_IN_NEED": p3.not_worse(p3r)}
            ref_beats = {"DR/EVENT_OCCURRENCE": (dk.beats(dkr) if dkr is not None
                                                 else er.passes(bt["DR"], rolling=True)),
                         "TC/EVENT_OCCURRENCE": er.passes(bt["TC"], rolling=True),
                         "DR/PHASE3PLUS_IN_NEED": p3.passes(p3r)}
            pairs, bf = backfill(con, write=not args.dry_run)
            scored = score_backfill(con, pairs) if not args.dry_run else {}
            rr = rule(con, pairs, ref_pass)
            rep = {"reference_not_worse": ref_pass, "reference_beats": ref_beats, "rule": rr, "backfill": bf, "scores_written": scored}
            out = Path(args.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "anchored_events.json").write_text(json.dumps(rep, indent=2, default=str))
            (out / "anchored_events.md").write_text(render(rr, bf))
            print(render(rr, bf))
    except Exception as exc:  # noqa: BLE001
        print(f"::warning title=Anchored events::{args.command} failed: {exc}")
        rep = {"error": str(exc)}
    finally:
        con.close()
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(rep, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
