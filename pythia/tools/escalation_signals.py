# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Every signal Fred holds, scored as an alert for onset and major escalation
(Dec 2026, prompt 7 Part C). Read-only; stored data only; no LLM call.

Events are ``pythia.tools.escalation_events`` (onset, major escalation, and
the two combined), at production timing: a forecast on the 13th of month M
sees what was knowable then, for targets M+1 .. M+3.

Signals (higher = more alarm):

* ``pool``      the reference pool's own probability of the event, from
  ``ref_pool_v2`` months 1-3. Onset: per month the mass on 25 deaths or more;
  escalation: the mass at or above the event's threshold (b+2's lower bound,
  or three times the 6-month median, a bucket straddling the threshold
  counted by the share of its range above it, half for the open top bucket).
  Months combined as independent: 1 - prod(1 - p_h). Months are positively
  correlated, so this overstates "at least one month"; it is a ranking first.
  This is the baseline every other signal is compared with.
* ``routing``   the uncertainty-routing score (``ace_routing.CHOSEN_RULE``,
  mean percentile rank within the month over every country), and each of its
  measures alone: ``mass``, ``edge``, ``vol``.
* ``rc_level``  the horizon scan's regime-change level for ACE (Fred's era).
* ``cf_risk``, ``cf_intensity`` conflictforecast.org 3-month risk and
  intensity as held, and ``cf_risk_change``, ``cf_intensity_change`` against
  the previous issue.
* ``views_ratio`` VIEWS read against its own recent level
  (``outside_forecasts.views_ratios``), the largest of leads 1-3.
* ``crisiswatch`` the CrisisWatch edition held on the 13th (the previous
  month's): 1 for a deteriorated arrow, +1 for a conflict-risk alert.
* ``nowcast``   the month-in-progress nowcast. No snapshot exists before
  December 2026, so it is reported untested.

Metrics per signal, event and population (all countries; countries that had
an ACE/FATALITIES question for the window):

* recall at 10, 15 and 20 alerts a month (alerts go to the at-risk countries
  of the month with the highest signal; ties share the remaining slots, so a
  categorical signal is credited what random tie-breaking would give in
  expectation). Recall counts EPISODES (caught when any forecast month that
  sees it alerted), precision counts forecast rows.
* the paired difference in recall at 15 from the pool, on the same months,
  with a 90% interval from resampling countries.
* Brier on the test period (forecast months from ``TEST_FIRST_MONTH``, every
  target in 2024 or later), after a logistic calibration fitted on forecasts
  whose targets end by 2021-12, the feature transform (raw or within-month
  rank) chosen on 2022-2023 validation. Skill = 1 - Brier / the pool's Brier
  after the SAME calibration (logistic on the logit of its probability, fitted
  on the same rows), with a country-resampling interval; the skill against the
  raw pool probability is reported beside it and is not the comparison (the raw
  probability is far from calibrated, so every calibrated signal beats it).
  A signal with no training data is not fitted.
* lead time of caught episodes at 15 alerts: first event month minus the
  first alerting forecast month.
* partial area under the row-level precision-recall curve up to 20 alerts.

A signal is judged only where at least ``MIN_EVENTS`` (10) episodes fall in the
months it covers. CLI: ``python -m pythia.tools.escalation_signals --db <duckdb>
--out-dir <dir>`` writes ``escalation_signal_scores.csv`` and ``.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythia.tools import escalation_events as ee

LOG = logging.getLogger(__name__)

ALERT_COUNTS = (10, 15, 20)
HEADLINE_K = 15
PR_MAX_K = 20
MIN_EVENTS = 10
SEED = 20261204
DRAWS = 2000
TRAIN_LAST_MONTH = "2021-09"     # targets end by 2021-12
VALID_FIRST_MONTH = "2021-10"
VALID_LAST_MONTH = "2023-09"     # targets end by 2023-12
TEST_FIRST_MONTH = "2023-12"     # targets from 2024-01
#: (train last, valid first, valid last, test first, test start for event
#: counts). ``present`` is prompt 7/8's split; ``long`` is prompt 10 Part A's,
#: for the extended history: train to 2015, validate 2016-2019, test 2020 on.
SPLITS = {
    "present": ("2021-09", "2021-10", "2023-09", "2023-12", "2024-01"),
    "long": ("2015-09", "2015-10", "2019-09", "2019-12", "2020-01"),
}
SPLIT = "present"


def set_split(name: str) -> None:
    """Point every period constant here, in ``escalation_screen`` (which reads
    them at call time) and ``escalation_events.TEST_START`` at one split."""
    global TRAIN_LAST_MONTH, VALID_FIRST_MONTH, VALID_LAST_MONTH, TEST_FIRST_MONTH, SPLIT
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; one of {sorted(SPLITS)}")
    TRAIN_LAST_MONTH, VALID_FIRST_MONTH, VALID_LAST_MONTH, TEST_FIRST_MONTH, test_start = SPLITS[name]
    ee.TEST_START = test_start
    SPLIT = name
KINDS = (ee.ONSET, ee.ESCALATION, ee.COMBINED)
#: Prompt 10 Part B: the move targets the early signals are also scored
#: against. ``break``: month M+1 leaves the level month's bucket; ``up2``: a
#: month of M+1..M+3 two buckets or more above it. Opt-in (``set_targets``),
#: so prompt 7 and 8's outputs are unchanged.
BREAK = "break"
UP2 = "up2"
MOVE_KINDS = (BREAK, UP2)
EVENT_KINDS = KINDS


def set_targets(which: str) -> None:
    """``events`` (onset, escalation, combined) or ``moves`` (adds break, up2)."""
    global KINDS
    KINDS = EVENT_KINDS + (MOVE_KINDS if which == "moves" else ())


def _moves(r: ee.Row, ref: Optional[Mapping[int, Sequence[float]]]) -> Dict[str, Any]:
    """Risk, event, first month and the pool's probability for each move kind."""
    out: Dict[str, Any] = {}
    if r.level_value is None:
        return out
    lb = ee.bucket_of(r.level_value)
    tb = [ee.bucket_of(v) for v in r.targets]
    up = [i for i, b in enumerate(tb) if b >= lb + 2]
    out[BREAK] = {"event": tb[0] != lb, "first": ee.ym_add(r.month, 1) if tb[0] != lb else None}
    out[UP2] = {"event": bool(up), "first": ee.ym_add(r.month, up[0] + 1) if up else None}
    if ref:
        v1 = ref.get(1)
        if v1 and lb < len(v1):
            out[BREAK]["p"] = 1.0 - float(v1[lb])
        vecs = [ref[h] for h in ee.TARGET_HORIZONS if ref.get(h)]
        if vecs:
            out[UP2]["p"] = combine_months([float(sum(v[lb + 2:])) if lb + 2 < len(v) else 0.0 for v in vecs])
    return out
POPULATIONS = ("all", "asked")
SIGNALS = ("pool", "routing", "mass", "edge", "vol", "rc_level", "cf_risk", "cf_intensity",
           "cf_risk_change", "cf_intensity_change", "views_ratio", "crisiswatch", "nowcast")
SIGNAL_LABEL = {
    "pool": "reference pool's own probability (ref_pool_v2)",
    "routing": "uncertainty-routing score (mass+edge+vol)",
    "mass": "routing measure: 1 - pool modal mass",
    "edge": "routing measure: nearness to a bucket edge",
    "vol": "routing measure: 12-month volatility",
    "rc_level": "regime-change flag level (ACE)",
    "cf_risk": "conflictforecast.org risk (3m), as held",
    "cf_intensity": "conflictforecast.org intensity (3m), as held",
    "cf_risk_change": "conflictforecast.org risk, change from previous issue",
    "cf_intensity_change": "conflictforecast.org intensity, change from previous issue",
    "views_ratio": "VIEWS against its own recent level",
    "crisiswatch": "CrisisWatch arrow and alert, as held",
    "nowcast": "month-in-progress nowcast",
}
#: Signals added by ``escalation_features`` (prompt 8), ``{name: label}``,
#: filled by ``build_frame``. Their names carry a group prefix (``acled:``,
#: ``nbr:``, ``stress:``, ``trig:``).
EXTRA_LABELS: Dict[str, str] = {}


def label_of(signal: str) -> str:
    return SIGNAL_LABEL.get(signal) or EXTRA_LABELS.get(signal) or signal


def extra_signals(frame: Sequence[Mapping[str, Any]]) -> List[str]:
    """Prefixed feature signals present in at least one row, in label order."""
    present = set()
    for d in frame:
        present.update(k for k in d if ":" in k)
    return [k for k in EXTRA_LABELS if k in present] + sorted(present - set(EXTRA_LABELS))


# ---------------------------------------------------------------------------
# The frame: one row per country and forecast month
# ---------------------------------------------------------------------------

def prob_at_least(vec: Sequence[float], threshold: float) -> float:
    """Mass of a FATALITIES vector at or above ``threshold``; the bucket that
    straddles it counts by the share of its range above it (half for the
    open top bucket)."""
    from pythia.buckets import get_bucket_specs

    p = 0.0
    for v, s in zip(vec, get_bucket_specs("FATALITIES")):
        lo = float(s.lower or 0.0)
        hi = float(s.upper) if s.upper is not None else None
        if lo >= threshold:
            p += float(v)
        elif hi is None:
            p += 0.5 * float(v)
        elif hi > threshold:
            p += float(v) * (hi - threshold) / (hi - lo)
    return min(max(p, 0.0), 1.0)


def combine_months(ps: Sequence[float]) -> float:
    """P(at least one month), months treated as independent."""
    q = 1.0
    for p in ps:
        q *= 1.0 - min(max(float(p), 0.0), 1.0)
    return 1.0 - q


def _rc_by_month(con) -> Dict[Tuple[str, str], float]:
    """{(iso3, forecast month): RC level} from the latest production HS run
    whose questions open in month M+1."""
    try:
        rows = con.execute(
            """SELECT t.run_id, upper(t.iso3), t.regime_change_level, q.ws
               FROM hs_triage t
               JOIN (SELECT hs_run_id, substr(CAST(MIN(window_start_date) AS VARCHAR), 1, 7) ws
                     FROM questions GROUP BY 1) q ON q.hs_run_id = t.run_id
               LEFT JOIN hs_runs h ON h.hs_run_id = t.run_id
               WHERE upper(t.hazard_code) = 'ACE' AND NOT COALESCE(t.is_test, FALSE)
                 AND NOT COALESCE(h.is_test, FALSE)
               ORDER BY t.run_id""").fetchall()
    except Exception:  # noqa: BLE001
        return {}
    out: Dict[Tuple[str, str], float] = {}
    for _run, iso, lvl, ws in rows:      # ordered by run id: a later run overwrites
        if ws and lvl is not None:
            out[(str(iso), ee.ym_add(str(ws), -1))] = float(lvl)
    return out


def _cf_by_month(con, months: Sequence[str]) -> Dict[str, Dict[Tuple[str, str], float]]:
    from pythia.tools import outside_forecasts as of

    out: Dict[str, Dict[Tuple[str, str], float]] = {}
    for metric, key in (("cf_armed_conflict_risk_3m", "cf_risk"), ("cf_violence_intensity_3m", "cf_intensity")):
        try:
            series = of.cf_series(con, metric)
        except Exception:  # noqa: BLE001
            continue
        lvl, chg = {}, {}
        for iso, by_issue in series.items():
            issues = sorted(by_issue)
            for m in months:
                held = [i for i in issues if i <= m]      # issued on the 1st, held on the 13th
                if not held:
                    continue
                if ee.ym_add(held[-1], 3) < m:            # stale beyond three months
                    continue
                lvl[(iso, m)] = by_issue[held[-1]]
                if len(held) > 1:
                    chg[(iso, m)] = by_issue[held[-1]] - by_issue[held[-2]]
        out[key], out[key + "_change"] = lvl, chg
    return out


def _views_by_month(con, months: Sequence[str]) -> Dict[Tuple[str, str], float]:
    from pythia.tools import outside_forecasts as of

    try:
        vint = of.views_vintages(con)
    except Exception:  # noqa: BLE001
        return {}
    out: Dict[Tuple[str, str], float] = {}
    for iso, by_issue in vint.items():
        issues = sorted(by_issue)
        for m in months:
            held = [i for i in issues if i <= m]
            if not held or ee.ym_add(held[-1], 3) < m:
                continue
            r = of.views_ratios(by_issue, held[-1])
            lead_vals = [r[h] for h in (1, 2, 3) if h in r]
            if lead_vals:
                out[(iso, m)] = max(lead_vals)
    return out


def _crisiswatch_by_month(con) -> Dict[Tuple[str, str], float]:
    """The edition of M-1 (published by the 10th of M) read on the 13th of M."""
    try:
        rows = con.execute("SELECT upper(iso3), year, month, arrow, alert_type FROM crisiswatch_entries").fetchall()
        eds = {f"{y:04d}-{m:02d}" for _i, y, m, _a, _t in rows}
    except Exception:  # noqa: BLE001
        return {}
    out: Dict[Tuple[str, str], float] = {}
    for iso, y, m, arrow, alert in rows:
        ed = f"{int(y):04d}-{int(m):02d}"
        score = float(str(arrow or "").lower() == "deteriorated") + float(str(alert or "").lower() == "conflict_risk")
        out[(str(iso), ee.ym_add(ed, 1))] = score
    # A month whose edition is held counts every country not listed as 0.
    out["__editions__"] = sorted(eds)  # type: ignore[assignment]
    return out


def build_frame(con, rows: Optional[Sequence[ee.Row]] = None, *,
                progress: bool = False, with_features: bool = True) -> List[Dict[str, Any]]:
    """One dict per classified (country, forecast month) with every signal."""
    from pythia.tools import ace_routing
    from pythia.tools import base_rate_spd as brs
    from sibyl.reference_backtest import _cached_acled_series

    rows = list(rows) if rows is not None else ee.build_rows(con)
    months = sorted({r.month for r in rows})
    windows = ee.production_question_windows(con)
    rc = _rc_by_month(con)
    cf = _cf_by_month(con, months)
    views = _views_by_month(con, months)
    cw = _crisiswatch_by_month(con)
    cw_months = {ee.ym_add(e, 1) for e in cw.pop("__editions__", [])}  # type: ignore[arg-type]
    ep_of: Dict[Tuple[int, str], Tuple[str, str, str]] = {}
    for kind in (ee.ONSET, ee.ESCALATION, ee.COMBINED):
        src = (ee.ONSET, ee.ESCALATION) if kind == ee.COMBINED else (kind,)
        for k in src:
            for key, rs in ee.episodes(rows, k).items():
                for r in rs:
                    ep_of[(id(r), kind)] = key
    frame: List[Dict[str, Any]] = []
    with _cached_acled_series():
        for i, r in enumerate(rows):
            if progress and i % 2000 == 0:
                LOG.info("[escalation-signals] %d / %d rows", i, len(rows))
            known = date(int(r.month[:4]), int(r.month[5:7]), ee.FORECAST_DAY)
            window = ee.ym_add(r.month, 1)
            d: Dict[str, Any] = {
                "iso3": r.iso3, "month": r.month, "region": r.region,
                "onset_at_risk": r.onset_at_risk, "esc_at_risk": r.esc_at_risk,
                "onset": r.onset, "escalation": r.escalation, "targets": list(r.targets),
                "base_bucket": r.base_bucket,
                "asked": ee.asked(windows, r.iso3, window),
                "episode": {k: ep_of.get((id(r), k)) for k in EVENT_KINDS},
                "first": {k: r.first(k) for k in EVENT_KINDS},
            }
            ref, _s, _d = brs.reference_pool_v2_spds(con, r.iso3, window, ee.TARGET_HORIZONS, known)
            if any(k in MOVE_KINDS for k in KINDS):
                mv = _moves(r, ref)
                d["moves"] = mv
                for k, m in mv.items():
                    d["first"][k] = m.get("first")
                    d["episode"][k] = (r.iso3, k, m["first"]) if m.get("first") else None
            if ref:
                vecs = [ref[h] for h in ee.TARGET_HORIZONS if ref.get(h)]
                d["p_onset"] = combine_months([prob_at_least(v, ee.ONSET_REACH) for v in vecs])
                if r.esc_threshold is not None:
                    d["p_esc"] = combine_months([prob_at_least(v, r.esc_threshold) for v in vecs])
                sig = ace_routing.signals_from_vector(con, r.iso3, window, known, ref.get(1))
                if sig:
                    d.update({k: sig[k] for k in ("mass", "edge", "vol", "level")})
            d["rc_level"] = rc.get((r.iso3, r.month))
            for key in ("cf_risk", "cf_intensity", "cf_risk_change", "cf_intensity_change"):
                d[key] = (cf.get(key) or {}).get((r.iso3, r.month))
            d["views_ratio"] = views.get((r.iso3, r.month))
            if r.month in cw_months:
                d["crisiswatch"] = cw.get((r.iso3, r.month), 0.0)
            d["nowcast"] = None
            frame.append(d)
    _add_routing(frame)
    if with_features:
        from pythia.tools import escalation_features

        EXTRA_LABELS.update(escalation_features.add_all(con, frame, rows))
    return frame


def _add_routing(frame: List[Dict[str, Any]]) -> None:
    from pythia.tools import ace_routing

    by_m: Dict[str, List[Dict[str, Any]]] = {}
    for d in frame:
        if d.get("mass") is not None:
            by_m.setdefault(d["month"], []).append(d)
    for rows in by_m.values():
        for d, s in zip(rows, ace_routing.scores(rows, ace_routing.CHOSEN_RULE)):
            d["routing"] = float(s)


def pool_prob(d: Mapping[str, Any], kind: str) -> Optional[float]:
    if kind in MOVE_KINDS:
        return ((d.get("moves") or {}).get(kind) or {}).get("p")
    if kind == ee.ONSET:
        return d.get("p_onset")
    if kind == ee.ESCALATION:
        return d.get("p_esc")
    return d.get("p_onset") if d.get("onset_at_risk") else d.get("p_esc")


def at_risk(d: Mapping[str, Any], kind: str) -> bool:
    if kind in MOVE_KINDS:
        return kind in (d.get("moves") or {})
    if kind == ee.ONSET:
        return bool(d["onset_at_risk"])
    if kind == ee.ESCALATION:
        return bool(d["esc_at_risk"])
    return bool(d["onset_at_risk"] or d["esc_at_risk"])


def is_event(d: Mapping[str, Any], kind: str) -> bool:
    if kind in MOVE_KINDS:
        return bool(((d.get("moves") or {}).get(kind) or {}).get("event"))
    if kind == ee.ONSET:
        return bool(d["onset"])
    if kind == ee.ESCALATION:
        return bool(d["escalation"])
    return bool(d["onset"] or d["escalation"])


def value_of(d: Mapping[str, Any], signal: str, kind: str) -> Optional[float]:
    v = pool_prob(d, kind) if signal == "pool" else d.get(signal)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def top_k_credit(values: Sequence[Optional[float]], k: int) -> List[float]:
    """Expected alert share of each row when the k highest are alerted and
    ties at the cut share the remaining slots. A missing value never alerts."""
    n = len(values)
    credit = [0.0] * n
    known = sorted([(v, i) for i, v in enumerate(values) if v is not None], key=lambda t: -t[0])
    slots = min(k, len(known))
    j = 0
    while slots > 0 and j < len(known):
        v = known[j][0]
        group = [i for vv, i in known[j:] if vv == v]
        share = min(1.0, slots / len(group))
        for i in group:
            credit[i] = share
        slots -= min(slots, len(group))
        j += len(group)
    return credit


def _months_for(frame: Sequence[Mapping[str, Any]], signal: str, kind: str, pop: str) -> Dict[str, List[int]]:
    """{month: row indices} for at-risk rows of the population, only months in
    which the signal has a value for at least one at-risk row."""
    by_m: Dict[str, List[int]] = {}
    for i, d in enumerate(frame):
        if not at_risk(d, kind) or (pop == "asked" and not d["asked"]):
            continue
        by_m.setdefault(d["month"], []).append(i)
    # A signal is compared with the pool only in months where BOTH have a
    # value: on the extended history the pool does not exist before 2018,
    # and counting those months credited the pool with catching nothing.
    return {m: idx for m, idx in by_m.items()
            if any(value_of(frame[i], signal, kind) is not None for i in idx)
            and any(value_of(frame[i], "pool", kind) is not None for i in idx)}


def _credits(frame, months: Mapping[str, List[int]], signal: str, kind: str, k: int) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for idx in months.values():
        for i, c in zip(idx, top_k_credit([value_of(frame[i], signal, kind) for i in idx], k)):
            out[i] = c
    return out


def _episode_caught(frame, months, credit: Mapping[int, float], kind: str) -> Dict[Tuple[str, str, str], float]:
    """{episode: probability it was alerted in at least one forecast month}."""
    miss: Dict[Tuple[str, str, str], float] = {}
    for idx in months.values():
        for i in idx:
            d = frame[i]
            if not is_event(d, kind):
                continue
            ep = d["episode"][kind]
            if ep is None:
                continue
            miss[ep] = miss.get(ep, 1.0) * (1.0 - credit.get(i, 0.0))
    return {ep: 1.0 - m for ep, m in miss.items()}


def _cluster_mean_ci(vals: Sequence[float], groups: Sequence[str], seed: int) -> Tuple[Optional[float], Optional[float]]:
    if not vals:
        return None, None
    v = np.asarray(vals, dtype=float)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(DRAWS, len(uniq)))
    boot = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(boot, (0.05, 0.95))
    return float(lo), float(hi)


def _fit_logistic(x: np.ndarray, y: np.ndarray, lam: float = 1e-2, iters: int = 50) -> Tuple[float, float]:
    """Intercept and slope by Newton's method with a small ridge on the slope."""
    a, b = 0.0, 0.0
    for _ in range(iters):
        z = np.clip(a + b * x, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        w = p * (1 - p)
        g = np.array([np.sum(p - y), np.sum((p - y) * x) + lam * b])
        h = np.array([[np.sum(w) + 1e-9, np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x) + lam]])
        try:
            step = np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            break
        a, b = a - step[0], b - step[1]
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(a), float(b)


def _features(frame, idx: Sequence[int], signal: str, kind: str, transform: str) -> np.ndarray:
    raw = np.array([value_of(frame[i], signal, kind) for i in idx], dtype=float)
    if transform == "logit":
        p = np.clip(raw, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))
    if transform == "rank":
        out = np.zeros(len(idx))
        by_m: Dict[str, List[int]] = {}
        for j, i in enumerate(idx):
            by_m.setdefault(frame[i]["month"], []).append(j)
        for js in by_m.values():
            vals = raw[js]
            order = vals.argsort(kind="mergesort")
            r = np.empty(len(js))
            r[order] = np.arange(len(js)) / max(len(js) - 1, 1)
            out[js] = r
        return out
    return raw


def brier_block(frame, signal: str, kind: str, pop: str) -> Dict[str, Any]:
    """Logistic calibration on training months, transform chosen on validation,
    Brier on test, against the pool's raw probability on the same test rows."""
    def rows(lo: Optional[str], hi: Optional[str]) -> List[int]:
        return [i for i, d in enumerate(frame)
                if at_risk(d, kind) and (pop == "all" or d["asked"])
                and (lo is None or d["month"] >= lo) and (hi is None or d["month"] <= hi)
                and value_of(d, signal, kind) is not None and value_of(d, "pool", kind) is not None]

    tr, va, te = rows(None, TRAIN_LAST_MONTH), rows(VALID_FIRST_MONTH, VALID_LAST_MONTH), rows(TEST_FIRST_MONTH, None)
    ytr = np.array([is_event(frame[i], kind) for i in tr], dtype=float)
    if len(tr) < 50 or ytr.sum() < 3:
        return {"status": "not_fitted", "reason": f"{int(ytr.sum())} training events in {len(tr)} rows"}
    if not te:
        return {"status": "not_fitted", "reason": "no test rows"}
    transforms = ("logit",) if signal == "pool" else ("raw", "rank")
    best = None
    for t in transforms:
        a, b = _fit_logistic(_features(frame, tr, signal, kind, t), ytr)
        if va:
            yv = np.array([is_event(frame[i], kind) for i in va], dtype=float)
            pv = 1 / (1 + np.exp(-np.clip(a + b * _features(frame, va, signal, kind, t), -30, 30)))
            loss = float(np.mean(-(yv * np.log(np.clip(pv, 1e-9, 1)) + (1 - yv) * np.log(np.clip(1 - pv, 1e-9, 1)))))
        else:
            loss = 0.0
        if best is None or loss < best[0]:
            best = (loss, t, a, b)
    _loss, t, a, b = best
    yt = np.array([is_event(frame[i], kind) for i in te], dtype=float)
    pt = 1 / (1 + np.exp(-np.clip(a + b * _features(frame, te, signal, kind, t), -30, 30)))
    pool = np.array([value_of(frame[i], "pool", kind) for i in te], dtype=float)
    # The fair baseline is the pool recalibrated the same way on the same
    # training rows: the raw probability is far from calibrated (the months are
    # combined as independent), so any calibrated signal beats it trivially.
    pa, pb = _fit_logistic(_features(frame, tr, "pool", kind, "logit"), ytr)
    prc = 1 / (1 + np.exp(-np.clip(pa + pb * _features(frame, te, "pool", kind, "logit"), -30, 30)))
    bs, bp, br = (pt - yt) ** 2, (pool - yt) ** 2, (prc - yt) ** 2
    bc = (float(ytr.mean()) - yt) ** 2   # the training event rate, for every row
    groups = [frame[i]["iso3"] for i in te]
    lo, hi = _cluster_mean_ci(list(bs - br), groups, SEED + 3)
    return {"status": "ok", "transform": t, "n_test": len(te), "test_events": int(yt.sum()),
            "brier": float(bs.mean()), "pool_brier_raw": float(bp.mean()),
            "pool_brier": float(br.mean()), "constant_brier": float(bc.mean()),
            "pool_skill_vs_constant": float(1 - br.mean() / bc.mean()) if bc.mean() > 0 else None,
            "skill_vs_pool_raw": float(1 - bs.mean() / bp.mean()) if bp.mean() > 0 else None,
            "skill_vs_pool": float(1 - bs.mean() / br.mean()) if br.mean() > 0 else None,
            "brier_minus_pool": float((bs - br).mean()), "lo90": lo, "hi90": hi}


def _fit_logistic_multi(x: np.ndarray, y: np.ndarray, lam: float = 1e-2, iters: int = 60) -> np.ndarray:
    """Coefficients (intercept first) by Newton's method, a small ridge on the slopes."""
    X = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(X.shape[1])
    reg = np.full(X.shape[1], lam)
    reg[0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + reg * w
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(reg + 1e-9)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w = w - step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def _predict_multi(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(x)), x])
    return 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))


def added_block(frame, signal: str, kind: str, pop: str) -> Dict[str, Any]:
    """Does the signal add to the pool? Logistic on the pool's logit AND the
    signal (transform chosen on validation), against the pool's logit alone,
    both fitted on the same training rows, Brier on the test period, with a
    country-resampling interval on the difference. Negative = the signal helps."""
    def rows(lo, hi):
        return [i for i, d in enumerate(frame)
                if at_risk(d, kind) and (pop == "all" or d["asked"])
                and (lo is None or d["month"] >= lo) and (hi is None or d["month"] <= hi)
                and value_of(d, signal, kind) is not None and value_of(d, "pool", kind) is not None]

    tr, va, te = rows(None, TRAIN_LAST_MONTH), rows(VALID_FIRST_MONTH, VALID_LAST_MONTH), rows(TEST_FIRST_MONTH, None)
    ytr = np.array([is_event(frame[i], kind) for i in tr], dtype=float)
    if len(tr) < 50 or ytr.sum() < 3:
        return {"status": "not_fitted", "reason": f"{int(ytr.sum())} training events in {len(tr)} rows"}
    if not te:
        return {"status": "not_fitted", "reason": "no test rows"}

    def xs(idx, t):
        return np.column_stack([_features(frame, idx, "pool", kind, "logit"),
                                _features(frame, idx, signal, kind, t)])

    best = None
    for t in ("raw", "rank"):
        w = _fit_logistic_multi(xs(tr, t), ytr)
        if va:
            yv = np.array([is_event(frame[i], kind) for i in va], dtype=float)
            pv = _predict_multi(w, xs(va, t))
            loss = float(np.mean(-(yv * np.log(np.clip(pv, 1e-9, 1)) + (1 - yv) * np.log(np.clip(1 - pv, 1e-9, 1)))))
        else:
            loss = 0.0
        if best is None or loss < best[0]:
            best = (loss, t, w)
    _l, t, w = best
    yt = np.array([is_event(frame[i], kind) for i in te], dtype=float)
    pt = _predict_multi(w, xs(te, t))
    w0 = _fit_logistic_multi(_features(frame, tr, "pool", kind, "logit")[:, None], ytr)
    p0 = _predict_multi(w0, _features(frame, te, "pool", kind, "logit")[:, None])
    bs, b0 = (pt - yt) ** 2, (p0 - yt) ** 2
    lo, hi = _cluster_mean_ci(list(bs - b0), [frame[i]["iso3"] for i in te], SEED + 5)
    return {"status": "ok", "transform": t, "n_test": len(te), "test_events": int(yt.sum()),
            "brier_with": float(bs.mean()), "brier_pool": float(b0.mean()),
            "skill": float(1 - bs.mean() / b0.mean()) if b0.mean() > 0 else None,
            "diff": float((bs - b0).mean()), "lo90": lo, "hi90": hi,
            "coef_signal": float(w[2])}


def evaluate(frame: Sequence[Mapping[str, Any]], signal: str, kind: str, pop: str) -> Dict[str, Any]:
    months = _months_for(frame, signal, kind, pop)
    rows_idx = [i for idx in months.values() for i in idx]
    event_rows = [i for i in rows_idx if is_event(frame[i], kind)]
    eps = sorted({frame[i]["episode"][kind] for i in event_rows if frame[i]["episode"][kind]})
    out: Dict[str, Any] = {
        "signal": signal, "label": label_of(signal), "kind": kind, "population": pop,
        "months": len(months), "first_month": min(months) if months else None,
        "last_month": max(months) if months else None,
        "at_risk_rows": len(rows_idx), "event_rows": len(event_rows), "episodes": len(eps),
    }
    if not months:
        out["verdict"] = "untested: no forecast month with this signal and three resolved target months"
        return out
    pr_area, pool_area = 0.0, 0.0
    for name, key in ((signal, "sig"), ("pool", "pool")):
        prev_recall, area = 0.0, 0.0
        for k in range(1, PR_MAX_K + 1):
            cr = _credits(frame, months, name, kind, k)
            alerts = sum(cr.values())
            hits = sum(cr[i] for i in event_rows)
            prec = hits / alerts if alerts else 0.0
            rec = hits / len(event_rows) if event_rows else 0.0
            area += prec * (rec - prev_recall)
            prev_recall = rec
            if k in ALERT_COUNTS:
                caught = _episode_caught(frame, months, cr, kind)
                out[f"{key}_recall@{k}"] = (sum(caught.values()) / len(eps)) if eps else None
                out[f"{key}_precision@{k}"] = prec
                if k == HEADLINE_K:
                    out[f"_{key}_caught"] = caught
                    out[f"_{key}_credit"] = cr
        out[f"{key}_pauprc@{PR_MAX_K}"] = area
    sc, pc = out.pop("_sig_caught"), out.pop("_pool_caught")
    scr = out.pop("_sig_credit")
    out.pop("_pool_credit")
    if eps:
        diffs = [sc.get(e, 0.0) - pc.get(e, 0.0) for e in eps]
        lo, hi = _cluster_mean_ci(diffs, [e[0] for e in eps], SEED + 1)
        out.update({f"recall@{HEADLINE_K}_minus_pool": float(np.mean(diffs)), "recall_lo90": lo, "recall_hi90": hi})
        leads = []
        for e in eps:
            if sc.get(e, 0.0) < 0.5:
                continue
            alerted = [frame[i]["month"] for i in event_rows
                       if frame[i]["episode"][kind] == e and scr.get(i, 0.0) >= 0.5]
            if alerted:
                leads.append(ee._gap(min(alerted), e[2]))
        out["lead_months_mean"] = float(np.mean(leads)) if leads else None
        out["lead_months_counts"] = {str(m): leads.count(m) for m in sorted(set(leads))}
    out["brier"] = brier_block(frame, signal, kind, pop) if signal != "nowcast" else {"status": "not_fitted"}
    if signal not in ("pool", "nowcast"):
        out["added"] = added_block(frame, signal, kind, pop)
    out["verdict"] = verdict(out)
    return out


def verdict(r: Mapping[str, Any]) -> str:
    n = r.get("episodes") or 0
    if r["signal"] == "pool":
        return f"baseline ({n} episodes)"
    if n < MIN_EVENTS:
        return f"cannot be judged ({n} episodes in the months it covers, fewer than {MIN_EVENTS})"
    lo, hi, d = r.get("recall_lo90"), r.get("recall_hi90"), r.get(f"recall@{HEADLINE_K}_minus_pool")
    if lo is None:
        return "cannot be judged"
    word = ("catches more than the pool" if lo > 0 else "catches less than the pool" if hi < 0
            else "catches the same as the pool, within the interval")
    s = f"{word} at {HEADLINE_K} alerts a month ({d:+.0%} recall, 90% [{lo:+.0%}, {hi:+.0%}], {n} episodes)"
    b = r.get("brier") or {}
    if b.get("status") == "ok" and b.get("lo90") is not None:
        bw = ("better than the pool" if b["hi90"] < 0 else "worse than the pool"
              if b["lo90"] > 0 else "level with the pool")
        s += (f"; as a calibrated probability {bw} on {b['test_events']} test-period event rows "
              f"(Brier skill {b['skill_vs_pool']:+.2f} against the pool calibrated the same way)")
    a = r.get("added") or {}
    if a.get("status") == "ok" and a.get("lo90") is not None:
        aw = ("adds to the pool" if a["hi90"] < 0 else "makes the pool worse" if a["lo90"] > 0
              else "adds nothing measurable to the pool")
        s += f"; beside the pool it {aw} (Brier skill {a['skill']:+.3f})"
    return s


def run(con, frame: Optional[List[Dict[str, Any]]] = None,
        populations: Sequence[str] = POPULATIONS) -> Dict[str, Any]:
    frame = frame if frame is not None else build_frame(con, progress=True)
    results = []
    signals = list(SIGNALS) + extra_signals(frame)
    for kind in KINDS:
        for pop in populations:
            for sig in signals:
                if sig == "nowcast":
                    results.append({"signal": sig, "label": label_of(sig), "kind": kind, "population": pop,
                                    "months": 0, "verdict": "untested: no nowcast snapshot exists before December 2026"})
                    continue
                results.append(evaluate(frame, sig, kind, pop))
    return {"n_rows": len(frame), "results": results, "top": top_signals(results)}


def informativeness(r: Mapping[str, Any]) -> Optional[float]:
    """How much a judged signal adds to the pool: the recall gain at 15
    alerts, plus the Brier skill against the calibrated pool (both 0 when level)."""
    if r.get("signal") == "pool" or (r.get("episodes") or 0) < MIN_EVENTS:
        return None
    d = r.get(f"recall@{HEADLINE_K}_minus_pool")
    if d is None:
        return None
    a = (r.get("added") or {})
    skill = a.get("skill") if a.get("status") == "ok" else None
    if skill is None:
        return None
    # A signal whose added Brier difference is entirely below zero ranks above
    # every signal whose interval crosses zero; within each, the added skill
    # decides and the recall gain of the signal alone breaks ties (a
    # contextual signal is not meant to rank countries on its own).
    clears = a.get("hi90") is not None and float(a["hi90"]) < 0
    return (10.0 if clears else 0.0) + float(skill) + 1e-3 * float(d)


def top_signals(results: Sequence[Mapping[str, Any]], n: int = 5,
                prefix_only: bool = True) -> Dict[str, List[Dict[str, Any]]]:
    """Per event, the ``n`` most informative judged signals (population all).
    With ``prefix_only`` only the prompt-8 feature signals are ranked."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for kind in KINDS:
        cand = []
        for r in results:
            if r.get("kind") != kind or r.get("population") != "all":
                continue
            if prefix_only and ":" not in str(r.get("signal")):
                continue
            v = informativeness(r)
            if v is not None:
                cand.append((v, r))
        cand.sort(key=lambda t: -t[0])
        out[kind] = [{"signal": r["signal"], "label": r["label"], "score": v,
                      "recall_minus_pool": r.get(f"recall@{HEADLINE_K}_minus_pool"),
                      "recall_lo90": r.get("recall_lo90"), "recall_hi90": r.get("recall_hi90"),
                      "brier_skill_vs_pool": (r.get("brier") or {}).get("skill_vs_pool"),
                      "added_skill": (r.get("added") or {}).get("skill"),
                      "verdict": r.get("verdict")} for v, r in cand[:n]]
    return out


def render_top(top: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    lines = ["## The most informative new signals", "",
             "Ranked first by whether the Brier skill the signal adds beside the pool clears zero "
             "(pool and signal together against the pool alone, both calibrated on the same "
             "training rows, scored on the test period), then by that skill; only signals with at least "
             f"{MIN_EVENTS} episodes in the months they cover.", ""]
    for kind, items in top.items():
        lines.append(f"**{kind}**")
        if not items:
            lines.append("- none can yet be judged")
        for it in items:
            lines.append(f"- {it['signal']} ({it['label']}): {it['verdict']}")
        lines.append("")
    return "\n".join(lines)


CSV_FIELDS = ("signal", "kind", "population", "months", "first_month", "last_month", "at_risk_rows",
              "event_rows", "episodes", "sig_recall@10", "sig_recall@15", "sig_recall@20",
              "pool_recall@10", "pool_recall@15", "pool_recall@20", "sig_precision@15",
              "pool_precision@15", f"recall@{HEADLINE_K}_minus_pool", "recall_lo90", "recall_hi90",
              "brier_status", "brier_transform", "brier_n_test", "brier_test_events", "brier", "pool_brier",
              "pool_brier_raw", "brier_skill_vs_pool", "brier_skill_vs_pool_raw", "brier_lo90", "brier_hi90", "lead_months_mean", "lead_months_counts",
              "sig_pauprc@20", "pool_pauprc@20", "added_status", "added_skill", "added_lo90", "added_hi90",
              "added_transform", "verdict")


def flat(r: Mapping[str, Any]) -> Dict[str, Any]:
    b = r.get("brier") or {}
    row = {k: r.get(k) for k in CSV_FIELDS}
    row.update({"brier_status": b.get("status"), "brier_transform": b.get("transform"),
                "brier_n_test": b.get("n_test"), "brier_test_events": b.get("test_events"),
                "brier": b.get("brier"), "pool_brier": b.get("pool_brier"),
                "pool_brier_raw": b.get("pool_brier_raw"), "brier_skill_vs_pool_raw": b.get("skill_vs_pool_raw"),
                "brier_skill_vs_pool": b.get("skill_vs_pool"), "brier_lo90": b.get("lo90"),
                "brier_hi90": b.get("hi90"),
                "lead_months_counts": json.dumps(r.get("lead_months_counts")) if r.get("lead_months_counts") else None})
    a = r.get("added") or {}
    row.update({"added_status": a.get("status"), "added_skill": a.get("skill"), "added_lo90": a.get("lo90"),
                "added_hi90": a.get("hi90"), "added_transform": a.get("transform")})
    return row


def render(rep: Mapping[str, Any]) -> str:
    """The headline table: per signal and event, recall and precision at 15
    alerts, the paired recall difference from the pool, Brier skill against the
    pool calibrated the same way, lead time, and the verdict."""
    def p(x):
        return "" if x is None else f"{x:.0%}"

    lines = ["| Event | Signal | months | episodes | recall@15 | pool recall@15 | precision@15 | "
             "recall minus pool [90%] | Brier skill vs pool [90% Brier diff] | added beside pool [90% Brier diff] | "
             "lead (months) | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        if r["population"] != "all":
            continue
        b = r.get("brier") or {}
        diff = r.get(f"recall@{HEADLINE_K}_minus_pool")
        dtxt = (f"{diff:+.0%} [{r['recall_lo90']:+.0%}, {r['recall_hi90']:+.0%}]"
                if diff is not None and r.get("recall_lo90") is not None else "")
        btxt = (f"{b['skill_vs_pool']:+.3f} [{b['lo90']:+.5f}, {b['hi90']:+.5f}]"
                if b.get("status") == "ok" and b.get("skill_vs_pool") is not None else (b.get("status") or ""))
        a = r.get("added") or {}
        atxt = (f"{a['skill']:+.3f} [{a['lo90']:+.5f}, {a['hi90']:+.5f}]"
                if a.get("status") == "ok" and a.get("skill") is not None else (a.get("status") or ""))
        lead = r.get("lead_months_mean")
        pr = r.get("sig_precision@15")
        prec = "" if pr is None else f"{pr:.1%}"
        lines.append(f"| {r['kind']} | {r['signal']} | {r.get('months', 0)} | {r.get('episodes', '')} | "
                     f"{p(r.get('sig_recall@15'))} | {p(r.get('pool_recall@15'))} | "
                     f"{prec} | "
                     f"{dtxt} | {btxt} | {atxt} | {'' if lead is None else f'{lead:.1f}'} | {r['verdict']} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-recheck", action="store_true",
                    help="skip the uncertainty-routing recheck (ace_routing.recheck)")
    ap.add_argument("--history", choices=("present", "extended"), default="present",
                    help="extended: read ACLED months before 2018 from the event features")
    ap.add_argument("--split", choices=sorted(SPLITS), default="present")
    ap.add_argument("--targets", choices=("events", "moves"), default="events",
                    help="moves: also score every signal against one-bucket breaks and rises of two or more")
    args = ap.parse_args(argv)
    set_targets(args.targets)
    ee.set_history(args.history == "extended")
    # prompt 10b Part C: the reference pool reads the extended series too, so
    # the long split's training years have a baseline.
    from pythia.tools import base_rate_spd as _brs

    _brs.set_extended_history(args.history == "extended")
    set_split(args.split)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    con = duckdb.connect(args.db, read_only=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = ee.build_rows(con)
    counts = ee.summary(con, rows=rows)
    (out / "escalation_event_counts.json").write_text(json.dumps(counts, indent=1, default=str), encoding="utf-8")
    with (out / "escalation_event_counts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["year", "region", "onset_at_risk", "escalation_at_risk",
                                           "onsets", "escalations", "spikes"])
        w.writeheader()
        w.writerows(counts["table"])
    frame = build_frame(con, rows, progress=True)
    rep = run(con, frame=frame)
    (out / "escalation_signal_scores.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    with (out / "escalation_signal_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS))
        w.writeheader()
        for r in rep["results"]:
            w.writerow(flat(r))
    md = ["# Escalation targets and the signals scored against them", "",
          f"History: {args.history}; split: {args.split} (train to {TRAIN_LAST_MONTH}, validate "
          f"{VALID_FIRST_MONTH} to {VALID_LAST_MONTH}, test from {TEST_FIRST_MONTH}).", "",
          f"Episodes {(counts.get('forecast_months') or ['2019'])[0][:4]}-{counts['series']['last_month'][:4]}: onset {counts['episodes']['onset']}, "
          f"major escalation {counts['episodes']['escalation']}, spike {counts['episodes']['spike']} "
          f"(test period from {ee.TEST_START}: {counts['episodes_test_period']}).", "", render(rep), render_top(rep.get("top") or {})]
    if not args.no_recheck:
        from pythia.tools import ace_routing

        rc = ace_routing.recheck(con, frame)
        (out / "ace_routing_recheck.json").write_text(json.dumps(rc, indent=1, default=str), encoding="utf-8")
        md += ["", ace_routing.render_recheck(rc)]
    text = "\n".join(md)
    (out / "escalation_signals.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
