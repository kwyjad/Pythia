# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Uncertainty routing for conflict-death questions (Dec 2026, Part H;
rechecked in prompt 7 Part D). It sends the five-model ensemble where the
baseline is least sure. It is not escalation detection: scored against onset
and major escalation (``pythia.tools.escalation_signals``) it catches no more
than the reference pool's own probability does.

Today a question goes to the five-model ensemble (Track 1) when the horizon
scan flags a regime change, and that flag carries no measured information on
conflict (``rc_transition``, Dec 2026). This module asks instead where the
reference pool is least sure, from signals known on the forecast date:

* ``mass``   1 - the reference pool's mass on its modal bucket, month 1;
* ``edge``   minus the distance, in ``log1p`` deaths, from the level month's
  count to the nearest finite bucket boundary (a count near an edge moves
  bucket on a small change);
* ``vol``    the standard deviation of ``log1p`` monthly deaths over the last
  twelve complete months;
* ``nowcast`` the month-in-progress nowcast's departure from the level, in
  buckets, where an ``acled_nowcast`` row exists (production only: no history
  of snapshots exists before December 2026, so the backtest cannot use it).

A rule is a set of signals; a country-month's score is the mean of its
percentile ranks on them among the questions ranked together. The rule is
chosen on forecasts whose outcomes end by ``TRAIN_END`` (the one catching the
most break months at the Track 1 share), and reported on later outcomes:
the share of break months (any of months 1-3 leaving the level month's
bucket) and of the worst-scored quarter of reference-pool forecasts it puts on
Track 1, against random selection at the same share, and, on the production
questions, against the RC flag at the same count. Intervals resample countries
(questions on the production set).

``assign_tracks`` applies it at question creation when ``routing_mode`` says
``baseline_uncertainty``: forced by ``PYTHIA_ACE_ROUTING=baseline_uncertainty``,
or by the date gate ``PYTHIA_ACE_ROUTING_FROM`` (YYYY-MM; config
``forecaster.ace_routing.from``), which routes every run whose window opens
in that month or later, so nobody has to remember the switch. Among
the ACE/FATALITIES questions of a run, the k with the highest score go to
Track 1 and the rest to Track 2, where k is the number the RC flag would have
put on Track 1, so the Track 1 count is unchanged. ACE/PA keeps RC routing.

CLI: ``python -m pythia.tools.ace_routing --db <duckdb> --out-dir <dir>``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

LOG = logging.getLogger(__name__)

SIGNALS = ("mass", "edge", "vol")
#: The rule chosen on outcomes to TRAIN_END (see docs/conflict_batch4_results.md);
#: ``assign_tracks`` uses it. Re-run the backtest before changing it.
CHOSEN_RULE: Tuple[str, ...] = ("mass", "edge", "vol")
TRAIN_START = "2019-01"
TRAIN_END = "2023-12"
TEST_START = "2024-01"
BREAK_HORIZONS = (1, 2, 3)
SEED = 20261204
ROUTING_ENV = "PYTHIA_ACE_ROUTING"
#: A month (YYYY-MM): runs whose window opens in that month or later route by
#: uncertainty; earlier runs keep the flag. Env wins over
#: ``forecaster.ace_routing.from`` in pythia/config.yaml; "off" disables it.
ROUTING_FROM_ENV = "PYTHIA_ACE_ROUTING_FROM"


def _valid_ym(v: Any) -> Optional[str]:
    s = str(v or "").strip()
    if len(s) >= 7 and s[4] == "-" and s[:4].isdigit() and s[5:7].isdigit() and 1 <= int(s[5:7]) <= 12:
        return s[:7]
    return None


def routing_from() -> Optional[str]:
    """The first window month routed by uncertainty, or None."""
    env = os.getenv(ROUTING_FROM_ENV)
    if env is not None and env.strip():
        return None if env.strip().lower() in ("off", "none", "never") else _valid_ym(env)
    try:
        from pythia.config import load

        v = (((load() or {}).get("forecaster") or {}).get("ace_routing") or {}).get("from")
    except Exception:  # noqa: BLE001
        return None
    return _valid_ym(v)


def routed_by_uncertainty(window_start: Any) -> bool:
    """Whether a run whose window opens at ``window_start`` falls on the
    uncertainty side of the date gate (the gate alone, not the force flag)."""
    frm, w = routing_from(), _valid_ym(window_start)
    return bool(frm and w and w >= frm)


def routing_mode(window_start: Any = None) -> str:
    """``baseline_uncertainty`` when ``PYTHIA_ACE_ROUTING`` forces it, or when
    the run's window opens on or after ``PYTHIA_ACE_ROUTING_FROM``; else ``rc``.
    With no window given only the force flag counts."""
    v = os.getenv(ROUTING_ENV, "rc").strip().lower()
    if v == "baseline_uncertainty":
        return v
    return "baseline_uncertainty" if routed_by_uncertainty(window_start) else "rc"


def _ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    i = y * 12 + (m - 1) + k
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def signals_for(con, iso3: str, window_ym: str, known_at: Any) -> Optional[Dict[str, float]]:
    """The routing signals for one country and window, as of ``known_at``,
    or None when the country has no reference pool."""
    from pythia.tools import base_rate_spd as brs

    ref, _s, _d = brs.reference_pool_v2_spds(con, iso3, window_ym, (1,), known_at)
    return signals_from_vector(con, iso3, window_ym, known_at, ref.get(1))


def signals_from_vector(con, iso3: str, window_ym: str, known_at: Any,
                        v1: Optional[Sequence[float]]) -> Optional[Dict[str, float]]:
    """``signals_for`` given the reference pool's month-1 vector already in hand."""
    from pythia.buckets import interior_thresholds_for
    from pythia.tools import base_rate_spd as brs

    if not v1:
        return None
    state, _why = brs._acled_level(con, iso3, window_ym, known_at)
    if state is None:
        return None
    level = float(state["by_iso"][state["iso"]].get(state["level_ym"], 0.0) or 0.0)
    window = brs._window_months(_ym_add(state["level_ym"], 1), 12)
    series = brs._filled(state["by_iso"][state["iso"]], window, state["live"])
    logs = [math.log1p(max(float(x), 0.0)) for x in series.values()]
    edges = [math.log1p(b) for b in interior_thresholds_for("FATALITIES")]
    lv = math.log1p(level)
    out = {
        "mass": 1.0 - max(v1),
        "edge": -min(abs(lv - e) for e in edges),
        "vol": float(np.std(logs)) if len(logs) > 1 else 0.0,
        "level": level,
        "level_bucket": brs._bucket_index_for_value(level, "FATALITIES"),
    }
    nc = _nowcast_departure(con, iso3, state["level_ym"], out["level_bucket"])
    if nc is not None:
        out["nowcast"] = nc
    return out


def _nowcast_departure(con, iso3: str, level_ym: str, level_bucket: Optional[int]) -> Optional[float]:
    try:
        row = con.execute(
            "SELECT q50 FROM acled_nowcast WHERE upper(iso3) = ? AND ym > ? ORDER BY ym DESC LIMIT 1",
            [iso3.upper(), level_ym]).fetchone()
    except Exception:  # noqa: BLE001
        return None
    if not row or row[0] is None or level_bucket is None:
        return None
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    b = _bucket_index_for_value(float(row[0]), "FATALITIES")
    return None if b is None else float(abs(b - level_bucket))


def scores(rows: Sequence[Mapping[str, Any]], rule: Sequence[str]) -> List[float]:
    """Mean percentile rank of each row on the rule's signals (higher = less sure)."""
    n = len(rows)
    if n == 0:
        return []
    acc = np.zeros(n)
    used = 0
    for sig in rule:
        vals = np.array([float(r.get(sig)) if r.get(sig) is not None else np.nan for r in rows])
        if np.all(np.isnan(vals)):
            continue
        vals = np.where(np.isnan(vals), np.nanmin(vals), vals)
        order = vals.argsort(kind="mergesort")
        ranks = np.empty(n)
        ranks[order] = np.arange(n) / max(n - 1, 1)
        acc += ranks
        used += 1
    return list(acc / max(used, 1))


def select_top(rows: Sequence[Mapping[str, Any]], rule: Sequence[str], k: int) -> List[int]:
    sc = scores(rows, rule)
    return sorted(range(len(rows)), key=lambda i: (-sc[i], i))[: max(0, int(k))]


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def build_history(con, months: Sequence[str], countries: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """One row per (country, forecast month): signals, whether any of months
    1-3 broke out of the level bucket, and the reference pool's mean RPS."""
    from pythia.tools import base_rate_spd as brs
    from pythia.tools import conflict_backtest as cb
    from sibyl.reference_backtest import _cached_acled_series

    isos = list(countries or [r[0] for r in con.execute(
        "SELECT DISTINCT upper(iso3) FROM acled_monthly_fatalities WHERE iso3 IS NOT NULL ORDER BY 1").fetchall()])
    outcome = cb.acled_outcomes(con, months[0], _ym_add(months[-1], 6))
    out: List[Dict[str, Any]] = []
    with _cached_acled_series():
        for m in months:
            known = date(int(m[:4]), int(m[5:7]), cb.FORECAST_DAY)
            window = _ym_add(m, 1)
            for iso in isos:
                sig = signals_for(con, iso, window, known)
                if not sig or (sig.get("level", 0) <= 0 and sig.get("vol", 0) <= 0):
                    # A country with no deaths in a year is never asked.
                    continue
                ref, _s, _d = brs.reference_pool_v2_spds(con, iso, window, cb.HORIZONS, known)
                rps_vals, brk, last_target = [], None, None
                for h in cb.HORIZONS:
                    y = outcome(iso, _ym_add(m, h))
                    if y is None or not ref.get(h):
                        continue
                    j = brs._bucket_index_for_value(y, "FATALITIES")
                    if j is None:
                        continue
                    rps_vals.append(cb.score_vector(ref[h], j)["rps"])
                    last_target = _ym_add(m, h)
                    if h in BREAK_HORIZONS and sig["level_bucket"] is not None:
                        brk = bool(brk) or (j != sig["level_bucket"])
                if not rps_vals or brk is None:
                    continue
                out.append({"iso3": iso, "month": m, **sig, "break": brk,
                            "ref_rps": float(np.mean(rps_vals)), "last_target": last_target})
    return out


def catch_share(rows: Sequence[Mapping[str, Any]], selected: Iterable[int], key: str) -> Tuple[int, int]:
    sel = set(selected)
    hits = [i for i, r in enumerate(rows) if r.get(key)]
    return sum(1 for i in hits if i in sel), len(hits)


def _select_by_month(rows: Sequence[Mapping[str, Any]], rule: Sequence[str], share: float) -> List[int]:
    """Rank within each forecast month (a run ranks its own questions)."""
    by_m: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        by_m.setdefault(str(r["month"]), []).append(i)
    out: List[int] = []
    for idx in by_m.values():
        sub = [rows[i] for i in idx]
        k = int(round(share * len(sub)))
        out.extend(idx[j] for j in select_top(sub, rule, k))
    return out


def _flag_worst(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    cut = float(np.quantile([r["ref_rps"] for r in rows], 0.75))
    for r in rows:
        r["worst"] = r["ref_rps"] >= cut


def _boot_share(rows: Sequence[Mapping[str, Any]], selected: Iterable[int], key: str, share: float,
                draws: int = 2000) -> Dict[str, Any]:
    """Catch share and, by country resampling, its difference from random
    selection at ``share`` (random catches ``share`` in expectation)."""
    sel = set(selected)
    by_c: Dict[str, List[Tuple[int, int]]] = {}
    for i, r in enumerate(rows):
        if r.get(key):
            by_c.setdefault(str(r["iso3"]), []).append((1, int(i in sel)))
    cs = sorted(by_c)
    if not cs:
        return {"n": 0}
    hits = np.array([sum(x for _, x in by_c[c]) for c in cs], dtype=float)
    tot = np.array([len(by_c[c]) for c in cs], dtype=float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(cs), size=(draws, len(cs)))
    boot = hits[idx].sum(axis=1) / tot[idx].sum(axis=1) - share
    lo, hi = np.quantile(boot, (0.05, 0.95))
    return {"n": int(tot.sum()), "caught": int(hits.sum()), "share": float(hits.sum() / tot.sum()),
            "minus_random": float(hits.sum() / tot.sum() - share), "lo90": float(lo), "hi90": float(hi)}


def production_rows(con) -> List[Dict[str, Any]]:
    """Resolved production ACE/FATALITIES questions with their signals at the
    forecast date, track, RC level and break / worst flags."""
    from pythia.tools import base_rate_spd as brs
    from pythia.tools.anchored_pool import _forecast_dates
    from pythia.tools.conflict_breaks import level_bucket
    from pythia.tools.forecast_of_record import record_runs
    from pythia.tools.scoring_class import exact_outcome_clause, scored_only_clause

    runs = record_runs(con)
    qs = con.execute(
        "SELECT question_id, upper(iso3), CAST(window_start_date AS VARCHAR), track, hs_run_id FROM questions "
        "WHERE upper(hazard_code) = 'ACE' AND upper(metric) = 'FATALITIES' AND NOT COALESCE(is_test, FALSE)"
    ).fetchall()
    dates = _forecast_dates(con, [(str(runs.get(q)), q) for q, *_ in qs if runs.get(q)])
    res = {(str(q), int(h)): float(v) for q, h, v in con.execute(
        f"SELECT question_id, horizon_m, value FROM resolutions r WHERE value IS NOT NULL"
        f"{scored_only_clause(con, 'r')}{exact_outcome_clause(con, 'r')}").fetchall()}
    rc = {}
    try:
        for run, iso, lvl in con.execute(
                "SELECT run_id, upper(iso3), regime_change_level FROM hs_triage WHERE upper(hazard_code) = 'ACE'"
        ).fetchall():
            rc[(str(run), str(iso))] = lvl
    except Exception:  # noqa: BLE001
        pass
    out: List[Dict[str, Any]] = []
    for qid, iso, window, track, hs_run in qs:
        run = runs.get(qid)
        fdate = dates.get((str(run), qid)) if run else None
        if fdate is None:
            continue
        w7 = str(window)[:7]
        sig = signals_for(con, iso, w7, fdate)
        if not sig:
            continue
        lb = level_bucket(con, iso, w7, fdate)
        ref, _s, _d = brs.reference_pool_v2_spds(con, iso, w7, tuple(range(1, 7)), fdate)
        brk, rps_vals = None, []
        for h in range(1, 7):
            if (qid, h) not in res or not ref.get(h):
                continue
            j = brs._bucket_index_for_value(res[(qid, h)], "FATALITIES")
            from pythia.tools.conflict_backtest import score_vector

            rps_vals.append(score_vector(ref[h], j)["rps"])
            if h in BREAK_HORIZONS and lb is not None:
                brk = bool(brk) or j != lb
        if brk is None:
            continue
        out.append({"question_id": qid, "iso3": iso, "month": str(run), "window_ym": w7, **sig, "track": track,
                    "rc_level": rc.get((str(hs_run), iso)), "break": brk, "ref_rps": float(np.mean(rps_vals))})
    return out


def _paired_vs_rc(rows: List[Dict[str, Any]], rule: Sequence[str], key: str, draws: int = 2000) -> Dict[str, Any]:
    """Within each run, the rule picks as many questions as were on Track 1;
    catch share of the rule minus that of the actual Track 1 set (which the
    RC flag decided), with a question-resampling interval."""
    by_run: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        by_run.setdefault(str(r["month"]), []).append(i)
    rule_sel, rc_sel = set(), set()
    for idx in by_run.values():
        sub = [rows[i] for i in idx]
        k = sum(1 for r in sub if int(r.get("track") or 0) == 1)
        rule_sel.update(idx[j] for j in select_top(sub, rule, k))
        rc_sel.update(i for i in idx if int(rows[i].get("track") or 0) == 1)
    hits = [i for i, r in enumerate(rows) if r.get(key)]
    if not hits:
        return {"n": 0}
    a = np.array([int(i in rule_sel) for i in hits], dtype=float)
    b = np.array([int(i in rc_sel) for i in hits], dtype=float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(hits), size=(draws, len(hits)))
    boot = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.quantile(boot, (0.05, 0.95))
    return {"n": len(hits), "rule_share": float(a.mean()), "rc_share": float(b.mean()),
            "diff": float(a.mean() - b.mean()), "lo90": float(lo), "hi90": float(hi),
            "n_questions": len(rows), "n_track1": len(rc_sel)}


def run(con, *, test_end: Optional[str] = None, countries: Optional[Sequence[str]] = None,
        train_start: str = TRAIN_START) -> Dict[str, Any]:
    from pythia.tools import conflict_backtest as cb

    if test_end is None:
        test_end = str(con.execute("SELECT strftime(MAX(month), '%Y-%m') FROM acled_monthly_fatalities"
                                   ).fetchone()[0])
    prod = production_rows(con)
    share = (sum(1 for r in prod if int(r.get("track") or 0) == 1) / len(prod)) if prod else 0.46
    months = cb.months_between(train_start, _ym_add(test_end, -1))
    hist = build_history(con, months, countries)
    train = [r for r in hist if r["last_target"] <= TRAIN_END]
    test = [r for r in hist if r["month"] >= _ym_add(TEST_START, -1)]
    _flag_worst(train)
    _flag_worst(test)
    rules = [c for n in range(1, len(SIGNALS) + 1) for c in itertools.combinations(SIGNALS, n)]
    train_table = []
    for rule in rules:
        sel = _select_by_month(train, rule, share)
        c, n = catch_share(train, sel, "break")
        train_table.append({"rule": "+".join(rule), "break_share": c / n if n else None, "n": n})
    best = max(train_table, key=lambda r: r["break_share"] or 0)
    chosen = tuple(best["rule"].split("+"))
    sel = _select_by_month(test, chosen, share)
    report = {
        "track1_share": share, "chosen_rule": list(chosen),
        "chosen_matches_code": chosen == CHOSEN_RULE,
        "train": {"n": len(train), "table": train_table},
        "test": {"n": len(test), "breaks": _boot_share(test, sel, "break", share),
                 "worst_quarter": _boot_share(test, sel, "worst", share)},
        "production": {"n": len(prod), "breaks": _paired_vs_rc(prod, chosen, "break")},
    }
    _flag_worst(prod)
    report["production"]["worst_quarter"] = _paired_vs_rc(prod, chosen, "worst")
    b = report["production"]["breaks"]
    report["proposal"] = (
        "switch on the 13 January 2027 run" if b.get("lo90") is not None and b["lo90"] > 0
        else "keep rc: the rule does not catch more breaks than the flag with the interval clear of zero")
    return report


def render(rep: Mapping[str, Any]) -> str:
    def p(x):
        return "n/a" if x is None else f"{x:.1%}"

    def d(x):
        return "n/a" if x is None else f"{x:+.1%}"

    lines = ["# Uncertainty routing (Part H): Track 1 where the baseline is least sure", "",
             f"Track 1 share of ACE/FATALITIES questions today: {p(rep['track1_share'])}. "
             f"Rule chosen on outcomes to {TRAIN_END}: `{'+'.join(rep['chosen_rule'])}`.", "",
             "Training (break share caught at the Track 1 share, by rule):", "",
             "| Rule | break months caught | break months |", "|---|---|---|"]
    for r in sorted(rep["train"]["table"], key=lambda r: -(r["break_share"] or 0)):
        lines.append(f"| {r['rule']} | {p(r['break_share'])} | {r['n']} |")
    t = rep["test"]
    lines += ["", f"Out of sample ({TEST_START} on, {t['n']} country-forecasts):", "",
              "| Target | caught | minus random | 90% interval | n |", "|---|---|---|---|---|"]
    for k in ("breaks", "worst_quarter"):
        r = t[k]
        lines.append(f"| {k} | {p(r.get('share'))} | {d(r.get('minus_random'))} | "
                     f"[{d(r.get('lo90'))}, {d(r.get('hi90'))}] | {r.get('n')} |")
    pr = rep["production"]
    lines += ["", f"Resolved production questions ({pr['n']}), the rule against the RC flag at the same "
              "Track 1 count per run:", "",
              "| Target | rule | RC flag | difference | 90% interval | n |", "|---|---|---|---|---|---|"]
    for k in ("breaks", "worst_quarter"):
        r = pr.get(k) or {}
        lines.append(f"| {k} | {p(r.get('rule_share'))} | {p(r.get('rc_share'))} | {d(r.get('diff'))} | "
                     f"[{d(r.get('lo90'))}, {d(r.get('hi90'))}] | {r.get('n')} |")
    lines += ["", f"Proposal: {rep['proposal']}."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Recheck against onset and major escalation (Dec 2026, prompt 7 Part D)
# ---------------------------------------------------------------------------

RECHECK_TARGETS = ("break", "onset", "escalation")
RECHECK_TEST_FIRST_MONTH = "2023-12"     # targets from 2024-01


def _rules_to_recheck() -> Dict[str, Tuple[str, ...]]:
    out = {"full": tuple(SIGNALS)}
    for drop in SIGNALS:
        out[f"no_{drop}"] = tuple(x for x in SIGNALS if x != drop)
    return out


def _routing_population(frame: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Frame rows a run could ask: a reference pool and some deaths in the
    year (as ``build_history``), each tagged with break / onset / escalation."""
    from pythia.tools.escalation_events import bucket_of

    out = []
    for d in frame:
        if d.get("mass") is None:
            continue
        if (d.get("level") or 0) <= 0 and (d.get("vol") or 0) <= 0:
            continue
        lb = bucket_of(float(d.get("level") or 0.0))
        out.append({**d, "break": any(bucket_of(t) != lb for t in d.get("targets") or []),
                    "onset": bool(d.get("onset")), "escalation": bool(d.get("escalation"))})
    return out


def _paired_rule_diff(rows: Sequence[Mapping[str, Any]], a: Iterable[int], b: Iterable[int], key: str,
                      draws: int = 2000) -> Dict[str, Any]:
    """Catch share under selection ``a`` minus under ``b`` over the rows with
    ``key``; 90% interval resampling countries."""
    sa, sb = set(a), set(b)
    by_c: Dict[str, List[float]] = {}
    hits = [(i, r) for i, r in enumerate(rows) if r.get(key)]
    if not hits:
        return {"n": 0}
    for i, r in hits:
        by_c.setdefault(str(r["iso3"]), []).append(float(i in sa) - float(i in sb))
    cs = sorted(by_c)
    sums = np.array([sum(by_c[c]) for c in cs])
    cnt = np.array([len(by_c[c]) for c in cs], dtype=float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(cs), size=(draws, len(cs)))
    boot = sums[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    lo, hi = np.quantile(boot, (0.05, 0.95))
    return {"n": len(hits), "a_share": sum(1 for i, _ in hits if i in sa) / len(hits),
            "b_share": sum(1 for i, _ in hits if i in sb) / len(hits),
            "diff": float(sums.sum() / cnt.sum()), "lo90": float(lo), "hi90": float(hi)}


def recheck(con, frame: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Part D: the routing backtest with break, onset and major escalation as
    targets, every measure dropped in turn, on all forecast months and on the
    test period; the edge decision; and the rule against the RC flag on the
    resolved production questions (breaks and major escalation)."""
    from pythia.tools import escalation_events as ee
    from pythia.tools import escalation_signals as es

    frame = list(frame) if frame is not None else es.build_frame(con)
    prod = production_rows(con)
    share = (sum(1 for r in prod if int(r.get("track") or 0) == 1) / len(prod)) if prod else 0.46
    pop = _routing_population(frame)
    rules = _rules_to_recheck()
    out: Dict[str, Any] = {"track1_share": share, "n_rows": len(pop), "periods": {}}
    for period, rows in (("all", pop), ("test", [r for r in pop if r["month"] >= RECHECK_TEST_FIRST_MONTH])):
        sel = {name: _select_by_month(rows, rule, share) for name, rule in rules.items()}
        per: Dict[str, Any] = {"n_rows": len(rows), "targets": {}}
        for key in RECHECK_TARGETS:
            t: Dict[str, Any] = {"n": sum(1 for r in rows if r.get(key)), "rules": {}}
            for name in rules:
                c, n = catch_share(rows, sel[name], key)
                t["rules"][name] = {"caught": c, "share": (c / n) if n else None,
                                    "minus_random": ((c / n) - share) if n else None}
                if name != "full":
                    t["rules"][name]["full_minus_this"] = _paired_rule_diff(rows, sel["full"], sel[name], key)
            per["targets"][key] = t
        out["periods"][period] = per
    # The edge decision, on every forecast month (the test period holds too few events).
    edge_needed = {}
    for key in ("onset", "escalation"):
        d = out["periods"]["all"]["targets"][key]["rules"]["no_edge"]["full_minus_this"]
        edge_needed[key] = bool(d.get("n")) and d.get("lo90") is not None and d["lo90"] > 0
    out["edge_adds_something"] = edge_needed
    out["drop_edge"] = not any(edge_needed.values())
    new_rule = tuple(x for x in SIGNALS if x != "edge") if out["drop_edge"] else tuple(SIGNALS)
    out["rule_after_recheck"] = list(new_rule)
    # Production questions: the rule against the RC flag at the same count per run.
    series = ee.load_series(con)
    for r in prod:
        w = ee.ym_add(str(r.get("window_ym") or ""), 0) if r.get("window_ym") else None
        row = ee.classify(series, r["iso3"], ee.ym_add(w, -1)) if w else None
        r["escalation"] = bool(row and row.escalation)
        r["escalation_known"] = row is not None
    out["production"] = {"n": len(prod), "rule": list(new_rule),
                         "breaks": _paired_vs_rc(prod, new_rule, "break"),
                         "escalation": _paired_vs_rc([r for r in prod if r["escalation_known"]], new_rule,
                                                     "escalation"),
                         "escalation_known_questions": sum(1 for r in prod if r["escalation_known"])}
    b = out["production"]["breaks"]
    e = out["production"]["escalation"]
    breaks_ok = b.get("lo90") is not None and b["lo90"] > 0
    esc_ok = (not e.get("n")) or (e.get("rule_share", 0.0) >= e.get("rc_share", 0.0))
    out["switch"] = {"breaks_clear_of_zero": breaks_ok, "escalation_not_worse": esc_ok,
                     "escalation_events_on_questions": e.get("n", 0),
                     "set_from": SWITCH_FROM_MONTH if (breaks_ok and esc_ok) else None}
    return out


#: The first window month routed by uncertainty when the recheck passes: the
#: run on 13 January 2027 forecasts from February.
SWITCH_FROM_MONTH = "2027-02"


def render_recheck(rep: Mapping[str, Any]) -> str:
    def p(x):
        return "n/a" if x is None else f"{x:.1%}"

    def d(x):
        return "n/a" if x is None else f"{x:+.1%}"

    lines = ["# Uncertainty routing rechecked against onset and major escalation", "",
             f"Track 1 share {p(rep['track1_share'])}; {rep['n_rows']} country-forecasts a run could ask "
             "(a reference pool and some deaths in the year).", ""]
    for period, per in rep["periods"].items():
        lines += [f"## {'All forecast months' if period == 'all' else 'Test period (targets from 2024)'} "
                  f"({per['n_rows']} rows)", "",
                  "| Target | event rows | rule | caught | minus chance | full minus this rule | 90% interval |",
                  "|---|---|---|---|---|---|---|"]
        for key, t in per["targets"].items():
            for name, r in t["rules"].items():
                f = r.get("full_minus_this") or {}
                lines.append(f"| {key} | {t['n']} | {name} | {p(r['share'])} | {d(r['minus_random'])} | "
                             f"{d(f.get('diff')) if f else ''} | "
                             f"{'[' + d(f.get('lo90')) + ', ' + d(f.get('hi90')) + ']' if f.get('n') else ''} |")
        lines.append("")
    lines += [f"Edge measure needed for onset: {rep['edge_adds_something']['onset']}; for major escalation: "
              f"{rep['edge_adds_something']['escalation']}. Rule after the recheck: "
              f"`{'+'.join(rep['rule_after_recheck'])}`.", ""]
    pr = rep["production"]
    lines += [f"Resolved production questions ({pr['n']}), the rule against the RC flag at the same Track 1 "
              "count per run:", "", "| Target | rule | RC flag | difference | 90% interval | n |",
              "|---|---|---|---|---|---|"]
    for key in ("breaks", "escalation"):
        r = pr.get(key) or {}
        lines.append(f"| {key} | {p(r.get('rule_share'))} | {p(r.get('rc_share'))} | {d(r.get('diff'))} | "
                     f"[{d(r.get('lo90'))}, {d(r.get('hi90'))}] | {r.get('n')} |")
    sw = rep["switch"]
    lines += ["", f"Switch: {'set PYTHIA_ACE_ROUTING_FROM=' + sw['set_from'] if sw['set_from'] else 'not set'} "
              f"(breaks clear of zero: {sw['breaks_clear_of_zero']}; escalation no worse: "
              f"{sw['escalation_not_worse']} on {sw['escalation_events_on_questions']} event(s))."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Production hook (question creation)
# ---------------------------------------------------------------------------

def assign_tracks(con, items: Sequence[Mapping[str, Any]], *, window_start: str,
                  known_at: Any = None, rule: Sequence[str] = CHOSEN_RULE,
                  report: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    """``{iso3: track}`` for the ACE/FATALITIES questions of one run under
    ``baseline_uncertainty`` routing. ``items`` carry ``iso3`` and the RC
    ``track``. The k most uncertain go to Track 1, k = the RC Track 1 count.
    A country with no signals keeps its RC track, so the Track 1 count can
    differ from k. ``report`` (optional) receives the target count, the
    actual count and the countries that kept their flag track. Never raises."""
    try:
        known = known_at or date.today()
        k = sum(1 for it in items if int(it.get("track") or 0) == 1)
        rows, isos = [], []
        kept: Dict[str, int] = {}
        for it in items:
            iso = str(it.get("iso3")).upper()
            sig = signals_for(con, iso, str(window_start)[:7], known)
            if sig:
                rows.append(sig)
                isos.append(iso)
            else:
                kept[iso] = int(it.get("track") or 0)
        top = set(select_top(rows, rule, k)) if rows else set()
        out = {iso: (1 if i in top else 2) for i, iso in enumerate(isos)}
        final = {**{i: t for i, t in kept.items()}, **out}
        actual = sum(1 for v in final.values() if v == 1)
        summary = routing_summary(target=k, actual=actual, kept=kept,
                                  n_questions=len(items), window_start=window_start)
        if report is not None:
            report.update(summary)
        LOG.info("[ace-routing] baseline_uncertainty: %d of %d ACE/FATALITIES questions on Track 1 "
                 "(target %d, the RC Track 1 count); %d kept their flag track for want of "
                 "signals: %s", actual, len(items), k, len(kept),
                 ", ".join(f"{i} (track {t})" for i, t in sorted(kept.items())) or "none")
        return out
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[ace-routing] fell back to RC routing: %s", exc)
        if report is not None:
            report.update({"mode": "baseline_uncertainty", "fell_back_to_rc": True,
                           "error": str(exc)})
        return {}


def routing_summary(*, target: int, actual: int, kept: Mapping[str, int],
                    n_questions: int, window_start: str) -> Dict[str, Any]:
    """The run diagnostic for one routing decision: what the rule aimed at,
    what it produced, and which countries kept their flag track."""
    return {
        "mode": "baseline_uncertainty",
        "window_start": str(window_start)[:7],
        "n_questions": int(n_questions),
        "track1_target": int(target),
        "track1_actual": int(actual),
        "track1_over_target": int(actual) - int(target),
        "kept_flag_track": [{"iso3": i, "track": int(t)} for i, t in sorted(kept.items())],
        "fell_back_to_rc": False,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--countries", default="")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    con = duckdb.connect(args.db, read_only=True)
    countries = [c.strip().upper() for c in args.countries.split(",") if c.strip()] or None
    rep = run(con, countries=countries)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ace_routing.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    md = render(rep)
    (out / "ace_routing.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
