# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""An out-of-sample test of the second reference pool (Dec 2026, Part E).

``ref_pool_v2`` (0.75 x the 12-month record + 0.25 x the count reference
restricted to months of a similar size) was chosen in batch 2 on a backtest
whose outcomes overlap the questions it would then be judged on. This module
tests it on a TIME SPLIT:

* Choose the free settings (the weight on the 12-month record and the size
  bands) by batch 2's procedure, on outcomes up to ``TRAIN_END`` only: every
  candidate pool scored at production timing (forecast on the 13th of M for
  M+1 .. M+6), the one with the lowest mean RPS over all horizons whose paired
  difference from the reference pool is clear of zero wins (else the lowest).
* Freeze the winner and score it on outcomes from ``TEST_START`` to the newest
  complete ACLED month, paired against ``__ext_ref_pool`` on the same
  (country, month, horizon): all country-months, active-conflict country-months
  (the reference pool's month-1 mass on zero under one half), break months (the
  outcome left the level month's bucket, ``pythia.tools.conflict_breaks``) and
  the resolved production questions. Intervals resample countries (questions
  for the production set), 90%, seeded.

Verdict, one line: ``v2 passes`` when the frozen settings beat the reference
pool on active-conflict months with the interval clear of zero and do not lose
on break months beyond their interval (the break interval's lower end is not
above zero); otherwise ``v2 does not pass``.

Read-only. CLI: ``python -m pythia.tools.ref_pool_v2_oos --db <duckdb> --out-dir <dir>``.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pythia.tools import conflict_backtest as cb

LOG = logging.getLogger(__name__)

TRAIN_START = "2019-01"
TRAIN_END = "2023-12"   # last OUTCOME month the settings may see
TEST_START = "2024-01"  # first outcome month of the test
WEIGHTS = (0.25, 0.5, 0.75)
#: Size-band layouts tried, as FATALITIES bucket groups. ``v2`` is production.
BAND_LAYOUTS: Dict[str, Tuple[Tuple[int, ...], ...]] = {
    "v2": ((0,), (1, 2), (3, 4), (5, 6)),
    "three": ((0,), (1, 2, 3), (4, 5, 6)),
    "per_bucket": ((0,), (1,), (2,), (3,), (4,), (5, 6)),
}
#: What production ran before this test (``REFERENCE_POOL_V2_SIZE_BANDS`` was
#: the four-band ``COUNT_SIZE_BANDS``). The test chose the three-band layout,
#: which production uses since Dec 2026.
PRODUCTION = ("v2", 0.75)
SEED = 20261204


def candidates() -> Dict[str, cb.CandidateFn]:
    """The 12-month record, the reference pool, the unbanded count reference
    and one banded count reference per layout."""
    from pythia.tools import base_rate_spd as brs

    out = dict(cb.standard_candidates())
    out.pop("level_transition", None)
    out["count_bootstrap"] = lambda con, iso, w, k: brs.count_bootstrap_spds(con, iso, w, cb.HORIZONS, k)[0]

    def banded(layout):
        def fn(con, iso, w, k):
            return brs.count_bootstrap_banded_spds(con, iso, w, cb.HORIZONS, k, bands=layout)[0]
        return fn

    for name, layout in BAND_LAYOUTS.items():
        out[f"banded_{name}"] = banded(layout)
    return out


def pools() -> Dict[str, Tuple[str, str, float]]:
    out: Dict[str, Tuple[str, str, float]] = {}
    for base in ["count_bootstrap"] + [f"banded_{n}" for n in BAND_LAYOUTS]:
        for w in WEIGHTS:
            out[pool_name(base, w)] = ("conflictology12", base, w)
    return out


def pool_name(base: str, w: float) -> str:
    return f"pool_c12_{w:g}+{base}"


def _tagger(con):
    from pythia.tools.conflict_breaks import classify, level_bucket
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    cache: Dict[Any, Optional[int]] = {}

    def tag(iso: str, month: str, h: int, y: float, vecs: Dict[str, Any]) -> Dict[str, Any]:
        v = (vecs.get(cb.REFERENCE) or {}).get(1)
        known = date(int(month[:4]), int(month[5:7]), cb.FORECAST_DAY)
        lb = level_bucket(con, iso, cb._ym_add(month, 1), known, cache)
        cls = classify(lb, _bucket_index_for_value(y, "FATALITIES"))
        return {"active": bool(v) and float(v[0]) < 0.5, "target": cb._ym_add(month, h),
                "cls": cls}

    return tag


def _restrict(store: cb.Store, lo: Optional[str], hi: Optional[str]) -> cb.Store:
    out = cb.Store()
    for name, rows in store.rows.items():
        out.rows[name] = [r for r in rows if (lo is None or r["target"] >= lo)
                          and (hi is None or r["target"] <= hi)]
    return out


def choose_frozen(train_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Batch 2's choice: lowest mean RPS (all horizons, all countries) among
    pools that beat the reference pool with the interval clear of zero; the
    lowest of all when none does."""
    cand = [r for r in train_rows if r["subset"] == "all" and r["horizon"] == "all"
            and r["score_type"] == "rps" and str(r["candidate"]).startswith("pool_c12_")
            and r.get("status") == "ok"]
    clear = [r for r in cand if r.get("diff_hi") is not None and r["diff_hi"] < 0]
    pick = min(clear or cand, key=lambda r: r["mean"])
    name = str(pick["candidate"])
    w = float(name.split("_")[2].split("+")[0])
    base = name.split("+", 1)[1]
    layout = base[len("banded_"):] if base.startswith("banded_") else None
    return {"candidate": name, "weight": w, "base": base, "bands": layout,
            "bands_value": [list(b) for b in BAND_LAYOUTS[layout]] if layout else None,
            "train_mean_rps": pick["mean"], "train_diff_vs_ref": pick.get("diff_vs_ref"),
            "train_diff_lo": pick.get("diff_lo"), "train_diff_hi": pick.get("diff_hi"),
            "clear_of_zero": bool(clear), "matches_production": (layout, w) == PRODUCTION}


def _ci(diffs: Sequence[float], groups: Sequence[str], draws: int = 2000,
        seed: int = SEED) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not diffs:
        return None, None, None
    d = np.array(diffs, dtype=float)
    lo, hi = cb._cluster_ci(d, np.array(groups), np.random.default_rng(seed), draws)
    return float(d.mean()), lo, hi


def paired(store: cb.Store, cand: str, where=None) -> Dict[str, Any]:
    ref = {(r["iso3"], r["month"], r["h"]): r for r in store.rows.get(cb.REFERENCE, [])}
    pairs = [(r["rps"] - ref[k]["rps"], r["iso3"])
             for r in store.rows.get(cand, [])
             if (where is None or where(r))
             for k in [(r["iso3"], r["month"], r["h"])] if k in ref]
    mean, lo, hi = _ci([p for p, _ in pairs], [g for _, g in pairs])
    return {"mean_diff": mean, "lo90": lo, "hi90": hi, "n": len(pairs),
            "n_countries": len({g for _, g in pairs})}


def production_questions(con, frozen: Dict[str, Any]) -> Dict[str, Any]:
    """The frozen v2 against the reference pool on resolved production
    ACE/FATALITIES questions (forecast of record, scored class, exact outcomes),
    at each question's own forecast date. Intervals resample questions."""
    from pythia.tools import base_rate_spd as brs
    from pythia.tools.anchored_pool import _forecast_dates
    from pythia.tools.forecast_of_record import record_runs
    from pythia.tools.scoring_class import exact_outcome_clause, scored_only_clause

    qs = con.execute(
        "SELECT question_id, upper(iso3), CAST(window_start_date AS VARCHAR) FROM questions "
        "WHERE upper(hazard_code)='ACE' AND upper(metric)='FATALITIES' AND NOT COALESCE(is_test, FALSE)"
    ).fetchall()
    runs = record_runs(con)
    dates = _forecast_dates(con, [(str(runs.get(q)), q) for q, _, _ in qs if runs.get(q)])
    res = con.execute(
        f"SELECT question_id, horizon_m, value FROM resolutions r WHERE value IS NOT NULL"
        f"{scored_only_clause(con, 'r')}{exact_outcome_clause(con, 'r')}").fetchall()
    out_by: Dict[Tuple[str, int], float] = {(str(q), int(h)): float(v) for q, h, v in res}
    diffs: List[float] = []
    groups: List[str] = []
    cls_d: Dict[str, List[Tuple[float, str]]] = {"break": [], "stay": []}
    from pythia.tools.conflict_breaks import classify, level_bucket

    layout = BAND_LAYOUTS.get(frozen.get("bands") or "v2")
    for qid, iso, window in qs:
        fdate = dates.get((str(runs.get(qid)), qid))
        if fdate is None:
            continue
        hs = [h for h in cb.HORIZONS if (qid, h) in out_by]
        if not hs:
            continue
        w7 = str(window)[:7]
        ref, _s, _d = brs.reference_pool_spds(con, iso, w7, cb.HORIZONS, fdate)
        c12, _s, _d = brs.conflictology_spds(con, iso, w7, cb.HORIZONS, fdate)
        if frozen.get("bands"):
            cnt, _s, _d = brs.count_bootstrap_banded_spds(con, iso, w7, cb.HORIZONS, fdate, bands=layout)
        else:
            cnt, _s, _d = brs.count_bootstrap_spds(con, iso, w7, cb.HORIZONS, fdate)
        lb = level_bucket(con, iso, w7, fdate)
        for h in hs:
            j = brs._bucket_index_for_value(out_by[(qid, h)], "FATALITIES")
            if j is None or not ref.get(h) or not c12.get(h):
                continue
            v2 = (brs.pool_vectors(c12[h], cnt[h], frozen["weight"])
                  if cnt.get(h) and len(cnt[h]) == len(c12[h]) else list(c12[h]))
            d = cb.score_vector(v2, j)["rps"] - cb.score_vector(ref[h], j)["rps"]
            diffs.append(d)
            groups.append(qid)
            c = classify(lb, j)
            if c in cls_d:
                cls_d[c].append((d, qid))
    m, lo, hi = _ci(diffs, groups)
    out = {"all": {"mean_diff": m, "lo90": lo, "hi90": hi, "n": len(diffs),
                   "n_questions": len(set(groups))}}
    for c, pairs in cls_d.items():
        m, lo, hi = _ci([p for p, _ in pairs], [g for _, g in pairs])
        out[c] = {"mean_diff": m, "lo90": lo, "hi90": hi, "n": len(pairs),
                  "n_questions": len({g for _, g in pairs})}
    return out


def verdict(active: Dict[str, Any], breaks: Dict[str, Any]) -> str:
    beats_active = active.get("hi90") is not None and active["hi90"] < 0
    loses_breaks = breaks.get("lo90") is not None and breaks["lo90"] > 0
    return "v2 passes" if beats_active and not loses_breaks else "v2 does not pass"


def run(con, *, test_end: Optional[str] = None, countries: Optional[Sequence[str]] = None,
        train_start: str = TRAIN_START) -> Dict[str, Any]:
    if test_end is None:
        test_end = str(con.execute("SELECT strftime(MAX(month), '%Y-%m') FROM acled_monthly_fatalities"
                                   ).fetchone()[0])
    train_months = cb.months_between(train_start, cb._ym_add(TRAIN_END, -1))
    test_months = cb.months_between(cb._ym_add(TEST_START, -1), cb._ym_add(test_end, -1))
    tag = _tagger(con)
    cands = candidates()
    store_tr, info_tr = cb.backtest(con, train_months, cands, pools=pools(), countries=countries, tagger=tag)
    train = _restrict(store_tr, None, TRAIN_END)
    train_rows = cb.summarise(train)
    frozen = choose_frozen(train_rows)
    # The test needs only the frozen pool and the reference.
    test_cands = {k: v for k, v in cands.items() if k in ("conflictology12", cb.REFERENCE, frozen["base"])}
    if frozen["base"] != "banded_v2":
        test_cands["banded_v2"] = cands["banded_v2"]
    test_pools = {frozen["candidate"]: pools()[frozen["candidate"]],
                  pool_name("banded_v2", 0.75): pools()[pool_name("banded_v2", 0.75)]}
    store_te, info_te = cb.backtest(con, test_months, test_cands, pools=test_pools,
                                    countries=countries, tagger=tag)
    test = _restrict(store_te, TEST_START, test_end)
    prod_name = pool_name("banded_v2", 0.75)
    report: Dict[str, Any] = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train": {"forecast_months": [train_months[0], train_months[-1]], "outcomes_to": TRAIN_END,
                  **info_tr},
        "test": {"forecast_months": [test_months[0], test_months[-1]],
                 "outcomes": [TEST_START, test_end], **info_te},
        "frozen": frozen,
        "train_table": [r for r in train_rows if r["horizon"] == "all" and r["score_type"] == "rps"],
    }
    splits = {"all": None, "active": lambda r: r.get("active"),
              "break": lambda r: r.get("cls") == "break", "stay": lambda r: r.get("cls") == "stay"}
    report["test_frozen"] = {k: paired(test, frozen["candidate"], f) for k, f in splits.items()}
    report["test_production_v2"] = {k: paired(test, prod_name, f) for k, f in splits.items()}
    report["mean_rps_test"] = {
        name: float(np.mean([r["rps"] for r in test.rows.get(name, [])]))
        for name in (cb.REFERENCE, frozen["candidate"], prod_name) if test.rows.get(name)}
    try:
        report["production_questions"] = production_questions(con, frozen)
    except Exception as exc:  # noqa: BLE001
        report["production_questions"] = {"error": str(exc)}
    report["verdict"] = verdict(report["test_frozen"]["active"], report["test_frozen"]["break"])
    return report


def render(report: Dict[str, Any]) -> str:
    def f(x, nd=4):
        return "n/a" if x is None else f"{x:+.{nd}f}"

    fz = report["frozen"]
    lines = ["# ref_pool_v2 out of sample (Part E)", "",
             f"**Verdict: {report['verdict']}.**", "",
             f"Settings chosen on outcomes to {TRAIN_END}: `{fz['candidate']}` (weight "
             f"{fz['weight']:g} on the 12-month record, bands `{fz['bands']}`); "
             f"{'the same as' if fz['matches_production'] else 'different from'} production (v2, 0.75).",
             "", "| Test set | frozen minus ref pool (RPS) | 90% interval | pairs | countries |",
             "|---|---|---|---|---|"]
    for k, r in report["test_frozen"].items():
        lines.append(f"| {k} | {f(r['mean_diff'])} | [{f(r['lo90'])}, {f(r['hi90'])}] | {r['n']} | "
                     f"{r['n_countries']} |")
    pq = report.get("production_questions") or {}
    if "all" in pq:
        lines += ["", "Resolved production questions (intervals resample questions):", "",
                  "| Split | frozen minus ref pool | 90% interval | pairs | questions |", "|---|---|---|---|---|"]
        for k in ("all", "break", "stay"):
            r = pq.get(k) or {}
            lines.append(f"| {k} | {f(r.get('mean_diff'))} | [{f(r.get('lo90'))}, {f(r.get('hi90'))}] | "
                         f"{r.get('n')} | {r.get('n_questions')} |")
    lines += ["", "Training table (all horizons, RPS, paired against the reference pool):", "",
              "| Candidate | mean | diff | 90% interval | n |", "|---|---|---|---|---|"]
    for r in sorted(report["train_table"], key=lambda r: r.get("mean") or 9):
        lines.append(f"| {r['candidate']} | {r.get('mean', 0):.4f} | {f(r.get('diff_vs_ref'))} | "
                     f"[{f(r.get('diff_lo'))}, {f(r.get('diff_hi'))}] | {r['n']} |")
    return "\n".join(lines) + "\n"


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
    report = run(con, countries=countries)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ref_pool_v2_oos.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    md = render(report)
    (out / "ref_pool_v2_oos.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
