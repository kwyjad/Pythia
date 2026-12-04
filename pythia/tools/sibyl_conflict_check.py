# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Sibyl against the reference pool on conflict deaths (Dec 2026, Part F).

From stored rows only. Every resolved Sibyl ACE/FATALITIES forecast (the
latest evidence-backed ok Sibyl forecast of each production question, scored
class, exact outcomes) is scored with RPS beside, on the same (question,
horizon):

* ``ref_pool``    the reference pool at the forecast run's own date;
* ``ref_pool_v2`` the second reference pool, the same way;
* ``anchored``    the anchored primary of the same forecast run where one is
  stored (``ensemble_anchored_v2`` / ``track2_anchored_v2``, else their
  ``_backfill`` copies, else v1);
* ``blend``       a 50/50 linear pool of Sibyl and the reference pool.

Paired differences (Sibyl minus each, and the blend minus the reference
pool) over all months and break months only (``pythia.tools.conflict_breaks``)
with question-resampling 90% intervals, the cost per question, and a proposal
line for the register. Read-only.

CLI: ``python -m pythia.tools.sibyl_conflict_check --db <duckdb> --out-dir <dir>``.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HORIZONS = (1, 2, 3, 4, 5, 6)
#: The published anchored aggregate first (v2 since 13 December 2026), then
#: its backfill, then v1 and its backfill for runs that only carry those.
ANCHORED_NAMES = ("ensemble_anchored_v2", "track2_anchored_v2", "ensemble_anchored_v2_backfill",
                  "track2_anchored_v2_backfill", "ensemble_anchored_v1", "track2_anchored_v1",
                  "ensemble_anchored_v1_backfill", "track2_anchored_v1_backfill")
SEED = 20261204
MIN_PAIRS = 10


def _ci(diffs: Dict[str, List[float]], draws: int = 2000) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    qs = sorted(diffs)
    if not qs:
        return None, None, None
    sums = np.array([sum(diffs[q]) for q in qs])
    cnts = np.array([len(diffs[q]) for q in qs], dtype=float)
    mean = float(sums.sum() / cnts.sum())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(qs), size=(draws, len(qs)))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, (0.05, 0.95))
    return mean, float(lo), float(hi)


def _vec(rows: Sequence[Tuple[int, int, float]], k: int) -> Dict[int, List[float]]:
    out: Dict[int, List[float]] = {}
    for h, b, p in rows:
        if 1 <= int(b) <= k:
            out.setdefault(int(h), [0.0] * k)[int(b) - 1] = float(p or 0.0)
    return {h: v for h, v in out.items() if sum(v) > 0}


def run(con) -> Dict[str, Any]:
    from pythia.buckets import n_buckets_for
    from pythia.tools import base_rate_spd as brs
    from pythia.tools.anchored_pool import mix, rps
    from pythia.tools.conflict_breaks import classify, level_bucket
    from pythia.tools.scoring_class import exact_outcome_clause, scored_only_clause

    k = n_buckets_for("FATALITIES")
    rows = con.execute(
        """
        SELECT sf.question_id, sf.run_id, upper(q.iso3), CAST(q.window_start_date AS VARCHAR), q.track,
               sf.cost_usd, sf.created_at
        FROM sibyl_forecasts sf JOIN questions q ON q.question_id = sf.question_id
        WHERE upper(q.hazard_code) = 'ACE' AND upper(q.metric) = 'FATALITIES'
          AND sf.status = 'ok' AND COALESCE(sf.evidence_ok, TRUE)
          AND NOT COALESCE(sf.is_test, FALSE) AND NOT COALESCE(q.is_test, FALSE)
        QUALIFY ROW_NUMBER() OVER (PARTITION BY sf.question_id ORDER BY sf.created_at DESC) = 1
        """).fetchall()
    res = con.execute(
        f"SELECT question_id, horizon_m, value FROM resolutions r WHERE value IS NOT NULL"
        f"{scored_only_clause(con, 'r')}{exact_outcome_clause(con, 'r')}").fetchall()
    outcome = {(str(q), int(h)): float(v) for q, h, v in res}
    # The forecast run's own date (the reference pools read the record as it
    # stood then).
    fdates = {(str(r), str(q)): (t.date() if isinstance(t, datetime) else t) for r, q, t in con.execute(
        "SELECT run_id, question_id, MIN(created_at) FROM forecasts_ensemble GROUP BY 1, 2").fetchall()}
    names = ("sibyl", "ref_pool", "ref_pool_v2", "anchored", "blend")
    diffs: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    means: Dict[str, List[float]] = {n: [] for n in names}
    costs: List[float] = []
    n_q = 0
    for qid, run, iso, window, track, cost, created in rows:
        hs = [h for h in HORIZONS if (str(qid), h) in outcome]
        if not hs:
            continue
        fr = con.execute(
            "SELECT model_name, month_index, bucket_index, probability FROM forecasts_raw "
            f"WHERE run_id = ? AND question_id = ? AND model_name IN ('sibyl', "
            f"{', '.join(repr(n) for n in ANCHORED_NAMES)})",
            [run, qid]).fetchall()
        by_model: Dict[str, List[Tuple[int, int, float]]] = {}
        for m, h, b, p in fr:
            by_model.setdefault(str(m), []).append((h, b, p))
        sib = _vec(by_model.get("sibyl", []), k)
        if not sib:
            continue
        anch_name = next((n for n in ANCHORED_NAMES if n in by_model), None)
        anch = _vec(by_model.get(anch_name, []), k) if anch_name else {}
        known = fdates.get((str(run), str(qid))) or (created.date() if isinstance(created, datetime) else created)
        w7 = str(window)[:7]
        ref, _s, _d = brs.reference_pool_spds(con, iso, w7, HORIZONS, known)
        ref2, _s, _d = brs.reference_pool_v2_spds(con, iso, w7, HORIZONS, known)
        lb = level_bucket(con, iso, w7, known)
        used = False
        for h in hs:
            j = brs._bucket_index_for_value(outcome[(str(qid), h)], "FATALITIES")
            if j is None or h not in sib or not ref.get(h):
                continue
            sc = {"sibyl": rps(sib[h], j), "ref_pool": rps(ref[h], j),
                  "blend": rps(mix(sib[h], ref[h], 0.5), j)}
            if ref2.get(h):
                sc["ref_pool_v2"] = rps(ref2[h], j)
            if anch.get(h):
                sc["anchored"] = rps(anch[h], j)
            cls = classify(lb, j)
            for n, v in sc.items():
                means[n].append(v)
            pairs = [("sibyl", b) for b in ("ref_pool", "ref_pool_v2", "anchored")] + [("blend", "ref_pool")]
            for a, b in pairs:
                if a in sc and b in sc:
                    key = f"{a} minus {b}"
                    for split in ("all", cls or "unknown"):
                        diffs.setdefault(key, {}).setdefault(split, {}).setdefault(str(qid), []).append(
                            sc[a] - sc[b])
            used = True
        if used:
            n_q += 1
            if cost is not None:
                costs.append(float(cost))
    table = []
    for key, splits in diffs.items():
        for split in ("all", "break"):
            d = splits.get(split) or {}
            m, lo, hi = _ci(d)
            n = sum(len(v) for v in d.values())
            verdict = ("too few" if n < MIN_PAIRS else "first worse" if lo is not None and lo > 0
                       else "first better" if hi is not None and hi < 0 else "no clear difference")
            table.append({"comparison": key, "split": split, "mean_diff": m, "lo90": lo, "hi90": hi,
                          "n_pairs": n, "n_questions": len(d), "verdict": verdict})
    report = {"n_questions": n_q, "mean_rps": {n: (float(np.mean(v)) if v else None) for n, v in means.items()},
              "n_pairs": {n: len(v) for n, v in means.items()}, "table": table,
              "cost_per_question_usd": (float(np.mean(costs)) if costs else None)}
    vs_ref = next((r for r in table if r["comparison"] == "sibyl minus ref_pool" and r["split"] == "all"), None)
    if vs_ref and vs_ref["verdict"] == "first worse":
        report["proposal"] = ("Sibyl is entirely worse than the reference pool on conflict: cut Sibyl's "
                              "conflict slots to the minimum floor and move them to drought.")
    elif vs_ref and vs_ref["n_questions"] < 20:
        report["proposal"] = (f"Level so far on {vs_ref['n_questions']} questions, too few to decide: keep the "
                              "present mix; consider blending Sibyl into the published conflict figure once "
                              "20 questions have resolved.")
    elif vs_ref and vs_ref["verdict"] in ("first better", "no clear difference"):
        report["proposal"] = ("Sibyl is level with or better than the reference pool on conflict: keep the "
                              "present mix and consider blending Sibyl into the published conflict figure.")
    else:
        report["proposal"] = "Too few resolved pairs to propose a change."
    return report


def render(report: Dict[str, Any]) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:+.4f}"

    lines = ["# Sibyl against the reference pool on conflict deaths (Part F)", "",
             f"{report['n_questions']} resolved Sibyl ACE/FATALITIES questions; Sibyl's cost "
             f"${report['cost_per_question_usd'] or 0:.2f} a question.", "",
             "| Forecast | mean RPS | pairs |", "|---|---|---|"]
    for n, v in report["mean_rps"].items():
        lines.append(f"| {n} | {'n/a' if v is None else f'{v:.4f}'} | {report['n_pairs'][n]} |")
    lines += ["", "| Comparison | months | difference | 90% interval | pairs | questions | verdict |",
              "|---|---|---|---|---|---|---|"]
    for r in report["table"]:
        lines.append(f"| {r['comparison']} | {r['split']} | {f(r['mean_diff'])} | [{f(r['lo90'])}, "
                     f"{f(r['hi90'])}] | {r['n_pairs']} | {r['n_questions']} | {r['verdict']} |")
    lines += ["", f"Proposal (register, not a change): {report['proposal']}"]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    import duckdb

    con = duckdb.connect(args.db, read_only=True)
    report = run(con)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sibyl_conflict_check.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    md = render(report)
    (out / "sibyl_conflict_check.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
