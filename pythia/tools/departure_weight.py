# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""A member weight that depends on the forecast, tested on stored rows
(prompt 10b Part D, Dec 2026). No model is called.

The 7 Dec 2026 hindcast suggested the model's value lies in the months it
MOVES: on Track 2 the control beat ``ref_pool`` on break months, -0.0351
[-0.0675, -0.0009] on 17 pairs, while every new lane lost to the control there
and gained on stays. A fixed blend weight cannot use a skill that shows only
when the model departs from the pool. Three rules for the member's weight
``w`` in ``w x member + (1 - w) x ref_pool_v2``, each fitted LEAVE ONE TARGET
MONTH OUT (the month scored is never in the fit):

* ``fixed``: one weight, the best on a 0.05 grid;
* ``departure``: ``w = logistic(a + b x departure)``, two parameters on a grid,
  where departure is the total variation distance between the member's
  distribution and ``ref_pool_v2`` for that month;
* ``backed``: the same, with the departure counted only where the member
  backed its update with an item dated after the last complete ACLED month
  (group B of the dating pass; ``lane_check`` on the stored hindcast row,
  only the dated lanes carry it). An unbacked departure counts as zero.

Each rule is reported against ``ref_pool_v2`` and against the fixed blend, on
all months, breaks and stays (``conflict_breaks``), per track, with 90%
intervals resampling questions. Below :data:`MIN_BREAK_PAIRS` (30) break pairs
a result is not called, and the report says how many more are needed.

The populations are the stored hindcast rows (``hindcast_forecasts``, one row
set per variant) and the live forecasts with resolved outcomes
(``anchored_pool.load_samples``: Track 2's ``track2_flash``, Track 1's member
mean).

CLI::

    python -m pythia.tools.departure_weight --db PATH --out-dir DIR [--rows-csv CSV ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

MIN_BREAK_PAIRS = 30
FIXED_GRID = [round(i * 0.05, 2) for i in range(21)]
A_GRID = [round(-6.0 + 0.5 * i, 2) for i in range(19)]      # -6 .. 3
B_GRID = [round(2.0 * i, 1) for i in range(21)]            # 0 .. 40
RULES = ("fixed", "departure", "backed")
REPORT_MD = "departure_weight.md"
REPORT_JSON = "departure_weight.json"


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def tv_distance(p: Sequence[float], q: Sequence[float]) -> float:
    """Total variation distance (half the L1 distance), 0..1."""
    return 0.5 * sum(abs(float(a) - float(b)) for a, b in zip(p, q))


def expected_bucket(p: Sequence[float]) -> float:
    z = sum(p) or 1.0
    return sum(i * float(x) for i, x in enumerate(p)) / z


def _mix(p: Sequence[float], r: Sequence[float], w: float) -> List[float]:
    from pythia.tools.anchored_pool import mix

    return mix(p, r, w)


def _rps(p: Sequence[float], j: int) -> float:
    from pythia.tools.anchored_pool import rps

    return rps(p, j)


# ---------------------------------------------------------------------------
# The rules (pure)
# ---------------------------------------------------------------------------

def _weight(rule: str, params: Tuple[float, ...], pair: Mapping[str, Any]) -> float:
    if rule == "fixed":
        return params[0]
    dep = float(pair["departure"])
    if rule == "backed" and not pair.get("backed"):
        dep = 0.0
    return _sigmoid(params[0] + params[1] * dep)


def _candidates(rule: str) -> List[Tuple[float, ...]]:
    if rule == "fixed":
        return [(w,) for w in FIXED_GRID]
    return [(a, b) for a in A_GRID for b in B_GRID]


def fit(rule: str, pairs: Sequence[Mapping[str, Any]]) -> Tuple[float, ...]:
    """The parameters with the lowest mean RPS on ``pairs`` (ties: the first
    in grid order, i.e. the smallest weight / slope)."""
    best, best_v = _candidates(rule)[0], None
    for c in _candidates(rule):
        v = sum(_rps(_mix(p["p"], p["ref"], _weight(rule, c, p)), p["j"]) for p in pairs) / len(pairs)
        if best_v is None or v < best_v - 1e-12:
            best, best_v = c, v
    return best


def loo_scores(rule: str, pairs: Sequence[Mapping[str, Any]]) -> Tuple[List[Optional[float]], List[Tuple]]:
    """RPS of the rule on each pair, its parameters fitted on the OTHER target
    months; None where no other month exists."""
    out: List[Optional[float]] = [None] * len(pairs)
    params_used: List[Tuple] = []
    months = sorted({p["target_ym"] for p in pairs})
    for m in months:
        train = [p for p in pairs if p["target_ym"] != m]
        if not train:
            continue
        c = fit(rule, train)
        params_used.append((m, c))
        for i, p in enumerate(pairs):
            if p["target_ym"] == m:
                out[i] = _rps(_mix(p["p"], p["ref"], _weight(rule, c, p)), p["j"])
    return out, params_used


def evaluate(pairs: Sequence[Mapping[str, Any]], ci: Optional[Callable] = None) -> Dict[str, Any]:
    """Every rule against ref_pool_v2 and against the fixed blend, all / breaks
    / stays, with the break-pair count and the verdict rule applied."""
    from pythia.tools import conflict_breaks as cb

    if ci is None:
        from scripts.ai_bundle.error_attribution import _cluster_mean_ci

        ci = lambda by_q: _cluster_mean_ci(by_q, n_boot=2000)  # noqa: E731
    n_breaks = sum(1 for p in pairs if p.get("cls") == cb.BREAK)
    n_backed = sum(1 for p in pairs if p.get("backed"))
    has_backing = any(p.get("backed") is not None for p in pairs)
    scored = {r: loo_scores(r, pairs) for r in RULES if r != "backed" or has_backing}
    out: Dict[str, Any] = {"n_pairs": len(pairs), "n_questions": len({p["qid"] for p in pairs}),
                           "n_breaks": n_breaks, "n_months": len({p["target_ym"] for p in pairs}),
                           "n_backed": n_backed if has_backing else None,
                           "called": n_breaks >= MIN_BREAK_PAIRS,
                           "more_break_pairs_needed": max(0, MIN_BREAK_PAIRS - n_breaks),
                           "mean_departure": (sum(p["departure"] for p in pairs) / len(pairs)) if pairs else None,
                           "rules": {}}
    fixed = scored.get("fixed", ([], []))[0]
    for rule, (rps_rule, params) in scored.items():
        vs_ref: Dict[str, list] = defaultdict(list)
        vs_fix: Dict[str, list] = defaultdict(list)
        for i, p in enumerate(pairs):
            if rps_rule[i] is None:
                continue
            r_ref = _rps(p["ref"], p["j"])
            vs_ref[p["qid"]].append((rps_rule[i] - r_ref, p.get("cls")))
            if fixed and fixed[i] is not None and rule != "fixed":
                vs_fix[p["qid"]].append((rps_rule[i] - fixed[i], p.get("cls")))
        out["rules"][rule] = {
            "vs_ref_pool_v2": cb.split_paired(vs_ref, ci=ci),
            "vs_fixed": cb.split_paired(vs_fix, ci=ci) if vs_fix else None,
            "params_by_month": [{"month": m, "params": list(c)} for m, c in params],
        }
    return out


# ---------------------------------------------------------------------------
# Populations
# ---------------------------------------------------------------------------

def _lane_checks(con) -> Dict[Tuple[str, int, str, str, str], Optional[bool]]:
    """{(qid, h, model, variant, source_run): backed} from ``applied_json``'s
    ``lane_check``: True where an update cited a group B item, False where the
    lane recorded its citations and none was B, absent where it recorded none."""
    from pythia.tools.hindcast import TABLE

    out: Dict[Tuple[str, int, str, str, str], Optional[bool]] = {}
    try:
        rows = con.execute(
            f"SELECT question_id, horizon_m, model_id, variant, source_run_id, applied_json FROM {TABLE} "
            "WHERE eligible AND probs_json IS NOT NULL").fetchall()
    except Exception:  # noqa: BLE001
        return out
    for qid, h, model, variant, run, aj in rows:
        try:
            chk = (json.loads(aj or "{}") or {}).get("lane_check")
        except ValueError:
            chk = None
        if not isinstance(chk, dict) or chk.get("groups") is None:
            continue
        out[(str(qid), int(h), str(model), str(variant), str(run))] = "B" in list(chk.get("groups") or [])
    return out


def hindcast_pairs(con, refs=None) -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    """{(variant, model, track): [pair]} from ``hindcast_forecasts`` (track 1,
    2 and 'all'). A pair needs the variant, the outcome and ``ref_pool_v2``."""
    from pythia.tools import conflict_breaks as cb
    from pythia.tools import hindcast_rescore as hr

    refs = refs or hr._Refs(con)
    checks = _lane_checks(con)
    out: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for c in hr.load_cells(con).values():
        if c["fdate"] is None:
            continue
        r2 = refs.pools(c["iso3"], c["window"], c["fdate"])["ref_pool_v2"].get(c["h"])
        if not r2:
            continue
        cls = cb.classify(refs.level_bucket(c["iso3"], c["window"], c["fdate"]), c["j"])
        for variant, p in c["p"].items():
            if len(p) != len(r2):
                continue
            pair = {"qid": c["qid"], "h": c["h"], "j": c["j"], "p": p, "ref": r2, "cls": cls,
                    "target_ym": hr._ym_add(c["window"], c["h"] - 1),
                    "departure": tv_distance(p, r2), "shift": expected_bucket(p) - expected_bucket(r2),
                    "backed": checks.get((c["qid"], c["h"], c["model"], variant, c["run"]))}
            for tk in (str(c["track"]), "all"):
                out[(variant, c["model"], tk)].append(pair)
    return dict(out)


def live_pairs(con) -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    """{('live', member, track): [pair]}: the forecast of record of every
    resolved ACE/FATALITIES question, partial-input runs included (the fit's
    own rule), against ``ref_pool_v2`` at the forecast date."""
    from pythia.tools import anchored_pool as ap
    from pythia.tools import conflict_breaks as cb

    out: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    cache: Dict = {}
    for track, member in ((2, "track2_flash"), (1, "member_mean")):
        try:
            samples = ap.load_samples(con, track, pool="v2", include_partial=True)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("[departure-weight] live track %s unreadable: %s", track, exc)
            continue
        pairs = []
        for s in samples:
            iso3, window = s.extra.get("iso3"), s.extra.get("window")
            cls = cb.classify(cb.level_bucket(con, iso3, window, s.forecast_date, cache), s.outcome)
            pairs.append({"qid": s.question_id, "h": s.horizon, "j": s.outcome, "p": list(s.member),
                          "ref": list(s.ref), "cls": cls, "target_ym": s.target_ym,
                          "departure": tv_distance(s.member, s.ref),
                          "shift": expected_bucket(s.member) - expected_bucket(s.ref), "backed": None})
        out[("live", member, str(track))] = pairs
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(s: Optional[Mapping[str, Any]]) -> str:
    if not s or s.get("mean") is None:
        return f"n={int((s or {}).get('n_pairs') or 0)}"
    if s.get("lo90") is None:
        return f"{s['mean']:+.4f} (n={s['n_pairs']})"
    return f"{s['mean']:+.4f} [{s['lo90']:+.4f}, {s['hi90']:+.4f}] (n={s['n_pairs']})"


def render(results: Mapping[Tuple[str, str, str], Mapping[str, Any]]) -> str:
    lines = ["# A member weight that depends on the forecast (prompt 10b Part D)", "",
             "Mean RPS of `w x member + (1 - w) x ref_pool_v2` minus `ref_pool_v2` alone, and minus the "
             "fixed blend, paired, 90% intervals resampling questions; negative means the rule is better. "
             "Every rule is fitted leave one target month out. `departure`: w = logistic(a + b x TV "
             "distance from ref_pool_v2); `backed`: the departure counts only where the update cited an item "
             "dated after the last complete ACLED month (only the dated lanes record this). "
             f"A population with fewer than {MIN_BREAK_PAIRS} break pairs is reported and not called.", ""]
    for key in sorted(results, key=lambda k: (k[0] != "live", k[0], k[1], k[2])):
        res = results[key]
        who, model, track = key
        label = f"live {model}" if who == "live" else f"hindcast {who} on {model}"
        call = ("called" if res["called"] else
                f"not called: {res['n_breaks']} break pairs, {res['more_break_pairs_needed']} more needed")
        lines += [f"## {label}, track {track} ({call})", "",
                  f"{res['n_pairs']} pairs, {res['n_questions']} questions, {res['n_months']} target months; "
                  f"mean departure (TV) {res['mean_departure']:.3f}"
                  + (f"; {res['n_backed']} pairs backed by a dated item" if res.get("n_backed") is not None else "")
                  + ".", "",
                  "| rule | minus ref_pool_v2: all | breaks | stays | minus fixed blend: all | breaks | stays |",
                  "|---|---|---|---|---|---|---|"]
        for rule in RULES:
            rr = res["rules"].get(rule)
            if not rr:
                lines.append(f"| {rule} | not testable: no row records which evidence its updates cited | | | | | |")
                continue
            a, f = rr["vs_ref_pool_v2"], rr.get("vs_fixed") or {}
            lines.append(f"| {rule} | {_fmt(a.get('all'))} | {_fmt(a.get('break'))} | {_fmt(a.get('stay'))} | "
                         f"{_fmt(f.get('all')) if f else ''} | {_fmt(f.get('break')) if f else ''} | "
                         f"{_fmt(f.get('stay')) if f else ''} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def run(con, *, variants: Optional[Iterable[str]] = None, include_live: bool = True) -> Dict[Tuple, Dict[str, Any]]:
    pops: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    try:
        hp = hindcast_pairs(con)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[departure-weight] hindcast rows unreadable: %s", exc)
        hp = {}
    keep = set(variants) if variants else None
    for k, v in hp.items():
        if keep is None or k[0] in keep:
            pops[k] = v
    if include_live:
        pops.update(live_pairs(con))
    return {k: evaluate(v) for k, v in pops.items() if v}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rows-csv", action="append", default=[],
                    help="import a hindcast run's hindcast_forecasts.csv first (repeatable)")
    ap.add_argument("--variants", default="control,ace_v2b,ace_dated,ace_count_history,ace_v3",
                    help="hindcast variants to test (comma-separated; 'all' for every one)")
    ap.add_argument("--no-live", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        con = duckdb.connect(args.db, read_only=not args.rows_csv)
        if args.rows_csv:
            from pythia.tools.hindcast_rescore import import_rows

            for path in args.rows_csv:
                LOG.info("[departure-weight] imported %d rows from %s", import_rows(con, path), path)
        variants = None if args.variants.strip() == "all" else [v.strip() for v in args.variants.split(",") if v.strip()]
        res = run(con, variants=variants, include_live=not args.no_live)
        (out / REPORT_JSON).write_text(json.dumps({"|".join(k): v for k, v in res.items()}, indent=1, default=str),
                                       encoding="utf-8")
        text = render(res)
        (out / REPORT_MD).write_text(text, encoding="utf-8")
        print(text)
        con.close()
    except Exception as exc:  # noqa: BLE001
        print(f"::warning title=Departure weight::{type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
