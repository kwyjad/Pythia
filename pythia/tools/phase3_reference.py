# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""A reference for drought Phase 3+ people (Dec 2026, prompt 11 Part E).

``__ext_phase3_proj``: for a question whose window opens in month W
(forecast on the 13th of W-1), each target month T = W..W+5 gets

* the latest FEWS NET or IPC Most Likely projection for T known on the
  forecast date, placed in its bucket; or, where no projection covers T,
* the latest Current Situation figure (persistence),

with its probability spread over the neighbouring buckets by the historical
error of such forecasts: the share of resolved months whose realised bucket
sat k buckets from the forecast's, fitted separately for projections and for
persistence (by gap in months, 1-3, 4-6, 7+), with a Jeffreys half-count
per offset and a floor.

**When a projection counts as known.** ``facts_resolved`` stores a
projection with ``publication_date`` set to the end of the month it
projects (a period end, not a publication), and ``created_at`` is the day
Fred ingested the history (July 2026 for every earlier row). Neither says
when FEWS NET published it. A projection for month T is therefore ASSUMED
known from the first day of T - ``PROJECTION_LEAD_MONTHS`` (3): FEWS NET's
Most Likely scenarios cover the next eight months and are issued three times
a year, so a month three ahead is covered by the outlook in force. The same
assumption the prompt 8 stress features make. Optimistic for a month at the
end of an outlook period, pessimistic for one at its start; the report
says so.

The backtest (``backtest``) replays every country-month with a Current
Situation figure at production timing and scores RPS against persistence
(``__ext_persistence``: the last value, 90% on its bucket), the 36-month
history vector (climatology) and Sibyl's DR reference (half persistence,
half history), on all months and on months whose bucket changed from the
last figure the forecaster could read. Error tables are fitted on targets
to 2023 and scored from 2024 (moved back while the test period holds fewer
than 100 target months). Pure Python; never raises in public functions.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

REF_NAME = "__ext_phase3_proj"
METRIC = "PHASE3PLUS_IN_NEED"
PROJECTION_LEAD_MONTHS = 3
#: Prompt 12 Part E: which rule decides when a projection counts as known.
#: ``published`` (default): the source's own date (``published_at``: FEWS NET
#: ``reporting_date``, IPC ``analysis_date``; for IPC rows written before the
#: column existed, ``publication_date`` holds the analysis date), else the day
#: Fred first stored it where that is after the July 2026 bulk load; only a
#: projection with neither falls back to the lead assumption, and every such
#: use is counted. ``lead``: prompt 11's assumption alone.
KNOWN_RULE_ENV = "PYTHIA_PHASE3_KNOWN_RULE"
BULK_LOAD_END = "2026-07-10"
GAP_BANDS = ((1, 3), (4, 6), (7, 99))
FLOOR = 0.005
PERSISTENCE_SMOOTHING = 0.1
HISTORY_MONTHS = 36
MIN_TEST_MONTHS = 100
FORECAST_DAY = 13


def ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    t = y * 12 + (m - 1) + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def ym_diff(a: str, b: str) -> int:
    return (int(a[:4]) * 12 + int(a[5:7])) - (int(b[:4]) * 12 + int(b[5:7]))


def _k() -> int:
    from pythia.buckets import n_buckets_for

    return int(n_buckets_for(METRIC))


def bucket(value: float) -> Optional[int]:
    """0-based bucket of a Phase 3+ value."""
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    j = _bucket_index_for_value(float(value), METRIC)
    return None if j is None else int(j)


def rps(p: Sequence[float], j: int) -> float:
    k = len(p)
    cum = 0.0
    tot = 0.0
    for i in range(k - 1):
        cum += p[i]
        tot += (cum - (1.0 if j <= i else 0.0)) ** 2
    return tot / (k - 1)


def _floor(vec: Sequence[float]) -> List[float]:
    v = [max(float(x), FLOOR) for x in vec]
    z = sum(v)
    return [x / z for x in v]


def gap_band(gap: int) -> str:
    for lo, hi in GAP_BANDS:
        if lo <= gap <= hi:
            return f"{lo}-{hi}" if hi < 99 else f"{lo}+"
    return "1-3"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_series(con, written_before: Optional[Any] = None
                ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """``(current, projection)``: {iso3: {ym: value}} for FEWS NET first, IPC
    where FEWS NET has no row for the month. ``written_before`` reads only
    rows created earlier (what a forecast on that date could read)."""
    cur: Dict[str, Dict[str, Tuple[int, float]]] = {}
    proj: Dict[str, Dict[str, Tuple[int, float]]] = {}
    w_sql, w_args = "", []
    if written_before is not None:
        w_sql, w_args = " AND (created_at IS NULL OR created_at < ?)", [written_before]
    try:
        rows = con.execute(
            "SELECT upper(iso3), substr(CAST(ym AS VARCHAR), 1, 7), lower(metric), upper(publisher), MAX(value) "
            "FROM facts_resolved WHERE lower(metric) IN ('phase3plus_in_need', 'phase3plus_projection') "
            "AND value IS NOT NULL" + w_sql + " GROUP BY 1, 2, 3, 4", w_args
        ).fetchall()
    except Exception:  # noqa: BLE001
        return {}, {}
    for iso3, ym, metric, pub, v in rows:
        rank = 0 if "FEWS" in str(pub) else 1
        d = cur if metric == "phase3plus_in_need" else proj
        prev = d.setdefault(iso3, {}).get(ym)
        if prev is None or rank < prev[0]:
            d[iso3][ym] = (rank, float(v))
    strip = lambda d: {c: {ym: v for ym, (_r, v) in m.items()} for c, m in d.items()}  # noqa: E731
    return strip(cur), strip(proj)


def known_rule() -> str:
    import os

    v = os.getenv(KNOWN_RULE_ENV, "published").strip().lower()
    return v if v in ("published", "lead") else "published"


def load_known_from(con, written_before: Optional[Any] = None) -> Dict[str, Dict[str, Optional[str]]]:
    """``{iso3: {target ym: YYYY-MM-DD or None}}``: the earliest date a
    projection for the month is known to have existed, by the publisher the
    reference reads (FEWS NET first). None where the database cannot say
    (FEWS NET rows of the July 2026 bulk load). Never raises."""
    out: Dict[str, Dict[str, Tuple[int, Optional[str]]]] = {}
    has_pub = False
    try:
        has_pub = bool(con.execute(
            "SELECT 1 FROM information_schema.columns WHERE table_name = 'facts_resolved' "
            "AND column_name = 'published_at'").fetchone())
    except Exception:  # noqa: BLE001
        pass
    w_sql, w_args = "", []
    if written_before is not None:
        w_sql, w_args = " AND (created_at IS NULL OR created_at < ?)", [written_before]
    pub_col = "TRY_CAST(published_at AS DATE)" if has_pub else "CAST(NULL AS DATE)"
    try:
        rows = con.execute(
            f"""SELECT upper(iso3), substr(CAST(ym AS VARCHAR), 1, 7), upper(publisher),
                       MIN({pub_col}),
                       MIN(CASE WHEN upper(publisher) = 'IPC' THEN TRY_CAST(publication_date AS DATE) END),
                       MIN(created_at)
                FROM facts_resolved WHERE lower(metric) = 'phase3plus_projection' AND value IS NOT NULL{w_sql}
                GROUP BY 1, 2, 3""", w_args).fetchall()
    except Exception:  # noqa: BLE001
        return {}
    for iso3, ym, pub, p_at, ipc_analysis, first in rows:
        rank = 0 if "FEWS" in str(pub) else 1
        known: Optional[str] = None
        if p_at is not None:
            known = str(p_at)[:10]
        elif ipc_analysis is not None:
            known = str(ipc_analysis)[:10]
        elif first is not None and str(first)[:10] >= BULK_LOAD_END:
            known = str(first)[:10]
        prev = out.setdefault(iso3, {}).get(ym)
        if prev is None or rank < prev[0]:
            out[iso3][ym] = (rank, known)
    return {c: {ym: v for ym, (_r, v) in m.items()} for c, m in out.items()}


#: Counts of how each projection use was decided, reset by ``backtest``.
KNOWN_USES: Dict[str, int] = {}


def _known(target: str, forecast_month: str, known_from: Optional[Mapping[str, Optional[str]]],
           in_db_on_date: bool) -> bool:
    if known_rule() == "lead" or known_from is None:
        KNOWN_USES["lead"] = KNOWN_USES.get("lead", 0) + 1
        return projection_known(target, forecast_month)
    k = known_from.get(target)
    if k:
        KNOWN_USES["dated"] = KNOWN_USES.get("dated", 0) + 1
        return k <= f"{forecast_month}-{FORECAST_DAY:02d}"
    if in_db_on_date:
        # Undated, but the row was in the database on the forecast date: known.
        KNOWN_USES["stored"] = KNOWN_USES.get("stored", 0) + 1
        return True
    KNOWN_USES["lead"] = KNOWN_USES.get("lead", 0) + 1
    return projection_known(target, forecast_month)


def _latest_current(cur: Mapping[str, float], level: str) -> Optional[Tuple[str, float]]:
    best = None
    for ym, v in cur.items():
        if ym <= level and (best is None or ym > best[0]):
            best = (ym, v)
    return best


def projection_known(target: str, forecast_month: str) -> bool:
    """A projection for ``target`` is ASSUMED known from the first day of
    target - PROJECTION_LEAD_MONTHS; the forecast is on the 13th of
    ``forecast_month``."""
    return ym_add(target, -PROJECTION_LEAD_MONTHS) <= forecast_month


def point_forecasts(cur: Mapping[str, float], proj: Mapping[str, float], forecast_month: str,
                    targets: Sequence[str], known_from: Optional[Mapping[str, Optional[str]]] = None,
                    in_db_on_date: bool = False) -> Dict[str, Dict[str, Any]]:
    """Per target: the bucket forecast and its kind (projection | persistence)."""
    level = ym_add(forecast_month, -1)
    last = _latest_current(cur, level)
    out: Dict[str, Dict[str, Any]] = {}
    for t in targets:
        if t in proj and _known(t, forecast_month, known_from, in_db_on_date):
            j = bucket(proj[t])
            if j is not None:
                out[t] = {"kind": "projection", "bucket": j, "value": proj[t], "gap": ym_diff(t, forecast_month)}
                continue
        if last is not None:
            j = bucket(last[1])
            if j is not None:
                out[t] = {"kind": "persistence", "bucket": j, "value": last[1], "gap": ym_diff(t, last[0]),
                          "level_ym": last[0]}
    return out


# ---------------------------------------------------------------------------
# Error tables
# ---------------------------------------------------------------------------

def fit_errors(cur: Mapping[str, Mapping[str, float]], proj: Mapping[str, Mapping[str, float]],
               *, target_until: str, forecast_months: Optional[Sequence[str]] = None) -> Dict[str, Dict[int, float]]:
    """``{"projection|<band>" or "persistence|<band>": {offset: share}}`` from
    resolved targets up to ``target_until``."""
    counts: Dict[str, Dict[int, float]] = {}
    for iso3, series in cur.items():
        months = sorted(series)
        if not months:
            continue
        fms = forecast_months or [ym_add(m, 1) for m in months]
        for M in fms:
            if M > target_until:
                continue
            targets = [ym_add(M, h) for h in range(1, 7)]
            pts = point_forecasts(series, proj.get(iso3, {}), M, targets)
            for t, pt in pts.items():
                if t > target_until or t not in series:
                    continue
                jr = bucket(series[t])
                if jr is None:
                    continue
                key = f"{pt['kind']}|{gap_band(int(pt['gap']))}"
                off = jr - int(pt["bucket"])
                counts.setdefault(key, {})
                counts[key][off] = counts[key].get(off, 0.0) + 1.0
    return counts


def spread(j: int, kind: str, gap: int, errors: Mapping[str, Mapping[int, float]], k: int) -> List[float]:
    """Mass over buckets: the error table's offsets around bucket ``j``, with
    a Jeffreys half-count on every offset that keeps the vector inside the
    scale; a kind with no table falls back to persistence's 0.9 / 0.1."""
    table = errors.get(f"{kind}|{gap_band(gap)}") or errors.get(f"{kind}|1-3")
    vec = [0.0] * k
    if not table:
        vec = [PERSISTENCE_SMOOTHING / k] * k
        vec[j] += 1.0 - PERSISTENCE_SMOOTHING
        return _floor(vec)
    for i in range(k):
        vec[i] = float(table.get(i - j, 0.0)) + 0.5
    z = sum(vec)
    return _floor([v / z for v in vec])


# ---------------------------------------------------------------------------
# Live / scoring
# ---------------------------------------------------------------------------

_CACHE: Dict[Tuple[int, Optional[str]], Tuple[Any, Any]] = {}


def reset_cache() -> None:
    _CACHE.clear()


def reference_spds(con, iso3: str, window_ym: str, written_before: Optional[Any] = None) -> Dict[int, List[float]]:
    """``{horizon: vector}`` for a question whose window opens in
    ``window_ym``. Error tables from targets settled before the forecast;
    ``written_before`` reads the database as it stood then. Never raises;
    empty where nothing is known."""
    try:
        key = (id(con), written_before.isoformat() if written_before is not None else None)
        if key not in _CACHE:
            _CACHE[key] = (load_series(con, written_before), load_known_from(con, written_before))
        (cur, proj), known = _CACHE[key]
        M = ym_add(str(window_ym)[:7], -1)
        errors = fit_errors(cur, proj, target_until=ym_add(M, -1))
        k = _k()
        targets = [ym_add(M, h) for h in range(1, 7)]
        pts = point_forecasts(cur.get(iso3.upper(), {}), proj.get(iso3.upper(), {}), M, targets,
                              known_from=known.get(iso3.upper(), {}), in_db_on_date=written_before is not None)
        return {h: spread(int(pts[t]["bucket"]), pts[t]["kind"], int(pts[t]["gap"]), errors, k)
                for h, t in enumerate(targets, start=1) if t in pts}
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[phase3_ref] %s %s: %s", iso3, window_ym, exc)
        return {}


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def _history_vec(series: Mapping[str, float], level: str, k: int) -> Optional[List[float]]:
    vals = [v for ym, v in series.items() if ym <= level and ym_diff(level, ym) < HISTORY_MONTHS]
    if not vals:
        return None
    vec = [0.5] * k
    for v in vals:
        j = bucket(v)
        if j is not None:
            vec[j] += 1.0
    z = sum(vec)
    return _floor([x / z for x in vec])


def _persist_vec(j: int, k: int) -> List[float]:
    vec = [PERSISTENCE_SMOOTHING / k] * k
    vec[j] += 1.0 - PERSISTENCE_SMOOTHING
    return _floor(vec)


def backtest(con) -> Dict[str, Any]:
    """Every country-month with a Current Situation figure, at production
    timing. Never raises."""
    try:
        cur, proj = load_series(con)
        known = load_known_from(con)
        KNOWN_USES.clear()
        k = _k()
        cells: List[Dict[str, Any]] = []
        for iso3, series in cur.items():
            months = sorted(series)
            for t in months:
                jr = bucket(series[t])
                if jr is None:
                    continue
                for h in range(1, 7):
                    M = ym_add(t, -h)
                    level = ym_add(M, -1)
                    last = _latest_current(series, level)
                    if last is None or ym_diff(level, last[0]) > 12:
                        continue
                    jl = bucket(last[1])
                    if jl is None:
                        continue
                    cells.append({"iso3": iso3, "target": t, "h": h, "M": M, "jr": jr, "jl": jl,
                                  "break": jr != jl})
        if not cells:
            return {"error": "no Phase 3+ months"}
        test_from = "2024-01"
        while sum(1 for c in cells if c["target"] >= test_from and c["h"] == 1) < MIN_TEST_MONTHS \
                and test_from > "2021-01":
            test_from = ym_add(test_from, -12)
        fit_until = ym_add(test_from, -1)
        errors = fit_errors(cur, proj, target_until=fit_until)
        test = [c for c in cells if c["target"] >= test_from]
        scores: Dict[str, List[Tuple[str, float, bool]]] = {"phase3_proj": [], "persistence": [],
                                                            "climatology": [], "sibyl_dr_reference": []}
        kinds = {"projection": 0, "persistence": 0}
        for c in test:
            series = cur[c["iso3"]]
            pts = point_forecasts(series, proj.get(c["iso3"], {}), c["M"], [c["target"]],
                                  known_from=known.get(c["iso3"], {}))
            pt = pts.get(c["target"])
            if pt is None:
                continue
            kinds[pt["kind"]] += 1
            v_ref = spread(int(pt["bucket"]), pt["kind"], int(pt["gap"]), errors, k)
            v_per = _persist_vec(c["jl"], k)
            v_cli = _history_vec(series, ym_add(c["M"], -1), k) or v_per
            v_syb = _floor([0.5 * a + 0.5 * b for a, b in zip(v_per, v_cli)])
            for name, vec in (("phase3_proj", v_ref), ("persistence", v_per), ("climatology", v_cli),
                              ("sibyl_dr_reference", v_syb)):
                scores[name].append((c["iso3"], rps(vec, c["jr"]), c["break"]))
        from pythia.tools.event_reference import _country_ci

        out: Dict[str, Any] = {"test_from": test_from, "error_tables_fitted_to": fit_until,
                               "projection_lead_months_assumed": PROJECTION_LEAD_MONTHS,
                               "known_rule": known_rule(),
                               "n_test": len(scores["phase3_proj"]), "point_kinds": kinds,
                               "n_breaks": sum(1 for _c, _v, b in scores["phase3_proj"] if b),
                               "mean_rps": {}, "diff_vs_phase3_proj": {}}
        for name, vals in scores.items():
            out["mean_rps"][name] = {
                "all": (sum(v for _c, v, _b in vals) / len(vals)) if vals else None,
                "breaks": (sum(v for _c, v, b in vals if b) / max(1, sum(1 for _ in vals if _[2]))) if vals else None,
            }
        for name in ("persistence", "climatology", "sibyl_dr_reference"):
            for cls in ("all", "breaks"):
                byc: Dict[str, List[float]] = {}
                for (c1, v1, b1), (_c2, v2, _b2) in zip(scores["phase3_proj"], scores[name]):
                    if cls == "breaks" and not b1:
                        continue
                    byc.setdefault(c1, []).append(v1 - v2)
                m, lo, hi = _country_ci(byc)
                out["diff_vs_phase3_proj"].setdefault(name, {})[cls] = {
                    "mean": m, "lo90": lo, "hi90": hi, "n": sum(len(x) for x in byc.values())}
        out["known_uses"] = dict(KNOWN_USES)
        return out
    except Exception as exc:  # noqa: BLE001
        LOG.exception("phase3 reference backtest failed")
        return {"error": f"{type(exc).__name__}: {exc}"}


def passes(report: Mapping[str, Any]) -> bool:
    """Part F rule, first half: the reference beats climatology with the
    interval clear of zero (phase3_proj minus climatology < 0)."""
    d = ((report.get("diff_vs_phase3_proj") or {}).get("climatology") or {}).get("all") or {}
    return d.get("hi90") is not None and float(d["hi90"]) < 0


def not_worse(report: Mapping[str, Any]) -> bool:
    """Switch rule, first half, since prompt 12: phase3_proj minus climatology
    has a 90% interval that includes zero or lies below it (``lo90 <= 0``)."""
    d = ((report.get("diff_vs_phase3_proj") or {}).get("climatology") or {}).get("all") or {}
    return d.get("lo90") is not None and float(d["lo90"]) <= 0


def render(report: Mapping[str, Any]) -> str:
    lines = ["## Drought Phase 3+: `__ext_phase3_proj`", ""]
    if report.get("error"):
        return "\n".join(lines + [f"Not built: {report['error']}", ""])
    f4 = lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else "n/a"  # noqa: E731
    lines += [
        f"Test from {report['test_from']} ({report['n_test']} forecasts, {report['n_breaks']} whose bucket "
        f"changed from the last figure); error tables fitted on targets to {report['error_tables_fitted_to']}. "
        f"Projections assumed known {report['projection_lead_months_assumed']} months before the month they "
        f"project (no stored publication date; see the module). Point forecasts: {report['point_kinds']}.",
        "", "| forecast | RPS all | RPS breaks |", "|---|---|---|"]
    for name, m in report["mean_rps"].items():
        lines.append(f"| {name} | {f4(m['all'])} | {f4(m['breaks'])} |")
    lines += ["", "| phase3_proj minus | all [90%, countries] | breaks |", "|---|---|---|"]
    for name, d in report["diff_vs_phase3_proj"].items():
        cells = []
        for cls in ("all", "breaks"):
            x = d[cls]
            cells.append(f"{x['mean']:+.4f} [{x['lo90']:+.4f}, {x['hi90']:+.4f}] (n={x['n']})"
                         if x["mean"] is not None else "n/a")
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    lines += ["", f"Rule (beats climatology, interval clear of zero): **{passes(report)}**", ""]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Drought Phase 3+ reference backtest (prompt 11 Part E).")
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", default="diagnostics/event_reference")
    args = ap.parse_args(argv)
    import duckdb

    path = args.db[len("duckdb:///"):] if args.db.startswith("duckdb:///") else args.db
    con = duckdb.connect(path, read_only=True)
    try:
        rep = backtest(con)
    finally:
        con.close()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase3_reference_backtest.json").write_text(json.dumps(rep, indent=2, default=str))
    (out / "phase3_reference_backtest.md").write_text(render(rep))
    print(render(rep))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
