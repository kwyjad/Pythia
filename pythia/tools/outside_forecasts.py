# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Outside conflict forecasts in their own terms (Dec 2026, batch 2 Part F).

The prompt shows VIEWS state-based death counts beside a question that
resolves on ACLED's all-event total. Scored as a forecast, ``__ext_views``
has a skill near -2: the number is in the wrong unit. Its DIRECTION may
still be useful, so this module reads each source against itself.

* VIEWS: each lead-1..6 forecast of ``views_predicted_fatalities`` as a ratio
  to VIEWS's own mean forecast for the three months before the issue month
  (the newest earlier vintage that covered each of those months; at least
  two of the three must be covered, else no ratio).
* conflictforecast.org: risk (``cf_armed_conflict_risk_3m``) and intensity
  (``cf_violence_intensity_3m``) as a percentile of the country's own stored
  history and as the change from the previous issue.

Backtest (``backtest``): for each vintage issued in month I, the start is the
ACLED bucket of I-1 (the last complete month at issue time) and the outcome
the bucket of the target month (VIEWS: I+lead; conflictforecast.org: I+1..I+3).
Signals: a VIEWS ratio above ``RATIO_UP`` (1.25) says up, below
``RATIO_DOWN`` (0.8) says down; a conflictforecast.org change above zero says
up, below zero says down. Reported per signal: n, the share that moved in the
signalled direction with a 90% Wilson interval, the unconditional share
moving that way over every case of the same source, and the difference with
Newcombe's interval. Stored in ``outside_forecast_hit_rates``; the formatter
quotes the newest row. The data limit is stated: stored vintages are few
(the table held four VIEWS and five conflictforecast.org issues on 27 Nov
2026; ``KEEP_VINTAGES_PER_SOURCE`` kept nine until Dec 2026 and keeps sixty
now, so the record lengthens one issue a month from here).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import defaultdict
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

TABLE = "outside_forecast_hit_rates"
RATIO_UP = 1.25
RATIO_DOWN = 0.8
MAX_AGE_DAYS = 90
VIEWS_METRIC = "views_predicted_fatalities"
CF_METRICS = ("cf_armed_conflict_risk_3m", "cf_violence_intensity_3m")


def _ym(d: Any) -> str:
    return str(d)[:7]


def _add(ym: str, n: int) -> str:
    from pythia.tools.base_rate_spd import _add_months

    return _add_months(ym, n)


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Relative figures (pure given the rows)
# ---------------------------------------------------------------------------

def views_vintages(con, iso3: Optional[str] = None) -> Dict[str, Dict[str, Dict[str, float]]]:
    """{iso3: {issue_ym: {target_ym: value}}} for VIEWS predicted fatalities."""
    where = " AND upper(iso3) = ?" if iso3 else ""
    rows = con.execute(
        "SELECT upper(iso3), forecast_issue_date, target_month, value FROM conflict_forecasts "
        f"WHERE upper(source) = 'VIEWS' AND metric = ?{where}",
        [VIEWS_METRIC] + ([iso3.upper()] if iso3 else []),
    ).fetchall()
    out: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for iso, issue, target, v in rows:
        out[str(iso)][_ym(issue)][_ym(target)] = float(v)
    return out


def views_ratios(vintages: Dict[str, Dict[str, float]], issue_ym: str) -> Dict[int, float]:
    """{lead: ratio} for one country's vintage ``issue_ym`` (pure)."""
    cur = vintages.get(issue_ym) or {}
    earlier = sorted(i for i in vintages if i < issue_ym)
    base_vals: List[float] = []
    for back in (2, 1, 0):
        m = _add(issue_ym, -back)
        for v in reversed(earlier):
            if m in vintages[v]:
                base_vals.append(vintages[v][m])
                break
    if len(base_vals) < 2:
        return {}
    base = sum(base_vals) / len(base_vals)
    out: Dict[int, float] = {}
    for target, v in cur.items():
        lead = (int(target[:4]) - int(issue_ym[:4])) * 12 + int(target[5:7]) - int(issue_ym[5:7])
        if 1 <= lead <= 6:
            # A small floor so a quiet country's ratio is not a division by zero.
            out[lead] = (v + 1.0) / (base + 1.0)
    return out


def cf_series(con, metric: str, iso3: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    where = " AND upper(iso3) = ?" if iso3 else ""
    rows = con.execute(
        "SELECT upper(iso3), forecast_issue_date, value FROM conflict_forecasts "
        f"WHERE source = 'conflictforecast_org' AND metric = ?{where}",
        [metric] + ([iso3.upper()] if iso3 else []),
    ).fetchall()
    out: Dict[str, Dict[str, float]] = defaultdict(dict)
    for iso, issue, v in rows:
        out[str(iso)][_ym(issue)] = float(v)
    return out


def cf_relative(series: Dict[str, float], issue_ym: str) -> Dict[str, Optional[float]]:
    """Percentile of the issue's value in the country's own stored history
    (issues on or before it) and the change from the previous issue (pure)."""
    hist = sorted((i, v) for i, v in series.items() if i <= issue_ym)
    if not hist or hist[-1][0] != issue_ym:
        return {"percentile": None, "change": None, "n_history": len(hist)}
    v = hist[-1][1]
    vals = [x for _i, x in hist]
    pct = 100.0 * sum(1 for x in vals if x <= v) / len(vals)
    change = v - hist[-2][1] if len(hist) >= 2 else None
    return {"percentile": pct, "change": change, "n_history": len(hist), "value": v}


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def backtest(con) -> Dict[str, Any]:
    from pythia.tools import base_rate_spd as brs
    from pythia.tools.signal_hit_rates import diff_interval, wilson

    if not _table_exists(con, "conflict_forecasts"):
        return {"rows": [], "reason": "conflict_forecasts missing"}
    by_iso, live = brs._acled_series_all(con, "2018-01", "2099-12")

    def bucket(iso: str, ym: str) -> Optional[int]:
        v = by_iso.get(iso, {}).get(ym)
        if v is None:
            if ym in live and iso in by_iso:
                v = 0.0
            else:
                return None
        return brs._bucket_index_for_value(float(v), "FATALITIES")

    # cases[source] = list of (signal, moved)
    cases: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    depth: Dict[str, Any] = {}
    vv = views_vintages(con)
    depth["VIEWS"] = sorted({i for c in vv.values() for i in c})
    for iso, vint in vv.items():
        for issue in vint:
            for lead, r in views_ratios(vint, issue).items():
                s0 = bucket(iso, _add(issue, -1))
                s1 = bucket(iso, _add(issue, lead))
                if s0 is None or s1 is None:
                    continue
                moved = "up" if s1 > s0 else "down" if s1 < s0 else "same"
                sig = "up" if r > RATIO_UP else "down" if r < RATIO_DOWN else "flat"
                cases["VIEWS"].append((sig, moved))
    for metric in CF_METRICS:
        ser = cf_series(con, metric)
        depth[metric] = sorted({i for c in ser.values() for i in c})
        for iso, s in ser.items():
            for issue in s:
                rel = cf_relative(s, issue)
                if rel["change"] is None:
                    continue
                sig = "up" if rel["change"] > 0 else "down" if rel["change"] < 0 else "flat"
                s0 = bucket(iso, _add(issue, -1))
                for k in (1, 2, 3):
                    s1 = bucket(iso, _add(issue, k))
                    if s0 is None or s1 is None:
                        continue
                    moved = "up" if s1 > s0 else "down" if s1 < s0 else "same"
                    cases[metric].append((sig, moved))
    rows: List[Dict[str, Any]] = []
    for source, cs in cases.items():
        n_all = len(cs)
        for sig in ("up", "down"):
            sel = [m for s, m in cs if s == sig]
            n = len(sel)
            k = sum(1 for m in sel if m == sig)
            k_all = sum(1 for _s, m in cs if m == sig)
            lo, hi = wilson(k, n) if n else (None, None)
            d, dlo, dhi = diff_interval(k, n, k_all, n_all) if n and n_all else (None, None, None)
            rows.append({
                "source": source, "signal": sig, "n": n,
                "hit_share": k / n if n else None, "hit_lo": lo, "hit_hi": hi,
                "unconditional_share": k_all / n_all if n_all else None, "n_all": n_all,
                "diff": d, "diff_lo": dlo, "diff_hi": dhi,
                "verdict": (None if d is None else "helps" if dlo > 0
                            else "no_evidence" if dhi > 0 else "misleads"),
                "n_vintages": len(depth.get(source, [])),
            })
    return {"rows": rows, "vintages": depth}


def ensure_table(con) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            source TEXT, signal TEXT, n INTEGER, hit_share DOUBLE, hit_lo DOUBLE, hit_hi DOUBLE,
            unconditional_share DOUBLE, n_all INTEGER, diff DOUBLE, diff_lo DOUBLE, diff_hi DOUBLE,
            verdict TEXT, n_vintages INTEGER, as_of_month TEXT, computed_at TIMESTAMP)""")


def write(con, as_of_month: Optional[str] = None) -> Dict[str, Any]:
    ensure_table(con)
    as_of = as_of_month or date.today().strftime("%Y-%m")
    res = backtest(con)
    con.execute(f"DELETE FROM {TABLE} WHERE as_of_month = ?", [as_of])
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for r in res["rows"]:
        con.execute(f"INSERT INTO {TABLE} VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [r["source"], r["signal"], r["n"], r["hit_share"], r["hit_lo"], r["hit_hi"],
                     r["unconditional_share"], r["n_all"], r["diff"], r["diff_lo"], r["diff_hi"],
                     r["verdict"], r["n_vintages"], as_of, now])
    return {"as_of_month": as_of, "rows": res["rows"], "vintages": res.get("vintages")}


def latest_hit_rates(con, as_of_month: Optional[str] = None) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """The newest backtest rows; with ``as_of_month``, the newest fitted on
    or before it (a hindcast reads the rate as it stood then)."""
    if not _table_exists(con, TABLE):
        return {}
    cap = " WHERE as_of_month <= ?" if as_of_month else ""
    rows = con.execute(
        f"SELECT source, signal, n, hit_share, unconditional_share, diff_lo, diff_hi, verdict "
        f"FROM {TABLE} WHERE as_of_month = (SELECT MAX(as_of_month) FROM {TABLE}{cap})",
        [as_of_month] if as_of_month else [],
    ).fetchall()
    return {(s, g): {"n": n, "hit": h, "uncond": u, "lo": lo, "hi": hi, "verdict": v}
            for s, g, n, h, u, lo, hi, v in rows}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db-url", default=os.getenv("PYTHIA_DB_URL", ""))
    ap.add_argument("--as-of-month", default=None)
    ap.add_argument("--read-only", action="store_true")
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    path = args.db_url[len("duckdb:///"):] if args.db_url.startswith("duckdb:///") else args.db_url
    con = duckdb.connect(path, read_only=args.read_only)
    try:
        report = backtest(con) if args.read_only else write(con, args.as_of_month)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("outside_forecasts failed: %s", exc)
        report = {"error": str(exc)}
    finally:
        con.close()
    print(json.dumps(report, indent=2, default=str))
    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
