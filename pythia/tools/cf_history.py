# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""conflictforecast.org's past forecasts, kept per period (Dec 2026, prompt 8 Part C).

conflictforecast.org does not publish an archive of past ISSUES. Each monthly
file it publishes is a panel: one row per country and PERIOD from 2010-01 to the
newest period, the forecast made with information up to that period. The
connector keeps only the newest period (``conflict_forecasts``, capped at 60
issues); this module keeps every period of every file in
``cf_forecast_history``, so prompt 7's scorer has a history to test.

Honesty about the history. The older periods of a file are the provider's own
out-of-sample forecasts as the current file states them; whether a period's
value is what was published at the time, or a later re-estimate, cannot be
checked from the file. So a period keeps the value from the FIRST file Fred
saw it in (``first_issue_date``), never a later restatement, and every value
from the first import is marked ``backfilled = TRUE``: a backtest on those is
optimistic. From the first import on, each new period is stored as issued.

When a period is knowable: ``PERIOD_KNOWN_LAG`` (2) months after it, on the 1st:
the file issued on 2026-12-01 carried 2026-10 as its newest period. Each import records the file's newest
period beside its issue date in ``cf_history_imports`` so the lag can be read
off the data; the scorer reads a period only where ``known_at`` is on or before
the 13th of the forecast month.

Metrics: ``cf_armed_conflict_risk_3m``, ``cf_armed_conflict_risk_12m``,
``cf_violence_intensity_3m`` (the connector's ``_FILE_PATTERNS``), the
combined (``_all``) column, else ``_text``, else ``_hist``; ``_target`` (the
outcome) and ``_naive`` (a baseline) are never read.

CLI: ``python -m pythia.tools.cf_history --db <duckdb> [--summary-out f]``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

LOG = logging.getLogger(__name__)

#: Months after a period that it is read as known. The file issued on
#: 2026-12-01 carried 2026-10 as its newest period (first import, 5 Dec
#: 2026), so a period is published at the start of the second month after it.
PERIOD_KNOWN_LAG = 2
TABLE = "cf_forecast_history"
_ISO_COLS = ("iso3", "iso", "isocode", "iso_code", "isoab")
_PERIOD_COLS = ("period", "ym", "month_id", "time")
_SUFFIX_PRIORITY = ("_all", "_text", "_hist")


def ensure_tables(con) -> None:
    con.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE} (
        iso3 VARCHAR, metric VARCHAR, period VARCHAR, value DOUBLE,
        first_issue_date DATE, known_at DATE, backfilled BOOLEAN, value_column VARCHAR,
        fetched_at TIMESTAMP, PRIMARY KEY (iso3, metric, period))""")
    con.execute("""CREATE TABLE IF NOT EXISTS cf_history_imports (
        imported_at TIMESTAMP, issue_date DATE, metric VARCHAR, newest_period VARCHAR,
        oldest_period VARCHAR, rows_in_file INTEGER, rows_new INTEGER, value_column VARCHAR)""")


def _period_str(v) -> Optional[str]:
    s = re.sub(r"[^0-9]", "", str(v))
    if len(s) >= 6:
        y, m = int(s[:4]), int(s[4:6])
        if 1990 <= y <= 2100 and 1 <= m <= 12:
            return f"{y:04d}-{m:02d}"
    return None


def known_at(period: str) -> date:
    y, m = int(period[:4]), int(period[5:7])
    i = y * 12 + (m - 1) + PERIOD_KNOWN_LAG
    return date(i // 12, i % 12 + 1, 1)


def value_column(df: pd.DataFrame, pattern: str) -> Optional[str]:
    cands = [c for c in df.columns if re.search(pattern, str(c), re.IGNORECASE)
             and not str(c).endswith("_target") and not str(c).endswith("_naive")]
    cands.sort(key=lambda c: next((i for i, s in enumerate(_SUFFIX_PRIORITY) if str(c).endswith(s)), 99))
    for c in cands:
        if pd.to_numeric(df[c], errors="coerce").notna().any():
            return str(c)
    return None


def panel_rows(df: pd.DataFrame, metric: str, pattern: str) -> Tuple[List[Tuple[str, str, float]], Optional[str]]:
    """[(iso3, period, value)] from one downloaded file, and the value column read."""
    iso = next((c for c in df.columns if str(c).lower() in _ISO_COLS), None)
    per = next((c for c in df.columns if str(c).strip().lower() in _PERIOD_COLS), None)
    col = value_column(df, pattern)
    if iso is None or per is None or col is None:
        LOG.warning("[cf-history] %s: cannot read the panel (iso=%s period=%s value=%s; columns %s)",
                    metric, iso, per, col, list(df.columns)[:20])
        return [], col
    vals = pd.to_numeric(df[col], errors="coerce")
    out = []
    for i, p, v in zip(df[iso], df[per], vals):
        ps = _period_str(p)
        if ps and isinstance(i, str) and len(i.strip()) == 3 and pd.notna(v):
            out.append((i.strip().upper(), ps, float(v)))
    return out, col


def store(con, metric: str, rows: Sequence[Tuple[str, str, float]], issue_date: date,
          value_col: Optional[str]) -> int:
    """Insert periods not yet stored; a stored period keeps its first value."""
    ensure_tables(con)
    have = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    backfill = have == 0 or not con.execute(
        f"SELECT 1 FROM {TABLE} WHERE metric = ? LIMIT 1", [metric]).fetchone()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    newest = max((p for _i, p, _v in rows), default=None)
    df = pd.DataFrame([{
        "iso3": i, "metric": metric, "period": p, "value": v, "first_issue_date": issue_date,
        "known_at": known_at(p),
        # On the first import every period but the newest is the file's
        # statement of its past; later imports add only the newest periods.
        "backfilled": bool(backfill and p != newest),
        "value_column": value_col, "fetched_at": now} for i, p, v in rows])
    if df.empty:
        return 0
    before = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    con.register("_cfh", df)
    con.execute(f"INSERT OR IGNORE INTO {TABLE} SELECT * FROM _cfh")
    con.unregister("_cfh")
    after = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    con.execute("INSERT INTO cf_history_imports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [now, issue_date, metric, newest, min(p for _i, p, _v in rows), len(rows),
                 after - before, value_col])
    return int(after - before)


def restamp_known_at(con) -> int:
    """Rewrite ``known_at`` from each period under the current lag rule."""
    ensure_tables(con)
    con.execute(f"""UPDATE {TABLE} SET known_at = CAST(
        strptime(period || '-01', '%Y-%m-%d') + INTERVAL ({PERIOD_KNOWN_LAG}) MONTH AS DATE)""")
    return int(con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0])


def fetch_and_store(con, connector=None) -> Dict[str, Any]:
    from resolver.connectors.conflictforecast import _FILE_PATTERNS, ConflictForecastOrgConnector

    c = connector or ConflictForecastOrgConnector()
    listing = c._get_file_listing()
    if not listing:
        return {"status": "empty_listing"}
    issue = c._derive_issue_date(listing)
    out: Dict[str, Any] = {"status": "ok", "issue_date": issue.isoformat(), "metrics": {},
                           "restamped": restamp_known_at(con)}
    for pattern, metric, _lead in _FILE_PATTERNS:
        url = c._find_file_url(listing, pattern)
        if not url:
            out["metrics"][metric] = {"status": "not_listed"}
            continue
        try:
            df = c._download_csv(url)
        except Exception as exc:  # noqa: BLE001
            out["metrics"][metric] = {"status": "download_failed", "error": str(exc)[:300]}
            continue
        rows, col = panel_rows(df, metric, pattern)
        n = store(con, metric, rows, issue, col)
        periods = sorted({p for _i, p, _v in rows})
        out["metrics"][metric] = {"status": "ok", "rows_in_file": len(rows), "rows_new": n,
                                  "value_column": col,
                                  "oldest_period": periods[0] if periods else None,
                                  "newest_period": periods[-1] if periods else None}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    from resolver.common.logs import env_log_level

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--summary-out")
    args = ap.parse_args(argv)
    logging.basicConfig(level=env_log_level())
    import duckdb

    con = duckdb.connect(args.db.replace("duckdb:///", ""))
    try:
        out = fetch_and_store(con)
    except Exception as exc:  # noqa: BLE001
        print(f"::error title=conflictforecast.org history::{exc!r}")
        return 1
    finally:
        con.close()
    text = json.dumps(out, indent=1, default=str)
    if args.summary_out:
        Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if out.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
