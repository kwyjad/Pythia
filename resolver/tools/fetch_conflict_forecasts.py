# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Fetch conflict forecasts from VIEWS, conflictforecast.org, and ACLED CAST.

Standalone script (separate from run_pipeline.py) because these
forecasts write to the dedicated ``conflict_forecasts`` table, not
through the Resolver precedence/delta pipeline.

Usage:
    python -m resolver.tools.fetch_conflict_forecasts
    python -m resolver.tools.fetch_conflict_forecasts --sources views
    python -m resolver.tools.fetch_conflict_forecasts --sources conflictforecast_org
    python -m resolver.tools.fetch_conflict_forecasts --sources acled_cast
    python -m resolver.tools.fetch_conflict_forecasts --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from typing import Sequence

import pandas as pd

LOG = logging.getLogger(__name__)

# Lazy-import connectors to keep the module importable without pandas at
# parse time (mirrors the pattern in run_pipeline.py).
_FORECAST_CONNECTORS = {
    "views": "resolver.connectors.views.ViewsConnector",
    "conflictforecast_org": "resolver.connectors.conflictforecast.ConflictForecastOrgConnector",
    "acled_cast": "resolver.connectors.acled_cast.AcledCastConnector",
}

_EXPECTED_COLUMNS = [
    "source",
    "iso3",
    "hazard_code",
    "metric",
    "lead_months",
    "value",
    "forecast_issue_date",
    "target_month",
    "model_version",
]


def _import_connector(dotted_path: str):
    """Import a connector class from a dotted path."""
    module_path, class_name = dotted_path.rsplit(".", 1)
    import importlib
    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


#: Each source's own staleness threshold, in days from its issue date.
#: VIEWS and CAST are issued monthly and conflictforecast.org refreshes
#: monthly, so 45 days is one missed edition plus slack. Stamped onto every
#: row as ``is_stale_vintage`` / ``vintage_age_days`` by
#: :func:`stamp_vintage_flags`, so a stale vintage is a fact on the row and
#: not only a warning in a log the reader has learned to skip.
STALENESS_THRESHOLD_DAYS: dict[str, int] = {
    "VIEWS": 45,
    "conflictforecast_org": 45,
    "ACLED_CAST": 45,
}
DEFAULT_STALENESS_THRESHOLD_DAYS = 45

# How many issue dates each source keeps, INCLUDING the one being written.
# Prompt readers take the newest vintage and never see the rest; the rest are
# kept for the benchmark scorer (pythia/tools/score_views.py), which needs the
# vintage issued the month before a question's window, at lead = horizon.
# A window starting in month W+1 is forecast by vintage W; its sixth month is
# resolved and scored around the 11th of W+7 (the 28th of W+7 before the
# 2026-10-05 move to the 11th/13th cycle; the count is the same), by which
# time vintages W+1..W+6 exist and W+7's may already be out. So vintage W must
# still be at most the eighth newest then, and one more is kept for a missed
# cycle. At two vintages (the old value) the lead-1
# vintage for a window was deleted before its second horizon could be scored.
#
# Raised 9 -> 60 (five years) in Dec 2026: the outside-forecast backtest
# (pythia/tools/outside_forecasts.py) judges each source's direction against
# what ACLED later recorded, and nine vintages could never reach far back. A
# vintage is ~2,300 rows for VIEWS, ~550 for conflictforecast.org and ~1,750
# for ACLED CAST; sixty of each is ~270,000 rows, a few MB against a 280 MB
# release and its 2 GB asset limit (measured on the release DB of 27 Nov 2026:
# 13,650 rows for ten vintages). Kept bounded rather than unpruned so the
# table cannot grow without limit.
KEEP_VINTAGES_PER_SOURCE = 60

#: What each connector found on its last fetch (target months, dropped
#: country-months, duplicates), keyed by source name, for the run summary.
LAST_RUN_SUMMARIES: dict[str, dict] = {}


def stamp_vintage_flags(con, *, today: date | None = None) -> dict[str, int]:
    """Set ``is_stale_vintage`` and ``vintage_age_days`` on EVERY row.

    Re-run on every write (and idempotent on its own), because the age of a
    vintage is a function of today, and a row stamped fresh in December is
    stale by February whether or not anything was written since. Returns
    the count of rows flagged stale per source.
    """

    day = today or date.today()
    con.execute(
        "UPDATE conflict_forecasts SET vintage_age_days = "
        "date_diff('day', CAST(forecast_issue_date AS DATE), CAST(? AS DATE))",
        [day],
    )
    sources = [r[0] for r in con.execute(
        "SELECT DISTINCT source FROM conflict_forecasts"
    ).fetchall()]
    stale_by_source: dict[str, int] = {}
    for source_name in sources:
        threshold = STALENESS_THRESHOLD_DAYS.get(
            str(source_name), DEFAULT_STALENESS_THRESHOLD_DAYS
        )
        con.execute(
            "UPDATE conflict_forecasts SET is_stale_vintage = (vintage_age_days > ?) "
            "WHERE source = ?",
            [threshold, source_name],
        )
        stale_by_source[str(source_name)] = int(con.execute(
            "SELECT COUNT(*) FROM conflict_forecasts "
            "WHERE source = ? AND is_stale_vintage",
            [source_name],
        ).fetchone()[0])
    for source_name, n in stale_by_source.items():
        if n:
            LOG.warning(
                "[fetch_conflict_forecasts] %s: %d row(s) carry a stale vintage "
                "(older than %d days) and are flagged is_stale_vintage",
                source_name, n,
                STALENESS_THRESHOLD_DAYS.get(source_name, DEFAULT_STALENESS_THRESHOLD_DAYS),
            )
    return stale_by_source


#: The ``conflict_forecasts.source`` value each connector writes.
SOURCE_COLUMN_VALUE: dict[str, str] = {
    "views": "VIEWS",
    "conflictforecast_org": "conflictforecast_org",
    "acled_cast": "ACLED_CAST",
}

#: An empty answer is ``no_new_vintage`` (info) when this is the outcome.
OUTCOME_NO_NEW_VINTAGE = "no_new_vintage"


def newest_stored_issue_date(source: str) -> date | None:
    """The newest ``forecast_issue_date`` stored for *source*, or None."""
    try:
        from pythia.db.schema import connect

        con = connect()
        try:
            row = con.execute(
                "SELECT MAX(CAST(forecast_issue_date AS DATE)) FROM conflict_forecasts "
                "WHERE source = ?",
                [source],
            ).fetchone()
        finally:
            con.close()
    except Exception as exc:  # noqa: BLE001 - a missing table is "none stored"
        LOG.info("[fetch_conflict_forecasts] newest stored vintage unreadable: %s", exc)
        return None
    value = row[0] if row else None
    if value is None:
        return None
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def classify_empty_answer(
    summary: dict, newest_stored: date | None, today: date | None = None,
) -> str:
    """Why a source answered with no rows: ``no_new_vintage`` or ``fetch_failed``.

    ``no_new_vintage`` when the connector itself saw the listing name a
    vintage already stored, or when a vintage for the current or previous
    month is already stored (nothing is lost this run, whatever went wrong
    with the fetch; the connector's errors stay on the summary). Otherwise
    the empty answer is a failure. On 8 and 11 November 2026 the CSV host
    failed TLS verification while the November vintage was already stored.
    """
    if (summary or {}).get("outcome") == OUTCOME_NO_NEW_VINTAGE:
        return OUTCOME_NO_NEW_VINTAGE
    if newest_stored is not None:
        day = today or date.today()
        prev = (day.replace(day=1) - timedelta(days=1)).replace(day=1)
        if newest_stored >= prev:
            return OUTCOME_NO_NEW_VINTAGE
    return "fetch_failed"


def fetch_and_store(
    *,
    db_url: str | None = None,
    sources: Sequence[str] | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Fetch conflict forecasts and write to DuckDB.

    Parameters
    ----------
    db_url : override the DuckDB URL (default: from pythia config)
    sources : list of connector names (default: all)
    dry_run : if True, fetch but don't write to DB

    Returns
    -------
    dict mapping source name → row count
    """
    if sources is None:
        sources = list(_FORECAST_CONNECTORS.keys())

    unknown = [s for s in sources if s not in _FORECAST_CONNECTORS]
    if unknown:
        raise ValueError(f"Unknown forecast source(s): {unknown}")

    all_dfs: list[pd.DataFrame] = []
    row_counts: dict[str, int] = {}

    for name in sources:
        LOG.info("[fetch_conflict_forecasts] fetching %s ...", name)
        cls = _import_connector(_FORECAST_CONNECTORS[name])
        connector = cls()
        stored = newest_stored_issue_date(SOURCE_COLUMN_VALUE.get(name, name))
        if hasattr(connector, "newest_stored"):
            connector.newest_stored = stored

        try:
            df = connector.fetch_forecasts()
        except Exception as exc:
            LOG.error("[fetch_conflict_forecasts] %s failed: %s", name, exc)
            row_counts[name] = 0
            LAST_RUN_SUMMARIES[name] = {"error": str(exc)[:300]}
            continue
        summary = getattr(connector, "summary", None)
        if isinstance(summary, dict):
            LAST_RUN_SUMMARIES[name] = dict(summary)

        if df.empty:
            outcome = classify_empty_answer(
                summary if isinstance(summary, dict) else {}, stored,
            )
            entry = LAST_RUN_SUMMARIES.setdefault(name, {})
            entry["empty_answer"] = outcome
            entry["newest_stored_issue_date"] = stored.isoformat() if stored else None
            LOG.info(
                "[fetch_conflict_forecasts] %s returned 0 rows (%s; newest stored "
                "issue date %s)", name, outcome, stored.isoformat() if stored else "none",
            )
            row_counts[name] = 0
            continue

        # Validate expected columns
        missing = [c for c in _EXPECTED_COLUMNS if c not in df.columns]
        if missing:
            LOG.error(
                "[fetch_conflict_forecasts] %s missing columns: %s",
                name, missing,
            )
            row_counts[name] = 0
            continue

        row_counts[name] = len(df)
        all_dfs.append(df[_EXPECTED_COLUMNS])
        LOG.info("[fetch_conflict_forecasts] %s: %d rows", name, len(df))

    if not all_dfs:
        LOG.info("[fetch_conflict_forecasts] no data to write")
        return row_counts

    combined = pd.concat(all_dfs, ignore_index=True)

    # --- Dedup: keep only the latest forecast_issue_date per source --------
    # conflictforecast.org returns historical time-series (~105k rows) but
    # the HS pipeline only uses the latest issue date per source, so older
    # vintages are wasted storage.
    before_dedup = len(combined)
    latest_dates = combined.groupby("source")["forecast_issue_date"].transform("max")
    combined = combined[combined["forecast_issue_date"] == latest_dates].copy()
    if len(combined) < before_dedup:
        LOG.info(
            "[fetch_conflict_forecasts] dedup: %d → %d rows (kept latest issue date per source)",
            before_dedup, len(combined),
        )

    if dry_run:
        LOG.info(
            "[fetch_conflict_forecasts] DRY RUN — would write %d rows",
            len(combined),
        )
        print(f"\n--- DRY RUN: {len(combined)} total rows ---")
        print(f"Sources: {dict(row_counts)}")
        print(f"Countries: {combined['iso3'].nunique()}")
        print(f"Metrics: {combined['metric'].unique().tolist()}")
        print(combined.head(20).to_string(index=False))
        return row_counts

    _write_to_db(combined, db_url=db_url)
    LOG.info(
        "[fetch_conflict_forecasts] wrote %d rows to conflict_forecasts",
        len(combined),
    )
    return row_counts


def prune_old_vintages(con, sources, keep: int = KEEP_VINTAGES_PER_SOURCE) -> None:
    """Keep the ``keep`` newest issue dates per source; delete older ones."""
    for source_name in sources:
        dates = con.execute(
            "SELECT DISTINCT forecast_issue_date FROM conflict_forecasts "
            "WHERE source = ? ORDER BY forecast_issue_date DESC",
            [source_name],
        ).fetchall()
        if len(dates) <= keep:
            continue
        cutoff = dates[keep - 1][0]  # the oldest issue date kept
        con.execute(
            "DELETE FROM conflict_forecasts "
            "WHERE source = ? AND forecast_issue_date < ?",
            [source_name, cutoff],
        )
        LOG.info(
            "[fetch_conflict_forecasts] pruned %s vintages older than %s (keeping %d)",
            source_name, cutoff, keep,
        )


def _write_to_db(df: pd.DataFrame, *, db_url: str | None = None) -> None:
    """Write forecast rows to the conflict_forecasts table.

    Uses upsert semantics: delete existing rows for the same
    (source, forecast_issue_date) then insert.
    """
    from pythia.db.schema import connect, ensure_schema

    con = connect()
    try:
        ensure_schema(con)

        # Delete stale rows for each (source, forecast_issue_date) combo
        combos = df[["source", "forecast_issue_date"]].drop_duplicates()
        for _, row in combos.iterrows():
            con.execute(
                "DELETE FROM conflict_forecasts "
                "WHERE source = ? AND forecast_issue_date = ?",
                [row["source"], row["forecast_issue_date"]],
            )

        # Deduplicate: keep last row per unique key to avoid constraint violations
        # (some upstream CSVs contain multiple rows per country, e.g. time-series)
        key_cols = ["source", "iso3", "hazard_code", "metric", "lead_months", "forecast_issue_date"]
        df = df.drop_duplicates(subset=key_cols, keep="last")

        # Insert new rows
        con.execute(
            "INSERT INTO conflict_forecasts "
            "(source, iso3, hazard_code, metric, lead_months, value, "
            " forecast_issue_date, target_month, model_version) "
            "SELECT source, iso3, hazard_code, metric, lead_months, value, "
            "       forecast_issue_date, target_month, model_version "
            "FROM df"
        )

        # Prune AFTER the insert, so the count includes the vintage just
        # written and means what KEEP_VINTAGES_PER_SOURCE says.
        prune_old_vintages(con, df["source"].unique())
        # Every row, not only the new ones: a vintage's age is a function of
        # today, and the flag must be true on the row whenever it is true in
        # the world.
        stamp_vintage_flags(con)
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch conflict forecasts from VIEWS, conflictforecast.org, and ACLED CAST",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=list(_FORECAST_CONNECTORS.keys()),
        default=None,
        help="Which sources to fetch (default: all)",
    )
    parser.add_argument(
        "--db",
        dest="db_url",
        default=None,
        help="Override DuckDB URL",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch data but don't write to DB",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.db_url:
        import os
        os.environ["PYTHIA_DB_URL"] = args.db_url

    try:
        counts = fetch_and_store(
            db_url=args.db_url,
            sources=args.sources,
            dry_run=args.dry_run,
        )
        total = sum(counts.values())
        print(f"\nDone. {total} rows across {len(counts)} source(s): {counts}")
    except Exception as exc:
        LOG.error("Fatal: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
