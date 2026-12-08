# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""When each GDACS alert month first reached Fred, and every change since
(prompt 12 Part B, Dec 2026).

GDACS places drought alerts backward, inside episodes published weeks or
months after the month they describe (``pythia/tools/gdacs_arrival.py``). The
as-of reads that decide a switch need, for every (country, hazard, month),
the state Fred held on a date. ``facts_resolved`` can answer that today only
because the GDACS connector writes a new row whenever an episode's end date
moves and keeps each row's ``created_at``; a compaction, a key change or a
repair could take that away silently. ``gdacs_alert_history`` keeps it
explicitly: one row per distinct alert state (0 none or Green, 2 Orange,
3 Red) a (country, hazard, month) has held, with the time Fred first stored
it. ``record`` runs after every write of GDACS rows, adds a row only when the
state changed (idempotent) and never raises; ``state_as_of`` reads it.

Months before the history began are backfilled once from ``facts_resolved``'s
own ``created_at`` (``seed``), so the table starts as complete as the
database allows.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

LOG = logging.getLogger(__name__)

TABLE = "gdacs_alert_history"
_STATE_SQL = """
    MAX(CASE WHEN COALESCE(value, 0) >= 1 THEN
        CASE upper(COALESCE(alertlevel, '')) WHEN 'RED' THEN 3 WHEN 'ORANGE' THEN 2 ELSE 0 END
        ELSE 0 END)
"""


def ensure_table(con) -> None:
    con.execute(
        f"""CREATE TABLE IF NOT EXISTS {TABLE} (
            iso3 VARCHAR NOT NULL,
            hazard_code VARCHAR NOT NULL,
            ym VARCHAR NOT NULL,
            alert_state INTEGER NOT NULL,
            first_seen_at TIMESTAMP NOT NULL,
            PRIMARY KEY (iso3, hazard_code, ym, first_seen_at)
        )"""
    )


def seed(con) -> int:
    """For a (country, hazard, month) the table has never seen, the first time
    ``facts_resolved`` held each state, from its rows' ``created_at``."""
    ensure_table(con)
    before = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    con.execute(
        f"""
        INSERT INTO {TABLE}
        WITH r AS (
            SELECT upper(iso3) AS iso3, upper(hazard_code) AS hz, substr(CAST(ym AS VARCHAR), 1, 7) AS ym,
                   created_at,
                   CASE WHEN COALESCE(value, 0) >= 1 THEN
                     CASE upper(COALESCE(alertlevel, '')) WHEN 'RED' THEN 3 WHEN 'ORANGE' THEN 2 ELSE 0 END
                   ELSE 0 END AS st
            FROM facts_resolved
            WHERE publisher ILIKE '%gdacs%' AND lower(metric) = 'event_occurrence' AND created_at IS NOT NULL
        ), cum AS (
            SELECT iso3, hz, ym, created_at,
                   MAX(st) OVER (PARTITION BY iso3, hz, ym ORDER BY created_at
                                 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS state
            FROM r
        ), firsts AS (
            SELECT iso3, hz, ym, state, MIN(created_at) AS t FROM cum GROUP BY 1, 2, 3, 4
        )
        SELECT f.iso3, f.hz, f.ym, f.state, f.t FROM firsts f
        WHERE NOT EXISTS (SELECT 1 FROM {TABLE} h WHERE h.iso3 = f.iso3 AND h.hazard_code = f.hz
                          AND h.ym = f.ym)
        """
    )
    return con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] - before


def record(con, now: Optional[datetime] = None) -> int:
    """Seed what is missing, then add a row for every (country, hazard,
    month) whose current state differs from the newest recorded one."""
    try:
        ensure_table(con)
        added = seed(con)
        now = now or datetime.utcnow()
        before = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
        con.execute(
            f"""
            INSERT INTO {TABLE}
            SELECT a.iso3, a.hz, a.ym, a.state, ?
            FROM (SELECT upper(iso3) AS iso3, upper(hazard_code) AS hz, substr(CAST(ym AS VARCHAR), 1, 7) AS ym,
                         {_STATE_SQL} AS state
                  FROM facts_resolved
                  WHERE publisher ILIKE '%gdacs%' AND lower(metric) = 'event_occurrence'
                  GROUP BY 1, 2, 3) a
            JOIN (SELECT iso3, hazard_code, ym, arg_max(alert_state, first_seen_at) AS state
                  FROM {TABLE} GROUP BY 1, 2, 3) h
              ON h.iso3 = a.iso3 AND h.hazard_code = a.hz AND h.ym = a.ym
            WHERE h.state IS DISTINCT FROM a.state
            """,
            [now],
        )
        added += con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] - before
        LOG.info("gdacs_alert_history | added=%s", added)
        return int(added)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("gdacs_alert_history: not recorded: %s", exc)
        return 0


def state_as_of(con, iso3: str, hazard: str, ym: str, when: datetime) -> Optional[int]:
    """The alert state Fred held at ``when`` (0, 2 or 3); None if none yet."""
    row = con.execute(
        f"""SELECT alert_state FROM {TABLE} WHERE iso3 = ? AND hazard_code = ? AND ym = ?
            AND first_seen_at <= ? ORDER BY first_seen_at DESC LIMIT 1""",
        [iso3.upper(), hazard.upper(), ym, when],
    ).fetchone()
    return None if row is None else int(row[0])
