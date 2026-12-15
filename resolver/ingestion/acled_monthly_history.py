# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Every value an ACLED monthly count has held, and when (prompt 12 Part F, Dec 2026).

``acled_monthly_fatalities`` keeps one row per (country, month) and overwrites
it on every ingest, so it cannot say what a month read on an earlier date.
ACLED revises its counts, and the conflict switch's audit had to rebuild past
values from stored prompt text. ``acled_monthly_history`` keeps one row per
distinct value a (country, month) has held, with the time Fred first stored
it: the value as of date D is the newest row with ``first_seen_at <= D``
(``value_as_of``). The first row of a month is its first stored value.

``record`` runs after every write of ``acled_monthly_fatalities``; it is
idempotent (a row is added only when the value differs from the newest one
recorded) and never raises.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

LOG = logging.getLogger(__name__)

TABLE = "acled_monthly_history"


def ensure_table(con) -> None:
    con.execute(
        f"""CREATE TABLE IF NOT EXISTS {TABLE} (
            iso3 VARCHAR NOT NULL,
            month DATE NOT NULL,
            fatalities BIGINT,
            first_seen_at TIMESTAMP NOT NULL,
            PRIMARY KEY (iso3, month, first_seen_at)
        )"""
    )


def record(con, now: Optional[datetime] = None) -> int:
    """Add a row for every (country, month) whose current value differs from
    the newest recorded one (or has none). Returns the rows added."""
    try:
        ensure_table(con)
        now = now or datetime.utcnow()
        before = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
        con.execute(
            f"""
            INSERT INTO {TABLE} (iso3, month, fatalities, first_seen_at)
            SELECT a.iso3, a.month, a.fatalities, ?
            FROM (SELECT upper(iso3) AS iso3, month, SUM(fatalities) AS fatalities
                  FROM acled_monthly_fatalities WHERE iso3 IS NOT NULL GROUP BY 1, 2) a
            LEFT JOIN (
                SELECT iso3, month, arg_max(fatalities, first_seen_at) AS fatalities
                FROM {TABLE} GROUP BY 1, 2
            ) h ON h.iso3 = a.iso3 AND h.month = a.month
            WHERE h.iso3 IS NULL OR h.fatalities IS DISTINCT FROM a.fatalities
            """,
            [now],
        )
        added = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] - before
        LOG.info("acled_monthly_history | added=%s", added)
        return int(added)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("acled_monthly_history: not recorded: %s", exc)
        return 0


def value_as_of(con, iso3: str, month: Any, when: datetime) -> Optional[int]:
    """The count Fred held for (country, month) at ``when``; None when it
    held none (or the history does not reach back that far)."""
    row = con.execute(
        f"""SELECT fatalities FROM {TABLE} WHERE iso3 = ? AND month = CAST(? AS DATE)
            AND first_seen_at <= ? ORDER BY first_seen_at DESC LIMIT 1""",
        [iso3.upper(), str(month)[:10], when],
    ).fetchone()
    return None if row is None else int(row[0])
