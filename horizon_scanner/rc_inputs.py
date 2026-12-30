# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Repaired data blocks for the regime-change and triage prompts.

The December 2026 prompts were read back from ``llm_calls`` and three blocks
were wrong:

* "Political violence events" counted rows of ``acled_political_events``, a
  table of protests, riots and strategic developments. Ukraine's prompt said
  286 against 92,143 violent events.
* "IFRC Montandon PA history" also read GDACS ``in_need``, which is modelled
  exposure, and printed one line per ROW, so a drought prompt showed one month
  five times and nothing but zeros. No prompt carried the past alerts.
* An outside forecast two months old was printed under a warning, and quiet
  answers went on citing it.

``PYTHIA_HS_RC_INPUTS_V2`` turns the repaired blocks on. Off, every prompt is
byte-identical to the one before (``tests/test_rc_inputs_v2.py``). The flag
covers regime change and triage together, because both read the same builders.
"""

from __future__ import annotations

import logging
import os
from datetime import date
from typing import Any, Optional

log = logging.getLogger(__name__)

FLAG = "PYTHIA_HS_RC_INPUTS_V2"
INPUTS_VERSION = 2

#: An outside forecast issued longer ago than this is left out, and its
#: absence stated. ``conflict_forecasts.age_note`` calls the same age
#: "a historical prior, not a current outlook".
MAX_FORECAST_AGE_DAYS = 60

#: Reported-impact months listed per hazard, newest first.
MAX_IMPACT_MONTHS = 6

_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

_VIOLENT_TYPES = (
    ("events_battles", "Battles"),
    ("events_erv", "Explosions/remote violence"),
    ("events_vac", "Violence against civilians"),
)
_OTHER_TYPES = (("events_riots", "Riots"), ("events_protests", "Protests"))


def enabled() -> bool:
    return os.getenv(FLAG, "0").strip().lower() in ("1", "true", "yes")


def prompt_version(base: str) -> str:
    """The version stamped on the call: ``2.0.0`` becomes ``2.0.0+inputs2``."""

    return f"{base}+inputs{INPUTS_VERSION}" if enabled() else base


def _month_add(ym: str, n: int) -> str:
    idx = int(ym[:4]) * 12 + int(ym[5:7]) - 1 + n
    return f"{idx // 12:04d}-{idx % 12 + 1:02d}"


# ---------------------------------------------------------------------------
# Conflict
# ---------------------------------------------------------------------------


def build_acled_summary(con, iso3: str, today: Optional[date] = None) -> Optional[dict[str, Any]]:
    """Deaths by month and violent-event counts for the last twelve months.

    Every figure is for complete calendar months, and a month the source has
    no row for is reported as missing, never as zero. Returns None when ACLED
    holds nothing for the country.
    """

    today = today or date.today()
    this_month = f"{today.year:04d}-{today.month:02d}"
    window = [_month_add(this_month, -k) for k in range(12, 0, -1)]
    iso = (iso3 or "").upper()

    deaths: dict[str, int] = {}
    try:
        for ym, v in con.execute(
            """
            SELECT substr(CAST(month AS VARCHAR), 1, 7), MAX(fatalities)
            FROM acled_monthly_fatalities
            WHERE upper(iso3) = ? AND substr(CAST(month AS VARCHAR), 1, 7) BETWEEN ? AND ?
            GROUP BY 1
            """,
            [iso, window[0], window[-1]],
        ).fetchall():
            if v is not None:
                deaths[ym] = int(v)
    except Exception as exc:  # noqa: BLE001 - an unread table is stated below
        log.warning("ACLED deaths unread for %s: %s", iso, exc)

    cols = [c for c, _ in _VIOLENT_TYPES + _OTHER_TYPES]
    events: dict[str, dict[str, int]] = {}
    events_read = True
    try:
        for row in con.execute(
            f"""
            SELECT substr(ym, 1, 7), deaths_total, events_violent, {', '.join(cols)}
            FROM acled_country_month_features
            WHERE upper(iso3) = ? AND substr(ym, 1, 7) BETWEEN ? AND ?
            """,  # noqa: S608 - column names are the constants above
            [iso, window[0], window[-1]],
        ).fetchall():
            events[row[0]] = {
                k: int(v or 0) for k, v in zip(["events_violent", *cols], row[2:])
            }
            # The monthly deaths table has no row for most quiet months; the
            # event table, built from the same ACLED events, has one for every
            # month it covers, and its total fills the gap.
            if row[1] is not None:
                deaths.setdefault(row[0], int(row[1]))
    except Exception as exc:  # noqa: BLE001
        events_read = False
        log.warning("ACLED event counts unread for %s: %s", iso, exc)

    if not deaths and not events:
        return None
    return {
        "inputs_version": INPUTS_VERSION,
        "window": window,
        "deaths": deaths,
        "events": events,
        "events_read": events_read,
    }


def _change(cur: int, prev: int) -> str:
    if prev > 0:
        return f"{(cur - prev) / prev * 100:+.0f}% on the 3 months before"
    return "none in the 3 months before" if cur > 0 else "none in the 3 months before either"


def format_acled_summary(s: dict[str, Any]) -> str:
    window: list[str] = s["window"]
    deaths: dict[str, int] = s["deaths"]
    events: dict[str, dict[str, int]] = s["events"]
    lines = [f"Source: ACLED, complete months only, {window[0]} to {window[-1]}."]

    if deaths:
        lines.append("- Deaths by month: " + ", ".join(
            f"{m} {deaths[m]:,}" if m in deaths else f"{m} no data" for m in window))
        missing = [m for m in window if m not in deaths]
        if not missing:
            last3 = sum(deaths[m] for m in window[-3:])
            prior3 = sum(deaths[m] for m in window[-6:-3])
            lines.append(f"- Deaths, 12 months: {sum(deaths.values()):,}; "
                         f"last 3 months: {last3:,} ({_change(last3, prior3)})")
    else:
        lines.append("- Deaths: no ACLED figure held for these months. This is not a zero.")

    if events:
        covered = [m for m in window if m in events]

        def total(key: str, months: list[str]) -> int:
            return sum(events.get(m, {}).get(key, 0) for m in months)

        span = "12 months" if len(covered) == 12 else f"the {len(covered)} of 12 months held"
        lines.append(f"- Violent events (battles, explosions, attacks on civilians), "
                     f"{span}: {total('events_violent', covered):,}")
        if all(m in covered for m in window[-6:]):
            last3 = total("events_violent", window[-3:])
            prior3 = total("events_violent", window[-6:-3])
            lines.append(f"- Violent events, last 3 months: {last3:,} ({_change(last3, prior3)})")
        lines.append(f"- By type, {span}: " + ", ".join(
            f"{label} {total(key, covered):,}" for key, label in _VIOLENT_TYPES))
        lines.append(f"- Unrest, counted apart, {span}: " + ", ".join(
            f"{label} {total(key, covered):,}" for key, label in _OTHER_TYPES))
    elif s.get("events_read"):
        lines.append("- Event counts: ACLED holds none for this country in these months.")
    else:
        lines.append("- Event counts: could not be read this month. This is not a zero.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Floods, drought, cyclones
# ---------------------------------------------------------------------------


def reported_impact(con, iso3: str, hazard: str, today: Optional[date] = None) -> dict[str, Any]:
    """Reported people affected, one line per month. Never GDACS exposure.

    The people-affected machine (``haz_resolutions``) is read first: it holds
    the reported figure per month and separates "nothing happened" from "no
    figure found". A database without it falls back to reported rows of
    ``facts_resolved``, whose record is short, and says so.
    """

    today = today or date.today()
    last = _month_add(f"{today.year:04d}-{today.month:02d}", -1)
    iso = (iso3 or "").upper()
    try:
        rows = con.execute(
            """
            SELECT printf('%04d-%02d', year, month) AS ym, status, value
            FROM haz_resolutions
            WHERE upper(iso3) = ? AND hazard = ? AND printf('%04d-%02d', year, month) <= ?
            ORDER BY 1
            """,
            [iso, hazard, last],
        ).fetchall()
    except Exception as exc:  # noqa: BLE001 - absent from an older or public DB
        log.debug("haz_resolutions unread for %s/%s: %s", iso, hazard, exc)
        rows = []
    if rows:
        hit = [(ym, float(v)) for ym, st, v in rows
               if st == "RESOLVED_VALUE" and v is not None and float(v) > 0]
        return {
            "source": "Fred's record of reported people affected (EM-DAT, ReliefWeb, IFRC, IDMC)"
            if hazard != "DR" else
            "Fred's drought record: monthly RISE in people in IPC Phase 3 or worse",
            "record": f"{rows[0][0]} to {rows[-1][0]}",
            "months_with_reported_impact": len(hit),
            "months_with_none": sum(1 for r in rows if r[1] == "RESOLVED_ZERO"),
            "months_with_no_figure_found": sum(1 for r in rows if r[1] == "NO_DATA"),
            "latest_months_with_impact": [
                {"month": ym, "people": round(v)} for ym, v in hit[-MAX_IMPACT_MONTHS:][::-1]],
            "largest_month": (lambda m: {"month": m[0], "people": round(m[1])})(
                max(hit, key=lambda t: t[1])) if hit else None,
        }
    try:
        rows = con.execute(
            """
            SELECT substr(CAST(ym AS VARCHAR), 1, 7) AS m, MAX(value)
            FROM facts_resolved
            WHERE upper(iso3) = ? AND hazard_code = ? AND lower(metric) IN ('affected', 'pa')
              AND value > 0 AND substr(CAST(ym AS VARCHAR), 1, 7) <= ?
            GROUP BY 1 ORDER BY 1 DESC LIMIT ?
            """,
            [iso, hazard, last, MAX_IMPACT_MONTHS],
        ).fetchall()
    except Exception as exc:  # noqa: BLE001
        log.warning("reported impact unread for %s/%s: %s", iso, hazard, exc)
        return {"source": "none", "notes": "Reported impact could not be read. This is not a zero."}
    if not rows:
        return {"source": "none",
                "notes": "No reported-impact record is held for this country and hazard. "
                         "This is not a zero."}
    return {
        "source": "IFRC reports",
        "latest_months_with_impact": [{"month": m, "people": round(float(v))} for m, v in rows],
        "notes": "A short, partial record. A month not listed is not a zero.",
    }


def alert_history(con, iso3: str, hazard: str, today: Optional[date] = None) -> dict[str, Any]:
    """Orange and Red GDACS alerts by season, for the six months ahead."""

    from forecaster.gdacs_history import (
        gdacs_calendar_series,
        recent_alert_months,
        seasonal_frequency,
    )

    today = today or date.today()
    series = gdacs_calendar_series(con, iso3, hazard, today=today)
    if not series["history_available"]:
        return {"notes": f"Alert history unavailable: {series['unavailable_reason']}. "
                         "This is not a zero."}
    freq = seasonal_frequency(series["months"])
    ahead = [(today.month + k - 1) % 12 + 1 for k in range(1, 7)]
    out: dict[str, Any] = {
        "source": "GDACS Orange or Red alerts",
        "record": f"{series['window_start']} to {series['window_end']}",
        "alert_months": f"{series['complete_event_months']} of {series['complete_total_months']}",
        "years_with_an_alert_by_month_ahead": {
            _ABBR[m - 1]: f"{freq[m]['years_with_event']} of {freq[m]['years_observed']} years"
            for m in ahead
        },
    }
    try:
        out["latest_alert_months"] = [
            f"{r['ym']} {r['alertlevel']}" + (" (month in progress)" if r["in_progress"] else "")
            for r in recent_alert_months(con, iso3, hazard, today=today)
        ]
    except Exception as exc:  # noqa: BLE001
        log.warning("recent alerts unread for %s/%s: %s", iso3, hazard, exc)
        out["latest_alert_months"] = "could not be read"
    if series["provisional_months"]:
        out["notes"] = ("GDACS may still publish alerts for "
                        + ", ".join(series["provisional_months"])
                        + "; do not read these months as quiet.")
    return out


def natural_hazard_features(con, iso3: str, hazard: str,
                            today: Optional[date] = None) -> dict[str, Any]:
    return {
        "reported_impact": reported_impact(con, iso3, hazard, today),
        "past_alerts": alert_history(con, iso3, hazard, today),
    }


# ---------------------------------------------------------------------------
# Outside forecasts
# ---------------------------------------------------------------------------

_SOURCES = (("views_", "VIEWS"), ("cf_", "conflictforecast.org"), ("cast_", "ACLED CAST"))


def drop_stale_forecasts(forecasts: Optional[dict[str, Any]],
                         today: Optional[date] = None) -> Optional[dict[str, Any]]:
    """Remove each source older than ``MAX_FORECAST_AGE_DAYS`` and record that
    it was removed, so the prompt can say so."""

    if not forecasts:
        return forecasts
    today = today or date.today()
    out = dict(forecasts)
    left_out: list[str] = []
    for prefix, name in _SOURCES:
        issued = out.get(f"{prefix}issue_date")
        if not issued:
            continue
        try:
            age = (today - date.fromisoformat(str(issued)[:10])).days
        except ValueError:
            continue
        if age > MAX_FORECAST_AGE_DAYS:
            out = {k: v for k, v in out.items() if not k.startswith(prefix)}
            left_out.append(f"{name} (newest issue {str(issued)[:10]}, {age} days old)")
    out["inputs_version"] = INPUTS_VERSION
    out["left_out"] = left_out
    return out


def forecast_closing(forecasts: dict[str, Any], *, has_views: bool, has_cf: bool,
                     has_cast: bool) -> str:
    """The closing paragraph, naming only what the model was given."""

    parts: list[str] = []
    if forecasts.get("left_out"):
        parts.append("Left out as too old to be a current outlook: "
                     + "; ".join(forecasts["left_out"]) + ".")
    if has_views:
        parts.append("VIEWS counts deaths in conflicts that involve a state. A low VIEWS figure "
                     "says nothing about communal, criminal or militia violence.")
    if has_cf:
        parts.append("conflictforecast.org is driven by news and is the better of the two at "
                     "sudden shifts." if has_views else
                     "conflictforecast.org is driven by news text.")
    if has_cast:
        parts.append("ACLED CAST forecasts event counts, not deaths.")
    if has_views or has_cf or has_cast:
        parts.append("Weigh these against the evidence. They are inputs, not substitutes for "
                     "your own judgment.")
    return "\n" + " ".join(parts) if parts else ""
