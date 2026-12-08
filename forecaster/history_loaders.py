# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Resolver history / base-rate loaders and prompt formatters (moved verbatim from cli.py)."""

from __future__ import annotations

import csv
import functools
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb

from pythia.db.schema import connect
from pythia.tools._db_utils import column_exists

from .aggregators import _pythia_db_path_from_config
from .month_utils import _parse_month_key, _sanitize_month_series


COUNTRIES_CSV = Path(__file__).resolve().parents[1] / "resolver" / "data" / "countries.csv"


NATURAL_HAZARD_CODES = {"FL", "DR", "TC", "HW"}


IDMC_HZ_MAP = {"ACE", "DI"}


def _load_idmc_conflict_flow_history_summary(
    con,
    iso3: str,
    hazard_code: str,
) -> Dict[str, Any]:
    """
    Best-effort IDMC/DTM conflict displacement history.

    NOT on the SPD base-rate path any more. ``_build_history_summary`` routed
    ACE/PA here until July 2026; the dict below carries no ``type``, so
    ``_format_base_rate_for_prompt`` fell through to its legacy JSON-dump
    branch and ACE/PA prompts got a raw blob instead of a curated block. Both
    conflict metrics now go through ``_build_conflict_base_rate``. Retained as
    a re-export (``forecaster.cli`` still exposes the name).

    Two caveats if you ever put it back on a prompt path: the query does NOT
    exclude the current partial calendar month (see the conflict-base-rate
    entry in CLAUDE.md's Known failure modes), and the shape needs a ``type``
    plus a matching renderer branch.

    Reads per-month flows from facts_deltas for conflict hazards:
      - metric ∈ {new_displacements, idp_displacement_new_dtm, idp_displacement_flow_idmc}
      - series_semantics = 'new'
      - iso3 and hazard_code filtered.

    Returns a summary dict with:
      - source: "IDMC"
      - history_length_months: number of months with non-zero flow
      - recent_mean: mean over the last up-to-6 months
      - recent_max: max over the full window
      - trend: crude "increasing" / "decreasing" / "flat" based on first vs last month
      - last_6m_values: list of {"ym", "value"} for up to the last 6 months
      - data_quality: "medium" (we’re using delta flows only)
      - notes: short explanation of what we used.
    """
    iso3_up = (iso3 or "").upper().strip()
    hz_up = (hazard_code or "").upper().strip()

    if not iso3_up or not hz_up:
        return {
            "source": "IDMC",
            "history_length_months": 0,
            "recent_mean": None,
            "recent_max": None,
            "trend": "uncertain",
            "last_6m_values": [],
            "data_quality": "low",
            "notes": "Missing iso3 or hazard_code for IDMC conflict PA history.",
        }

    try:
        rows = con.execute(
            """
            SELECT
                ym,
                SUM(
                    CASE
                        WHEN lower(metric) = 'new_displacements'
                             THEN COALESCE(value_new, 0)
                        WHEN lower(metric) = 'idp_displacement_new_dtm'
                             THEN COALESCE(value_new, 0)
                        WHEN lower(metric) = 'idp_displacement_flow_idmc'
                             THEN COALESCE(value_new, 0)
                        ELSE 0
                    END
                ) AS flow_value
            FROM facts_deltas
            WHERE upper(iso3) = ?
              -- IDMC conflict displacement only (hazard ACE since Oct 2026);
              -- an IDU row is the pre-fix all-cause sum and is never read.
              AND upper(hazard_code) = 'ACE' AND ? IS NOT NULL
              AND lower(series_semantics) = 'new'
              AND lower(metric) IN (
                'new_displacements',
                'idp_displacement_new_dtm',
                'idp_displacement_flow_idmc'
              )
            GROUP BY ym
            ORDER BY ym
            """,
            [iso3_up, hz_up],
        ).fetchall()
    except Exception as exc:  # noqa: BLE001
        logging.warning(
            "IDMC conflict PA history query failed for %s/%s: %s",
            iso3_up,
            hz_up,
            exc,
        )
        return {
            "source": "IDMC",
            "history_length_months": 0,
            "recent_mean": None,
            "recent_max": None,
            "trend": "uncertain",
            "last_6m_values": [],
            "data_quality": "low",
            "notes": f"IDMC history unavailable due to query error: {type(exc).__name__}",
        }

    logging.debug("IDMC displacement query for %s/%s: %d rows", iso3_up, hz_up, len(rows))

    if not rows:
        return {
            "source": "IDMC",
            "history_length_months": 0,
            "recent_mean": None,
            "recent_max": None,
            "trend": "uncertain",
            "last_6m_values": [],
            "data_quality": "low",
            "notes": "No IDMC/DTM displacement flow history found in facts_deltas.",
        }

    month_to_value: Dict[str, float] = {}
    for ym_val, flow_val in rows:
        try:
            v = float(flow_val or 0.0)
        except Exception:
            v = 0.0
        if v == 0:
            continue
        month_to_value[str(ym_val)] = v

    month_to_value, dropped_future, unparseable_keys = _sanitize_month_series(month_to_value)
    if not month_to_value:
        summary_empty: Dict[str, Any] = {
            "source": "IDMC",
            "history_length_months": 0,
            "recent_mean": None,
            "recent_max": None,
            "trend": "uncertain",
            "last_6m_values": [],
            "data_quality": "low",
            "notes": "IDMC displacement flows found but all were zero or filtered out.",
        }
        sanity_empty: Dict[str, Any] = {}
        if dropped_future:
            sanity_empty["dropped_future_months"] = dropped_future
        if unparseable_keys:
            sanity_empty["unparseable_month_keys"] = unparseable_keys
        if sanity_empty:
            summary_empty["_sanity"] = sanity_empty
        return summary_empty

    ordered_items = sorted(month_to_value.items())
    history: list[Dict[str, Any]] = [{"ym": k, "value": v} for k, v in ordered_items]
    values: list[float] = [float(v) for _k, v in ordered_items]

    n = len(history)
    last_6 = history[-6:]
    recent_window = values[-6:]
    recent_mean = sum(recent_window) / len(recent_window) if recent_window else None
    recent_max = max(values) if values else None

    trend = "flat"
    if len(values) >= 2:
        if values[-1] > values[0]:
            trend = "increasing"
        elif values[-1] < values[0]:
            trend = "decreasing"

    summary: Dict[str, Any] = {
        "source": "IDMC",
        "history_length_months": n,
        "recent_mean": recent_mean,
        "recent_max": recent_max,
        "trend": trend,
        "last_6m_values": last_6,
        "data_quality": "medium",
        "notes": (
            "IDMC/DTM monthly displacement flows (facts_deltas) used as the conflict PA base rate."
        ),
    }
    sanity: Dict[str, Any] = {}
    if dropped_future:
        sanity["dropped_future_months"] = dropped_future
    if unparseable_keys:
        sanity["unparseable_month_keys"] = unparseable_keys
    if sanity:
        summary["_sanity"] = sanity
    return summary


_HAZARD_DISPLAY_NAMES: Dict[str, str] = {
    "FL": "Flood",
    "DR": "Drought",
    "TC": "Tropical Cyclone",
    "HW": "Heat Wave",
    "ACE": "Armed Conflict",
    "DI": "Displacement Inflow",
}


def _build_gdacs_event_history(
    iso3: str,
    hazard_code: str,
) -> Dict[str, Any] | None:
    """Build GDACS event occurrence history for natural hazard base rate support.

    Queries facts_resolved for event_occurrence metric (binary 1/0) and
    alertlevel (Green/Orange/Red) for the given country + hazard.

    Only applicable for FL, DR, TC hazards.

    Returns None when GDACS has no row for the HAZARD at all. A country with
    no row in a month GDACS covered had no qualifying event, so it gets a
    history of quiet months, not None.
    """
    iso3_up = (iso3 or "").upper().strip()
    hz_up = (hazard_code or "").upper().strip()

    if hz_up not in ("FL", "DR", "TC"):
        return None

    from .gdacs_history import gdacs_calendar_series, seasonal_frequency

    con = connect(read_only=True)
    try:
        series = gdacs_calendar_series(con, iso3_up, hz_up)
    except Exception:
        return None
    finally:
        con.close()

    if not series["window_start"]:
        return None

    # Every calendar month of the source's window counts once; see
    # forecaster/gdacs_history.py for why rows and the country's own span
    # were the wrong denominator and window.
    events_sorted = series["months"]
    total_months = series["total_months"]
    # Prompt 12: the rate is over complete months; provisional months (GDACS
    # may still publish alerts for them) are listed apart, never as quiet.
    provisional = list(series.get("provisional_months") or [])
    complete_total = series.get("complete_total_months", total_months)
    event_months = series.get("complete_event_months", series["event_months"])
    event_rate = event_months / complete_total if complete_total > 0 else 0.0
    first_ym = series["window_start"]
    last_ym = series["window_end"]

    alert_counts: Dict[str, int] = {}
    for e in events_sorted:
        if e["occurred"] and e["alertlevel"] and not e.get("provisional"):
            alert_counts[e["alertlevel"]] = alert_counts.get(e["alertlevel"], 0) + 1

    seasonal = seasonal_frequency(events_sorted)
    recent_12 = events_sorted[-12:]

    return {
        "type": "gdacs_event_history",
        "iso3": iso3_up,
        "hazard_code": hz_up,
        "data_range": f"{first_ym} to {last_ym}",
        "total_months": total_months,
        "event_months": event_months,
        "complete_total_months": complete_total,
        "provisional_months": provisional,
        "event_rate_pct": round(event_rate * 100, 1),
        "alert_distribution": alert_counts,
        "seasonal": seasonal,
        "recent_12": recent_12,
        "history_available": series["history_available"],
        "unavailable_reason": series["unavailable_reason"],
    }


def _months_between(a: str, b: str):
    """Whole months from YYYY-MM ``a`` to YYYY-MM ``b``; None if either is unreadable."""
    try:
        return (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])
    except (TypeError, ValueError, IndexError):
        return None



def _conflict_ladder_lines(rungs: list) -> list[str]:
    """How an ACE/PA question resolves, and which source answered each month
    shown. Generated from ``base_rate_spd``'s ladder, never written by hand."""
    try:
        from pythia.tools.base_rate_spd import CONFLICT_LADDER, CONFLICT_RUNG_LABEL  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return []
    order = ", then ".join(CONFLICT_RUNG_LABEL[r] for r in CONFLICT_LADDER)
    lines = [
        f"  This question resolves on the best reported figure: {order}. "
        "A DTM figure is the rise in the displaced population between two "
        "close survey rounds, so it is a floor on new displacement."
    ]
    shown = []
    for r in rungs:
        rung = r.get("rung")
        value = r.get("value")
        if value is None:
            continue
        if rung == "zero":
            src = "no displacement (IDMC regular reporter, month bracketed by later reports)"
        else:
            src = CONFLICT_RUNG_LABEL.get(rung, str(rung))
        floor = "at least " if r.get("lower_bound") else ""
        shown.append(f"{r.get('ym')} {floor}{float(value):,.0f} ({src})")
    if shown and any(r.get("rung") not in ("idmc", "zero") for r in rungs):
        lines.append("  Months shown, by source: " + "; ".join(shown) + ".")
    return lines

def _format_base_rate_for_prompt(
    history_summary: Dict[str, Any],
    forecast_keys: list[str],
    iso3: str = "",
    hazard_code: str = "",
    metric: str = "",
) -> str:
    """Format a base-rate dict into a human-readable prompt block.

    Handles fewsnet_phase3, seasonal_profile, conflict_trajectory,
    no_base_rate, and legacy dict formats (falls back to JSON dump).

    ``metric`` is optional and only affects ``conflict_trajectory``, where the
    same summary serves two questions: it puts the series the question actually
    resolves against first and names it as the prior anchor (PA resolves on
    IDMC displacement, FATALITIES on ACLED). Omitting it keeps the historical
    fatalities-first order, so existing callers render exactly as before.
    """
    summary_type = history_summary.get("type", "")
    iso3_up = (iso3 or "").upper().strip()
    hz_up = (hazard_code or "").upper().strip()
    metric_up = (metric or "").upper().strip()

    country_name = _load_country_names().get(iso3_up, iso3_up)
    hazard_display = _HAZARD_DISPLAY_NAMES.get(hz_up, hz_up)

    # Determine which calendar months the forecast covers
    forecast_months: list[int] = []
    for k in forecast_keys:
        parsed = _parse_month_key(k)
        if parsed:
            forecast_months.append(parsed.month)

    _MONTH_NAMES = {
        1: "January", 2: "February", 3: "March", 4: "April",
        5: "May", 6: "June", 7: "July", 8: "August",
        9: "September", 10: "October", 11: "November", 12: "December",
    }

    def _fmt(n: Any) -> str:
        """Format a number with comma separators, or return 'N/A'."""
        if n is None:
            return "N/A"
        try:
            return f"{int(n):,}"
        except (TypeError, ValueError):
            return str(n)

    if summary_type == "fewsnet_phase3":
        if history_summary.get("error"):
            # Loader-level failure (e.g. DB unavailable) — say so explicitly
            # instead of rendering a false "0% coverage" history.
            return (
                "RESOLVER HISTORY (FEWS NET IPC Phase 3+, Current Situation):\n"
                "History unavailable this run (data loader error — not evidence "
                "of missing FEWS NET coverage). Treat the base rate as uncertain."
            )
        source = history_summary.get("source", "FEWSNET_IPC")
        observed = history_summary.get("observed_months", 0)
        total = history_summary.get("history_length_months", 36)
        coverage = history_summary.get("coverage_pct", 0)
        recent_mean = history_summary.get("recent_mean")
        recent_max = history_summary.get("recent_max")
        trend = history_summary.get("trend", "unknown")
        trend_pct = history_summary.get("trend_pct")
        data_quality = history_summary.get("data_quality", "unknown")
        last_6m = history_summary.get("last_6m_values", [])

        def _rng(value: Any, high: Any) -> str:
            """A FEWS NET figure is the lower bound of a published range."""
            if high is not None and value is not None and float(high) > float(value):
                return f"{_fmt(value)} to {_fmt(high)}"
            return _fmt(value)

        label = history_summary.get("source_label") or "FEWS NET IPC"
        window = history_summary.get("window")
        window_txt = f" ({window})" if window else ""
        lines = [
            f"RESOLVER HISTORY ({label} Phase 3+, Current Situation):",
            f"Phase 3+ population reported in {observed} of the last {total} months"
            f"{window_txt} ({coverage:.0f}% coverage).",
        ]
        if history_summary.get("values_are_range_lower_bounds"):
            # The upper-bound clause is written only when a figure below
            # carries one: before the 11 October 2026 ingest no row did, and
            # every prompt promised a "to" figure that never appeared.
            shown = [history_summary.get("last_observed") or {}]
            shown += list(last_6m) + list(history_summary.get("projections") or [])
            any_range = any(
                e.get("value") is not None and e.get("value_high") is not None
                and float(e["value_high"]) > float(e["value"])
                for e in shown
            )
            lines.append(
                "Each FEWS NET figure is the LOWER bound of the population range FEWS NET "
                "publishes (for example \"1.0 - 2.49 million\" is stored as 1,000,000)"
                + ("; the upper bound is shown after \"to\" where FEWS NET gave one."
                   if any_range else ".")
                + " The question resolves on the lower bound."
            )

        # The newest observation, with its month and age. The six-month
        # table below can be all null while an older figure stands.
        last_obs = history_summary.get("last_observed")
        if last_obs:
            age = last_obs.get("months_before_forecast")
            age_txt = (
                "" if age is None else
                " (the month of this forecast)" if age == 0 else
                f" ({age} month{'s' if age != 1 else ''} before this forecast)"
            )
            pub = f", {last_obs['publisher']}" if last_obs.get("publisher") else ""
            lines.append(
                f"Last observed value: {last_obs['ym']}: "
                f"{_rng(last_obs['value'], last_obs.get('value_high'))}{age_txt}{pub}"
            )
        else:
            latest = None
            for entry in reversed(last_6m):
                if entry.get("value") is not None:
                    latest = entry
                    break
            if latest:
                lines.append(
                    f"Latest value: {latest['ym']}: {_rng(latest['value'], latest.get('value_high'))}"
                )

        if recent_mean is not None:
            lines.append(f"Recent 6-month average (observed only): {_fmt(recent_mean)}")
        if recent_max is not None:
            lines.append(f"Peak (recent 6 months): {_fmt(recent_max)}")

        trend_str = trend
        if trend_pct is not None:
            trend_str = f"{trend} ({'+' if trend_pct > 0 else ''}{trend_pct:.0f}% over 12 months)"
        lines.append(f"Trend: {trend_str}")
        quality_txt = f"Data quality: {data_quality} ({coverage:.0f}% monthly coverage"
        if last_obs and (last_obs.get("months_before_forecast") or 0) > 3:
            quality_txt += f"; no observation since {last_obs['ym']}"
        lines.append(quality_txt + ")")

        lines.append("")
        lines.append("Recent values (null = no FEWS NET assessment that month):")

        # Format last 6 months in 2 rows of 3
        for i in range(0, len(last_6m), 3):
            chunk = last_6m[i:i+3]
            parts = []
            for entry in chunk:
                val = (
                    "null" if entry.get("value") is None
                    else _rng(entry["value"], entry.get("value_high"))
                )
                parts.append(f"  {entry['ym']}: {val:<12}")
            lines.append(" | ".join(parts))

        lines.append("")
        projections = history_summary.get("projections") or []
        if projections:
            lines.append(
                "Projections (Most Likely scenario, a FORECAST by the analysts, not an "
                "observation; the question resolves on the Current Situation figure):"
            )
            lines.append(
                "  " + " | ".join(
                    f"{p['ym']}: {_rng(p['value'], p.get('value_high'))}" for p in projections[:6]
                )
            )
            lines.append("")
        lines.append(
            "Note: Months marked 'null' mean FEWS NET did not publish a Current "
            "Situation assessment for this country that month. This does NOT mean "
            "zero food insecurity. Your forecast should interpolate through gaps "
            "using the surrounding observed values and seasonal patterns."
        )

        return "\n".join(lines)

    if summary_type == "seasonal_profile":
        source = history_summary.get("source", "IFRC")
        data_range = history_summary.get("data_range", "unknown")
        years = history_summary.get("years_of_data", 0)
        months_data = history_summary.get("months", {})

        lines = [
            f"BASE RATE: {country_name} {hazard_display} ({hz_up}) people affected "
            f"— {source} data from {data_range} ({years} years)",
            "",
            "Seasonal profile for your forecast months:",
        ]

        # Find the longest month name for alignment
        month_names_for_forecast = [_MONTH_NAMES.get(m, str(m)) for m in forecast_months]
        max_name_len = max((len(n) for n in month_names_for_forecast), default=10)

        for cal_month in forecast_months:
            month_name = _MONTH_NAMES.get(cal_month, str(cal_month))
            m_data = months_data.get(cal_month) or months_data.get(str(cal_month)) or {}
            n_obs = m_data.get("n_observations", 0)
            lines.append(
                f"  {month_name + ':':<{max_name_len + 1}} "
                f"min={_fmt(m_data.get('min', 0))}, "
                f"max={_fmt(m_data.get('max', 0))}, "
                f"avg={_fmt(m_data.get('mean', 0))}, "
                f"median={_fmt(m_data.get('median', 0))} "
                f"({n_obs} obs)"
            )

        lines.append("")
        lines.append(
            "Note: These are historical monthly values across all available years. "
            "Use as your prior anchor, then update with current signals."
        )
        return "\n".join(lines)

    if summary_type == "conflict_trajectory":
        fat = history_summary.get("fatalities", {})
        disp = history_summary.get("displacements", {})
        as_of_ym = str(history_summary.get("as_of_ym") or "")

        def _series_block(
            series: Dict[str, Any],
            *,
            label: str,
            default_source: str,
            unit_suffix: str,
            empty_note: str,
            is_anchor: bool,
        ) -> list[str]:
            heading = f"{label} ({series.get('source', default_source)})"
            if is_anchor:
                heading += " — THIS QUESTION'S SERIES"
            if series.get("last_month") is None:
                return [f"{heading}: {series.get('note', empty_note)}"]

            last = series["last_month"]
            last_ym = str(last.get("ym", "?"))
            recent = [str(e.get("ym")) for e in (series.get("last_6m") or [])][-3:]
            consecutive = len(recent) == 3 and all(
                _months_between(recent[i], recent[i + 1]) == 1 for i in range(2)
            )
            window_word = (
                "prior 3-month window" if consecutive or len(recent) < 3
                else "the 3 reports before them"
            )
            trend_pct = series.get("trend_pct")
            trend_dir = series.get("trend_direction", "unknown")
            if trend_pct == "new_activity":
                trend_str = "new activity (no prior baseline)"
            elif trend_pct is not None:
                trend_str = (
                    f"{trend_dir} ({'+' if trend_pct > 0 else ''}{trend_pct}% "
                    f"vs {window_word})"
                )
            elif series.get("trend_note"):
                trend_str = str(series["trend_note"])
            else:
                trend_str = "insufficient data for trend"

            # Name the month and its age. A source that reports irregularly
            # (IDMC) can have its latest month half a year back, and calling
            # that "Last month" told the model it was current (Oct 2026).
            age = _months_between(last_ym, as_of_ym)
            if age is None or age == 1:
                last_label = f"Last month ({last_ym})"
            else:
                last_label = (
                    f"Latest month reported ({last_ym}, {age} months before this forecast)"
                )
            if consecutive or len(recent) < 3:
                avg_label = "3-month avg"
            else:
                avg_label = f"Average of the last 3 months reported ({recent[0]} to {recent[-1]})"
            out = [
                f"{heading}:",
                f"  {last_label}: {_fmt(last.get('value'))}{unit_suffix}",
                f"  {avg_label}: {_fmt(series.get('trailing_3m_avg'))}/month",
                f"  Trend: {trend_str}",
            ]
            if series.get("latest_settled_month"):
                settled_line = (
                    f"  Latest settled month: {series['latest_settled_month']}. IDMC reports "
                    "late; later months are not yet settled and are UNKNOWN, not quiet."
                )
                if series.get("regular_reporter") is False:
                    settled_line += (
                        f" IDMC reported this country in {series.get('n_reported_12m', 0)} of "
                        "the last 12 months, so a month with no report is unknown, not zero."
                    )
                out.append(settled_line)
            if is_anchor and series.get("rungs") is not None:
                out.extend(_conflict_ladder_lines(series.get("rungs") or []))
            if series.get("n_negative_dropped"):
                out.append(
                    f"  ({series['n_negative_dropped']} negative monthly value(s) left out: "
                    "a monthly flow cannot be negative)"
                )
            return out

        # PA resolves on displacement, FATALITIES on fatalities. Lead with the
        # series the question is actually scored against; the other stays as
        # conflict context. With no metric supplied, keep the legacy order.
        anchor = "displacements" if metric_up == "PA" else "fatalities"
        blocks = {
            "fatalities": lambda: _series_block(
                fat,
                label="Fatalities",
                default_source="ACLED",
                unit_suffix="",
                empty_note="No ACLED fatalities data available.",
                is_anchor=(anchor == "fatalities" and bool(metric_up)),
            ),
            "displacements": lambda: _series_block(
                disp,
                label="Displacement",
                default_source="IDMC",
                unit_suffix=" new displacements",
                empty_note="No IDMC displacement data available.",
                is_anchor=(anchor == "displacements" and bool(metric_up)),
            ),
        }
        order = (
            ["displacements", "fatalities"]
            if anchor == "displacements"
            else ["fatalities", "displacements"]
        )

        lines = [
            f"BASE RATE: {country_name} {hazard_display} ({hz_up}) — recent trajectory",
        ]
        for key in order:
            lines.append("")
            lines.extend(blocks[key]())

        lines.append("")
        lines.append(
            "Note: Conflict base rates reflect recent trajectory, not seasonal patterns. "
            "Use as your prior anchor."
        )
        return "\n".join(lines)

    if summary_type == "no_base_rate":
        note = history_summary.get("note", "No base rate available for this hazard.")
        return (
            f"BASE RATE: {country_name} {hazard_display} ({hz_up})\n"
            f"{note}"
        )

    # Legacy fallback: dump as JSON (backward compat for any unrecognised type)
    return (
        "Resolver history summary (Resolver is one imperfect source; "
        "ACLED strong, IDMC short, IFRC Montandon may be sparse):\n"
        "```json\n"
        f"{json.dumps(history_summary, default=str, indent=2)}\n"
        "```"
    )


# Publisher slug -> display name, for labelling a base rate with the source
# that actually produced it. Mirrors the publisher tiers in
# pythia/tools/compute_resolutions.py::_PUBLISHER_TIER_CASE.
_PA_PUBLISHER_LABELS: Dict[str, str] = {
    "ifrc": "IFRC",
    "ifrc_go": "IFRC",
    "ifrc_montandon": "IFRC",
    "idmc": "IDMC",
    "acled": "ACLED",
}


def _pa_metric_in_clause(column: str = "metric") -> str:
    """SQL ``lower(col) IN (...)`` over the PA metrics the resolver will score.

    Single-sourced from ``compute_resolutions`` — imported defensively with a
    literal fallback, matching how ``AGGREGATE_MODEL_NAMES`` is shared — so a
    base rate can never drift wider than the resolver that scores it. Pinned by
    forecaster/tests/test_base_rate_matches_resolution_source.py.
    """
    try:
        from pythia.tools.compute_resolutions import PA_FACTS_RESOLVED_METRICS as metrics
    except Exception:  # pragma: no cover - defensive, mirrors the literal above
        metrics = ("affected", "people_affected", "pa", "displaced")
    joined = ",".join(f"'{m}'" for m in metrics)
    return f"lower({column}) IN ({joined})"


def _seasonal_profile_source_label(publishers: set[str]) -> str:
    """Human-readable source label for the publishers behind a base rate.

    Falls back to "IFRC" only when no row carried a publisher — legacy rows
    predate the column being populated, and IFRC is the tier-0 natural-hazard
    PA source.
    """
    if not publishers:
        return "IFRC"
    names = {_PA_PUBLISHER_LABELS.get(p, p.upper()) for p in publishers}
    return ", ".join(sorted(names))


def _load_ifrc_pa_history(
    iso3: str,
    hazard_code: str,
    *,
    months: int = 36,
) -> Tuple[str, Dict[str, Any]]:
    """
    Load a 36-month reported 'people affected' history for a given
    ISO3 + Pythia hazard code.

    Queries facts_resolved over the SAME metrics the resolver will use to score
    a PA question, so the history can never anchor a model on a series it will
    not be scored against. ``in_need`` is deliberately excluded: GDACS writes it
    for FL/DR/TC and it is modelled population exposure, not reported impact
    (see docs/montandon_assessment.md).

    NOTE: this loader is currently unreached in production. Its only caller is
    :func:`_load_pa_history_block`, which nothing invokes —
    ``_build_history_summary`` routes natural-hazard PA to
    ``_build_natural_hazard_seasonal_profile`` instead. It is kept correct
    rather than deleted so wiring it back up cannot reintroduce the leak.
    """

    hz = (hazard_code or "").upper()

    try:
        con = connect(read_only=True)
    except Exception:
        return "", {"error": "missing_db", "history_rows_detail": [], "summary_text": ""}

    metric_clause = _pa_metric_in_clause()
    # Legacy DBs / minimal fixtures may lack the publisher column.
    publisher_expr = (
        "lower(COALESCE(f.publisher, ''))"
        if column_exists(con, "facts_resolved", "publisher")
        else "''"
    )
    try:
        # LIMIT over distinct months, not rows: several metrics can land in one
        # month, and a row-limited query silently returns fewer than `months`
        # months of history.
        rows = con.execute(
            f"""
            WITH recent_months AS (
                SELECT DISTINCT ym
                FROM facts_resolved
                WHERE iso3 = ? AND hazard_code = ? AND {metric_clause}
                ORDER BY ym DESC
                LIMIT ?
            )
            SELECT f.ym,
                   f.value,
                   COALESCE(f.source_id, '') AS source_id,
                   {publisher_expr} AS publisher_slug
            FROM facts_resolved f
            JOIN recent_months m ON f.ym = m.ym
            WHERE f.iso3 = ? AND f.hazard_code = ? AND {metric_clause}
            ORDER BY f.ym DESC
            """,
            [iso3, hz, months, iso3, hz],
        ).fetchall()
    except Exception as exc:
        con.close()
        return "", {
            "error": f"ifrc_query_error:{type(exc).__name__}",
            "history_rows_detail": [],
            "summary_text": "",
        }

    con.close()

    if not rows:
        return "", {"error": "no_history", "history_rows_detail": [], "summary_text": ""}

    history: List[Dict[str, Any]] = []
    values: List[float] = []
    for ym, pa_val, source_id, publisher in rows:
        ym_str = str(ym)
        v = float(pa_val or 0.0)
        history.append(
            {
                "ym": ym_str,
                "value": v,
                # Report the publisher that actually produced the row. Legacy
                # rows predate the column being populated; IFRC is the tier-0
                # natural-hazard PA source, so it is the right fallback.
                "source": _PA_PUBLISHER_LABELS.get(
                    publisher, publisher.upper() if publisher else "IFRC"
                ),
                "source_id": source_id,
            }
        )
        values.append(v)

    history_for_table = list(reversed(history))

    summary_lines: List[str] = [
        "### IFRC Montandon people affected — 36-month history (Resolver)",
        "",
        f"- Months available: {len(history)}",
        f"- Min monthly PA: {min(values):,.0f}",
        f"- Max monthly PA: {max(values):,.0f}",
    ]
    summary_lines.append("")
    summary_lines.append("| Month | People affected |")
    summary_lines.append("|-------|-----------------|")
    for row in history_for_table:
        summary_lines.append(f"| {row['ym']} | {row['value']:,.0f} |")
    summary = "\n".join(summary_lines)

    return summary, {
        "error": "",
        "history_rows_detail": history,
        "summary_text": summary,
    }


def _load_idmc_pa_history(
    iso3: str,
    hazard_code: str,
    *,
    months: int = 36,
) -> Tuple[str, Dict[str, Any]]:
    """
    Load a 36-month IDMC/DTM displacement history for conflict/displacement
    questions.

    Combines:
      - flows from facts_deltas (new_displacements, idp_displacement_new_dtm),
      - stocks from facts_resolved (idp_displacement_stock_dtm).

    We group by ym and sum flows; stocks are carried as-is per ym.
    """

    hz = (hazard_code or "").upper()
    if hz not in IDMC_HZ_MAP:
        return "", {"error": "no_mapping", "history_rows_detail": [], "summary_text": ""}

    try:
        con = duckdb.connect(_pythia_db_path_from_config(), read_only=True)
    except Exception:
        return "", {"error": "missing_db", "history_rows_detail": [], "summary_text": ""}

    try:
        flow_rows = con.execute(
            """
            SELECT
                ym,
                SUM(CASE WHEN lower(metric) = 'new_displacements'
                         THEN COALESCE(value_new, 0) ELSE 0 END) AS idmc_flow,
                SUM(CASE WHEN lower(metric) = 'idp_displacement_new_dtm'
                         THEN COALESCE(value_new, 0) ELSE 0 END) AS dtm_flow
            FROM facts_deltas
            WHERE iso3 = ?
              AND lower(series_semantics) = 'new'
              AND lower(metric) IN ('new_displacements', 'idp_displacement_new_dtm')
            GROUP BY ym
            ORDER BY ym DESC
            LIMIT ?
            """,
            [iso3, months],
        ).fetchall()

        stock_rows = con.execute(
            """
            SELECT ym, value AS stock_value
            FROM facts_resolved
            WHERE iso3 = ?
              AND lower(metric) = 'idp_displacement_stock_dtm'
            ORDER BY ym DESC
            LIMIT ?
            """,
            [iso3, months],
        ).fetchall()
    except Exception as exc:
        con.close()
        return "", {
            "error": f"idmc_query_error:{type(exc).__name__}",
            "history_rows_detail": [],
            "summary_text": "",
        }

    if not flow_rows and not stock_rows:
        con.close()
        return "", {"error": "no_history", "history_rows_detail": [], "summary_text": ""}

    stock_by_ym = {str(ym): float(stock or 0.0) for ym, stock in stock_rows}

    history: List[Dict[str, Any]] = []
    chosen_flow_values: List[float] = []
    stock_values: List[float] = []

    for ym, idmc_flow, dtm_flow in flow_rows:
        ym_str = str(ym)
        idmc_v = float(idmc_flow or 0.0)
        dtm_v = float(dtm_flow or 0.0)
        if idmc_v:
            chosen = idmc_v
            source = "IDMC"
        elif dtm_v:
            chosen = dtm_v
            source = "DTM"
        else:
            chosen = 0.0
            source = ""

        stock_v = stock_by_ym.get(ym_str, 0.0)

        history.append(
            {
                "ym": ym_str,
                "value": chosen,
                "value_flow": chosen,
                "value_stock": stock_v,
                "source": source or "IDMC/DTM",
                "flow_idmc": idmc_v,
                "flow_dtm": dtm_v,
            }
        )
        chosen_flow_values.append(chosen)
        stock_values.append(stock_v)

    con.close()

    if not history and not stock_values:
        return "", {"error": "no_history", "history_rows_detail": [], "summary_text": ""}

    history_for_table = list(reversed(history))

    summary_lines: List[str] = [
        "### IDMC/DTM displacement — 36-month history (Resolver)",
        "",
        f"- Months available: {len(history)}",
    ]
    if chosen_flow_values:
        summary_lines.append(
            f"- Flow (new displacements) min={min(chosen_flow_values):,.0f}, max={max(chosen_flow_values):,.0f}"
        )
    if stock_values:
        summary_lines.append(
            f"- Stock (IDPs, DTM) min={min(stock_values):,.0f}, max={max(stock_values):,.0f}"
        )
    summary_lines.append(
        "- Source selection: IDMC is used when available for a given month; DTM is used only when IDMC is missing."
    )
    summary_lines.append("")
    summary_lines.append("| Month | Flow (people displaced) | Stock (IDPs, DTM) | Source |")
    summary_lines.append("|-------|--------------------------|-------------------|--------|")
    for row in history_for_table:
        summary_lines.append(
            f"| {row['ym']} | {row['value_flow']:,.0f} | {row['value_stock']:,.0f} | {row['source']} |"
        )
    summary = "\n".join(summary_lines)

    return summary, {
        "error": "",
        "history_rows_detail": history,
        "summary_text": summary,
    }


def _load_acled_fatalities_history(
    iso3: str,
    *,
    months: int = 36,
) -> Tuple[str, Dict[str, Any]]:
    """
    Load a 36-month ACLED fatalities history for conflict questions.

    Reads ``acled_monthly_fatalities`` — deaths over ALL ACLED event types,
    the series ACE/FATALITIES questions resolve against. It used to try
    ``facts_resolved`` 'fatalities' first, which held the battles-only
    series (and, unfiltered by hazard, IFRC natural-hazard deaths).
    """

    try:
        con = duckdb.connect(_pythia_db_path_from_config(), read_only=True)
    except Exception:
        return "", {"error": "missing_db", "history_rows_detail": [], "summary_text": ""}

    history: List[Dict[str, Any]] = []
    values: List[float] = []
    try:
        rows2 = con.execute(
            """
            SELECT strftime(month, '%Y-%m') AS ym, fatalities, source
            FROM acled_monthly_fatalities
            WHERE iso3 = ?
            ORDER BY month DESC
            LIMIT ?
            """,
            [iso3, months],
        ).fetchall()
    except Exception as exc:
        con.close()
        return "", {
            "error": f"acled_query_error:{type(exc).__name__}",
            "history_rows_detail": [],
            "summary_text": "",
        }

    if not rows2:
        con.close()
        return "", {"error": "no_rows", "history_rows_detail": [], "summary_text": ""}

    for ym_str, fatalities, src in rows2:
        v = float(fatalities or 0)
        history.append({"ym": ym_str, "value": v, "source": src or "acled"})
        values.append(v)

    con.close()

    values_rev = list(reversed(values))
    summary_lines = [
        "### ACLED conflict fatalities — 36-month history (Resolver)",
        "",
        f"- Months available: {len(history)}",
        f"- Min monthly fatalities: {min(values_rev):,.0f}",
        f"- Max monthly fatalities: {max(values_rev):,.0f}",
    ]
    summary = "\n".join(summary_lines)

    return summary, {
        "error": "",
        "history_rows_detail": history,
        "summary_text": summary,
    }


def _load_pa_history_block(
    iso3: str,
    hazard_code: str,
    *,
    metric: str,
    months: int = 36,
) -> tuple[str, Dict[str, Any]]:
    """
    Dispatch to the appropriate history loader based on metric + hazard.

    - For metric='FATALITIES' → ACLED fatalities history.
    - For metric='PA' and conflict/displacement hazards (ACO/ACE/CU/DI) →
      IDMC/DTM displacement history.
    - For metric='PA' and natural hazards (FL/DR/TC/HW) → IFRC Montandon PA history.
    """

    hz = (hazard_code or "").upper()
    m = (metric or "").upper()

    if m == "FATALITIES":
        return _load_acled_fatalities_history(iso3, months=months)

    if m == "PA" and hz in IDMC_HZ_MAP:
        return _load_idmc_pa_history(iso3, hazard_code, months=months)

    if m == "PA" and hz in NATURAL_HAZARD_CODES:
        return _load_ifrc_pa_history(iso3, hazard_code, months=months)

    return "", {"error": "no_mapping", "history_rows_detail": [], "summary_text": ""}


@functools.lru_cache(maxsize=1)
def _load_country_names() -> dict[str, str]:
    names: dict[str, str] = {}
    try:
        with COUNTRIES_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                iso3 = (row.get("iso3") or "").strip().upper()
                name = (row.get("country_name") or "").strip()
                if iso3 and name:
                    names[iso3] = name
    except Exception:
        return {}
    return names
