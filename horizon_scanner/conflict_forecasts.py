# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Load conflict forecasts from DuckDB for prompt injection.

Provides :func:`load_conflict_forecasts` which queries the
``conflict_forecasts`` table and returns a dict ready to pass as the
``conflict_forecasts`` kwarg to ACE RC / triage prompt builders.

Also provides :func:`format_conflict_forecasts_for_prompt` which renders
the forecast data as a text block suitable for prompt injection.
"""

from __future__ import annotations

import logging
import os
from datetime import date, timedelta
from typing import Any, Optional

log = logging.getLogger(__name__)

_STALENESS_DAYS = 45

#: The one predicate every prompt reader applies: a forecast is served only
#: for a target month that has not passed. Filter on the TARGET month, never
#: on lead_months — lead is computed from the issue date, so on a frozen
#: vintage "leads 1 to 3" in September 2026 meant January to March 2026.
#: The resolver debug bundle imports this so its contradiction check runs
#: the same predicate the readers do.
SERVED_TARGET_FILTER_SQL = "target_month >= date_trunc('month', CURRENT_DATE)"


def _db_url() -> str:
    """Resolve the Pythia DuckDB URL."""
    url = os.getenv("PYTHIA_DB_URL", "").strip()
    if url:
        return url
    try:
        from pythia.config import load as load_config
        cfg = load_config()
        url = str((cfg.get("app") or {}).get("db_url", "")).strip()
        if url:
            return url
    except Exception:
        pass
    from resolver.db.duckdb_io import DEFAULT_DB_URL
    return DEFAULT_DB_URL


def load_conflict_forecasts(
    iso3: str,
    db_url: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Load latest conflict forecasts for a country.

    Returns a dict suitable for the ``conflict_forecasts`` parameter
    accepted by the ACE RC and triage prompt builders, or *None* if no
    data is available.

    Keys returned::

        views_fatalities  – list of {lead_months, value} for predicted fatalities
        views_p_gte25     – list of {lead_months, value} for P(≥25 BRD)
        views_issue_date  – forecast issue date (str)
        views_model       – model version string
        views_stale       – True if data is >45 days old

        cf_risk_3m        – armed conflict risk 3-month value
        cf_risk_12m       – armed conflict risk 12-month value
        cf_intensity_3m   – violence intensity 3-month value
        cf_issue_date     – forecast issue date (str)
        cf_stale          – True if data is >45 days old

        cast_total        – list of {lead_months, value} for total predicted events
        cast_battles      – list of {lead_months, value} for predicted battle events
        cast_erv          – list of {lead_months, value} for predicted ERV events
        cast_vac          – list of {lead_months, value} for predicted VAC events
        cast_issue_date   – forecast issue date (str)
        cast_stale        – True if data is >45 days old
    """
    try:
        from resolver.db.duckdb_io import get_db
    except Exception:
        log.debug("DuckDB helpers unavailable — skipping conflict forecast load.")
        return None

    db_url = db_url or _db_url()

    try:
        con = get_db(db_url)
    except Exception:
        log.debug("Could not connect to DuckDB at %s", db_url)
        return None

    try:
        # Check the table exists.
        tables = [
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main'"
            ).fetchall()
        ]
        if "conflict_forecasts" not in tables:
            return None

        # Fetch VIEWS forecasts (latest issue date).
        views_data = _load_views(con, iso3)

        # Fetch conflictforecast.org forecasts (latest issue date).
        cf_data = _load_conflictforecast_org(con, iso3)

        # Fetch ACLED CAST forecasts (latest issue date).
        cast_data = _load_acled_cast(con, iso3)

    except Exception as exc:
        log.warning("Failed to load conflict forecasts for %s: %s", iso3, exc)
        return None
    finally:
        pass  # Let the resolver connection cache manage lifecycle.

    if not views_data and not cf_data and not cast_data:
        return None

    result: dict[str, Any] = {}
    if views_data:
        result.update(views_data)
    if cf_data:
        result.update(cf_data)
    if cast_data:
        result.update(cast_data)
    else:
        # An absent forecast is a fact the prompt states, not a gap it hides.
        try:
            result["cast_unavailable_reason"] = cast_unavailable_reason(con, iso3)
        except Exception:  # noqa: BLE001
            result["cast_unavailable_reason"] = (
                "no ACLED CAST forecast is available for this country"
            )

    return result


def _load_views(con, iso3: str) -> Optional[dict[str, Any]]:
    """Load VIEWS forecast data for a country."""
    row = con.execute(
        f"""
        SELECT MAX(forecast_issue_date)
        FROM conflict_forecasts
        WHERE source = 'VIEWS' AND iso3 = ? AND {SERVED_TARGET_FILTER_SQL}
        """,
        [iso3.upper()],
    ).fetchone()

    if not row or row[0] is None:
        return None
    latest_date = row[0]

    result = con.execute(
        f"""
        SELECT metric, lead_months, value, model_version
        FROM conflict_forecasts
        WHERE source = 'VIEWS' AND iso3 = ? AND forecast_issue_date = ?
          AND {SERVED_TARGET_FILTER_SQL}
        ORDER BY metric, lead_months
        """,
        [iso3.upper(), latest_date],
    ).fetchall()

    if not result:
        return None

    fatalities: list[dict[str, Any]] = []
    p_gte25: list[dict[str, Any]] = []
    model_version = ""

    for metric, lead, value, model in result:
        model_version = model or model_version
        entry = {"lead_months": lead, "value": float(value)}
        if metric == "views_predicted_fatalities":
            fatalities.append(entry)
        elif metric == "views_p_gte25_brd":
            p_gte25.append(entry)

    issue_date = latest_date if isinstance(latest_date, date) else date.fromisoformat(str(latest_date))
    stale = (date.today() - issue_date).days > _STALENESS_DAYS

    return {
        "views_fatalities": fatalities,
        "views_p_gte25": p_gte25,
        "views_issue_date": str(latest_date),
        "views_model": model_version,
        "views_stale": stale,
    }


def _load_conflictforecast_org(con, iso3: str) -> Optional[dict[str, Any]]:
    """Load conflictforecast.org data for a country."""
    row = con.execute(
        f"""
        SELECT MAX(forecast_issue_date)
        FROM conflict_forecasts
        WHERE source = 'conflictforecast_org' AND iso3 = ? AND {SERVED_TARGET_FILTER_SQL}
        """,
        [iso3.upper()],
    ).fetchone()

    if not row or row[0] is None:
        return None
    latest_date = row[0]

    result = con.execute(
        f"""
        SELECT metric, value
        FROM conflict_forecasts
        WHERE source = 'conflictforecast_org' AND iso3 = ? AND forecast_issue_date = ?
          AND {SERVED_TARGET_FILTER_SQL}
        """,
        [iso3.upper(), latest_date],
    ).fetchall()

    if not result:
        return None

    data: dict[str, float] = {}
    for metric, value in result:
        data[metric] = float(value)

    issue_date = latest_date if isinstance(latest_date, date) else date.fromisoformat(str(latest_date))
    stale = (date.today() - issue_date).days > _STALENESS_DAYS

    return {
        "cf_risk_3m": data.get("cf_armed_conflict_risk_3m"),
        "cf_risk_12m": data.get("cf_armed_conflict_risk_12m"),
        "cf_intensity_3m": data.get("cf_violence_intensity_3m"),
        "cf_issue_date": str(latest_date),
        "cf_stale": stale,
    }


def cast_unavailable_reason(con, iso3: str) -> str:
    """Why this country's prompt carries no ACLED CAST block, in words.

    CAST has served the 2025-12-10 vintage since January 2026, so every
    target month it carries is now in the past and the served-target filter
    correctly withholds it. The block used to be omitted in silence while
    the closing paragraph went on describing CAST to the model as one of
    the three forecasts it had been given — so the model was told about
    evidence it never received. Saying it plainly is the fix.
    """

    try:
        row = con.execute(
            """
            SELECT COUNT(*), MAX(forecast_issue_date), MAX(target_month)
            FROM conflict_forecasts
            WHERE source = 'ACLED_CAST' AND iso3 = ?
            """,
            [iso3.upper()],
        ).fetchone()
    except Exception:  # noqa: BLE001 - a missing column is not worth a crash
        return "no ACLED CAST forecast is available for this country"
    n = int((row or [0])[0] or 0)
    if not n:
        return "ACLED CAST has never published a forecast for this country"
    issued = (row or [None, None, None])[1]
    newest_target = (row or [None, None, None])[2]
    return (
        "ACLED CAST is UNAVAILABLE: the newest vintage this system holds was "
        f"issued {issued} and the last month it forecasts is {newest_target}, "
        "which is now in the past. Treat the event-count dimension as absent, "
        "not as a forecast of no events."
    )


def _load_acled_cast(con, iso3: str) -> Optional[dict[str, Any]]:
    """Load ACLED CAST forecast data for a country."""
    row = con.execute(
        f"""
        SELECT MAX(forecast_issue_date)
        FROM conflict_forecasts
        WHERE source = 'ACLED_CAST' AND iso3 = ? AND {SERVED_TARGET_FILTER_SQL}
        """,
        [iso3.upper()],
    ).fetchone()

    if not row or row[0] is None:
        return None
    latest_date = row[0]

    result = con.execute(
        f"""
        SELECT metric, lead_months, value
        FROM conflict_forecasts
        WHERE source = 'ACLED_CAST' AND iso3 = ? AND forecast_issue_date = ?
          AND {SERVED_TARGET_FILTER_SQL}
        ORDER BY metric, lead_months
        """,
        [iso3.upper(), latest_date],
    ).fetchall()

    if not result:
        return None

    total: list[dict[str, Any]] = []
    battles: list[dict[str, Any]] = []
    erv: list[dict[str, Any]] = []
    vac: list[dict[str, Any]] = []

    for metric, lead, value in result:
        entry = {"lead_months": lead, "value": float(value)}
        if metric == "cast_total_events":
            total.append(entry)
        elif metric == "cast_battles_events":
            battles.append(entry)
        elif metric == "cast_erv_events":
            erv.append(entry)
        elif metric == "cast_vac_events":
            vac.append(entry)

    issue_date = (
        latest_date
        if isinstance(latest_date, date)
        else date.fromisoformat(str(latest_date))
    )
    stale = (date.today() - issue_date).days > _STALENESS_DAYS

    return {
        "cast_total": total,
        "cast_battles": battles,
        "cast_erv": erv,
        "cast_vac": vac,
        "cast_issue_date": str(latest_date),
        # Kept for callers that read it. The PROMPT no longer does: it renders
        # the age from the issue date via age_note(), so the label and the
        # date beside it cannot disagree.
        "cast_stale": stale,
    }


def age_note(issue_date: Any, *, today: Optional[date] = None) -> str:
    """A staleness label that states the forecast's ACTUAL age.

    ">45 DAYS OLD" is true of a forecast 46 days old and of one nine months
    old, and the two are not the same claim. ACLED CAST has served a
    2025-12-01 vintage since the 2026-01 cycle, so by the time a reader sees
    it the label understates the problem by a factor of six — the same shape
    as the CrisisWatch "(June 2026)" heading beside an October forecast, and
    the same fix: say how old.

    Returns "" for a fresh forecast, so a healthy source's block is
    unchanged.
    """

    if not issue_date:
        return ""
    try:
        issued = (
            issue_date
            if isinstance(issue_date, date)
            else date.fromisoformat(str(issue_date)[:10])
        )
    except (TypeError, ValueError):
        return ""

    days = ((today or date.today()) - issued).days
    if days <= _STALENESS_DAYS:
        return ""

    months = days // 30
    if months >= 2:
        age = f"{months} MONTHS"
        counsel = (
            " — treat it as a historical prior, not a current outlook, and "
            "weight recent evidence above it"
        )
    else:
        age = f"{days} DAYS"
        counsel = ""
    return f" [WARNING: THIS FORECAST IS {age} OLD{counsel}]"


def format_conflict_forecasts_for_prompt(
    forecasts: Optional[dict[str, Any]],
) -> str:
    """Format conflict forecast data as a text block for prompt injection.

    Returns an empty string if no data is available.
    """
    if not forecasts:
        return ""

    parts: list[str] = []
    parts.append("EXTERNAL CONFLICT FORECASTS:")

    # VIEWS section
    views_fat = forecasts.get("views_fatalities")
    views_p25 = forecasts.get("views_p_gte25")
    if views_fat or views_p25:
        stale_note = age_note(forecasts.get("views_issue_date"))
        model = forecasts.get("views_model", "fatalities003")
        issue = forecasts.get("views_issue_date", "unknown")
        parts.append(f"\n### VIEWS Early Warning System ({model}){stale_note}")
        parts.append(f"Forecast issued: {issue}")
        parts.append("Source: Uppsala University / PRIO. ML ensemble trained on UCDP/ACLED data.")

        if views_fat:
            line = "Predicted fatalities (state-based armed conflict), next 1-6 months:"
            vals = " | ".join(
                f"M{e['lead_months']}: {e['value']:.1f}"
                for e in sorted(views_fat, key=lambda x: x["lead_months"])
            )
            parts.append(f"{line}\n  {vals}")

        if views_p25:
            line = "Probability of ≥25 battle-related deaths:"
            vals = " | ".join(
                f"M{e['lead_months']}: {e['value'] * 100:.1f}%"
                for e in sorted(views_p25, key=lambda x: x["lead_months"])
            )
            parts.append(f"{line}\n  {vals}")

    # conflictforecast.org section
    cf_risk_3m = forecasts.get("cf_risk_3m")
    cf_risk_12m = forecasts.get("cf_risk_12m")
    cf_intensity_3m = forecasts.get("cf_intensity_3m")
    has_cf = any(v is not None for v in (cf_risk_3m, cf_risk_12m, cf_intensity_3m))
    if has_cf:
        stale_note = age_note(forecasts.get("cf_issue_date"))
        issue = forecasts.get("cf_issue_date", "unknown")
        parts.append(f"\n### conflictforecast.org (Mueller/Rauh){stale_note}")
        parts.append(f"Forecast issued: {issue}")
        parts.append("Source: FEA/BSE. NLP + ML model trained on news text + panel data.")
        parts.append("NOTE: This model is particularly useful for detecting escalation/de-escalation driven by news signals.")

        if cf_risk_3m is not None:
            parts.append(f"Armed conflict risk (3-month horizon): {cf_risk_3m:.3f}")
        if cf_risk_12m is not None:
            parts.append(f"Armed conflict risk (12-month horizon): {cf_risk_12m:.3f}")
        if cf_intensity_3m is not None:
            parts.append(f"Violence intensity outlook (3-month): {cf_intensity_3m:.3f}")

    # ACLED CAST section
    cast_total = forecasts.get("cast_total")
    cast_battles = forecasts.get("cast_battles")
    cast_erv = forecasts.get("cast_erv")
    cast_vac = forecasts.get("cast_vac")
    has_cast = any(v for v in (cast_total, cast_battles, cast_erv, cast_vac))
    if has_cast:
        stale_note = age_note(forecasts.get("cast_issue_date"))
        issue = forecasts.get("cast_issue_date", "unknown")
        parts.append(f"\n### ACLED CAST (Conflict Alert System Tool){stale_note}")
        parts.append(f"Forecast issued: {issue}")
        parts.append("Source: ACLED. ML ensemble (random forest + XGBoost) trained on ACLED event data.")
        parts.append("NOTE: CAST forecasts event *counts* (not fatalities). Event-type breakdown is unique to CAST.")

        if cast_total:
            line = "Predicted total conflict events, next months:"
            vals = " | ".join(
                f"M{e['lead_months']}: {e['value']:.0f}"
                for e in sorted(cast_total, key=lambda x: x["lead_months"])
            )
            parts.append(f"{line}\n  {vals}")

        if cast_battles:
            line = "Predicted battle events:"
            vals = " | ".join(
                f"M{e['lead_months']}: {e['value']:.0f}"
                for e in sorted(cast_battles, key=lambda x: x["lead_months"])
            )
            parts.append(f"{line}\n  {vals}")

        if cast_erv:
            line = "Predicted explosions/remote violence events:"
            vals = " | ".join(
                f"M{e['lead_months']}: {e['value']:.0f}"
                for e in sorted(cast_erv, key=lambda x: x["lead_months"])
            )
            parts.append(f"{line}\n  {vals}")

        if cast_vac:
            line = "Predicted violence against civilians events:"
            vals = " | ".join(
                f"M{e['lead_months']}: {e['value']:.0f}"
                for e in sorted(cast_vac, key=lambda x: x["lead_months"])
            )
            parts.append(f"{line}\n  {vals}")

    cast_absent_reason = "" if has_cast else str(
        forecasts.get("cast_unavailable_reason") or ""
    )
    if cast_absent_reason:
        parts.append("\n### ACLED CAST (Conflict Alert System Tool) — NO DATA")
        parts.append(cast_absent_reason)

    if forecasts.get("inputs_version"):
        # Repaired inputs (rc_inputs): the closing names only the sources
        # above it, and says which were left out for age.
        from horizon_scanner import rc_inputs

        closing_v2 = rc_inputs.forecast_closing(
            forecasts, has_views=bool(views_fat or views_p25), has_cf=has_cf,
            has_cast=has_cast,
        )
        if closing_v2:
            parts.append(closing_v2)
        return "\n".join(parts) if len(parts) > 1 else ""

    if len(parts) <= 1:
        return ""

    closing = [
        "\nThe conflict forecast data above comes from independent sources. "
        "VIEWS provides ML-based fatality predictions (treat as a statistical "
        "baseline — good at trends, weak at sudden onset). conflictforecast.org "
        "provides news-driven risk scores (better at detecting shifts and "
        "escalation signals)."
    ]
    if has_cast:
        closing.append(
            " ACLED CAST provides event count predictions by type (battles, "
            "ERV, VAC) based on historical patterns."
        )
    else:
        # Do not describe a source the model was not given.
        closing.append(
            " No ACLED CAST event-count forecast was available for this "
            "country, so nothing above rests on one."
        )
    closing.append(
        " These are inputs to your assessment, not "
        "substitutes for it. Where they disagree, note the disagreement and "
        "reason about why."
    )
    parts.append("".join(closing))

    return "\n".join(parts)


def format_conflict_forecasts_for_research(
    forecasts: Optional[dict[str, Any]],
) -> str:
    """Format conflict forecast data for the Forecaster research prompt.

    Uses a more structured tabular format suitable for the research brief.
    """
    if not forecasts:
        return ""

    parts: list[str] = ["QUANTITATIVE CONFLICT FORECASTS:"]

    # VIEWS table
    views_fat = forecasts.get("views_fatalities")
    views_p25 = forecasts.get("views_p_gte25")
    if views_fat or views_p25:
        model = forecasts.get("views_model", "fatalities003")
        issue = forecasts.get("views_issue_date", "unknown")
        stale_note = " [STALE — >45 days old]" if forecasts.get("views_stale") else ""
        parts.append(f"\n### VIEWS {model} ensemble (issued {issue}){stale_note}")

        header = "| Lead month | Predicted fatalities | P(≥25 BRD) |"
        sep = "|-----------|---------------------|-------------|"
        parts.append(header)
        parts.append(sep)

        # Build lookup dicts
        fat_by_lead = {e["lead_months"]: e["value"] for e in (views_fat or [])}
        p25_by_lead = {e["lead_months"]: e["value"] for e in (views_p25 or [])}
        all_leads = sorted(set(list(fat_by_lead.keys()) + list(p25_by_lead.keys())))

        for lead in all_leads:
            fat_val = f"{fat_by_lead[lead]:.1f}" if lead in fat_by_lead else "n/a"
            p25_val = f"{p25_by_lead[lead] * 100:.1f}%" if lead in p25_by_lead else "n/a"
            parts.append(f"| Month {lead}   | {fat_val:>19} | {p25_val:>11} |")

    # conflictforecast.org
    cf_risk_3m = forecasts.get("cf_risk_3m")
    cf_risk_12m = forecasts.get("cf_risk_12m")
    cf_intensity_3m = forecasts.get("cf_intensity_3m")
    has_cf = any(v is not None for v in (cf_risk_3m, cf_risk_12m, cf_intensity_3m))
    if has_cf:
        issue = forecasts.get("cf_issue_date", "unknown")
        stale_note = " [STALE]" if forecasts.get("cf_stale") else ""
        parts.append(f"\n### conflictforecast.org — news-based (issued {issue}){stale_note}")
        if cf_risk_3m is not None:
            parts.append(f"Armed conflict risk (3m): {cf_risk_3m:.3f}")
        if cf_risk_12m is not None:
            parts.append(f"Armed conflict risk (12m): {cf_risk_12m:.3f}")
        if cf_intensity_3m is not None:
            parts.append(f"Violence intensity outlook (3m): {cf_intensity_3m:.3f}")

    # ACLED CAST
    cast_total = forecasts.get("cast_total")
    cast_battles = forecasts.get("cast_battles")
    cast_erv = forecasts.get("cast_erv")
    cast_vac = forecasts.get("cast_vac")
    has_cast = any(v for v in (cast_total, cast_battles, cast_erv, cast_vac))
    if has_cast:
        issue = forecasts.get("cast_issue_date", "unknown")
        stale_note = " [STALE]" if forecasts.get("cast_stale") else ""
        parts.append(f"\n### ACLED CAST — event count forecasts (issued {issue}){stale_note}")

        header = "| Lead month | Total events | Battles | ERV | VAC |"
        sep = "|-----------|-------------|---------|-----|-----|"
        parts.append(header)
        parts.append(sep)

        total_by_lead = {e["lead_months"]: e["value"] for e in (cast_total or [])}
        battles_by_lead = {e["lead_months"]: e["value"] for e in (cast_battles or [])}
        erv_by_lead = {e["lead_months"]: e["value"] for e in (cast_erv or [])}
        vac_by_lead = {e["lead_months"]: e["value"] for e in (cast_vac or [])}
        all_leads = sorted(set(
            list(total_by_lead) + list(battles_by_lead)
            + list(erv_by_lead) + list(vac_by_lead)
        ))

        for lead in all_leads:
            t = f"{total_by_lead[lead]:.0f}" if lead in total_by_lead else "n/a"
            b = f"{battles_by_lead[lead]:.0f}" if lead in battles_by_lead else "n/a"
            e = f"{erv_by_lead[lead]:.0f}" if lead in erv_by_lead else "n/a"
            v = f"{vac_by_lead[lead]:.0f}" if lead in vac_by_lead else "n/a"
            parts.append(f"| Month {lead}   | {t:>11} | {b:>7} | {e:>3} | {v:>3} |")

    # A source the prompt did not receive is STATED, never omitted. The RC
    # path has said so since the vintage work; this one did not, so across
    # the 2026-09-15 cycle all 120 ACE regime-change prompts named CAST's
    # absence and none of the 234 ACE SPD prompts mentioned it at all —
    # while the closing paragraph went on describing three forecasts to a
    # model that had been handed two.
    cast_absent_reason = "" if has_cast else str(
        forecasts.get("cast_unavailable_reason") or ""
    )
    if cast_absent_reason:
        parts.append("\n### ACLED CAST — event count forecasts — NO DATA")
        parts.append(cast_absent_reason)
        parts.append(
            "Nothing above rests on an ACLED CAST forecast."
        )

    return "\n".join(parts) if len(parts) > 1 else ""


# ---------------------------------------------------------------------------
# Outside forecasts in their own terms (Dec 2026, conflict batch 2 Part F)
# ---------------------------------------------------------------------------

#: A source whose newest vintage is older than this is left out of the
#: relative block altogether.
RELATIVE_MAX_AGE_DAYS = 90


def _worth_line(rates: dict, source: str, label: str) -> str:
    """One line saying what a source's direction has been worth in the backtest
    (``pythia.tools.outside_forecasts``), or that it has not been measured."""
    parts = []
    for sig in ("up", "down"):
        r = rates.get((source, sig))
        if not r or not r.get("n"):
            continue
        parts.append(
            f"when it pointed {sig}, conflict deaths moved {sig} a bucket in "
            f"{100 * (r['hit'] or 0):.0f}% of {r['n']} cases against {100 * (r['uncond'] or 0):.0f}% "
            f"of all cases"
        )
    if not parts:
        return f"  What it has been worth: not yet measured for {label}."
    verdicts = {(rates.get((source, s)) or {}).get("verdict") for s in ("up", "down")}
    tail = (" No evidence yet that the direction adds anything."
            if verdicts <= {"no_evidence", None} else "")
    return f"  What it has been worth: {'; '.join(parts)}.{tail}"


def format_conflict_forecasts_relative(
    iso3: str,
    *,
    con: Any = None,
    db_url: Optional[str] = None,
    today: Optional[date] = None,
    as_of: Optional[date] = None,
) -> str:
    """The outside forecasts read against themselves, for a prompt lane.

    VIEWS: each lead's forecast as a ratio to VIEWS's own forecast for the
    three months before the issue (direction, not deaths: VIEWS counts
    state-based deaths and the question resolves on ACLED's all-event total).
    conflictforecast.org: risk and intensity as a percentile of the country's
    own stored history and the change from the previous issue. One line per
    source on what it has been worth in the backtest. Nothing for a source
    older than ``RELATIVE_MAX_AGE_DAYS``; ACLED CAST is left out while its
    vintage is stale. Production keeps ``format_conflict_forecasts_for_prompt``;
    the ``ace_hitrates`` prompt lane calls this. With ``as_of`` (a hindcast)
    only issues dated in or before that month and hit rates fitted by then
    are read. Returns '' when nothing qualifies. Never raises.
    """
    try:
        from pythia.tools.outside_forecasts import (
            CF_METRICS,
            cf_relative,
            cf_series,
            latest_hit_rates,
            views_ratios,
            views_vintages,
        )

        own = con is None
        if own:
            import duckdb  # noqa: PLC0415

            url = db_url or _db_url()
            path = url[len("duckdb:///"):] if url.startswith("duckdb:///") else url
            con = duckdb.connect(path, read_only=True)
        try:
            today = today or date.today()
            cap_ym = as_of.strftime("%Y-%m") if as_of else None
            rates = latest_hit_rates(con, cap_ym)
            parts: list[str] = []
            vint = views_vintages(con, iso3).get(iso3.upper(), {})
            if cap_ym:
                vint = {i: v for i, v in vint.items() if i <= cap_ym}
            if vint:
                issue = max(vint)
                age = (today - date(int(issue[:4]), int(issue[5:7]), 1)).days
                ratios = views_ratios(vint, issue) if age <= RELATIVE_MAX_AGE_DAYS else {}
                if ratios:
                    parts.append(f"VIEWS (issued {issue}), forecast against its own forecast for the "
                                 "three months before, by lead:")
                    parts.append("  " + " | ".join(f"M{k}: x{v:.2f}" for k, v in sorted(ratios.items())))
                    parts.append(_worth_line(rates, "VIEWS", "VIEWS"))
            for metric, label in zip(CF_METRICS, ("armed-conflict risk", "violence intensity")):
                ser = cf_series(con, metric, iso3).get(iso3.upper(), {})
                if cap_ym:
                    ser = {i: v for i, v in ser.items() if i <= cap_ym}
                if not ser:
                    continue
                issue = max(ser)
                age = (today - date(int(issue[:4]), int(issue[5:7]), 1)).days
                if age > RELATIVE_MAX_AGE_DAYS:
                    continue
                rel = cf_relative(ser, issue)
                if rel.get("percentile") is None:
                    continue
                change = rel.get("change")
                ch = "no earlier issue" if change is None else f"{change:+.3f} since the previous issue"
                parts.append(
                    f"conflictforecast.org {label} (issued {issue}): at the {rel['percentile']:.0f}th "
                    f"percentile of this country's {rel['n_history']} stored issues; {ch}."
                )
                parts.append(_worth_line(rates, metric, f"conflictforecast.org {label}"))
            if not parts:
                return ""
            return "\n".join(["OUTSIDE CONFLICT FORECASTS, READ AGAINST THEMSELVES:"] + parts)
        finally:
            if own:
                con.close()
    except Exception as exc:  # noqa: BLE001
        log.debug("relative conflict forecast block unavailable for %s: %s", iso3, exc)
        return ""
