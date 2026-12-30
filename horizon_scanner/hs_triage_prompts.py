# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Per-hazard Horizon Scanner triage prompt builders.

Triage is the SECOND step in the HS pipeline, after RC. It answers:
"What is the overall humanitarian risk level for this hazard in this
country over the next 1–6 months?"

This is fundamentally different from RC:
- RC asks: "Is the PATTERN changing?"
- Triage asks: "How BAD is it (or will it be), whether or not the
  pattern is changing?"

A country with severe ongoing conflict and stable trends should have:
- HIGH triage_score (the situation is bad)
- LOW RC likelihood (the pattern isn't changing)

A country at peace with emerging instability should have:
- MODERATE triage_score (not yet severe)
- HIGH RC likelihood (the pattern is breaking)

Pipeline:
    1. RC grounding → RC prompt → RC result (per hazard)
    2. Seasonal/ACLED filtering
    3. Triage grounding → Triage prompt → Triage result (per hazard)
       RC result is injected as structured context into the triage prompt.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# Shared triage output schema
# ---------------------------------------------------------------------------

_TRIAGE_SCHEMA = {
    "triage_score": 0.0,
    "tier": "quiet|priority",
    "drivers": ["..."],
    "data_quality": {
        "resolution_source": "...",
        "reliability": "low|medium|high",
        "notes": "...",
    },
    "scenario_stub": "...",
    "confidence_note": "...",
}


# ---------------------------------------------------------------------------
# Shared triage preamble
# ---------------------------------------------------------------------------

# Opening lines — country-specific (legacy order) vs country-generic (V3
# order, where the country and RC context are named in the data tail so the
# preamble stays byte-identical across countries).
_TRIAGE_PREAMBLE_OPENING = """You are a humanitarian risk analyst assessing {country_name} ({iso3}).
Your task: estimate the OVERALL HUMANITARIAN RISK LEVEL for {hazard_name} \
({hazard_code}) over the next 1–6 months.
"""

_TRIAGE_PREAMBLE_OPENING_GENERIC = """You are a humanitarian risk analyst assessing the country identified in \
the COUNTRY DATA below.
Your task: estimate the OVERALL HUMANITARIAN RISK LEVEL for {hazard_name} \
({hazard_code}) over the next 1–6 months.
"""

_TRIAGE_PREAMBLE_BODY = """
This is a triage assessment, not a precise forecast. You are producing a \
coarse risk score that determines how much analytical attention this \
hazard-country pair receives downstream.

CRITICAL DISTINCTION — triage_score vs regime_change:
- triage_score captures the OVERALL risk level, including ongoing/chronic \
situations. Severe but steady conflict = HIGH triage_score.
- regime_change (provided below as context from a prior assessment) captures \
ONLY whether the pattern is breaking. Severe but steady conflict = LOW RC.
- These two scores are PARTIALLY INDEPENDENT. Do not simply copy RC into \
triage_score. A high RC should nudge triage_score upward (emerging risk), \
but a low RC does NOT mean low triage_score (chronic crises continue).
"""

_TRIAGE_RC_CONTEXT_BLOCK = """
REGIME CHANGE CONTEXT (from prior RC assessment):
{rc_context}
"""

# Legacy-order preamble — unchanged text.
_TRIAGE_PREAMBLE = _TRIAGE_PREAMBLE_OPENING + _TRIAGE_PREAMBLE_BODY + _TRIAGE_RC_CONTEXT_BLOCK

_TRIAGE_SCORING_RUBRIC = """
SCORING RUBRIC:

triage_score (0.0 to 1.0) — overall risk of significant humanitarian \
impact from this hazard in the next 1–6 months:

  0.00–0.49  QUIET: Low or negligible risk. No active crisis, no strong
             emerging signals. Background structural exposure or seasonal
             patterns may exist, but no active concern warranting
             forecasting resources.
  0.50–1.00  PRIORITY: Significant active concern. Ongoing situation with
             moderate-to-severe impact, strong emerging signals, seasonal
             peak approaching in a highly exposed country, or active
             humanitarian crisis. Scores above 0.85 indicate the most
             severe, large-scale emergencies.

SCORING INPUTS (in priority order):
1. CURRENT SITUATION (from evidence pack): What is happening RIGHT NOW?
   Active crisis, ongoing response, current impact levels. This is the
   strongest driver of triage_score.
2. REGIME CHANGE (from RC context): Is the pattern changing? If RC
   likelihood is high, nudge triage_score upward to account for emerging
   risk that may not yet be visible in current impact data.
3. SEASONAL CONTEXT: Is the country entering a high-risk season? Seasonal
   peaks elevate risk even without current signals.
4. STRUCTURAL EXPOSURE (from resolver features): Historical frequency
   and severity of this hazard in this country. Use as a floor — a
   country with a high base rate should not score very low unless there
   is strong evidence of unusually benign conditions.
5. VULNERABILITY AND CAPACITY: Coping capacity, humanitarian access,
   government response capacity. These amplify or attenuate risk.

IMPORTANT CALIBRATION RULES:
- Score the NEXT 6 MONTHS, not the current moment alone.
- For chronic crises (steady conflict, protracted displacement), the
  triage_score should reflect the ongoing severity, not just whether
  things are getting worse.
- For seasonal hazards, score relative to the upcoming season's expected
  severity, informed by climate forecasts and historical patterns.
- If evidence is thin (few sources, no recent signals), state this in
  confidence_note and score conservatively (closer to the structural
  base rate rather than inflating based on absence of information).
"""

# --- Flood and cyclone, second version (seasonal_anchors_* gates) ------------
# The first anchors put a score at or above 0.50 only where a flood or a storm
# was under way on the day of the scan, while the window it chooses questions
# for opens the month after. No cyclone question was asked in the December 2026
# scan, at the height of the southern season. The second version scores the
# window, and ties the number to a chance that can be checked afterwards.

SEASONAL_ANCHORS_VERSION = "window_v2"

_TRIAGE_PREAMBLE_BODY_WINDOW = """
Your score decides whether this hazard and country are forecast at all, so it \
is a chance, not a grade of how bad things are.

The regime change context below comes from an earlier reading that asked only \
whether the usual pattern is breaking. It is evidence to weigh. A quiet \
reading there does not make an ordinary bad season less likely.
"""

_TRIAGE_SCORING_RUBRIC_WINDOW = """
SCORING RUBRIC:

triage_score (0.0 to 1.0) is your estimate of the CHANCE of a serious event \
from this hazard in this country during the FORECAST WINDOW given in the \
country data.

A serious event is either of these, in any month of the window:
  - an Orange or Red GDACS alert for this hazard naming the country;
  - 50,000 or more people affected in one month.

  0.00-0.49  QUIET: less likely than not.
  0.50-1.00  PRIORITY: at least as likely as not.

Work in this order:
1. Start from the PAST ALERTS line: the share of recent years with an alert in
   these same six months is your starting chance.
2. Move it for the season ahead: the rainfall or cyclone outlook, and how much
   of the hazard's season falls inside the window.
3. Move it for the present: water already high, ground already wet, people
   already displaced, defences already broken. What is happening today counts
   only as far as it will still matter once the window opens.
4. Move it for the regime change context, if it names something new.

Do not score how bad things are today, and do not score the country's general
hardship. If evidence is thin, stay near the starting chance and say so in
confidence_note.
"""

_FL_ANCHORS_WINDOW = """FL TRIAGE SCORING ANCHORS (for the forecast window):

  The window falls outside the flood season, no past alerts:      0.00-0.05
  Part of the season falls inside; alerts in 0 or 1 of 10 years:  0.05-0.20
  Season inside the window; alerts in 2 or 3 of 10 years,
    ordinary rainfall outlook:                                    0.20-0.40
  The same, with a wetter outlook, high rivers or wet ground:     0.40-0.60
  Alerts in half of past years or more, season inside the window: 0.50-0.75
  Large flooding under way and set to last into the window, or
    alerts in most past years with a wet outlook:                 0.75-0.95

Read the rainfall outlook as chances: a wet month is 1 in 3 by default, so 45%
is a clear lean to wet and 35% is nothing. A river flood forecast (GloFAS)
that reaches the window counts for more than a seasonal lean.

GDACS alerts and reported people affected decide whether you were right. Say
in data_quality if the country's floods are poorly recorded.

=== END FL-SPECIFIC GUIDANCE ==="""

_TC_ANCHORS_WINDOW = """TC TRIAGE SCORING ANCHORS (for the forecast window):

  No cyclone season inside the window, or a coast storms miss:    0.00-0.05
  Season inside the window; alerts in 0 or 1 of 10 years:         0.05-0.20
  Season inside the window; alerts in 2 or 3 of 10 years,
    ordinary outlook for the basin:                               0.20-0.40
  The same, with an active outlook for the basin:                 0.40-0.55
  Alerts in half of past years or more, season inside the window: 0.50-0.75
  Alerts in most past years with an active outlook, or a strong
    storm now on course to strike as the window opens:            0.75-0.95

A storm today matters only if it can still strike, or still be felt, once the
window opens. The absence of a storm today says nothing about a window of six
months. An El Nino or La Nina shifts where storms form, basin by basin: say
which way it moves this country's coast and by how much.

GDACS alerts and reported people affected decide whether you were right. Say
in data_quality if the country's cyclones are poorly recorded.

=== END TC-SPECIFIC GUIDANCE ==="""

_TRIAGE_OUTPUT_INSTRUCTIONS = """
OUTPUT: Return a single JSON object only. No prose. No markdown fences.
Match this schema exactly:

{schema}

Field rules:
- triage_score (0.0–1.0): overall risk score per rubric above.
- tier: one of "quiet", "priority". Derived from triage_score:
  quiet < 0.50, priority >= 0.50. Include for
  interpretability but score-first — decide triage_score then assign tier.
- drivers: 2–5 key factors pushing risk up or down, with evidence references.
  For quiet hazards, 1–2 drivers explaining why risk is low is sufficient.
- data_quality: note the primary resolution data source (ACLED, EM-DAT,
  IDMC, etc.), its reliability for this country, and any known biases or
  gaps.
- scenario_stub: For priority only. 2–4 sentences describing the
  plausible scenario over the next 6 months, humanitarian needs, and
  operational constraints. Omit or set to "" for quiet hazards.
- confidence_note: one sentence on how confident you are and what data
  gaps limit your assessment.
"""


def _assemble_triage_prompt(
    *,
    country_name: str,
    iso3: str,
    hazard_name: str,
    hazard_code: str,
    preamble: str,
    guidance_label: str,
    rc_text: str,
    data_block: str,
    guidance_static: str,
    additional_section: str,
    schema_text: str,
    rubric: str = _TRIAGE_SCORING_RUBRIC,
    preamble_body: str = _TRIAGE_PREAMBLE_BODY,
) -> str:
    """Assemble a triage prompt in legacy or V3 (static-first) section order.

    Legacy order reproduces the historical prompt byte-for-byte. V3 order
    leads with the per-hazard static blocks (generic preamble, scoring
    anchors, rubric, output schema) and trails with the per-country data
    (COUNTRY line, RC context, evidence), enabling provider prefix caching.
    """

    from horizon_scanner.rc_prompts import _hs_prompt_v3_order_enabled

    output_instructions = _TRIAGE_OUTPUT_INSTRUCTIONS.format(schema=schema_text)
    guidance_open = f"=== {guidance_label}-SPECIFIC TRIAGE GUIDANCE ==="

    if not _hs_prompt_v3_order_enabled():
        return (
            preamble
            + f"\n\n{guidance_open}\n\n"
            + data_block
            + "\n"
            + guidance_static
            + "\n"
            + additional_section
            + "\n"
            + rubric
            + "\n"
            + output_instructions
        )

    prefix = (
        _TRIAGE_PREAMBLE_OPENING_GENERIC.format(
            hazard_name=hazard_name, hazard_code=hazard_code
        )
        + preamble_body
        + f"\n{guidance_open}\n\n"
        + guidance_static
        + "\n"
        + rubric
        + "\n"
        + output_instructions
        + "\nThe COUNTRY DATA follows below.\n\n"
    )
    suffix = (
        f"COUNTRY: {country_name} ({iso3})\n"
        + _TRIAGE_RC_CONTEXT_BLOCK.format(rc_context=rc_text)
        + "\n"
        + data_block
        + additional_section
        + "\nEND OF COUNTRY DATA.\n"
        "Now score this country-hazard pair per the rubric above and return "
        "ONLY the JSON object matching the schema.\n"
    )
    return prefix + suffix


# ---------------------------------------------------------------------------
# Helper: format new data connector sections for triage prompts
# ---------------------------------------------------------------------------

def _format_new_data_sections(
    reliefweb_reports: Any = None,
    acled_political_events: Any = None,
    ipc_phases: Any = None,
    fewsnet_food_security: Any = None,
    inform_severity: Any = None,
    acaps_risk_radar: Any = None,
    acaps_monitoring: Any = None,
    humanitarian_access: Any = None,
    hdx_signals: Any = None,
    gdelt_conflict_indicators: Any = None,
) -> str:
    """Format all new data sources into a combined text block for triage prompts."""
    sections: list[str] = []

    if reliefweb_reports:
        try:
            from horizon_scanner.reliefweb import format_reliefweb_for_prompt
            t = format_reliefweb_for_prompt(reliefweb_reports)
            if t:
                sections.append(t)
        except Exception:
            pass

    if acled_political_events:
        try:
            from pythia.acled_political import format_political_events_for_prompt
            t = format_political_events_for_prompt(acled_political_events)
            if t:
                sections.append(t)
        except Exception:
            pass

    if ipc_phases:
        try:
            from pythia.ipc_phases import format_ipc_for_prompt
            t = format_ipc_for_prompt(ipc_phases)
            if t:
                sections.append(t)
        except Exception:
            pass

    if fewsnet_food_security:
        try:
            from pythia.food_security import format_food_security_for_prompt
            t = format_food_security_for_prompt(fewsnet_food_security)
            if t:
                sections.append(t)
        except Exception:
            pass

    if inform_severity:
        try:
            from pythia.acaps import format_inform_severity_for_prompt
            t = format_inform_severity_for_prompt(inform_severity)
            if t:
                sections.append(t)
        except Exception:
            pass

    if acaps_risk_radar:
        try:
            from pythia.acaps import format_risk_radar_for_prompt
            t = format_risk_radar_for_prompt(acaps_risk_radar)
            if t:
                sections.append(t)
        except Exception:
            pass

    if acaps_monitoring:
        try:
            from pythia.acaps import format_daily_monitoring_for_prompt
            t = format_daily_monitoring_for_prompt(acaps_monitoring)
            if t:
                sections.append(t)
        except Exception:
            pass

    if humanitarian_access:
        try:
            from pythia.acaps import format_humanitarian_access_for_prompt
            t = format_humanitarian_access_for_prompt(humanitarian_access)
            if t:
                sections.append(t)
        except Exception:
            pass

    if hdx_signals:
        if isinstance(hdx_signals, str) and hdx_signals.strip():
            sections.append(hdx_signals)

    if gdelt_conflict_indicators:
        if isinstance(gdelt_conflict_indicators, str) and gdelt_conflict_indicators.strip():
            sections.append(gdelt_conflict_indicators)

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# ACE — Armed Conflict Events
# ---------------------------------------------------------------------------

def build_triage_prompt_ace(
    country_name: str,
    iso3: str,
    resolver_features: Dict[str, Any],
    rc_result: Optional[Dict[str, Any]] = None,
    evidence_pack: Optional[Dict[str, Any]] = None,
    acled_summary: Optional[Dict[str, Any]] = None,
    conflict_forecasts: Optional[Dict[str, Any]] = None,
    reliefweb_reports: Optional[Any] = None,
    acled_political_events: Optional[Any] = None,
    ipc_phases: Optional[Any] = None,
    fewsnet_food_security: Optional[Any] = None,
    inform_severity: Optional[Any] = None,
    acaps_risk_radar: Optional[Any] = None,
    acaps_monitoring: Optional[Any] = None,
    humanitarian_access: Optional[Any] = None,
    hdx_signals: Optional[str] = None,
    crisiswatch_context: Optional[str] = None,
    gdelt_conflict_indicators: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """Build triage prompt for Armed Conflict Events (ACE).

    ACE triage is about the OVERALL conflict risk level, not just whether
    conflict is changing. A country with 5,000 conflict fatalities in the
    last year and a stable trend has a high triage_score even if RC is low.

    Parameters
    ----------
    rc_result : dict from the prior RC assessment for this hazard-country
    acled_summary : dict with trailing fatalities, events, trend data
    conflict_forecasts : optional dict from load_conflict_forecasts()
    crisiswatch_context : optional string with ICG CrisisWatch arrow + summary
    """

    from horizon_scanner.conflict_forecasts import format_conflict_forecasts_for_prompt

    evidence_text = _format_evidence(evidence_pack)
    rc_text = _format_rc_context(rc_result)
    acled_text = _format_acled_summary(acled_summary)
    conflict_forecast_text = format_conflict_forecasts_for_prompt(conflict_forecasts)
    resolver_text = json.dumps(resolver_features, indent=2, default=str)
    schema_text = json.dumps(_TRIAGE_SCHEMA, indent=2)

    preamble = _TRIAGE_PREAMBLE.format(
        country_name=country_name,
        iso3=iso3,
        hazard_name="Armed Conflict Events",
        hazard_code="ACE",
        rc_context=rc_text,
    )

    # NEW: Format additional data sources
    additional_context = _format_new_data_sections(
        reliefweb_reports=reliefweb_reports,
        acled_political_events=acled_political_events,
        ipc_phases=ipc_phases,
        fewsnet_food_security=fewsnet_food_security,
        inform_severity=inform_severity,
        acaps_risk_radar=acaps_risk_radar,
        acaps_monitoring=acaps_monitoring,
        hdx_signals=hdx_signals,
        humanitarian_access=humanitarian_access,
        gdelt_conflict_indicators=gdelt_conflict_indicators,
    )
    additional_section = f"\n\n{additional_context}\n" if additional_context else ""

    # Build optional conflict forecasts section
    forecast_section = ""
    if conflict_forecast_text:
        forecast_section = f"""
{conflict_forecast_text}
"""

    # Build optional ICG CrisisWatch section
    crisiswatch_section = ""
    if crisiswatch_context:
        crisiswatch_section = f"""
{crisiswatch_context}
"""

    data_block = f"""ACLED BASE RATE DATA:
{acled_text}
{forecast_section}{crisiswatch_section}
RESOLVER FEATURES (historical context):
{resolver_text}

EVIDENCE PACK (current situation — from triage-focused web research):
{evidence_text}
"""
    guidance_static = """ACE TRIAGE SCORING ANCHORS:

Use ACLED trailing-12-month fatalities as the primary quantitative anchor:

  0 fatalities/year, no armed groups active:         → 0.02–0.10
  1–99 fatalities/year, localized violence:           → 0.10–0.25
  100–499 fatalities/year, low-intensity conflict:    → 0.25–0.45
  500–1,999 fatalities/year, active conflict:         → 0.45–0.65
  2,000–9,999 fatalities/year, major conflict:        → 0.65–0.85
  10,000+ fatalities/year, severe/catastrophic:       → 0.85–1.00

These are starting points. Adjust based on:
- TREND: If fatalities are trending up, shift score upward within the
  band. If trending down, shift downward.
- RC RESULT: If RC likelihood > 0.30, add 0.05–0.15 to account for
  emerging escalation risk not yet reflected in trailing data.
- GEOGRAPHIC SCOPE: Conflict affecting the whole country vs. confined
  to a remote border region has different humanitarian implications.
- CIVILIAN TARGETING: Conflicts where civilians are the primary targets
  (mass atrocities, ethnic cleansing) warrant higher scores than those
  focused on combatant-vs-combatant.
- HUMANITARIAN ACCESS: Active conflict restricting humanitarian access
  amplifies humanitarian impact and warrants a higher score.
- DISPLACEMENT: If conflict is generating significant displacement
  (captured in DI, but cross-reference here), the humanitarian impact
  is larger than fatalities alone suggest.

WHAT DRIVES ACE TRIAGE SCORE DOWN:
- Active peace process with tangible progress (not just talks).
- Effective ceasefire holding for 3+ months.
- Peacekeeping/stabilization forces deployed and effective.
- Post-conflict transition proceeding normally.

RESOLUTION DATA: ACLED is the primary source. Note ACLED coverage gaps
in data_quality — some countries have systematically lower reporting.
EM-DAT may capture large discrete events that ACLED misses.

=== END ACE-SPECIFIC GUIDANCE ==="""

    return _assemble_triage_prompt(
        country_name=country_name,
        iso3=iso3,
        hazard_name="Armed Conflict Events",
        hazard_code="ACE",
        preamble=preamble,
        guidance_label="ACE",
        rc_text=rc_text,
        data_block=data_block,
        guidance_static=guidance_static,
        additional_section=additional_section,
        schema_text=schema_text,
    )


# ---------------------------------------------------------------------------
# DR — Drought
# ---------------------------------------------------------------------------

def build_triage_prompt_dr(
    country_name: str,
    iso3: str,
    resolver_features: Dict[str, Any],
    rc_result: Optional[Dict[str, Any]] = None,
    evidence_pack: Optional[Dict[str, Any]] = None,
    climate_data: Optional[Dict[str, Any]] = None,
    season_context: Optional[str] = None,
    reliefweb_reports: Optional[Any] = None,
    ipc_phases: Optional[Any] = None,
    fewsnet_food_security: Optional[Any] = None,
    inform_severity: Optional[Any] = None,
    acaps_risk_radar: Optional[Any] = None,
    acaps_monitoring: Optional[Any] = None,
    humanitarian_access: Optional[Any] = None,
    enso_context: Optional[str] = None,
    hdx_signals: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """Build triage prompt for Drought (DR).

    DR triage assesses overall drought-related humanitarian risk. This
    includes ongoing drought conditions, food insecurity from prior
    droughts, and emerging drought risk from RC and seasonal forecasts.
    """

    evidence_text = _format_evidence(evidence_pack)
    rc_text = _format_rc_context(rc_result)
    climate_text = _format_climate_data(climate_data)
    resolver_text = json.dumps(resolver_features, indent=2, default=str)
    schema_text = json.dumps(_TRIAGE_SCHEMA, indent=2)
    season_block = f"\nCurrent season context: {season_context}\n" if season_context else ""

    enso_section = ""
    if enso_context:
        enso_section = f"\n{enso_context}\n"

    # NEW: Format additional data sources
    additional_context = _format_new_data_sections(
        reliefweb_reports=reliefweb_reports,
        ipc_phases=ipc_phases,
        fewsnet_food_security=fewsnet_food_security,
        inform_severity=inform_severity,
        acaps_risk_radar=acaps_risk_radar,
        acaps_monitoring=acaps_monitoring,
        humanitarian_access=humanitarian_access,
        hdx_signals=hdx_signals,
    )
    additional_section = f"\n\n{additional_context}\n" if additional_context else ""

    preamble = _TRIAGE_PREAMBLE.format(
        country_name=country_name,
        iso3=iso3,
        hazard_name="Drought",
        hazard_code="DR",
        rc_context=rc_text,
    )

    data_block = f"""CLIMATE DATA (structured observations and forecasts):
{climate_text}
{season_block}{enso_section}
RESOLVER FEATURES (historical context):
{resolver_text}

EVIDENCE PACK (current situation — from triage-focused web research):
{evidence_text}
"""
    guidance_static = """DR TRIAGE SCORING ANCHORS:

Use the combination of current food security status (IPC/FEWS NET), climate
conditions, and seasonal forecast as primary anchors:

  No drought, normal season, no food insecurity:          → 0.02–0.10
  Below-average rainfall but no crisis yet:               → 0.10–0.25
  Drought developing, IPC Phase 2 widespread:             → 0.25–0.45
  Active drought, IPC Phase 3 in parts of country:        → 0.45–0.65
  Severe drought, IPC Phase 3–4 widespread, aid needed:   → 0.65–0.85
  Catastrophic drought, IPC Phase 4–5, famine risk:       → 0.85–1.00

Adjust based on:
- SEASONAL TIMING: If the country is about to enter its growing season
  and forecasts are poor, score should reflect the anticipated impact,
  not just the current state.
- CONSECUTIVE FAILURES: Multi-season drought compounds impact. A second
  consecutive poor season warrants a significantly higher score than
  a single below-average season.
- RC RESULT: If RC indicates drought conditions are breaking from the
  historical pattern (e.g., unprecedented rainfall deficit), add
  0.05–0.15 to reflect emerging risk.
- COPING CAPACITY: Countries with strong social safety nets and food
  reserves can absorb moderate drought. Countries where households are
  already stressed from prior shocks are more vulnerable.
- MARKET ACCESS: Drought in a country with good import capacity and
  market function has lower humanitarian impact than drought in a
  landlocked country with poor infrastructure.

WHAT DRIVES DR TRIAGE SCORE DOWN:
- Above-normal rainfall forecast for the upcoming season.
- Good prior harvest providing food reserves.
- Government drought preparedness programs active.
- La Niña/El Niño conditions favorable for this region.

RESOLUTION DATA: EM-DAT for large drought events. FEWS NET IPC phases
are the gold standard for food security status. Note in data_quality
if IPC/FEWS NET coverage is absent for this country.

=== END DR-SPECIFIC GUIDANCE ==="""

    return _assemble_triage_prompt(
        country_name=country_name,
        iso3=iso3,
        hazard_name="Drought",
        hazard_code="DR",
        preamble=preamble,
        guidance_label="DR",
        rc_text=rc_text,
        data_block=data_block,
        guidance_static=guidance_static,
        additional_section=additional_section,
        schema_text=schema_text,
    )


# ---------------------------------------------------------------------------
# FL — Flood
# ---------------------------------------------------------------------------

def build_triage_prompt_fl(
    country_name: str,
    iso3: str,
    resolver_features: Dict[str, Any],
    rc_result: Optional[Dict[str, Any]] = None,
    evidence_pack: Optional[Dict[str, Any]] = None,
    climate_data: Optional[Dict[str, Any]] = None,
    season_context: Optional[str] = None,
    reliefweb_reports: Optional[Any] = None,
    ipc_phases: Optional[Any] = None,
    fewsnet_food_security: Optional[Any] = None,
    inform_severity: Optional[Any] = None,
    acaps_risk_radar: Optional[Any] = None,
    acaps_monitoring: Optional[Any] = None,
    humanitarian_access: Optional[Any] = None,
    enso_context: Optional[str] = None,
    hdx_signals: Optional[str] = None,
    window_context: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """Build triage prompt for Flood (FL)."""

    evidence_text = _format_evidence(evidence_pack)
    rc_text = _format_rc_context(rc_result, interpret=not window_context)
    climate_text = _format_climate_data(climate_data)
    resolver_text = json.dumps(resolver_features, indent=2, default=str)
    schema_text = json.dumps(_TRIAGE_SCHEMA, indent=2)
    season_block = f"\nCurrent season context: {season_context}\n" if season_context else ""

    enso_section = ""
    if enso_context:
        enso_section = f"\n{enso_context}\n"

    # NEW: Format additional data sources
    additional_context = _format_new_data_sections(
        reliefweb_reports=reliefweb_reports,
        ipc_phases=ipc_phases,
        fewsnet_food_security=fewsnet_food_security,
        inform_severity=inform_severity,
        acaps_risk_radar=acaps_risk_radar,
        acaps_monitoring=acaps_monitoring,
        humanitarian_access=humanitarian_access,
        hdx_signals=hdx_signals,
    )
    additional_section = f"\n\n{additional_context}\n" if additional_context else ""

    preamble = _TRIAGE_PREAMBLE.format(
        country_name=country_name,
        iso3=iso3,
        hazard_name="Flood",
        hazard_code="FL",
        rc_context=rc_text,
    )

    data_block = f"""CLIMATE DATA (structured observations and forecasts):
{climate_text}
{season_block}{enso_section}
RESOLVER FEATURES (historical context):
{resolver_text}

EVIDENCE PACK (current situation — from triage-focused web research):
{evidence_text}
"""
    guidance_static = """FL TRIAGE SCORING ANCHORS:

Use the combination of current flood activity, seasonal position, and
forward-looking climate signals:

  Dry season, no flood risk, out of season:               → 0.02–0.08
  Pre-season, normal forecast, standard preparedness:     → 0.08–0.20
  Rainy season active, no unusual flooding:               → 0.15–0.30
  Active flooding, moderate displacement (<50k):          → 0.30–0.50
  Major flooding, significant displacement (50k–500k):    → 0.50–0.70
  Severe/catastrophic flooding, mass displacement:        → 0.70–0.90
  Unprecedented flooding, national emergency:             → 0.90–1.00

Adjust based on:
- SEASONAL POSITION: Score should reflect where the country is in its
  flood season. Pre-season with above-normal rainfall forecast warrants
  a higher score than pre-season with normal forecast.
- GloFAS SIGNALS: If GloFAS shows elevated flood probability on major
  river systems, this is a concrete forward-looking signal.
- COMPOUND RISK: Flooding on top of conflict (limiting response capacity)
  or flooding destroying crops mid-growing-season (amplifying food
  insecurity) warrants a higher score.
- RC RESULT: If RC indicates flood conditions are departing from the
  historical pattern, add 0.05–0.15.
- URBAN vs. RURAL: Urban flooding affects more people per event.
  Riverine flooding of agricultural land has longer-term food security
  implications.
- INFRASTRUCTURE: Dam conditions, levee integrity, drainage systems.
  Known infrastructure weaknesses amplify risk.

WHAT DRIVES FL TRIAGE SCORE DOWN:
- Dry season with months before flood season onset.
- Below-normal or normal rainfall forecast for the upcoming season.
- Effective flood management infrastructure.
- Recent investment in flood preparedness.

RESOLUTION DATA: EM-DAT is the primary source for historical flood
events. GloFAS provides real-time and forecast flood signals. Note in
data_quality if the country has limited hydrological monitoring.

=== END FL-SPECIFIC GUIDANCE ==="""

    rubric = _TRIAGE_SCORING_RUBRIC
    preamble_body = _TRIAGE_PREAMBLE_BODY
    if window_context:
        # The second version of the wording: see SEASONAL_ANCHORS_VERSION.
        data_block = f"{window_context}\n\n{data_block}"
        guidance_static = _FL_ANCHORS_WINDOW
        rubric = _TRIAGE_SCORING_RUBRIC_WINDOW
        preamble_body = _TRIAGE_PREAMBLE_BODY_WINDOW
        preamble = preamble.replace(_TRIAGE_PREAMBLE_BODY, preamble_body)

    return _assemble_triage_prompt(
        country_name=country_name,
        iso3=iso3,
        hazard_name="Flood",
        hazard_code="FL",
        preamble=preamble,
        guidance_label="FL",
        rc_text=rc_text,
        data_block=data_block,
        guidance_static=guidance_static,
        additional_section=additional_section,
        schema_text=schema_text,
        rubric=rubric,
        preamble_body=preamble_body,
    )


# ---------------------------------------------------------------------------
# HW — Heatwave
# ---------------------------------------------------------------------------

def build_triage_prompt_hw(
    country_name: str,
    iso3: str,
    resolver_features: Dict[str, Any],
    rc_result: Optional[Dict[str, Any]] = None,
    evidence_pack: Optional[Dict[str, Any]] = None,
    climate_data: Optional[Dict[str, Any]] = None,
    season_context: Optional[str] = None,
    reliefweb_reports: Optional[Any] = None,
    inform_severity: Optional[Any] = None,
    acaps_risk_radar: Optional[Any] = None,
    acaps_monitoring: Optional[Any] = None,
    humanitarian_access: Optional[Any] = None,
    enso_context: Optional[str] = None,
    hdx_signals: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """Build triage prompt for Heatwave (HW)."""

    evidence_text = _format_evidence(evidence_pack)
    rc_text = _format_rc_context(rc_result)
    climate_text = _format_climate_data(climate_data)
    resolver_text = json.dumps(resolver_features, indent=2, default=str)
    schema_text = json.dumps(_TRIAGE_SCHEMA, indent=2)
    season_block = f"\nCurrent season context: {season_context}\n" if season_context else ""

    enso_section = ""
    if enso_context:
        enso_section = f"\n{enso_context}\n"

    # NEW: Format additional data sources
    additional_context = _format_new_data_sections(
        reliefweb_reports=reliefweb_reports,
        inform_severity=inform_severity,
        acaps_risk_radar=acaps_risk_radar,
        acaps_monitoring=acaps_monitoring,
        humanitarian_access=humanitarian_access,
        hdx_signals=hdx_signals,
    )
    additional_section = f"\n\n{additional_context}\n" if additional_context else ""

    preamble = _TRIAGE_PREAMBLE.format(
        country_name=country_name,
        iso3=iso3,
        hazard_name="Heatwave",
        hazard_code="HW",
        rc_context=rc_text,
    )

    return f"""{preamble}

=== HW-SPECIFIC TRIAGE GUIDANCE ===

CLIMATE DATA (structured observations and forecasts):
{climate_text}
{season_block}{enso_section}
RESOLVER FEATURES (historical context):
{resolver_text}

EVIDENCE PACK (current situation — from triage-focused web research):
{evidence_text}

HW TRIAGE SCORING ANCHORS:

Heatwave humanitarian impact depends on the interaction between temperature
anomaly and vulnerability context. Use both:

  Out of hot season, no heat risk:                        → 0.02–0.08
  Approaching hot season, normal forecast:                → 0.08–0.15
  Hot season active, temperatures within historical norms: → 0.10–0.25
  Active heatwave, temperatures above norms, some impact: → 0.25–0.45
  Severe heatwave, significant health/infrastructure impact: → 0.45–0.65
  Extreme/record heatwave, mass health emergency:         → 0.65–0.85
  Unprecedented heat, critical infrastructure collapse:   → 0.85–1.00

Adjust based on:
- VULNERABILITY AMPLIFIERS: These can shift the score upward significantly:
  * Large outdoor labor force (agriculture, construction)
  * Unreliable power grid (limiting cooling access)
  * Urban heat island effect in densely populated cities
  * Limited water supply for cooling and hydration
  * Elderly/very young population without climate-controlled shelter
  * Conflict or displacement limiting coping mechanisms
- SEASONAL FORECAST: If IRI or CPC forecasts above-normal temperatures
  for the country's hot season, this is a concrete forward-looking signal.
- DURATION: Multi-week sustained heat is much more dangerous than brief
  spikes. Warm overnight temperatures preventing nighttime recovery
  amplify health impacts significantly.
- RC RESULT: If RC indicates heat conditions are anomalous, add 0.05–0.10.
- COMPOUND HAZARDS: Heat + drought (water stress), heat + power outages,
  heat + conflict (limited response capacity) all amplify risk.

WHAT DRIVES HW TRIAGE SCORE DOWN:
- Country not in or approaching its hot season.
- Below-normal or normal temperature forecast.
- Strong climate adaptation infrastructure (cooling centers, grid
  reliability, public health heat action plans).
- Temperate or cool climate with low historical heatwave impact.

IMPORTANT NOTE ON HW DATA QUALITY:
Heatwave is the LEAST well-documented hazard in humanitarian databases.
EM-DAT significantly undercounts heatwave events and mortality, especially
in low-income countries. The absence of heatwave records in EM-DAT does
NOT mean the country does not face heatwave risk. Use climate data and
vulnerability context to assess risk independently of historical event
records. State this data gap clearly in data_quality.

=== END HW-SPECIFIC GUIDANCE ===
{additional_section}
{_TRIAGE_SCORING_RUBRIC}
{_TRIAGE_OUTPUT_INSTRUCTIONS.format(schema=schema_text)}"""


# ---------------------------------------------------------------------------
# TC — Tropical Cyclone
# ---------------------------------------------------------------------------

def build_triage_prompt_tc(
    country_name: str,
    iso3: str,
    resolver_features: Dict[str, Any],
    rc_result: Optional[Dict[str, Any]] = None,
    evidence_pack: Optional[Dict[str, Any]] = None,
    climate_data: Optional[Dict[str, Any]] = None,
    season_context: Optional[str] = None,
    reliefweb_reports: Optional[Any] = None,
    inform_severity: Optional[Any] = None,
    acaps_risk_radar: Optional[Any] = None,
    acaps_monitoring: Optional[Any] = None,
    humanitarian_access: Optional[Any] = None,
    seasonal_tc_context: Optional[str] = None,
    enso_context: Optional[str] = None,
    hdx_signals: Optional[str] = None,
    window_context: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """Build triage prompt for Tropical Cyclone (TC)."""

    evidence_text = _format_evidence(evidence_pack)
    rc_text = _format_rc_context(rc_result, interpret=not window_context)
    climate_text = _format_climate_data(climate_data)
    resolver_text = json.dumps(resolver_features, indent=2, default=str)
    schema_text = json.dumps(_TRIAGE_SCHEMA, indent=2)
    season_block = f"\nCurrent season context: {season_context}\n" if season_context else ""

    enso_section = ""
    if enso_context:
        enso_section = f"\n{enso_context}\n"

    seasonal_tc_section = ""
    if seasonal_tc_context:
        seasonal_tc_section = (
            "\nSEASONAL TC FORECASTS (pre-scraped from TSR, NOAA CPC, BoM):\n"
            f"{seasonal_tc_context}\n"
        )

    # NEW: Format additional data sources
    additional_context = _format_new_data_sections(
        reliefweb_reports=reliefweb_reports,
        inform_severity=inform_severity,
        acaps_risk_radar=acaps_risk_radar,
        acaps_monitoring=acaps_monitoring,
        humanitarian_access=humanitarian_access,
        hdx_signals=hdx_signals,
    )
    additional_section = f"\n\n{additional_context}\n" if additional_context else ""

    preamble = _TRIAGE_PREAMBLE.format(
        country_name=country_name,
        iso3=iso3,
        hazard_name="Tropical Cyclone",
        hazard_code="TC",
        rc_context=rc_text,
    )

    data_block = f"""CLIMATE DATA (structured observations and forecasts):
{climate_text}
{season_block}{enso_section}{seasonal_tc_section}
RESOLVER FEATURES (historical context):
{resolver_text}

EVIDENCE PACK (current situation — from triage-focused web research):
{evidence_text}
"""
    guidance_static = """TC TRIAGE SCORING ANCHORS:

TC risk is highly seasonal, geographically constrained, and event-driven.
Scoring depends heavily on whether the country is in its TC season and
whether any active storms are threatening.

  Outside TC season, no active storms:                    → 0.02–0.05
  TC season approaching, normal seasonal outlook:         → 0.05–0.15
  TC season active, normal activity, no direct threat:    → 0.10–0.25
  TC season active, above-normal outlook, no direct threat: → 0.20–0.35
  Active storm in basin with possible track to country:   → 0.35–0.55
  Active storm on likely track to country:                → 0.55–0.75
  Active intense storm on direct track, landfall expected: → 0.75–0.95

Adjust based on:
- HISTORICAL LANDFALL FREQUENCY: Countries that get hit regularly (e.g.,
  Philippines, Bangladesh, Madagascar) have higher baseline scores during
  their season than countries that rarely experience direct hits.
- ENSO STATE: Strong ENSO signal modifying expected season activity
  should shift the score. La Niña → more Atlantic storms, fewer East
  Pacific. El Niño → opposite.
- COASTAL VULNERABILITY: Low-lying coastal areas, population density
  in coastal zones, quality of building construction, early warning
  system effectiveness.
- COMPOUND RISK: TC + flooding (almost always), TC + displacement,
  TC hitting an area already affected by prior TC or other disaster.
- RC RESULT: If RC indicates unusual TC risk (anomalous SSTs, unexpected
  storm track), add 0.05–0.15.

TC SCORING IS UNIQUELY TIME-SENSITIVE:
Unlike other hazards, TC triage scores can legitimately swing from 0.05
to 0.80 within days as a storm develops and its track becomes clearer.
Score based on the BEST INFORMATION AVAILABLE AT THE TIME OF ASSESSMENT.
If a storm is forming but track is uncertain, reflect that uncertainty
in a moderate score rather than committing to high or low.

WHAT DRIVES TC TRIAGE SCORE DOWN:
- Country is outside its TC season.
- Below-normal seasonal outlook for the relevant basin.
- No active storms in the basin.
- Country is geographically sheltered (e.g., inland, lee side of
  mountain range).

RESOLUTION DATA: EM-DAT for historical TC impact. IBTrACS for historical
TC tracks and frequency. Note if the country has limited historical TC
records in EM-DAT (small island states may have sparse data).

=== END TC-SPECIFIC GUIDANCE ==="""

    rubric = _TRIAGE_SCORING_RUBRIC
    preamble_body = _TRIAGE_PREAMBLE_BODY
    if window_context:
        # The second version of the wording: see SEASONAL_ANCHORS_VERSION.
        data_block = f"{window_context}\n\n{data_block}"
        guidance_static = _TC_ANCHORS_WINDOW
        rubric = _TRIAGE_SCORING_RUBRIC_WINDOW
        preamble_body = _TRIAGE_PREAMBLE_BODY_WINDOW
        preamble = preamble.replace(_TRIAGE_PREAMBLE_BODY, preamble_body)

    return _assemble_triage_prompt(
        country_name=country_name,
        iso3=iso3,
        hazard_name="Tropical Cyclone",
        hazard_code="TC",
        preamble=preamble,
        guidance_label="TC",
        rc_text=rc_text,
        data_block=data_block,
        guidance_static=guidance_static,
        additional_section=additional_section,
        schema_text=schema_text,
        rubric=rubric,
        preamble_body=preamble_body,
    )


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

TRIAGE_PROMPT_BUILDERS = {
    "ACE": build_triage_prompt_ace,
    "DR": build_triage_prompt_dr,
    "FL": build_triage_prompt_fl,
    "TC": build_triage_prompt_tc,
}


def build_triage_prompt(
    hazard_code: str,
    country_name: str,
    iso3: str,
    resolver_features: Dict[str, Any],
    rc_result: Optional[Dict[str, Any]] = None,
    evidence_pack: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> str:
    """Dispatch to the appropriate per-hazard triage prompt builder.

    Parameters
    ----------
    hazard_code : one of ACE, DR, FL, HW, TC
    country_name : full country name
    iso3 : ISO 3166-1 alpha-3 code
    resolver_features : historical base rate data from resolver
    rc_result : dict from the prior RC assessment (injected as context)
    evidence_pack : dict from triage-focused grounding call
    **kwargs : passed to hazard-specific builder (e.g., acled_summary,
        climate_data, season_context)
    """
    builder = TRIAGE_PROMPT_BUILDERS.get(hazard_code)
    if builder is None:
        raise ValueError(f"No triage prompt builder for hazard code: {hazard_code}")
    return builder(
        country_name=country_name,
        iso3=iso3,
        resolver_features=resolver_features,
        rc_result=rc_result,
        evidence_pack=evidence_pack,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _format_evidence(evidence_pack: Optional[Dict[str, Any]]) -> str:
    if not evidence_pack:
        return "Evidence pack unavailable (web research disabled or failed)."
    md = evidence_pack.get("markdown") or ""
    if not md.strip():
        return "Evidence pack was empty — no recent signals found."
    return md


def _format_rc_context(rc_result: Optional[Dict[str, Any]], *, interpret: bool = True) -> str:
    """Format the RC result as structured context for the triage prompt.

    ``interpret=False`` leaves out the closing instruction on how to weigh it.
    """
    if not rc_result:
        return (
            "RC assessment unavailable. Score triage based on evidence pack "
            "and resolver features only. Be slightly more conservative without "
            "RC context — you may be missing emerging signals."
        )

    lk = rc_result.get("likelihood", 0.0)
    mag = rc_result.get("magnitude", 0.0)
    direction = rc_result.get("direction", "unclear")
    window = rc_result.get("window", "unclear")
    bullets = rc_result.get("rationale_bullets", [])
    confidence = rc_result.get("confidence_note", "")

    lines = [
        f"  RC likelihood: {lk:.2f}",
        f"  RC magnitude:  {mag:.2f}",
        f"  RC direction:  {direction}",
        f"  RC window:     {window}",
    ]
    if bullets:
        lines.append("  RC rationale:")
        for b in bullets[:4]:
            lines.append(f"    - {b}")
    if confidence:
        lines.append(f"  RC confidence: {confidence}")

    if not interpret:
        return "\n".join(lines)

    # Interpretation guidance
    if lk <= 0.10:
        lines.append("  → Pattern is stable. Focus triage on current/chronic conditions.")
    elif lk <= 0.30:
        lines.append("  → Some emerging signals. Factor into triage but don't overweight.")
    elif lk <= 0.55:
        lines.append("  → Significant emerging risk. Triage should reflect this — add 0.05–0.15 to what current conditions alone would suggest.")
    else:
        lines.append("  → Strong regime change signal. Triage should substantially account for imminent pattern break.")

    return "\n".join(lines)


def _format_acled_summary(acled_summary: Optional[Dict[str, Any]]) -> str:
    if not acled_summary:
        return (
            "ACLED summary unavailable. Assess based on evidence pack and "
            "resolver features only."
        )

    if acled_summary.get("inputs_version"):
        from horizon_scanner import rc_inputs

        return rc_inputs.format_acled_summary(acled_summary)

    lines = []
    f12 = acled_summary.get("fatalities_trailing_12m")
    f3 = acled_summary.get("fatalities_trailing_3m")
    e12 = acled_summary.get("events_trailing_12m")
    e3 = acled_summary.get("events_trailing_3m")
    trend = acled_summary.get("trend_direction")
    pct = acled_summary.get("trend_pct_change")

    if f12 is not None:
        lines.append(f"- Fatalities (trailing 12 months): {f12:,}")
    if f3 is not None:
        lines.append(f"- Fatalities (trailing 3 months): {f3:,}")
    if e12 is not None:
        lines.append(f"- Events (trailing 12 months): {e12:,}")
    if e3 is not None:
        lines.append(f"- Events (trailing 3 months): {e3:,}")
    if trend:
        trend_str = f"- Trend: {trend}"
        if pct is not None:
            trend_str += f" ({pct:+.0f}% change, last 3m vs prior 3m)"
        lines.append(trend_str)

    top_types = acled_summary.get("top_event_types")
    if top_types:
        types_str = ", ".join(f"{t} ({c})" for t, c in top_types[:4])
        lines.append(f"- Top event types (12m): {types_str}")

    return "\n".join(lines) if lines else "ACLED data present but empty."


def _format_climate_data(climate_data: Optional[Dict[str, Any]]) -> str:
    if not climate_data:
        return "Structured climate data unavailable."

    lines = []
    for key, val in climate_data.items():
        if val is not None:
            label = key.replace("_", " ").capitalize()
            lines.append(f"- {label}: {val}")

    return "\n".join(lines) if lines else "Climate data present but empty."
