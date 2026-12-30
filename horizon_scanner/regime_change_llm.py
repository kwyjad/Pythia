# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Regime-change LLM module — per-hazard Gemini API calls for RC assessment.

This module runs separate RC assessments for each hazard (ACE, FL, DR, TC, HW),
each with its own dedicated Google Search grounding call.  DI is silenced
(defaults returned, no LLM call).  Seasonal filtering skips out-of-season
hazards based on resolver/data/seasonal_hazards.csv.

Each active hazard goes through:
  1. Per-hazard grounding call (Gemini + Google Search)
  2. Per-hazard RC prompt (2-pass for reliability)
  3. 2-pass merge → merged RC dict

The public entry point ``run_rc_for_country`` preserves the same return shape
as before::

    {
        "hazards": {"ACE": {"likelihood": ..., ...}, ...},
        "status": "ok" | "degraded" | "failed",
        "pass_results": [...],
    }
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import time
from datetime import date as date_type
from pathlib import Path
from typing import Any, Dict, Set

from forecaster.providers import (
    ModelSpec,
    call_chat_ms,
    estimate_cost_usd,
)
from horizon_scanner import rc_inputs
from horizon_scanner._utils import (
    merge_unique,
    merge_unique_signals,
    parse_json_response,
    repair_json_response,
    resolve_hs_model,
    short_error,
    status_from_error,
)
from horizon_scanner.db_writer import log_hs_hazard_tail_packs_to_db
from horizon_scanner.llm_logging import (
    build_compact_grounding_log,
    log_hs_llm_call,
    resolve_grounding_model_id,
)
from pythia.test_mode import is_test_mode
from horizon_scanner.rc_grounding_prompts import (
    build_grounding_prompt,
    get_recency_days,
)
from horizon_scanner.rc_prompts import build_rc_prompt
from horizon_scanner.regime_change import coerce_regime_change
from horizon_scanner.seasonal_context import CLIMATE_HAZARDS, load_seasonal_forecasts
from horizon_scanner.seasonal_filter import get_active_hazards

logger = logging.getLogger(__name__)

HS_TEMPERATURE = float(os.getenv("HS_TEMPERATURE", "0.0"))


def _rc_pass_count() -> int:
    """Number of RC LLM passes per hazard (default 1, max 2).

    Two passes only add signal when pass 2 is configured for diversity
    (a different `PYTHIA_RC_MODEL_PASS2` model or a nonzero temperature).
    With the default config — same model, same prompt, temperature 0.0 —
    the passes are deterministic duplicates and the mean-based merge is a
    no-op, so pass 2 doubles cost and latency for zero information
    (verified verbatim-identical outputs, July 2026 two-country run).
    Read at call time so tests and workflows can override per run.
    """
    try:
        n = int(os.getenv("PYTHIA_HS_RC_PASSES", "1"))
    except ValueError:
        n = 1
    return max(1, min(2, n))


# All RC-eligible hazard codes (DI excluded).
_RC_HAZARDS = {"ACE", "DR", "FL", "TC"}

# Default RC values for hazards that are seasonally inactive.
_RC_DEFAULTS: Dict[str, Any] = {
    "likelihood": 0.05,
    "direction": "unclear",
    "magnitude": 0.05,
    "window": "",
    "rationale_bullets": [],
    "trigger_signals": [],
    "valid": True,
    "status": "seasonal_skip",
}



# ---------------------------------------------------------------------------
# Model call (unchanged from previous version)
# ---------------------------------------------------------------------------

def _rc_model_spec(pass_idx: int = 1) -> ModelSpec:
    """Resolve the primary RC ModelSpec for a pass (env > config role).

    Single source of the pass-model rule, shared by the sync call path and
    the staged pipeline's batch enqueue (hs_batch.enqueue_hazard_call) so
    batch request bodies match the sync ones.
    """

    from pythia.llm_profiles import get_role_model, split_model_ref

    if pass_idx == 2:
        model_spec_str = os.getenv("PYTHIA_RC_MODEL_PASS2") or get_role_model("rc_pass2")
    else:
        model_spec_str = os.getenv("PYTHIA_RC_MODEL_PASS1") or get_role_model("rc_pass1")

    provider, model_id = split_model_ref(model_spec_str)
    return ModelSpec(
        name=model_id,  # specific model id — never a generic family label
        provider=provider,
        model_id=model_id,
        active=True,
        purpose="hs_regime_change",
    )


async def _call_rc_model(
    prompt_text: str,
    *,
    run_id: str | None = None,
    fallback_specs: list[ModelSpec] | None = None,
    pass_idx: int = 1,
) -> tuple[str, Dict[str, Any], str, ModelSpec]:
    """Call the LLM for regime-change assessment.

    Pass 1: Primary RC model (config role ``rc_pass1``)
    Pass 2: Secondary RC model for diversity (config role ``rc_pass2``)

    Override via env vars:
      PYTHIA_RC_MODEL_PASS1=google:gemini-3.8-flash
      PYTHIA_RC_MODEL_PASS2=google:gemini-3.8-flash

    Returns (text, usage, error, model_spec).
    """

    spec = _rc_model_spec(pass_idx)
    start = time.time()
    try:
        text, usage, error = await call_chat_ms(
            spec,
            prompt_text,
            temperature=HS_TEMPERATURE,
            prompt_key="hs.regime_change.v2",
            prompt_version=rc_inputs.prompt_version("2.0.0"),
            component="HorizonScanner",
            run_id=run_id,
            log_call=False,  # rich-logged via log_hs_llm_call in the pass loop
        )
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = int((time.time() - start) * 1000)
        return "", {"elapsed_ms": elapsed_ms}, f"provider call error: {exc}", spec

    usage = usage or {}
    usage.setdefault("elapsed_ms", int((time.time() - start) * 1000))
    if not error:
        usage["fallback_used"] = False
        usage["model_selected"] = f"{spec.provider}:{spec.model_id}"
        return text, usage, error, spec

    primary_error = short_error(error)
    fallback_specs = fallback_specs or []
    for fallback_spec in fallback_specs:
        fallback_start = time.time()
        try:
            fallback_text, fallback_usage, fallback_error = await call_chat_ms(
                fallback_spec,
                prompt_text,
                temperature=HS_TEMPERATURE,
                prompt_key="hs.regime_change.v2",
                prompt_version=rc_inputs.prompt_version("2.0.0"),
                component="HorizonScanner",
                run_id=run_id,
                log_call=False,  # rich-logged via log_hs_llm_call in the pass loop
            )
        except Exception as exc:  # noqa: BLE001
            fallback_error = f"provider call error: {exc}"
            fallback_text = ""
            fallback_usage = {}
        fallback_usage = fallback_usage or {}
        fallback_usage.setdefault("elapsed_ms", int((time.time() - fallback_start) * 1000))
        fallback_usage["fallback_used"] = True
        fallback_usage["primary_error"] = primary_error
        fallback_usage["model_selected"] = f"{fallback_spec.provider}:{fallback_spec.model_id}"
        if not fallback_error:
            return fallback_text, fallback_usage, "", fallback_spec
    usage["fallback_used"] = True
    usage["primary_error"] = primary_error
    usage["model_selected"] = f"{spec.provider}:{spec.model_id}"
    return "", usage, error, spec


# ---------------------------------------------------------------------------
# Per-hazard grounding
# ---------------------------------------------------------------------------

def _render_grounding_markdown(pack: dict[str, Any]) -> str:
    """Render an evidence pack dict as markdown for injection into RC prompts."""
    structural = (pack.get("structural_context") or "(none)").strip()
    recent_signals = pack.get("recent_signals") or []
    sources = pack.get("sources") or []

    lines = ["# Evidence pack", ""]
    lines.append(f"Query: {pack.get('query', '')}")
    if pack.get("recency_days"):
        lines.append(f"Recency window: last {pack.get('recency_days')} days")
    lines.append(f"Grounded: {bool(pack.get('grounded'))}")
    lines.append("")
    lines.append("Structural context (background only):")
    lines.append(structural if structural else "(none)")
    lines.append("")
    lines.append("Recent signals (last window):")
    if recent_signals:
        for sig in recent_signals:
            lines.append(f"- {sig}")
    else:
        lines.append("- (none)")
    lines.append("")
    lines.append("Sources:")
    if sources:
        for src in sources:
            if isinstance(src, dict):
                title = src.get("title") or src.get("url") or "(untitled)"
                url = src.get("url") or ""
            else:
                title = getattr(src, "title", "") or getattr(src, "url", "(untitled)")
                url = getattr(src, "url", "")
            lines.append(f"- {title} — {url}")
    else:
        lines.append("- (none)")
    return "\n".join(lines)


def _run_grounding_for_hazard(
    hazard_code: str,
    country_name: str,
    iso3: str,
    *,
    run_id: str | None = None,
) -> dict[str, Any] | None:
    """Run a per-hazard grounding call (Brave primary, OpenAI/Gemini fallback).

    Three-tier fallback chain:
      1. Brave Search (direct, deterministic) — primary
      2. OpenAI web_search (LLM-mediated) — first fallback
      3. Gemini grounding — second fallback

    Override with PYTHIA_GROUNDING_PRIMARY_BACKEND: "brave" (default),
    "openai", or "gemini".

    Returns an evidence pack dict with a ``markdown`` key ready for the
    RC prompt, or *None* on failure.
    """

    _HAZARD_QUERY_LABELS = {
        "ACE": "armed conflict violence displacement humanitarian situation",
        "DR": "drought food insecurity food security crisis",
        "FL": "flooding displacement humanitarian impact",
        "TC": "tropical cyclone hurricane typhoon storm impact",
    }

    try:
        grounding_prompt = build_grounding_prompt(hazard_code, country_name, iso3)
        recency = get_recency_days(hazard_code)
        label = _HAZARD_QUERY_LABELS.get(hazard_code, f"{hazard_code} recent developments")
        query_label = f"{country_name} ({iso3}) {label} {date_type.today().year}"

        primary_backend = os.getenv("PYTHIA_GROUNDING_PRIMARY_BACKEND", "brave").lower()
        pack = None

        # Build a broader fallback query: drop year, add generic humanitarian terms.
        fallback_query = query_label.replace(f" {date_type.today().year}", "")
        fallback_query += " humanitarian crisis update"

        def _has_sources(p: dict | None) -> bool:
            return p is not None and (bool(p.get("sources")) or bool(p.get("grounded")))

        def _try_fallbacks(primary_pack: dict | None, backends: list[str]) -> dict | None:
            """Try fallback backends in order until one returns sources."""
            result = primary_pack
            for backend in backends:
                if _has_sources(result):
                    break
                fb = None
                if backend == "brave":
                    fb = _try_brave_grounding(fallback_query, recency, iso3, hazard_code, "RC", country_name=country_name)
                elif backend == "openai":
                    fb = _try_openai_grounding(fallback_query, recency, iso3, hazard_code, "RC")
                elif backend == "gemini":
                    fb = _try_gemini_grounding(fallback_query, recency, grounding_prompt, iso3, hazard_code, "RC")
                if _has_sources(fb):
                    result = fb
                elif result is None:
                    result = fb
            return result

        if primary_backend == "brave":
            pack = _try_brave_grounding(query_label, recency, iso3, hazard_code, "RC", country_name=country_name)
            pack = _try_fallbacks(pack, ["openai", "gemini"])
        elif primary_backend == "openai":
            pack = _try_openai_grounding(query_label, recency, iso3, hazard_code, "RC")
            pack = _try_fallbacks(pack, ["brave", "gemini"])
        else:  # gemini
            pack = _try_gemini_grounding(query_label, recency, grounding_prompt, iso3, hazard_code, "RC")
            pack = _try_fallbacks(pack, ["brave", "openai"])

        if pack is None:
            pack = {"sources": [], "grounded": False, "markdown": "", "debug": {"grounding_backend": "all_failed"}}

        pack["markdown"] = _render_grounding_markdown(pack)

        # Log grounding call to llm_calls for cost tracking
        try:
            usage_info = dict(pack.get("debug", {}).get("usage", {}))
            model_id = resolve_grounding_model_id(pack)
            provider = pack.get("debug", {}).get("grounding_backend", "unknown")
            if "brave" in provider:
                provider = "brave"
            elif "openai" in provider:
                provider = "openai"
            elif "gemini" in provider:
                provider = "google"
            if not usage_info.get("cost_usd") and usage_info.get("total_tokens"):
                usage_info["cost_usd"] = estimate_cost_usd(str(model_id), usage_info)
            log_hs_llm_call(
                hs_run_id=run_id,
                iso3=iso3,
                hazard_code=f"grounding_{hazard_code}",
                model_spec=ModelSpec(
                    name="Grounding", provider=provider,
                    model_id=str(model_id), active=True, purpose="hs_grounding",
                ),
                prompt_text=query_label,
                response_text=build_compact_grounding_log(pack),
                usage=usage_info,
                error_text=str(pack["error"]["message"]) if pack.get("error") and isinstance(pack["error"], dict) else None,
                is_test=is_test_mode(),
                call_type="rc_grounding",
            )
        except Exception:  # noqa: BLE001
            logger.debug("Failed to log grounding call for %s %s", iso3, hazard_code, exc_info=True)

        return pack
    except Exception as exc:  # noqa: BLE001
        logger.warning("RC grounding failed for %s %s: %s", iso3, hazard_code, exc)
        return None


def _try_brave_grounding(
    query_label: str,
    recency: int,
    iso3: str,
    hazard_code: str,
    context: str,
    country_name: str | None = None,
) -> dict[str, Any] | None:
    """Try Brave Search API grounding. Returns pack dict or None."""
    try:
        from pythia.web_research.backends.brave_search import (
            fetch_via_brave_search,
            stage_grounding_limits,
        )
        limits = stage_grounding_limits("RC")
        evidence_pack = fetch_via_brave_search(
            query_label,
            recency_days=recency,
            include_structural=True,
            timeout_sec=30,
            max_results=limits["max_sources"],
            hazard_code=hazard_code,
            country_name=country_name,
            max_queries=limits["max_queries"],
        )
        pack = evidence_pack.to_dict() if hasattr(evidence_pack, "to_dict") else dict(evidence_pack)
        if pack.get("sources") or pack.get("grounded"):
            pack.setdefault("debug", {})["grounding_backend"] = "brave_search"
        else:
            pack.setdefault("debug", {})["grounding_backend"] = "brave_search_empty"
        return pack
    except Exception as exc:
        logger.debug("%s grounding Brave failed for %s %s: %s", context, iso3, hazard_code, exc)
        return None


def _try_openai_grounding(
    query_label: str,
    recency: int,
    iso3: str,
    hazard_code: str,
    context: str,
) -> dict[str, Any] | None:
    """Try OpenAI web search grounding. Returns pack dict or None."""
    try:
        from pythia.web_research.backends.openai_web_search import fetch_via_openai_web_search
        evidence_pack = fetch_via_openai_web_search(
            query_label,
            recency_days=recency,
            include_structural=True,
            timeout_sec=60,
            max_results=10,
        )
        pack = evidence_pack.to_dict() if hasattr(evidence_pack, "to_dict") else dict(evidence_pack)
        if pack.get("sources") or pack.get("grounded"):
            pack.setdefault("debug", {})["grounding_backend"] = "openai_web_search"
        else:
            pack.setdefault("debug", {})["grounding_backend"] = "openai_web_search_empty"
        return pack
    except Exception as exc:
        logger.debug("%s grounding OpenAI failed for %s %s: %s", context, iso3, hazard_code, exc)
        return None


def _try_gemini_grounding(
    query_label: str,
    recency: int,
    grounding_prompt: str,
    iso3: str,
    hazard_code: str,
    context: str,
) -> dict[str, Any] | None:
    """Try Gemini Google Search grounding. Returns pack dict or None."""
    try:
        from pythia.web_research.backends.gemini_grounding import fetch_via_gemini
        evidence_pack = fetch_via_gemini(
            query=query_label,
            recency_days=recency,
            include_structural=True,
            timeout_sec=60,
            max_results=10,
            custom_prompt=grounding_prompt,
        )
        pack = evidence_pack.to_dict() if hasattr(evidence_pack, "to_dict") else dict(evidence_pack)
        if pack.get("sources") or pack.get("grounded"):
            pack.setdefault("debug", {})["grounding_backend"] = "gemini_grounding"
        else:
            pack.setdefault("debug", {})["grounding_backend"] = "gemini_grounding_empty"
        return pack
    except Exception as exc:
        logger.debug("%s grounding Gemini failed for %s %s: %s", context, iso3, hazard_code, exc)
        return None


# ---------------------------------------------------------------------------
# Single-hazard 2-pass merge
# ---------------------------------------------------------------------------

def _merge_single_hazard_passes(
    p1: Dict[str, Any],
    p2: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge two passes of a single hazard's RC assessment.

    Averages numeric fields, reconciles categorical fields.
    """
    rc1_valid = bool(p1.get("valid"))
    rc2_valid = bool(p2.get("valid"))
    rc1_likelihood = p1.get("likelihood")
    rc2_likelihood = p2.get("likelihood")
    rc1_magnitude = p1.get("magnitude")
    rc2_magnitude = p2.get("magnitude")
    rc1_direction = p1.get("direction") or "unclear"
    rc2_direction = p2.get("direction") or "unclear"
    rc1_window = p1.get("window") or ""
    rc2_window = p2.get("window") or ""

    if rc1_valid and rc2_valid:
        rc_likelihood = (float(rc1_likelihood) + float(rc2_likelihood)) / 2
        rc_magnitude = (float(rc1_magnitude) + float(rc2_magnitude)) / 2
        rc_valid = True
        rc_status = "ok"
        if rc1_direction == "unclear" or rc2_direction == "unclear":
            rc_direction = "unclear"
        elif rc1_direction == rc2_direction:
            rc_direction = rc1_direction
        else:
            rc_direction = "mixed"
        if rc1_window == rc2_window:
            rc_window = rc1_window
        elif rc1_window and not rc2_window:
            rc_window = rc1_window
        elif rc2_window and not rc1_window:
            rc_window = rc2_window
        else:
            rc_window = ""
    elif rc1_valid:
        rc_likelihood = float(rc1_likelihood)
        rc_magnitude = float(rc1_magnitude)
        rc_valid = True
        rc_status = "degraded"
        rc_direction = rc1_direction
        rc_window = rc1_window
    elif rc2_valid:
        rc_likelihood = float(rc2_likelihood)
        rc_magnitude = float(rc2_magnitude)
        rc_valid = True
        rc_status = "degraded"
        rc_direction = rc2_direction
        rc_window = rc2_window
    else:
        rc_likelihood = 0.0
        rc_magnitude = 0.0
        rc_valid = False
        rc_status = "error"
        rc_direction = "unclear"
        rc_window = ""

    rc_bullets = merge_unique(
        p1.get("rationale_bullets") or [],
        p2.get("rationale_bullets") or [],
    )
    rc_signals = merge_unique_signals(
        p1.get("trigger_signals") or [],
        p2.get("trigger_signals") or [],
    )

    return {
        "likelihood": rc_likelihood,
        "direction": rc_direction,
        "magnitude": rc_magnitude,
        "window": rc_window,
        "rationale_bullets": rc_bullets,
        "trigger_signals": rc_signals,
        "valid": rc_valid,
        "status": rc_status,
    }


# ---------------------------------------------------------------------------
# Single-hazard 2-pass RC assessment
# ---------------------------------------------------------------------------

def _run_rc_for_single_hazard(
    hazard_code: str,
    country_name: str,
    iso3: str,
    resolver_features: Dict[str, Any],
    evidence_pack: Dict[str, Any] | None,
    *,
    run_id: str,
    fallback_specs: list[ModelSpec],
    crisiswatch_data: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run a 2-pass RC assessment for a single hazard.

    Returns a merged RC dict: ``{likelihood, direction, magnitude, window,
    rationale_bullets, trigger_signals, valid, status}``.
    """

    # Inject NMME seasonal climate data for climate-sensitive hazards.
    climate_kwargs: dict[str, Any] = {}
    if hazard_code in CLIMATE_HAZARDS:
        try:
            seasonal = load_seasonal_forecasts(iso3)
            if seasonal:
                climate_kwargs["climate_data"] = seasonal
        except Exception as exc:
            logger.debug("Seasonal forecast load failed for %s: %s", iso3, exc)

    # Inject pre-scraped seasonal TC forecasts for TC hazard.
    if hazard_code == "TC":
        try:
            from horizon_scanner.seasonal_tc import get_seasonal_tc_context_for_country
            stc = get_seasonal_tc_context_for_country(iso3)
            if stc:
                climate_kwargs["seasonal_tc_context"] = stc
        except Exception as exc:
            logger.debug("Seasonal TC context load failed for %s: %s", iso3, exc)

    # Inject ENSO forecast context for climate-sensitive hazards.
    if hazard_code in CLIMATE_HAZARDS:
        try:
            from horizon_scanner.enso import get_enso_prompt_context
            enso_ctx = get_enso_prompt_context()
            if enso_ctx:
                climate_kwargs["enso_context"] = enso_ctx
        except Exception as exc:
            logger.debug("ENSO context load failed: %s", exc)

    # Inject conflict forecasts and ICG "On the Horizon" for ACE hazard.
    conflict_kwargs: dict[str, Any] = {}
    if hazard_code == "ACE":
        # The ACE builder has taken an acled_summary since it was written
        # and no caller ever passed one, so every ACE prompt opened its
        # ACLED section with "unavailable ... do not assume either" a few
        # lines above RESOLVER FEATURES carrying the ACLED numbers.
        try:
            from horizon_scanner.horizon_scanner import (
                _build_acled_summary_for_country,
            )
            acled = _build_acled_summary_for_country(iso3)
            if acled:
                conflict_kwargs["acled_summary"] = acled
        except Exception as exc:
            logger.debug("ACLED summary load failed for %s: %s", iso3, exc)

        try:
            from horizon_scanner.conflict_forecasts import load_conflict_forecasts
            forecasts = load_conflict_forecasts(iso3)
            if forecasts and rc_inputs.enabled():
                forecasts = rc_inputs.drop_stale_forecasts(forecasts)
            if forecasts:
                conflict_kwargs["conflict_forecasts"] = forecasts
        except Exception as exc:
            logger.debug("Conflict forecast load failed for %s: %s", iso3, exc)

        try:
            from horizon_scanner.crisiswatch import format_crisiswatch_for_prompt
            cw_note = format_crisiswatch_for_prompt(iso3, crisiswatch_data)
            if cw_note:
                conflict_kwargs["crisiswatch_context"] = cw_note
                # Backwards compat: also set icg_on_the_horizon
                conflict_kwargs["icg_on_the_horizon"] = cw_note
        except Exception as exc:
            logger.debug("CrisisWatch load failed for %s: %s", iso3, exc)

    # Inject HDX Signals for all hazards.
    hdx_kwargs: dict[str, Any] = {}
    try:
        from horizon_scanner.hdx_signals import format_hdx_signals_for_prompt
        hdx_text = format_hdx_signals_for_prompt(iso3, hazard_code)
        if hdx_text:
            hdx_kwargs["hdx_signals"] = hdx_text
    except Exception as exc:
        logger.debug("HDX Signals load failed for %s %s: %s", iso3, hazard_code, exc)

    # Inject GDELT media conflict indicators (ACE only).
    gdelt_kwargs: dict[str, Any] = {}
    if hazard_code == "ACE":
        try:
            from pythia.gdelt import format_gdelt_for_rc_prompt
            gdelt_text = format_gdelt_for_rc_prompt(iso3, country_name=country_name)
            if gdelt_text:
                gdelt_kwargs["gdelt_conflict_indicators"] = gdelt_text
        except Exception as exc:
            logger.debug("GDELT load failed for %s: %s", iso3, exc)

    # --- Load additional structured data sources for RC ---
    new_data_kwargs: dict[str, Any] = {}
    # ReliefWeb reports (all hazards)
    try:
        from horizon_scanner.reliefweb import load_reliefweb_reports
        rw_reports = load_reliefweb_reports(iso3)
        if rw_reports:
            new_data_kwargs["reliefweb_reports"] = rw_reports
    except Exception as exc:
        logger.debug("ReliefWeb load failed for %s: %s", iso3, exc)
    # ACLED political events (ACE only)
    if hazard_code == "ACE":
        try:
            from pythia.acled_political import load_acled_political_events
            pol_events = load_acled_political_events(iso3)
            if pol_events:
                new_data_kwargs["acled_political_events"] = pol_events
        except Exception as exc:
            logger.debug("ACLED political load failed for %s: %s", iso3, exc)
    # ACAPS INFORM Severity (all hazards)
    try:
        from pythia.acaps import load_inform_severity
        inform = load_inform_severity(iso3)
        if inform:
            new_data_kwargs["inform_severity"] = inform
    except Exception as exc:
        logger.debug("INFORM Severity load failed for %s: %s", iso3, exc)
    # ACAPS Risk Radar (all hazards)
    try:
        from pythia.acaps import load_risk_radar
        risks = load_risk_radar(iso3)
        if risks:
            new_data_kwargs["acaps_risk_radar"] = risks
    except Exception as exc:
        logger.debug("ACAPS Risk Radar load failed for %s: %s", iso3, exc)
    # ACAPS Daily Monitoring (all hazards)
    try:
        from pythia.acaps import load_daily_monitoring
        monitoring = load_daily_monitoring(iso3)
        if monitoring:
            new_data_kwargs["acaps_monitoring"] = monitoring
    except Exception as exc:
        logger.debug("ACAPS Daily Monitoring load failed for %s: %s", iso3, exc)
    # FEWS NET food security (DR and ACE)
    if hazard_code in ("ACE", "DR"):
        try:
            from pythia.food_security import load_food_security
            food_sec = load_food_security(iso3)
            if food_sec:
                new_data_kwargs["fewsnet_food_security"] = food_sec
        except Exception as exc:
            logger.debug("FEWS NET food security load failed for %s: %s", iso3, exc)

    prompt = build_rc_prompt(
        hazard_code,
        country_name=country_name,
        iso3=iso3,
        resolver_features=resolver_features,
        evidence_pack=evidence_pack,
        **climate_kwargs,
        **conflict_kwargs,
        **hdx_kwargs,
        **gdelt_kwargs,
        **new_data_kwargs,
    )

    from horizon_scanner import hs_batch

    rc_mode = hs_batch.family_mode("hs_rc")
    if rc_mode == "submit":
        # Staged pipeline hs_submit: enqueue the pass calls as Batch-API
        # requests and stop — parsing/merging happens in the collect stage.
        # A non-batchable provider is simply not enqueued; its replay miss
        # routes the call down the sync path in the collect stage.
        for pass_idx in range(1, _rc_pass_count() + 1):
            hs_batch.enqueue_hazard_call(
                "hs_rc",
                prompt,
                spec=_rc_model_spec(pass_idx),
                iso3=iso3,
                hazard_code=hazard_code,
                pass_idx=pass_idx,
                temperature=HS_TEMPERATURE,
            )
        _run_shadow(prompt, run_id=run_id, iso3=iso3, hazard_code=hazard_code, mode=rc_mode)
        return {**_RC_DEFAULTS, "valid": False, "status": "pending_batch"}

    pass_rcs: list[Dict[str, Any]] = []
    pass_results: list[dict[str, Any]] = []

    for pass_idx in range(1, _rc_pass_count() + 1):
        call_start = time.time()
        replayed = None
        if rc_mode == "collect":
            replayed = hs_batch.replay_hazard_call(
                "hs_rc", iso3=iso3, hazard_code=hazard_code, pass_idx=pass_idx
            )
            if replayed is None:
                hs_batch.mark_fallback(
                    "hs_rc", iso3=iso3, hazard_code=hazard_code, pass_idx=pass_idx
                )
        sent_prompt: str | None = None
        if replayed is not None:
            text, usage, error, model_spec = replayed
            # The prompt the batch item was SENT (collect-stage prompts are rebuilt).
            sent_prompt = (usage or {}).pop("sent_prompt_text", None) or None
        else:
            text, usage, error, model_spec = asyncio.run(
                _call_rc_model(prompt, run_id=run_id, fallback_specs=fallback_specs, pass_idx=pass_idx)
            )
        usage = usage or {}
        usage.setdefault("elapsed_ms", int((time.time() - call_start) * 1000))

        log_error_text: str | None = None
        parsed: Dict[str, Any] = {}
        parse_ok = True
        json_repair_used = False
        repair_error: str | None = None
        repair_model_selected: str | None = None

        if error:
            log_error_text = str(error)
            parse_ok = False
        else:
            raw = (text or "").strip()
            if not raw:
                log_error_text = "empty response"
                parse_ok = False
            else:
                try:
                    parsed = parse_json_response(raw)
                except Exception as exc:  # noqa: BLE001
                    debug_dir = Path("debug/hs_rc_raw")
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    raw_path = debug_dir / f"{run_id}__{iso3}__{hazard_code}__rc_pass{pass_idx}.txt"
                    raw_path.write_text(text or "", encoding="utf-8")
                    log_error_text = f"rc parse failed: {type(exc).__name__}: {exc}"
                    parse_ok = False
                    logger.error(
                        "RC parse failed for %s %s pass %s: %s (raw saved to %s)",
                        iso3, hazard_code, pass_idx, exc, raw_path,
                    )
                    repair_obj, repair_usage, repair_error, repair_spec = asyncio.run(
                        repair_json_response(
                            raw,
                            run_id=run_id,
                            fallback_specs=fallback_specs,
                            prompt_key="hs.regime_change.json_repair",
                        )
                    )
                    if not repair_error:
                        parsed = repair_obj
                        parse_ok = True
                        json_repair_used = True
                        log_error_text = None
                        if repair_spec:
                            repair_model_selected = f"{repair_spec.provider}:{repair_spec.model_id}"
                        if repair_usage:
                            usage.setdefault("repair_usage", repair_usage)
                    else:
                        repair_model_selected = (
                            f"{repair_spec.provider}:{repair_spec.model_id}" if repair_spec else None
                        )

        # The per-hazard RC prompt returns a flat RC object (not nested {hazards: ...}).
        # Coerce it through the standard RC normalizer.
        rc_obj = coerce_regime_change(parsed if parse_ok else None)

        usage_for_log = dict(usage or {})
        if json_repair_used:
            usage_for_log["json_repair_used"] = True
            if repair_model_selected:
                usage_for_log["repair_model_selected"] = repair_model_selected
        if repair_error:
            usage_for_log["repair_error"] = short_error(repair_error)
        if (usage_for_log.get("cost_usd") in (None, 0, 0.0)) and (usage_for_log.get("total_tokens") or 0):
            model_id_for_cost = getattr(model_spec, "model_id", None) or resolve_hs_model()
            if model_id_for_cost:
                usage_for_log["cost_usd"] = estimate_cost_usd(str(model_id_for_cost), usage_for_log)

        # Replayed batch results log exactly once across (re-)collect stages;
        # sync calls always log (a real provider call happened just now).
        _rc_label = f"rc_{hazard_code}_pass_{pass_idx}"
        if replayed is None or not hs_batch.llm_call_already_logged(run_id, iso3, _rc_label):
            log_hs_llm_call(
                hs_run_id=run_id,
                iso3=iso3,
                hazard_code=_rc_label,
                model_spec=model_spec,
                prompt_text=sent_prompt or prompt,
                response_text=text or "",
                usage=usage_for_log,
                error_text=log_error_text,
                is_test=is_test_mode(),
                call_type=f"rc_pass_{pass_idx}",
            )
            logger.info(
                "RC logged call: hs_run_id=%s iso3=%s hazard=rc_%s_pass_%s",
                run_id, iso3, hazard_code, pass_idx,
            )

        pass_rcs.append(rc_obj)
        pass_results.append({
            "text": text or "",
            "usage": usage_for_log,
            "error_text": log_error_text,
            "parse_ok": parse_ok,
            "fallback_used": bool(usage_for_log.get("fallback_used")),
            "primary_error": usage_for_log.get("primary_error"),
            "json_repair_used": json_repair_used,
            "repair_error": repair_error,
            "model_selected": usage_for_log.get("model_selected"),
        })

    # Merge the passes for this hazard. With a single pass this reduces to
    # merge(p, p), which is exactly idempotent (mean(x, x) = x, equal
    # direction/window, deduped bullets) and keeps the status semantics:
    # valid -> "ok", invalid -> "error".
    merged = _merge_single_hazard_passes(pass_rcs[0], pass_rcs[-1])
    # The shadow arm sees the byte-identical prompt pass 1 received and
    # returns nothing: `merged` is computed above and never touched by it.
    _run_shadow(prompt, run_id=run_id, iso3=iso3, hazard_code=hazard_code, mode=rc_mode)
    return merged


def _run_shadow(prompt: str, *, run_id: str, iso3: str, hazard_code: str, mode: str) -> None:
    """Hand pass 1's prompt to the RC shadow arm. Never raises, returns nothing."""

    try:
        from horizon_scanner import rc_shadow

        rc_shadow.run_for_hazard(prompt, hs_run_id=run_id, iso3=iso3,
                                 hazard_code=hazard_code, mode=mode)
    except Exception as exc:  # noqa: BLE001
        logger.warning("RC shadow hook failed for %s %s: %s", iso3, hazard_code, exc)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_rc_for_country(
    run_id: str,
    iso3: str,
    country_name: str,
    hazard_catalog: Dict[str, str],
    resolver_features: Dict[str, Any],
    evidence_pack: Dict[str, Any] | None,
    fallback_specs: list[ModelSpec],
    expected_hazards: list[str] | None = None,
    run_date: date_type | None = None,
    crisiswatch_data: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run per-hazard regime-change assessment for a single country.

    For each active hazard:
      1. Per-hazard grounding call (Gemini + Google Search)
      2. Per-hazard RC prompt (2-pass for reliability)
      3. 2-pass merge

    DI is silenced (defaults returned).  Hazards out of season per
    ``seasonal_hazards.csv`` are skipped with defaults.

    Returns::

        {
            "hazards": {"ACE": {"likelihood": ..., ...}, ...},
            "status": "ok" | "degraded" | "failed",
            "pass_results": [...],
        }
    """

    iso3_up = (iso3 or "").upper()
    run_date = run_date or date_type.today()
    if expected_hazards is None:
        expected_hazards = sorted(hazard_catalog.keys())

    # Determine which hazards are seasonally active for this country.
    active: Set[str] = get_active_hazards(iso3_up, run_date)
    logger.info(
        "Running RC assessment for %s (%s): active=%s run_date=%s",
        country_name, iso3_up, sorted(active), run_date,
    )

    # Phase 1: Parallel grounding calls for active hazards.
    # In a staged collect stage the grounding already ran (and was persisted)
    # during hs_submit — reload the packs from the DB instead of re-fetching
    # (and re-paying for) Brave/OpenAI/Gemini searches.
    from horizon_scanner import hs_batch

    _rc_collect = hs_batch.family_mode("hs_rc") == "collect"
    hazards_to_ground = [hz for hz in expected_hazards if hz in active and hz in _RC_HAZARDS]
    grounding_results: Dict[str, dict[str, Any] | None] = {}

    if hazards_to_ground and _rc_collect:
        for hz in hazards_to_ground:
            grounding_results[hz] = hs_batch.load_grounding_pack(
                run_id, iso3_up, hz, prefer_prefix="rc_grounding"
            )
    elif hazards_to_ground:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(hazards_to_ground))) as executor:
            futures = {
                executor.submit(
                    _run_grounding_for_hazard,
                    hz,
                    country_name,
                    iso3_up,
                    run_id=run_id,
                ): hz
                for hz in hazards_to_ground
            }
            for future in concurrent.futures.as_completed(futures):
                hz = futures[future]
                try:
                    grounding_results[hz] = future.result()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("RC grounding future failed for %s %s: %s", iso3_up, hz, exc)
                    grounding_results[hz] = None

    # Persist grounding packs so the forecaster can inject them into SPD
    # prompts (skipped on collect — already persisted by hs_submit).
    if not _rc_collect:
        for hz, pack in grounding_results.items():
            if pack is None:
                continue
            try:
                log_hs_hazard_tail_packs_to_db(
                    run_id,
                    [{
                        "iso3": iso3_up,
                        "hazard_code": hz,
                        "rc_level": 0,
                        "rc_score": 0.0,
                        "rc_direction": "unknown",
                        "rc_window": "",
                        "query": f"rc_grounding: {pack.get('query', '')}",
                        "markdown": pack.get("markdown", ""),
                        "sources": pack.get("sources", []),
                        "grounded": pack.get("grounded", False),
                        "grounding_debug": pack.get("debug", {}),
                        "structural_context": pack.get("structural_context", ""),
                        "recent_signals": pack.get("recent_signals", []),
                    }],
                )
            except Exception as exc:
                logger.warning("Failed to persist RC grounding for %s %s: %s", iso3_up, hz, exc)

    # Phase 2: Sequential RC calls per active hazard (2-pass each).
    merged_hazards: Dict[str, Dict[str, Any]] = {}
    all_pass_results: list[dict[str, Any]] = []
    rc_start = time.time()

    for hz_code in expected_hazards:
        if hz_code not in _RC_HAZARDS:
            continue

        if hz_code not in active:
            merged_hazards[hz_code] = dict(_RC_DEFAULTS)
            logger.info("RC skip for %s %s (seasonal or unknown)", iso3_up, hz_code)
            continue

        hazard_evidence = grounding_results.get(hz_code)
        hazard_rc = _run_rc_for_single_hazard(
            hz_code,
            country_name,
            iso3_up,
            resolver_features,
            hazard_evidence,
            run_id=run_id,
            fallback_specs=fallback_specs,
            crisiswatch_data=crisiswatch_data,
        )
        merged_hazards[hz_code] = hazard_rc

    # Determine overall status across active hazards.
    active_statuses = [
        merged_hazards[hz].get("status", "error")
        for hz in expected_hazards
        if hz in active and hz in _RC_HAZARDS
    ]
    if not active_statuses:
        status = "ok"
    elif all(s == "error" for s in active_statuses):
        status = "failed"
    elif all(s == "ok" for s in active_statuses):
        status = "ok"
    else:
        status = "degraded"

    total_elapsed = int((time.time() - rc_start) * 1000)
    logger.info(
        "RC assessment completed for %s (%s): status=%s active=%s elapsed_ms=%s",
        country_name, iso3_up, status, sorted(active), total_elapsed,
    )

    return {
        "hazards": merged_hazards,
        "status": status,
        "pass_results": all_pass_results,
        "primary_model_id": resolve_hs_model(),
        "fallback_model_id": fallback_specs[0].model_id if fallback_specs else None,
    }
