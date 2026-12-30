# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from pythia.db.schema import connect, ensure_schema
from pythia.db.util import ensure_llm_calls_columns
from pythia.secret_scrub import scrub_text
from resolver.query.debug_ui import (
    _extract_hazard_scores_with_diagnostics,
    _extract_json_candidate,
    _FENCED_JSON_PATTERN,
)

LOG = logging.getLogger(__name__)


def build_compact_grounding_log(pack: dict) -> str:
    """Build a compact JSON string for logging grounding results to llm_calls.

    This is the canonical format that all health report parsers expect.
    Both RC and triage grounding should use this for ``response_text``.
    """
    sources = pack.get("sources") or []
    log_pack = {
        "query": pack.get("query", ""),
        "grounded": pack.get("grounded", False),
        "n_sources": len(sources),
        "source_urls": [
            (s.get("url") if isinstance(s, dict) else getattr(s, "url", str(s)))[:150]
            for s in sources[:15]
        ],
        "structural_context": (pack.get("structural_context") or "")[:500],
        "recent_signals": [str(s)[:200] for s in (pack.get("recent_signals") or [])[:8]],
        "backend": (
            pack.get("debug", {}).get("grounding_backend", "")
            if isinstance(pack.get("debug"), dict)
            else pack.get("backend", "")
        ),
        "error": pack.get("error"),
    }
    return json.dumps(log_pack, default=str)


# A grounding attempt that never reached a backend has no model id to report. Writing
# a bare "unknown" into llm_calls.model_id made these rows surface on the Costs page as
# if "unknown" were a model; they are actually country-hazard pairs that got NO
# grounding evidence. These sentinels name the reason instead. They are deliberately
# absent from pythia/model_costs.json — they are not models, and resolve_price_per_1m
# returning None (cost $0) is the correct outcome.
GROUNDING_FAILED_MODEL_ID = "grounding-failed"
GROUNDING_BREAKER_MODEL_ID = "grounding-breaker-tripped"
GROUNDING_UNAVAILABLE_MODEL_ID = "grounding-unavailable"

# pack["debug"]["grounding_backend"] value -> sentinel. The RC/triage chains log only
# the FINAL pack, so these are the backend markers that survive a fully failed chain.
_GROUNDING_BACKEND_SENTINELS: Dict[str, str] = {
    "all_failed": GROUNDING_FAILED_MODEL_ID,
    "brave_circuit_breaker_tripped": GROUNDING_BREAKER_MODEL_ID,
}

# Error types that mean "no backend was ever reachable", as opposed to "a backend ran
# and found nothing" (the latter carries a real model id and a real cost).
_GROUNDING_UNAVAILABLE_ERRORS = {"missing_api_key", "no_backend_available"}


def resolve_grounding_model_id(pack: dict) -> str:
    """Resolve the ``model_id`` to log for a grounding pack.

    Returns the backend's own model id when one exists (e.g. ``brave-web-search``,
    ``gpt-4.1``, ``gemini-2.5-flash``) — including for a backend that ran and returned
    zero results, since that call was still made and still cost money.

    When no backend produced a model id, returns a ``grounding-*`` sentinel naming the
    reason instead of an opaque ``"unknown"``. Shared by the RC and triage grounding
    log sites, which are otherwise copy-paste twins.
    """
    debug = pack.get("debug") if isinstance(pack, dict) else None
    if not isinstance(debug, dict):
        debug = {}

    model_id = debug.get("model_id") or debug.get("selected_model_id")
    if model_id:
        return str(model_id)

    backend = str(debug.get("grounding_backend") or "").strip()
    sentinel = _GROUNDING_BACKEND_SENTINELS.get(backend)
    if sentinel:
        return sentinel

    # The missing-key pack carries no grounding_backend at all, only debug["error"].
    error_types = {str(debug.get("error") or "").strip()}
    pack_error = pack.get("error") if isinstance(pack, dict) else None
    if isinstance(pack_error, dict):
        error_types.add(str(pack_error.get("type") or "").strip())
    if error_types & _GROUNDING_UNAVAILABLE_ERRORS:
        return GROUNDING_UNAVAILABLE_MODEL_ID

    return GROUNDING_FAILED_MODEL_ID


def _safe_get(d: Dict[str, Any], key: str, default: Any = 0) -> Any:
    """Safe dict getter that tolerates missing or None values."""
    try:
        v = d.get(key, default)
        return v if v is not None else default
    except Exception:  # noqa: BLE001
        return default


def log_hs_llm_call(
    *,
    hs_run_id: str,
    iso3: str,
    hazard_code: str,
    model_spec: Any,
    prompt_text: str,
    response_text: str,
    usage: Dict[str, Any],
    error_text: Optional[str],
    is_test: bool | None = None,
    call_type: str = "chat",
    is_shadow: bool = False,
) -> None:
    """
    Log a Horizon Scanner triage LLM call into llm_calls with phase='hs_triage'.

    - Uses the shared llm_calls schema defined in pythia.db.schema.ensure_schema.
    - Populates hs_run_id and (iso3, hazard_code); leaves run_id empty because HS
      runs are decoupled from Forecaster runs.
    - ``call_type`` carries the call's purpose (rc_pass_{n}, rc_grounding,
      triage_pass_{n}, triage_grounding, adversarial_search,
      adversarial_synthesis). ``phase`` stays 'hs_triage' for every HS call —
      the costs page groups by phase — and the synthetic hazard_code encoding
      (rc_{hz}_pass_{n}, grounding_{hz}, ...) is unchanged because the debug
      bundle parses it; call_type is the queryable purpose column. Rows written
      before July 2026 all carry call_type='chat'.
    - Never raises on logging failure; errors are logged as warnings.
    """

    usage_dict: Dict[str, Any] = {}
    try:
        usage_dict = dict(usage or {})
    except Exception:  # noqa: BLE001
        usage_dict = {}

    # Pull basic usage stats; if elapsed_ms is missing, leave it at 0 (HS already sets it).
    elapsed_ms = int(_safe_get(usage_dict, "elapsed_ms", 0))
    prompt_tokens = int(_safe_get(usage_dict, "prompt_tokens", 0))
    completion_tokens = int(_safe_get(usage_dict, "completion_tokens", 0))
    total_tokens = int(
        _safe_get(usage_dict, "total_tokens", prompt_tokens + completion_tokens)
    )
    cost_usd = float(_safe_get(usage_dict, "cost_usd", 0.0))

    # Bubble up error text, if any.
    error_text_local = error_text or ""
    usage_error_text = _safe_get(usage_dict, "error_text", "")
    if usage_error_text and not error_text_local:
        error_text_local = str(usage_error_text)

    # For convenience, keep HS temperature in the usage JSON (no dedicated column).
    temperature = getattr(model_spec, "temperature", None)
    try:
        from forecaster.providers import google_drops_sampling

        if google_drops_sampling(str(getattr(model_spec, "model_id", "") or "")):
            # The model ignores sampling params and none was sent: record none.
            temperature = None
    except Exception:
        pass
    if temperature is not None and "temperature" not in usage_dict:
        usage_dict["temperature"] = temperature

    iso3_up = (iso3 or "").upper().strip()
    hz_up = (hazard_code or "").upper().strip()

    if hs_run_id:
        usage_dict.setdefault("hs_run_id", hs_run_id)
    usage_dict.setdefault("iso3", iso3_up)
    if hz_up:
        usage_dict.setdefault("hazard_code", hz_up)

    try:
        usage_json = json.dumps(usage_dict, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        usage_json = "{}"

    model_name = getattr(model_spec, "name", None) or getattr(model_spec, "model_id", None)
    provider = getattr(model_spec, "provider", None)
    model_id = getattr(model_spec, "model_id", None)

    error_message = str(error_text_local).strip() if error_text_local else ""
    status = "error" if error_message else "ok"
    error_type = None
    if error_message:
        lowered = error_message.lower()
        if "timeout" in lowered:
            error_type = "timeout"
        elif "rate" in lowered and "limit" in lowered:
            error_type = "rate_limit"
        elif "parse" in lowered:
            error_type = "parse_error"
        else:
            error_type = "provider_error"

    response_format = None
    if response_text:
        if _FENCED_JSON_PATTERN.search(response_text):
            response_format = "fenced_json"
        elif _extract_json_candidate(response_text):
            response_format = "json"
        else:
            response_format = "text"

    hazard_scores: dict[str, float] = {}
    hazard_scores_parse_ok = False
    if status == "ok":
        hazard_scores, _, _, _ = _extract_hazard_scores_with_diagnostics(response_text)
        hazard_scores_parse_ok = bool(hazard_scores)

    hazard_scores_json = None
    if hazard_scores:
        try:
            hazard_scores_json = json.dumps(hazard_scores, ensure_ascii=False)
        except Exception:  # noqa: BLE001
            hazard_scores_json = None

    if is_test is None:
        # None-and-inherit, never a False default (see Invariants).
        try:
            from pythia.test_mode import is_test_mode

            is_test = is_test_mode()
        except Exception:  # noqa: BLE001
            is_test = False

    call_id = f"hs_{hs_run_id}_{iso3_up}_{hz_up}_{int(time.time() * 1000)}"
    ts = datetime.now(timezone.utc).replace(tzinfo=None)

    try:
        con = connect(read_only=False)
    except Exception as exc:  # noqa: BLE001
        LOG.warning(
            "HS triage: failed to connect to DuckDB for llm_calls logging: %s: %s",
            type(exc).__name__,
            exc,
        )
        return

    from pythia.cycle_budget import one_off_stamp

    try:
        # Make sure llm_calls exists with the expected schema.
        ensure_schema(con)
        ensure_llm_calls_columns(con)

        con.execute(
            """
            INSERT INTO llm_calls (
                call_id,
                run_id,
                hs_run_id,
                question_id,
                call_type,
                phase,
                model_name,
                provider,
                model_id,
                prompt_text,
                response_text,
                parsed_json,
                usage_json,
                elapsed_ms,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                cost_usd,
                error_text,
                status,
                error_type,
                error_message,
                hazard_scores_json,
                hazard_scores_parse_ok,
                response_format,
                timestamp,
                iso3,
                hazard_code,
                metric,
                is_test,
                is_shadow,
                one_off
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            [
                call_id,
                "",  # HS runs don't have a Forecaster run_id
                hs_run_id,
                None,  # No per-question ID yet at HS stage
                call_type or "chat",
                "hs_triage",
                model_name,
                provider,
                model_id,
                prompt_text,
                response_text,
                None,  # parsed_json; HS triage is currently stored as raw text
                scrub_text(usage_json),
                elapsed_ms,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                cost_usd,
                scrub_text(error_text_local),
                status,
                error_type,
                scrub_text(error_message)[:500] if error_message else None,
                hazard_scores_json,
                hazard_scores_parse_ok if hazard_scores_json is not None else None,
                response_format,
                ts,
                iso3_up,
                hz_up,
                None,  # metric not defined at HS stage
                is_test,
                bool(is_shadow),
                one_off_stamp(),
            ],
        )

        # Explicit INFO log so we can see that logging actually happened in CI logs.
        LOG.info(
            "HS triage: logged LLM call to llm_calls (call_id=%s, iso3=%s, hazard=%s, tokens=%s, cost_usd=%.6f).",
            call_id,
            iso3_up,
            hz_up,
            total_tokens,
            cost_usd,
        )
    except Exception as exc:  # noqa: BLE001
        LOG.warning(
            "HS triage: failed to log LLM call to llm_calls for %s/%s: %s: %s",
            iso3_up,
            hz_up,
            type(exc).__name__,
            exc,
        )
    finally:
        try:
            con.close()
        except Exception:
            pass
