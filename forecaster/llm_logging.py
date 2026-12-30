# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

from __future__ import annotations

import json
import weakref
import time
import inspect
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Tuple

from pythia.db.schema import connect, ensure_schema
from pythia.test_mode import is_test_mode
from pythia.secret_scrub import scrub_text
from pythia.db.util import (
    derive_error_message,
    derive_error_type,
    derive_response_format,
    derive_status,
    ensure_llm_calls_columns,
)
from forecaster.providers import estimate_cost_usd
from forecaster.providers import ModelSpec

LlmCallFn = Callable[..., Tuple[str, Dict[str, Any]] | Tuple[str, Dict[str, Any], Any]]


def _safe_get(d: Dict[str, Any], key: str, default: Any = 0) -> Any:
    try:
        v = d.get(key, default)
        return v if v is not None else default
    except Exception:
        return default


# ensure_schema is ~48 CREATE TABLE IF NOT EXISTS + ~48 PRAGMA table_info
# statements, and this logger runs once per LLM call — thousands of times in
# a PA-machine extraction pass on the same pooled connection. Once per
# connection is what it means. (A WeakSet, as ensure_haz_schema does; a
# closed and recreated connection is a new object and is ensured again.)
_SCHEMA_ENSURED: "weakref.WeakSet[object]" = weakref.WeakSet()


def _ensure_schema_once(con) -> None:
    try:
        if con in _SCHEMA_ENSURED:
            return
    except TypeError:  # pragma: no cover - not hashable: ensure every time
        ensure_schema(con)
        ensure_llm_calls_columns(con)
        return
    ensure_schema(con)
    ensure_llm_calls_columns(con)
    try:
        _SCHEMA_ENSURED.add(con)
    except TypeError:  # pragma: no cover - not weak-referenceable
        pass


async def log_forecaster_llm_call(
    *,
    run_id: str,
    question_id: str,
    prompt_text: str,
    model_spec: Optional[ModelSpec] = None,
    model_name: Optional[str] = None,
    provider: Optional[str] = None,
    model_id: Optional[str] = None,
    phase: Optional[str] = None,
    call_type: Optional[str] = None,
    iso3: Optional[str] = None,
    hazard_code: Optional[str] = None,
    metric: Optional[str] = None,
    low_level_call: Optional[LlmCallFn] = None,
    low_level_kwargs: Optional[Dict[str, Any]] = None,
    hs_run_id: Optional[str] = None,
    parsed_json: Optional[Any] = None,
    response_text: Optional[str] = None,
    usage: Optional[Dict[str, Any]] = None,
    error_text: Optional[str] = None,
    is_test: Optional[bool] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Wrap a Forecaster LLM call and log it to the llm_calls table.

    Returns (response_text, usage_dict). Any exceptions from the LLM call are
    logged with zeroed usage so callers can continue. Logging failures do NOT
    crash forecasting. Callers may also supply precomputed `response_text` and
    `usage` (e.g., when the LLM call was already executed) by omitting
    `low_level_call`.
    """

    # When the caller doesn't pass is_test explicitly, inherit the process
    # test-mode flag (PYTHIA_TEST_MODE). Previously this defaulted to False, so
    # forecaster spd_v2/binary_v2/scenario_v2 llm_calls in a test run were
    # stamped is_test=False even though their forecast outputs were is_test=True
    # — leaking test costs into non-test cost views.
    if is_test is None:
        is_test = is_test_mode()

    low_level_kwargs = low_level_kwargs or {}
    t_start = time.time()
    response: str = ""
    call_usage: Dict[str, Any] = {}
    error_text_local: str = error_text or ""

    if model_spec is not None:
        model_name = model_name or model_spec.name
        provider = provider or model_spec.provider
        model_id = model_id or model_spec.model_id

    if low_level_call is not None:
        try:
            result = low_level_call(prompt_text, **low_level_kwargs)
            if inspect.isawaitable(result):
                result = await result
            if isinstance(result, tuple) and len(result) == 3:
                response, call_usage, provider_error = result
                if provider_error and not error_text_local:
                    error_text_local = str(provider_error)
            else:
                response, call_usage = result  # type: ignore[misc]
        except BaseException as exc:  # noqa: BLE001
            elapsed_ms = int((time.time() - t_start) * 1000)
            call_usage = {
                "elapsed_ms": elapsed_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            }
            error_text_local = f"{type(exc).__name__}: {str(exc)[:400]}"
        else:
            elapsed_ms = int((time.time() - t_start) * 1000)
            try:
                call_usage = dict(call_usage or {})
            except Exception:
                call_usage = {}
            call_usage.setdefault("elapsed_ms", elapsed_ms)
    else:
        response = response_text or ""
        try:
            call_usage = dict(usage or {})
        except Exception:
            call_usage = {}

    elapsed_ms = int(
        _safe_get(call_usage, "elapsed_ms", int((time.time() - t_start) * 1000))
    )

    usage_error_text = _safe_get(call_usage, "error_text", "")
    if usage_error_text and not error_text_local:
        error_text_local = str(usage_error_text)

    prompt_tokens = int(_safe_get(call_usage, "prompt_tokens", 0))
    completion_tokens = int(_safe_get(call_usage, "completion_tokens", 0))
    total_tokens = int(_safe_get(call_usage, "total_tokens", prompt_tokens + completion_tokens))
    cost_usd = float(_safe_get(call_usage, "cost_usd", 0.0))

    input_cost_usd, output_cost_usd, total_cost_usd = _compute_costs_for_usage(
        provider, model_id, call_usage
    )

    if total_cost_usd <= 0.0:
        if cost_usd <= 0.0:
            # Pass the full usage dict so cache/batch fields keep their pricing
            # effect even on this fallback path.
            total_cost_usd = float(estimate_cost_usd(model_id, call_usage))
        else:
            total_cost_usd = cost_usd

    if cost_usd <= 0.0:
        cost_usd = total_cost_usd

    usage = {
        "elapsed_ms": elapsed_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
        "input_cost_usd": round(input_cost_usd, 6),
        "output_cost_usd": round(output_cost_usd, 6),
        "total_cost_usd": round(total_cost_usd, 6),
        **{
            k: v
            for k, v in call_usage.items()
            if k
            not in {
                "elapsed_ms",
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "cost_usd",
            }
        },
    }

    call_id = f"fc_{run_id}_{question_id}_{int(time.time() * 1000)}"
    ts = datetime.now(timezone.utc).replace(tzinfo=None)
    call_phase = phase or call_type or ""

    parsed_payload = parsed_json() if callable(parsed_json) else parsed_json

    usage_json = json.dumps(usage, ensure_ascii=False)
    status = derive_status(error_text_local)
    error_type = derive_error_type(error_text_local)
    error_message = derive_error_message(error_text_local)
    response_format = derive_response_format(response)

    from pythia.cycle_budget import one_off_stamp

    try:
        con = connect(read_only=False)
        _ensure_schema_once(con)
        cols = [
            "call_id",
            "run_id",
            "hs_run_id",
            "question_id",
            "call_type",
            "phase",
            "model_name",
            "provider",
            "model_id",
            "prompt_text",
            "response_text",
            "parsed_json",
            "usage_json",
            "elapsed_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "cost_usd",
            "error_text",
            "status",
            "error_type",
            "error_message",
            "response_format",
            "hazard_scores_json",
            "hazard_scores_parse_ok",
            "timestamp",
            "iso3",
            "hazard_code",
            "metric",
            "is_test",
            "one_off",
        ]
        params = [
            call_id,
            run_id,
            hs_run_id or "",
            question_id,
            call_type or call_phase,
            call_phase,
            model_name,
            provider,
            model_id,
            prompt_text,
            response,
            json.dumps(parsed_payload) if parsed_payload is not None else None,
            scrub_text(usage_json),
            elapsed_ms,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cost_usd,
            scrub_text(error_text_local),
            status,
            error_type,
            scrub_text(error_message),
            response_format,
            None,
            None,
            ts,
            iso3,
            hazard_code,
            metric,
            is_test,
            one_off_stamp(),
        ]
        placeholders = ", ".join(["?"] * len(cols))
        sql = f"INSERT INTO llm_calls ({', '.join(cols)}) VALUES ({placeholders})"
        if sql.count("?") != len(params):
            raise ValueError(
                f"llm_calls insert placeholder mismatch: cols={len(cols)} params={len(params)}"
            )
        con.execute(sql, params)
        con.close()
    except Exception as log_exc:  # noqa: BLE001
        print(
            f"[warn] Forecaster failed to log LLM call to llm_calls: {type(log_exc).__name__}: {log_exc}"
        )

    return response, usage
def _compute_costs_for_usage(
    provider: Optional[str], model_id: Optional[str], usage: Dict[str, Any]
) -> Tuple[float, float, float]:
    """
    Compute (input_cost_usd, output_cost_usd, total_cost_usd) from model and usage.

    Pricing is single-sourced from pythia/model_costs.json (USD per 1M
    tokens) via ``forecaster.providers.resolve_price_per_1m`` (the old
    hardcoded MODEL_PRICING dict here drifted out of sync, so Anthropic
    calls logged a zero input/output split).
    Falls back to zeros if pricing or token counts are missing.
    """

    if not model_id:
        return 0.0, 0.0, 0.0

    from forecaster.providers import compute_cost_split_usd

    # Single shared formula (cache-aware + batch-aware) — see
    # providers.compute_cost_split_usd. Do not re-implement pricing here.
    return compute_cost_split_usd(model_id, usage if isinstance(usage, dict) else {})
