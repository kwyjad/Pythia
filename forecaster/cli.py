# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""
cli.py — Forecaster runner (Pythia-only question sources)

WHAT THIS FILE DOES (high level, in plain English)
--------------------------------------------------
- Fetches Pythia Horizon Scanner questions (or local test questions).
- For each question:
  1) Runs the RESEARCH step to build a compact research brief.
  2) Classifies the question (primary/secondary topic + "strategic?" score).
     - If it's strategic *and* the question is binary, we try GTMC1.
  3) Builds a forecasting prompt and asks each LLM model in your ensemble for a forecast.
  4) Aggregates model outputs with a Bayesian Monte Carlo layer ("BMC"); optionally fuses GTMC1 for binary.
  5) Records *everything* into ONE wide CSV row via io_logs.write_unified_row(...).

- Additionally, it runs an **ablation** pass ("no-research") so you can quantify the
  value of the research component. Those results are logged into dedicated CSV columns.

- It also logs three ensemble **variants** for diagnostics:
  (a) no_gtmc1            → BMC aggregation without the GTMC1 signal,
  (b) uniform_weights     → treat all LLMs equally,
  (c) no_bmc_no_gtmc1     → a very simple average of model outputs (no BMC, no GTMC1).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import weakref
import csv
import functools
import importlib
import importlib.util
import json
import os
import logging
import re
import threading
from collections import Counter
from urllib.parse import urlparse
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import inspect

import duckdb
import numpy as np

from pathlib import Path
from pythia import conflict_prompt
from pythia.buckets import labels_for as bucket_labels_for
from pythia.buckets import NUM_HORIZONS, n_buckets_for
from pythia.db.schema import connect, ensure_schema
from pythia.tools._db_utils import column_exists
from pythia.db.schema import connect as pythia_connect
from pythia.test_mode import is_test_mode
from pythia.run_questions import stamp_forecaster_run
from pythia.run_questions import table_exists as run_questions_table_exists
from pythia.web_research import fetch_evidence_pack
from forecaster.hs_utils import load_hs_triage_entry, mark_rule_selection, rule_selection
from forecaster.self_search import (
    append_evidence_to_prompt,
    append_retriever_evidence_to_prompt,
    combine_usage,
    extract_self_search_query,
    model_self_search_enabled,
    run_self_search,
    self_search_enabled,
    self_search_limits,
    trim_sources,
)

# --- Backward-compat re-exports (pure code motion) --------------------------
# These names were moved verbatim to forecaster/month_utils.py,
# forecaster/aggregators.py and forecaster/history_loaders.py. They are
# re-imported here so `forecaster.cli.X` and `from forecaster.cli import X`
# keep working for every moved name (including the module-level mutable
# cache/lock, whose object identity is preserved).
from forecaster.month_utils import (  # noqa: F401 - backward-compat re-exports
    _add_months,
    _anchor_month_for_question,
    _coerce_date,
    _expected_months,
    _first_target_month,
    _is_calendar_month_key,
    _month_index_for_label,
    _parse_month_key,
    _parse_month_offset_key,
    _sanitize_month_series,
)
from forecaster.aggregators import (  # noqa: F401 - backward-compat re-exports
    _CALIB_WEIGHTS_CACHE,
    _CALIB_WEIGHTS_LOCK,
    _PYTHIA_CFG_LOAD,
    _calibration_weights_enabled,
    _load_calibration_weights_db,
    _load_calibration_weights_file,
    _member_weight_key,
    _pythia_db_path_from_config,
    _pythia_db_url_from_config,
    _reset_calibration_weights_cache,
)
from forecaster.history_loaders import (  # noqa: F401 - backward-compat re-exports
    COUNTRIES_CSV,
    IDMC_HZ_MAP,
    NATURAL_HAZARD_CODES,
    _HAZARD_DISPLAY_NAMES,
    _PA_PUBLISHER_LABELS,
    _build_gdacs_event_history,
    _format_base_rate_for_prompt,
    _load_acled_fatalities_history,
    _load_country_names,
    _load_idmc_conflict_flow_history_summary,
    _load_idmc_pa_history,
    _load_ifrc_pa_history,
    _load_pa_history_block,
    _pa_metric_in_clause,
    _seasonal_profile_source_label,
)

LOG = logging.getLogger(__name__)

MAX_RESEARCH_WORKERS = int(os.getenv("FORECASTER_RESEARCH_MAX_WORKERS", "6"))
MAX_SPD_WORKERS = int(os.getenv("FORECASTER_SPD_MAX_WORKERS", "6"))


_DEFAULT_ENSEMBLE_LOGGED = False
_IS_TEST = False  # set in main()

# --- Batch-phase state (set by main() from --phase; default "full" = today's
# fully synchronous behavior). In "submit" the per-question flows build
# prompts as usual but member calls are enqueued as provider Batch-API
# requests (pythia.llm_batch) instead of executed; in "collect" member calls
# replay collected batch results and fall back to the sync path on miss.
_FORECAST_PHASE = "full"
_BATCH_PIPELINE_ID: str | None = None
_BATCH_CON = None  # lazy DuckDB connection for llm_batch state

# Sentinel errors for submit-phase member "calls" (never parsed/logged as
# real calls — the submit early-returns right after the members fan-out).
_BATCH_SENTINEL_SUBMITTED = "batch_pending_submit"
_BATCH_SENTINEL_DEFERRED = "batch_deferred_sync"
_BATCH_SENTINEL_LANE_UNFINISHED = "batch_lane_unfinished"


def _batch_submit_active() -> bool:
    return _FORECAST_PHASE == "submit"


def _batch_collect_active() -> bool:
    return _FORECAST_PHASE == "collect"


def _batch_con():
    """Lazy shared connection for batch state (uses the patchable connect)."""

    global _BATCH_CON
    if _BATCH_CON is None:
        _BATCH_CON = connect(read_only=False)
        ensure_schema(_BATCH_CON)
    return _BATCH_CON


def _batch_model_key(ms: "ModelSpec") -> str:
    from pythia.llm_batch import _sanitize_token
    from pythia.forecast_names import lane_parts

    # A prompt lane (``<model>__lane_<variant>``) carries the same model_id as
    # its member; the variant goes into the key so two lanes on one model
    # (and the member itself) never share a replay row.
    parts = lane_parts(getattr(ms, "name", ""))
    if parts:
        # The id has room for 8 characters. A longer name is hashed, never cut:
        # ace_short and ace_short_low both cut to "ace_shor", so the second
        # overwrote the first and one answer would have been stored as both.
        variant = parts[1]
        if len(variant) > 8:
            variant = hashlib.sha1(variant.encode("utf-8")).hexdigest()[:8]
        variant = _sanitize_token(variant, 8)
        return _sanitize_token(getattr(ms, "model_id", "") or "primary", 15) + "L" + variant
    return _sanitize_token(getattr(ms, "model_id", "") or "primary", 24)


def _collect_phase_ingest(con_b, *, pipeline_id: str, run_id: str, hs_run_id: Optional[str]) -> str:
    """Collect-phase preamble: reuse the submit run id, drain the poller's
    leftovers, then re-batch what never got a batch result BEFORE the
    per-question replay falls back to full-price sync calls.

    Returns the run_id to use (the submit phase's, when one exists).
    """

    from pythia import llm_batch  # noqa: PLC0415

    prior = con_b.execute(
        """
        SELECT run_id FROM llm_batches
        WHERE pipeline_id = ? AND run_id IS NOT NULL
        ORDER BY submitted_at DESC LIMIT 1
        """,
        [pipeline_id],
    ).fetchone()
    if prior and prior[0]:
        # Reuse the forecaster run identity minted by the submit phase so
        # batch results, llm_calls and forecasts share one run_id.
        run_id = str(prior[0])
        print(f"[batch] collect reusing run_id={run_id}")
    # Ingest any batches the poller hasn't collected yet (the shared drain:
    # poll with retry, collect terminal ones, cancel-and-SALVAGE ones past
    # the wait cap, and wait in-process — bounded — on any still in flight
    # rather than leaving them running while the sync fallback pays for the
    # same items). Both the drain's wait and the re-batch below spend ONE
    # budget, PYTHIA_BATCH_RESUBMIT_WAIT_MIN.
    budget_min = llm_batch.resubmit_wait_minutes()
    drained = llm_batch.drain_pending(con_b, pipeline_id, wait_min=budget_min)
    print(f"[batch] collect drain: {drained}")
    wait_left_min = max(0.0, budget_min - float(drained.get("waited_sec") or 0.0) / 60.0)
    # Re-batch what never got a batch result (a submit that failed at the
    # submit stage, or a batch the provider rejected at validation) and wait
    # for it, bounded, before the per-question sync fallback. 2026-09-01:
    # 210 OpenAI requests went straight to full price with 23 hours of wait
    # budget unused (~$10.80 of discount).
    rb = llm_batch.resubmit_unserved(
        con_b,
        pipeline_id=pipeline_id,
        families=("spd_v2", "binary_v2", "track2_spd"),
        stage="fc_collect_resubmit",
        run_id=run_id,
        hs_run_id=hs_run_id,
        wait_min=wait_left_min,
    )
    print(f"[batch] collect re-batch: {rb}")
    try:
        from forecaster.prompt_lanes import collect_lane_batches

        lanes = collect_lane_batches(con_b, pipeline_id)
        if any(lanes.values()):
            print(f"[batch] prompt-lane batches: {lanes}")
    except Exception as exc:  # noqa: BLE001
        LOG.warning("prompt-lane batch collection skipped: %s", exc)
    return run_id


def _try_batch_phase(
    ms: "ModelSpec",
    prompt: str,
    *,
    batch_family: str,
    question_id: str | None,
    iso3: str | None,
    hazard_code: str | None,
    metric: str | None,
    anchor_month: str | None,
    run_id: str | None = None,
    cache_prefix: str | None = None,
    prompt_cache_key: str | None = None,
) -> tuple[str, dict, str | None, "ModelSpec"] | None:
    """Submit-phase enqueue or collect-phase replay for one member call.

    Returns a (text, usage, error, ms) short-circuit, or None to proceed
    with the normal synchronous provider call (which in collect phase IS the
    per-item fallback, inheriting retries/credit-retry/circuit-breaker).
    """

    if _FORECAST_PHASE == "full" or not batch_family or not question_id:
        return None

    from pythia import llm_batch
    from forecaster.providers import build_body_for_spec

    if _FORECAST_PHASE == "submit":
        if not llm_batch.provider_batchable(ms.provider):
            # Excluded providers run in the collect stage (sync), never in
            # submit — otherwise their cost would double when collect re-runs.
            return "", {"batch_phase": "submit"}, _BATCH_SENTINEL_DEFERRED, ms
        body = build_body_for_spec(
            ms, prompt, 0.2,
            cache_prefix=cache_prefix, prompt_cache_key=prompt_cache_key,
        )
        llm_batch.enqueue_request(
            _batch_con(),
            family=batch_family,
            provider=ms.provider,
            model_id=ms.model_id,
            request_body=body,
            prompt_text=prompt,
            question_id=question_id,
            model_key=_batch_model_key(ms),
            iso3=iso3,
            hazard_code=hazard_code,
            metric=metric,
            anchor_month=anchor_month,
            pipeline_id=_BATCH_PIPELINE_ID,
        )
        return "", {"batch_phase": "submit"}, _BATCH_SENTINEL_SUBMITTED, ms

    # collect phase: replay a collected batch result when available.
    hit = llm_batch.get_result(
        _batch_con(),
        batch_family,
        question_id=question_id,
        model_key=_batch_model_key(ms),
        pipeline_id=_BATCH_PIPELINE_ID,
    )
    if hit is not None and hit.get("status", "succeeded") == "succeeded":
        usage = dict(hit.get("usage") or {})
        usage.setdefault("elapsed_ms", 0)
        sent_prompt = hit.get("sent_prompt") or ""
        if sent_prompt and sent_prompt != prompt:
            # Collect-stage prompts are REBUILT and can differ from what was
            # submitted (e.g. the embedded 'Today' date across a 24h batch
            # wait). Stash the true sent prompt so the spd_v2/binary_v2
            # llm_calls row stays byte-exact — the existing pop pattern in
            # _call_spd_members_v2 routes it to the log sites.
            usage["sent_prompt_text"] = sent_prompt
        return hit.get("text") or "", usage, (hit.get("error") or None), ms
    if hit is not None:
        # Errored batch item: the provider still billed its tokens (e.g. an
        # Anthropic max_tokens truncation burned thinking+output). Cost it
        # before the sync fallback re-runs the call — otherwise this spend
        # never reaches llm_calls.
        _log_errored_batch_item(
            ms, hit, batch_family=batch_family, question_id=question_id,
            iso3=iso3, hazard_code=hazard_code, metric=metric, run_id=run_id,
        )
    if batch_family in llm_batch.NON_BLOCKING_FAMILIES:
        # A prompt lane whose batch has not ended (or whose item errored) is
        # recorded as unfinished; a paired shadow never pays full price.
        return "", {"batch_phase": "collect"}, _BATCH_SENTINEL_LANE_UNFINISHED, ms
    # Miss / errored / expired → sync fallback via the normal call path.
    llm_batch.mark_fallback_sync(
        _batch_con(),
        batch_family,
        question_id=question_id,
        model_key=_batch_model_key(ms),
        pipeline_id=_BATCH_PIPELINE_ID,
    )
    return None


def _log_errored_batch_item(
    ms: "ModelSpec",
    hit: dict,
    *,
    batch_family: str,
    question_id: str | None,
    iso3: str | None,
    hazard_code: str | None,
    metric: str | None,
    run_id: str | None = None,
) -> None:
    """Rich-log an errored batch item's usage so its cost is in the ledger."""

    try:
        from forecaster.llm_logging import log_forecaster_llm_call

        usage = dict(hit.get("usage") or {})
        usage.setdefault("elapsed_ms", 0)
        coro = log_forecaster_llm_call(
            run_id=run_id or "",
            question_id=question_id or "",
            prompt_text="",
            model_spec=ms,
            phase=batch_family,
            call_type="batch_item_errored",
            iso3=iso3,
            hazard_code=hazard_code,
            metric=metric,
            response_text="",
            usage=usage,
            error_text=f"batch item errored: {hit.get('error') or 'unknown'}",
        )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            loop.create_task(coro)
        else:
            asyncio.run(coro)
    except Exception:  # noqa: BLE001
        LOG.debug("failed to log errored batch item for %s", question_id, exc_info=True)


def _maybe_log_default_ensemble() -> None:
    global _DEFAULT_ENSEMBLE_LOGGED
    if _DEFAULT_ENSEMBLE_LOGGED:
        return
    if os.getenv("PYTHIA_DEBUG_MODELS", "0") != "1":
        return

    _DEFAULT_ENSEMBLE_LOGGED = True
    try:
        from forecaster.providers import DEFAULT_ENSEMBLE, default_ensemble_summary

        LOG.info(
            "[debug] DEFAULT_ENSEMBLE models=%d | %s",
            len(DEFAULT_ENSEMBLE),
            default_ensemble_summary(),
        )
    except Exception:  # noqa: BLE001
        LOG.exception("[debug] Failed to summarize DEFAULT_ENSEMBLE")


def strip_unary_plus_outside_strings(s: str) -> str:
    """Drop JSON-invalid unary ``+`` number prefixes (``+0.25`` -> ``0.25``).

    JSON has no unary plus, but models routinely write one in signed delta
    arrays (``"delta": [-0.07, -0.13, +0.25]``) because the prompt talks about
    positive and negative values. ``json.loads`` then rejects the WHOLE object,
    discarding an otherwise complete — and already paid for — SPD.

    The scan tracks string state so a literal ``+`` inside a string value is
    never touched, and only strips a ``+`` that sits in a value position
    (directly after ``[``, ``,`` or ``:``) and prefixes a number.
    """
    out: list[str] = []
    in_str = False
    esc = False
    last_significant = ""
    n = len(s)
    for i, ch in enumerate(s):
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                last_significant = '"'
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            continue
        if ch == "+" and last_significant in ("[", ",", ":"):
            nxt = s[i + 1] if i + 1 < n else ""
            nxt2 = s[i + 2] if i + 2 < n else ""
            if nxt.isdigit():
                # Skip the '+'; last_significant is deliberately unchanged so
                # the number that follows still reads as being in value position.
                continue
            if nxt == "." and nxt2.isdigit():
                # '+.5' -> '0.5': dropping the '+' alone would leave '.5',
                # which JSON also rejects (it requires a leading digit).
                out.append("0")
                last_significant = "0"
                continue
        out.append(ch)
        if not ch.isspace():
            last_significant = ch
    return "".join(out)


def _safe_json_loads(text: str) -> Any:
    """
    Best-effort JSON loader for LLM responses.

    - Strips ``` / ```json fences if present.
    - Tries to parse the whole string.
    - If that fails, tries the first {...} block.
    - If that fails, retries both with JSON-invalid unary ``+`` prefixes
      stripped (see :func:`strip_unary_plus_outside_strings`).
    Raises json.JSONDecodeError if all attempts fail.
    """
    if text is None:
        raise json.JSONDecodeError("Empty text", "", 0)

    s = str(text).strip()

    # Strip simple markdown fences (``` or ```json)
    if s.startswith("```"):
        lines = s.splitlines()
        # Drop opening fence
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        # Drop closing fence if present
        if lines and lines[-1].lstrip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()

    def _attempt(payload: str) -> Any:
        """Whole string, then the first {...} block."""
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            start = payload.find("{")
            end = payload.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(payload[start : end + 1])
            raise

    try:
        return _attempt(s)
    except json.JSONDecodeError:
        # Repair pass, last resort only: a successful parse above never reaches
        # here, so well-formed responses are byte-identical to before.
        repaired = strip_unary_plus_outside_strings(s)
        if repaired != s:
            try:
                return _attempt(repaired)
            except json.JSONDecodeError:
                pass
        # Re-raise the original error, not the repaired one.
        raise


def _find_balanced_object(s: str, start: int) -> Optional[str]:
    """Return the ``{...}`` object starting at ``s[start]`` (string-aware brace scan)."""

    if start < 0 or start >= len(s) or s[start] != "{":
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def _salvage_spds_object(text: str) -> Optional[dict]:
    """Recover the ``spds`` block from an SPD response whose JSON does not parse.

    Last resort after :func:`_safe_json_loads` has given up. On 2026-09-01
    three member responses (two Opus, one gpt-5.6-luna) were discarded whole
    for a broken prose field — an unescaped quote in ``human_explanation``,
    an unquoted key in the reasoning trace — while their ``spds`` block, the
    only part that becomes a forecast, was well formed. The call was billed
    and the ensemble for those questions quietly ran on four members.

    Locates the first ``"spds"`` key, takes the balanced object that follows
    it, and parses just that (with the unary-plus repair). Returns
    ``{"spds": ..., "_salvaged": True}`` so the caller can log that the
    explanation and reasoning trace were lost, or ``None`` when there is no
    parseable block — never an exception.
    """

    if not text:
        return None
    s = str(text)
    m = re.search(r'"spds"\s*:\s*', s)
    if not m:
        return None
    fragment = _find_balanced_object(s, m.end())
    if not fragment:
        return None
    for candidate in (fragment, strip_unary_plus_outside_strings(fragment)):
        try:
            spds = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(spds, dict) and spds:
            return {"spds": spds, "_salvaged": True}
    return None


def _json_dumps_for_db(obj: Any, **kwargs: Any) -> str:
    """
    JSON-encode helper for DB payloads that may contain non-JSON-native
    Python objects (e.g., date). Unknown types are stringified.
    """

    return json.dumps(obj, default=str, **kwargs)


@dataclass
class QuestionRunSummary:
    question_id: str
    iso3: str
    hazard_code: str
    metric: str
    month_count: int = 0
    buckets_per_month: int = 0
    ensemble_rows: int = 0
    raw_rows: int = 0
    ev_min: Optional[float] = None
    ev_max: Optional[float] = None
    models: Dict[str, Dict[str, float]] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class PythiaQuestion:
    """
    Minimal representation of a forecastable question in Pythia, as loaded from the
    `questions` table. This is used by the epoch-aware loader.
    """

    question_id: str
    hs_run_id: Optional[str]
    iso3: str
    hazard_code: str
    metric: str
    target_month: Optional[str]
    window_start_date: Optional[str]
    window_end_date: Optional[str]
    wording: str
    status: str
    pythia_metadata_json: Optional[str]
    scenario_ids_json: Optional[str] = None


def _dedupe_sources_by_url(sources: list[Any]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for src in sources:
        if isinstance(src, dict):
            url = str(src.get("url") or "").strip()
            if not url:
                continue
            if url in seen_urls:
                continue
            deduped.append(src)
            seen_urls.add(url)
        elif isinstance(src, str):
            url = src.strip()
            if not url:
                continue
            if url in seen_urls:
                continue
            deduped.append({"title": url, "url": url})
            seen_urls.add(url)
    return deduped


try:
    from pythia.llm_profiles import get_current_models as _get_llm_profile_models
except Exception:
    _get_llm_profile_models = None  # type: ignore


# Hazard codes for which GTMC1 is relevant (adjust as needed for your schema)
CONFLICT_HAZARD_CODES = {"ACE", "ACO"}

# SPD bucket labels, single-sourced from pythia/buckets.py BUCKET_SPECS
# (order must match prompts & aggregation).
SPD_CLASS_BINS_PA = bucket_labels_for("PA")

# SPD buckets for conflict fatalities forecasts (per month)
SPD_CLASS_BINS_FATALITIES = bucket_labels_for("FATALITIES")

# SPD buckets for FEWS NET IPC Phase 3+ population forecasts
SPD_CLASS_BINS_PHASE3 = bucket_labels_for("PHASE3PLUS_IN_NEED")

# Backwards-compatibility alias; PA remains the default bucket scheme
SPD_CLASS_BINS = SPD_CLASS_BINS_PA


def _n_buckets_for_metric(metric: str | None) -> int:
    """Bucket count for a metric, falling back to the PA scheme — loudly.

    A silent PA fallback for an empty/unknown metric would make the whole
    SPD chain quietly use the wrong bucket count (hard to debug); the
    fallback is kept for robustness but always logged.
    """
    n = n_buckets_for(metric or "")
    if n:
        return n
    LOG.warning(
        "Unknown/empty metric %r for bucket count; falling back to PA scheme (%d buckets)",
        metric, len(SPD_CLASS_BINS),
    )
    return len(SPD_CLASS_BINS)

HZ_QUERY_MAP = {
    # Natural hazards
    "FL": "FLOOD",
    "DR": "DROUGHT",
    "TC": "TROPICAL_CYCLONE",
    "HW": "HEAT_WAVE",

    # Conflict / displacement (PA)
    "ACO": "CONFLICT",
    "ACE": "CONFLICT",
    "CU": "CONFLICT",
    "DI": "DISPLACEMENT",
}


# ---------------------------------------------------------------------------
# Hazard-specific base-rate builders (replace generic JSON dump in SPD v2)
# ---------------------------------------------------------------------------

def _build_natural_hazard_seasonal_profile(
    iso3: str,
    hazard_code: str,
) -> Dict[str, Any]:
    """Build a calendar-month seasonal profile from facts_resolved for natural hazards.

    Queries ALL available data for the given iso3 + hazard_code over the SAME
    metrics the resolver will use to score the question
    (``PA_FACTS_RESOLVED_METRICS``). That coupling is the point: a base rate
    drawn from a wider set than the resolver anchors the model on a series it
    will never be scored against.

    This used to match ``('affected', 'in_need', 'pa')``. ``in_need`` is what
    GDACS writes for FL/DR/TC — modelled population exposure (hazard footprint
    x population), not reported impact — so GDACS exposure figures, orders of
    magnitude larger than an IFRC reported-affected figure, were entering the
    seasonal profile and being presented to the model as IFRC history, while
    the resolver's PA filter excluded them. See docs/montandon_assessment.md.

    Groups by calendar month (1-12) and computes min/max/mean/median across all
    available years.
    """
    iso3_up = (iso3 or "").upper().strip()
    hz_up = (hazard_code or "").upper().strip()

    empty: Dict[str, Any] = {
        "type": "seasonal_profile",
        "source": "IFRC",
        "data_range": "",
        "years_of_data": 0,
        "months": {m: {"min": 0, "max": 0, "mean": 0, "median": 0, "n_observations": 0} for m in range(1, 13)},
    }

    if not iso3_up or not hz_up:
        return empty

    con = connect(read_only=True)
    try:
        # Legacy DBs and minimal test fixtures may lack the publisher column;
        # degrade to an unlabelled profile rather than failing the base rate
        # (same guard compute_resolutions._try_facts_resolved applies).
        publisher_expr = (
            "lower(COALESCE(publisher, ''))"
            if column_exists(con, "facts_resolved", "publisher")
            else "''"
        )
        try:
            rows = con.execute(
                f"""
                SELECT ym, value, {publisher_expr} AS publisher_slug
                FROM facts_resolved
                WHERE iso3 = ?
                  AND hazard_code = ?
                  AND {_pa_metric_in_clause()}
                ORDER BY ym
                """,
                [iso3_up, hz_up],
            ).fetchall()
        except Exception as exc:
            logging.warning(
                "Seasonal profile query failed for %s/%s: %s", iso3_up, hz_up, exc
            )
            return empty

        if not rows:
            return empty

        # Parse rows, filter future months, group by calendar month
        now_month = datetime.now(timezone.utc).replace(tzinfo=None).strftime("%Y-%m")
        by_cal_month: Dict[int, list[float]] = {m: [] for m in range(1, 13)}
        all_yms: list[str] = []
        publishers: set[str] = set()

        for ym_raw, value, publisher in rows:
            parsed = _parse_month_key(str(ym_raw))
            if parsed is None:
                continue
            month_key = parsed.strftime("%Y-%m")
            if month_key > now_month:
                continue
            try:
                v = float(value or 0)
            except (TypeError, ValueError):
                v = 0.0
            by_cal_month[parsed.month].append(v)
            all_yms.append(month_key)
            if publisher:
                publishers.add(str(publisher))

        if not all_yms:
            return empty

        all_yms_sorted = sorted(all_yms)
        data_range = f"{all_yms_sorted[0]} to {all_yms_sorted[-1]}"

        # Compute distinct years
        years_set = {ym[:4] for ym in all_yms_sorted}
        years_of_data = len(years_set)

        months_result: Dict[int, Dict[str, Any]] = {}
        for cal_month in range(1, 13):
            vals = by_cal_month[cal_month]
            if not vals:
                months_result[cal_month] = {
                    "min": 0, "max": 0, "mean": 0, "median": 0, "n_observations": 0,
                }
            else:
                arr = np.array(vals)
                months_result[cal_month] = {
                    "min": round(float(np.min(arr))),
                    "max": round(float(np.max(arr))),
                    "mean": round(float(np.mean(arr))),
                    "median": round(float(np.median(arr))),
                    "n_observations": len(vals),
                }

        return {
            "type": "seasonal_profile",
            # Report the publishers actually behind these rows rather than
            # asserting "IFRC". The prompt tells the model where its base rate
            # came from, so that label must not be a guess.
            "source": _seasonal_profile_source_label(publishers),
            "data_range": data_range,
            "years_of_data": years_of_data,
            "months": months_result,
        }
    finally:
        con.close()


def _build_conflict_base_rate(
    iso3: str,
    hazard_code: str,
) -> Dict[str, Any]:
    """Build a conflict trajectory base rate from ACLED fatalities and IDMC displacements.

    Queries the most recent 6 months of data from each source, computes
    trailing 3-month averages and trend direction.
    """
    iso3_up = (iso3 or "").upper().strip()
    hz_up = (hazard_code or "").upper().strip()

    if hz_up == "DI":
        return {
            "type": "no_base_rate",
            "note": (
                "DI (displacement inflow) has no Resolver base rate; rely on HS + research "
                "and exogenous neighbour shocks."
            ),
        }

    # One implementation, shared with the scored bundle's base_rate_shown.
    from pythia.tools.base_rate_spd import conflict_trajectory as _compute_trajectory

    # Exclude the current (incomplete) calendar month: a run on e.g. the 9th
    # would otherwise present 8 days of data as "last month", producing a
    # spurious de-escalating trend that biases the prior anchor.
    current_ym = date.today().strftime("%Y-%m")

    con = connect(read_only=True)
    try:
        # --- Fatalities from ACLED ---
        fatalities_data: Dict[str, Any]
        try:
            # Complete months only: a row written before its month ended is
            # a partial count (see base_rate_spd.ACLED_COMPLETE_MONTH_SQL).
            from pythia.tools.base_rate_spd import acled_complete_month_clause

            complete_sql = acled_complete_month_clause(con)
            fat_rows = con.execute(
                f"""
                SELECT month, fatalities
                FROM acled_monthly_fatalities
                WHERE iso3 = ?
                  AND substr(CAST(month AS VARCHAR), 1, 7) < ?
                  AND {complete_sql}
                ORDER BY month DESC
                LIMIT 6
                """,
                [iso3_up, current_ym],
            ).fetchall()
            # Reverse to ascending order
            fat_rows = list(reversed(fat_rows))
            # Normalise month keys to YYYY-MM strings
            fat_rows = [(str(r[0])[:7] if len(str(r[0])) >= 7 else str(r[0]), r[1]) for r in fat_rows]
            fatalities_data = _compute_trajectory(fat_rows, "ACLED")
        except Exception as exc:
            logging.warning("ACLED fatalities query failed for %s: %s", iso3_up, exc)
            fatalities_data = {
                "source": "ACLED",
                "last_month": None, "trailing_3m_avg": None,
                "prior_3m_avg": None, "trend_pct": None,
                "trend_direction": None, "last_6m": [],
                "note": f"ACLED data unavailable: {type(exc).__name__}",
            }

        # --- Conflict displacements from IDMC ---
        # One rule, shared with the ACE/PA anchor, the reference forecasters
        # and compute_resolutions (base_rate_spd.resolve_conflict_month):
        # only SETTLED months are shown, a missing month is zero only for a
        # regular reporter with a later report, and every other month is
        # unknown. IDMC reports late and irregularly, so a month with no row
        # yet is not a quiet month.
        displacements_data: Dict[str, Any]
        try:
            from pythia.tools.base_rate_spd import conflict_displacement_settled_rows

            settled = conflict_displacement_settled_rows(con, iso3_up, date.today())
            disp_rows = settled["rows"][-6:]
            logging.debug("IDMC displacement query for %s/%s: %d rows", iso3_up, hz_up, len(disp_rows))
            rungs = settled.get("rows_detail", [])[-6:]
            non_idmc = any(r.get("rung") not in ("idmc", "zero") for r in rungs)
            displacements_data = _compute_trajectory(
                disp_rows, "IDMC, then OCHA/UN reports, then IOM DTM" if non_idmc else "IDMC"
            )
            displacements_data["rungs"] = rungs
            displacements_data["latest_settled_month"] = settled["latest_settled_month"]
            displacements_data["regular_reporter"] = settled["regular_reporter"]
            displacements_data["n_reported_12m"] = settled["n_reported_12m"]
            displacements_data["n_unsettled_reported"] = settled["n_unsettled_reported"]
            if not settled["regular_reporter"]:
                # A percentage across three reports spread over a year is not
                # a trend (Afghanistan read "+4616.6%", Oct 2026).
                displacements_data["trend_pct"] = None
                displacements_data["trend_direction"] = None
                displacements_data["trend_note"] = (
                    f"no trend: IDMC reported this country in {settled['n_reported_12m']} "
                    "of the last 12 months, too irregularly for one"
                )
        except Exception as exc:
            logging.warning("IDMC displacement query failed for %s/%s: %s", iso3_up, hz_up, exc)
            displacements_data = {
                "source": "IDMC",
                "last_month": None, "trailing_3m_avg": None,
                "prior_3m_avg": None, "trend_pct": None,
                "trend_direction": None, "last_6m": [],
                "note": f"IDMC data unavailable: {type(exc).__name__}",
            }

        return {
            "type": "conflict_trajectory",
            # The month this forecast is made in: the formatter states how
            # old each series' latest month is against it.
            "as_of_ym": current_ym,
            "fatalities": fatalities_data,
            "displacements": displacements_data,
        }
    finally:
        con.close()


def _load_fewsnet_phase3_history(
    iso3: str,
    *,
    months: int = 36,
) -> Dict[str, Any]:
    """Load FEWS NET Phase 3+ history for DR PA questions.

    Returns a dict compatible with the history_summary format, with
    null-aware semantics: months without data are marked as None.

    Uses the pooled pythia connection (schema.connect) — a raw
    duckdb.connect(..., read_only=True) here fails with DuckDB's
    same-process "different configuration" error whenever the pipeline
    already holds a read-write handle, which silently rendered every
    DR/PHASE3PLUS prompt with a false "0% coverage" history.
    """
    try:
        con = connect(read_only=True)
    except Exception:
        return {
            "type": "fewsnet_phase3",
            "source": "FEWSNET_IPC",
            "error": "missing_db",
        }

    try:
        # Read the window, not the newest N rows. "LIMIT 36" counted the 36
        # most recent analyses wherever they fell, so Ethiopia, whose newest
        # Current Situation figure is 2026-01, read "36 of 36 (100%
        # coverage) ... Data quality: high" in October 2026 beside six
        # empty months (Oct 2026). IPC API rows (publisher IPC) are the
        # same quantity for the countries FEWS NET does not cover; where
        # both report a month, FEWS NET wins.
        # FEWS NET publishes a range and ``value`` is its lower bound;
        # ``value_high`` carries the upper bound where the DB has the column.
        try:
            has_high = bool(con.execute(
                "SELECT COUNT(*) FROM information_schema.columns "
                "WHERE table_name = 'facts_resolved' AND column_name = 'value_high'"
            ).fetchone()[0])
        except Exception:
            has_high = False
        high_col = "value_high" if has_high else "CAST(NULL AS DOUBLE)"
        rows = con.execute(
            f"""
            SELECT ym, value, created_at, publisher, {high_col} AS value_high
            FROM facts_resolved
            WHERE iso3 = ?
              AND hazard_code = 'DR'
              AND lower(metric) = 'phase3plus_in_need'
            ORDER BY ym DESC
            LIMIT ?
            """,
            [iso3, months * 3],
        ).fetchall()
    except Exception:
        has_high = False
        rows = []
    projection_rows: list = []
    try:
        projection_rows = con.execute(
            f"""
            SELECT ym, value, publisher, {"value_high" if has_high else "CAST(NULL AS DOUBLE)"}
            FROM facts_resolved
            WHERE iso3 = ?
              AND hazard_code = 'DR'
              AND lower(metric) = 'phase3plus_projection'
            ORDER BY ym DESC
            LIMIT 12
            """,
            [iso3],
        ).fetchall()
    except Exception:
        projection_rows = []
    finally:
        con.close()

    # The window: the current month and the months before it.
    all_yms = []
    d = date.today().replace(day=1)
    current_ym = f"{d.year:04d}-{d.month:02d}"
    for _ in range(months):
        all_yms.append(f"{d.year:04d}-{d.month:02d}")
        d = d.replace(year=d.year - 1, month=12) if d.month == 1 else d.replace(month=d.month - 1)
    all_yms.reverse()
    window = set(all_yms)

    def _ym(v: Any) -> str:
        return str(v)[:7]

    def _pub(row: tuple) -> str:
        return str(row[3]) if len(row) > 3 and row[3] is not None else ""

    def _high(row: tuple) -> Optional[float]:
        v = row[4] if len(row) > 4 else None
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    data_by_ym: Dict[str, Optional[float]] = {}
    high_by_ym: Dict[str, Optional[float]] = {}
    pub_by_ym: Dict[str, str] = {}
    last_obs: Optional[tuple] = None
    for row in rows:
        ym_str, value = _ym(row[0]), row[1]
        val = float(value) if value is not None else None
        if val is not None and val > 0 and (last_obs is None or ym_str > last_obs[0]):
            last_obs = (ym_str, val, _pub(row), _high(row))
        if ym_str not in window:
            continue
        if ym_str in data_by_ym and data_by_ym[ym_str] is not None and "fews" in pub_by_ym.get(ym_str, "").lower():
            continue
        data_by_ym[ym_str] = val
        high_by_ym[ym_str] = _high(row)
        pub_by_ym[ym_str] = _pub(row)

    publishers = sorted({p for p in pub_by_ym.values() if p})
    source_label = " + ".join(publishers) if publishers else "FEWS NET / IPC"

    projections = []
    seen_proj: set[str] = set()
    for row in projection_rows:
        ym_str = _ym(row[0])
        if ym_str in seen_proj or row[1] is None or ym_str < current_ym:
            continue
        seen_proj.add(ym_str)
        hi = row[3] if len(row) > 3 else None
        projections.append({"ym": ym_str, "value": float(row[1]),
                            "value_high": float(hi) if hi is not None else None})
    projections.sort(key=lambda e: e["ym"])

    if not data_by_ym and last_obs is None:
        return {
            "type": "fewsnet_phase3",
            "source": "FEWSNET_IPC",
            "history_length_months": months,
            "observed_months": 0,
            "coverage_pct": 0.0,
            "projections": projections,
            "note": "No FEWS NET or IPC Phase 3+ data available for this country.",
        }

    last_6m_values = [
        {"ym": ym, "value": data_by_ym.get(ym), "value_high": high_by_ym.get(ym)}
        for ym in all_yms[-6:]
    ]

    # Coverage is over the displayed metric and the displayed window only.
    observed_values = [v for v in data_by_ym.values() if v is not None and v > 0]
    total_observed = len(observed_values)
    coverage_pct = (total_observed / months * 100) if months > 0 else 0.0

    recent_6m_yms = all_yms[-6:]
    recent_observed = [data_by_ym[ym] for ym in recent_6m_yms if data_by_ym.get(ym) is not None]
    prior_6m_yms = all_yms[-12:-6]
    prior_observed = [data_by_ym[ym] for ym in prior_6m_yms if data_by_ym.get(ym) is not None]

    recent_mean = sum(recent_observed) / len(recent_observed) if recent_observed else None
    recent_max = max(recent_observed) if recent_observed else None

    if recent_mean and prior_observed:
        prior_mean = sum(prior_observed) / len(prior_observed)
        if prior_mean > 0:
            trend_pct = ((recent_mean - prior_mean) / prior_mean) * 100
            trend = "increasing" if trend_pct > 5 else "decreasing" if trend_pct < -5 else "stable"
        else:
            trend = "new_data"
            trend_pct = None
    else:
        trend = "insufficient_data"
        trend_pct = None

    last_obs_age = None
    if last_obs is not None:
        try:
            last_obs_age = (
                (int(current_ym[:4]) - int(last_obs[0][:4])) * 12
                + int(current_ym[5:7]) - int(last_obs[0][5:7])
            )
        except ValueError:
            last_obs_age = None

    # "High" needs recent observations as well as coverage: a full window
    # that stopped half a year ago describes the past.
    recent_enough = last_obs_age is not None and last_obs_age <= 3
    if coverage_pct > 80 and recent_enough:
        data_quality = "high"
    elif coverage_pct >= 50 and recent_enough:
        data_quality = "medium"
    else:
        data_quality = "low"

    return {
        "type": "fewsnet_phase3",
        "source": "FEWSNET_IPC",
        "source_label": source_label,
        "history_length_months": months,
        "window": f"{all_yms[0]} to {all_yms[-1]}",
        "observed_months": total_observed,
        "coverage_pct": round(coverage_pct, 1),
        "recent_mean": round(recent_mean) if recent_mean else None,
        "recent_max": round(recent_max) if recent_max else None,
        "trend": trend,
        "trend_pct": round(trend_pct, 1) if trend_pct is not None else None,
        "data_quality": data_quality,
        "last_observed": (
            {"ym": last_obs[0], "value": round(last_obs[1]), "publisher": last_obs[2],
             "value_high": round(last_obs[3]) if last_obs[3] else None,
             "months_before_forecast": last_obs_age}
            if last_obs else None
        ),
        "projections": projections,
        "last_6m_values": last_6m_values,
        "values_are_range_lower_bounds": any("fews" in p.lower() for p in publishers),
        "notes": (
            "FEWS NET Phase 3+ (Current Situation). Months without data reflect "
            "FEWS NET analysis cycle gaps, not zero food insecurity."
        ),
    }


def _build_history_summary(iso3: str, hazard_code: str, metric: str) -> Dict[str, Any]:
    """Build Resolver history summary per hazard/metric rules.

    Dispatches to hazard-specific builders that return structured dicts
    with a ``type`` field (seasonal_profile, conflict_trajectory, or
    no_base_rate).  The ``source`` key is preserved for backward compat.
    """
    hz = (hazard_code or "").upper()
    m = (metric or "").upper()

    if hz == "DI":
        return {
            "type": "no_base_rate",
            "source": "NONE",
            "note": (
                "DI (displacement inflow) has no Resolver base rate; rely on HS + research "
                "and exogenous neighbour shocks."
            ),
        }

    # FEWS NET Phase 3+ — DR specific
    if hz == "DR" and m == "PHASE3PLUS_IN_NEED":
        return _load_fewsnet_phase3_history(iso3, months=36)

    # Natural hazards — seasonal profile
    if m == "PA" and hz in NATURAL_HAZARD_CODES:
        result = _build_natural_hazard_seasonal_profile(iso3, hz)
        # Preserve backward-compat "source" key at top level
        result.setdefault("source", "IFRC")
        return result

    # Conflict hazards — one trajectory builder for both metrics. PA anchors on
    # the IDMC displacement series and FATALITIES on the ACLED series; the
    # builder returns both, and the renderer leads with whichever one the
    # question resolves against (see _format_base_rate_for_prompt's `metric`).
    #
    # PA used to call _load_idmc_conflict_flow_history_summary instead, whose
    # dict carries no "type" — so _format_base_rate_for_prompt fell through to
    # its legacy JSON-dump branch and every ACE/PA prompt got a raw blob where
    # every other hazard/metric gets a curated base-rate block. That loader also
    # never excluded the current partial month, the exact bias
    # _build_conflict_base_rate was fixed for in July 2026.
    if hz == "ACE" and m in ("PA", "FATALITIES"):
        result = _build_conflict_base_rate(iso3, hz)
        result.setdefault("source", "IDMC" if m == "PA" else "ACLED")
        return result

    return {
        "type": "no_base_rate",
        "source": "NONE",
        "note": "No usable Resolver history for this hazard/metric.",
    }



def _extract_pythia_meta(post: Dict[str, Any]) -> Dict[str, str]:
    """
    Extract Pythia-specific metadata attached by _load_pythia_questions(...).

    Returns a dict with keys:
      - iso3
      - hazard_code
      - metric
      - target_month
    Missing fields are normalized to "".
    """
    return {
        "iso3": str(post.get("pythia_iso3") or "").upper(),
        "hazard_code": str(post.get("pythia_hazard_code") or "").upper(),
        "metric": str(post.get("pythia_metric") or "").upper(),
        "target_month": str(post.get("pythia_target_month") or ""),
    }


def _infer_resolution_source(hazard_code: str, metric: str) -> str:
    hz = (hazard_code or "").upper()
    mt = (metric or "").upper()

    if mt == "FATALITIES" and hz in {"ACE"}:
        return "ACLED"
    if mt == "PA" and hz in {"ACE"}:
        return "IDMC"
    if mt == "PA" and hz in {"DR", "FL", "TC", "HW"}:
        return "IFRC"
    if mt == "PA" and hz == "DI":
        return "NONE"
    if mt == "EVENT_OCCURRENCE" and hz in {"FL", "DR", "TC"}:
        return "GDACS"
    if mt == "PHASE3PLUS_IN_NEED" and hz == "DR":
        return "FEWSNET_IPC"
    return "NONE"



def _record_no_forecast(
    run_id: str,
    question_id: str,
    iso3: str,
    hazard_code: str,
    metric: str,
    reason: str,
    *,
    model_name: str = "ensemble",
    raw_debug_written: bool = False,
    raw_debug_tag: str | None = None,
    raw_debug_text: str | None = None,
) -> None:
    """Persist a no-forecast outcome with an explanation."""

    if (not raw_debug_written) and raw_debug_tag and raw_debug_text is not None:
        try:
            _write_spd_raw_text(run_id, question_id, raw_debug_tag, raw_debug_text)
        except Exception:
            pass

    con = connect(read_only=False)
    try:
        con.execute(
            """
            INSERT INTO forecasts_raw (
              run_id, question_id, model_name, month_index, bucket_index,
              probability, ok, elapsed_ms, cost_usd, prompt_tokens, completion_tokens,
              total_tokens, status, spd_json, human_explanation, is_test
            ) VALUES (?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 'no_forecast', NULL, ?, ?)
            """,
            [run_id, question_id, model_name, reason, _IS_TEST],
        )

        con.execute(
            """
            INSERT INTO forecasts_ensemble (
              run_id, question_id, iso3, hazard_code, metric, model_name,
              month_index, bucket_index, probability, ev_value, weights_profile, created_at,
              status, human_explanation, is_test
            ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, 'ensemble', CURRENT_TIMESTAMP, 'no_forecast', ?, ?)
            """,
            [run_id, question_id, iso3, hazard_code, metric, model_name, reason, _IS_TEST],
        )
    finally:
        con.close()


def _safe_json_load(s: str):
    try:
        import json as _json
        return _json.loads(s)
    except Exception:
        return None


def _as_dict(obj: Any) -> Dict[str, Any]:
    """Return a dict from obj. If obj is a JSON string, parse it. Else {}."""
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, (str, bytes)):
        try:
            parsed = json.loads(obj)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _must_dict(name: str, obj: Any) -> Dict[str, Any]:
    d = _as_dict(obj)
    if not d:
        # Keep this very explicit so CI logs are helpful and not a vague AttributeError
        raise RuntimeError(f"{name} is not a dict after coercion (type={type(obj).__name__})")
    return d


def _build_month_labels(start_date: Optional[date], horizon_months: int = 6) -> Dict[int, str]:
    labels: Dict[int, str] = {}
    if not isinstance(start_date, date):
        return labels
    y, m = start_date.year, start_date.month
    for idx in range(1, horizon_months + 1):
        labels[idx] = date(y, m, 1).strftime("%B %Y")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return labels


# ---- Forecaster internals (all relative imports) --------------------------------
from .prompts import (  # noqa: E402
    build_spd_prompt_v2,
    load_member_calibration_advice,
    merge_evidence_packs,
    legacy_prior_anchor_block_version,
    legacy_rc_guidance_version,
    rc_guidance_version,
    rc_shift_arm,
    adversarial_arm_applied,
    prior_anchor_block_version,
    advice_arm,
    effective_advice_arm,
    render_member_calibration_advice,
    reset_member_calibration_advice_cache,
)
from .binary_prompts import (  # noqa: E402
    build_binary_event_prompt,
    build_binary_base_rate,
    parse_binary_response,
    parse_rc_reconciliation,
)
from .scenario_writer import run_scenarios_for_run  # noqa: E402
from horizon_scanner.seasonal_context import CLIMATE_HAZARDS, load_seasonal_forecasts  # noqa: E402
from .providers import (  # noqa: E402
    DEFAULT_ENSEMBLE,
    GEMINI_MODEL_ID,
    ModelSpec,
    _PROVIDER_STATES,
    SPD_ENSEMBLE,
    call_chat_ms,
    disabled_providers_for_run,
    is_provider_disabled_for_run,
    is_shadow,
    parse_ensemble_specs,
    reset_provider_failures_for_run,
)
from .ensemble import (  # noqa: E402
    EnsembleResult,
    MemberOutput,
    _normalize_spd_keys,
    sanitize_mcq_vector,
)
from .aggregate import (  # noqa: E402
    aggregate_binary,
    aggregate_spd_v2_mean,
    aggregate_spd_v2_bayesmc,
)
from .llm_logging import log_forecaster_llm_call  # noqa: E402

# --- Corrected seen_guard import ---
try:
    from . import seen_guard
except ImportError as e:
    print(f"[warn] seen_guard not available ({e!r}); continuing without duplicate protection.")
    seen_guard = None


# --- seen_guard import shim (ensures a callable filter_unseen_posts exists) ---
try:
    try:
        # When cli.py is executed as a module
        from .seen_guard import SeenGuard  # type: ignore
    except Exception:
        # When cli.py is executed as a script from repo root
        from seen_guard import SeenGuard  # type: ignore

    _sg = SeenGuard()

    def filter_unseen_posts(posts):
        # Adapter to old call-site name; calls the actual class method.
        return _sg.filter_fresh_posts(posts)

except Exception as e:
    print(f"[seen_guard] disabled ({e}); processing all posts returned.")
    def filter_unseen_posts(posts):
        return posts
# --- end seen_guard import shim ---



# Unified CSV helpers (single file)

# --------------------------------------------------------------------------------
# Small utility helpers (safe JSON, timing, clipping, etc.)
# --------------------------------------------------------------------------------

# --- SeenGuard wiring (robust to different shapes/APIs) -----------------------
def _load_seen_guard():
    """
    Try to load a SeenGuard instance from seen_guard.py in a robust way.
    Will look for common instance names and fall back to constructing SeenGuard.
    Returns: guard instance or None
    """
    try:
        import seen_guard as sg_mod
    except Exception:
        return None

    # Prefer a ready-made instance exported from the module
    for attr in ("_GUARD", "GUARD", "guard"):
        guard = getattr(sg_mod, attr, None)
        if guard is not None:
            return guard

    # Fallback: instantiate if class is available
    try:
        SG = getattr(sg_mod, "SeenGuard", None)
        if SG is not None:
            cooldown = int(os.getenv("SEEN_COOLDOWN_HOURS", "24"))
            path = os.getenv("SEEN_GUARD_PATH", "forecast_logs/state/seen_forecasts.jsonl")
            return SG(Path(path), cooldown_hours=cooldown)
    except Exception:
        pass

    return None


def _apply_seen_guard(guard, posts):
    """
    Call the first matching method on guard to filter posts.
    Accepts either a return of (posts, dup_count) or just posts.
    """
    if not guard or not posts:
        return posts, 0

    candidates = [
        "filter_fresh_posts",
        "filter_unseen_posts",
        "filter_posts",
        "filter_recent_posts",
        "filter_new_posts",
        "filter",  # very generic, last
    ]

    last_err = None
    for name in candidates:
        if hasattr(guard, name):
            fn = getattr(guard, name)
            try:
                # Try simple positional call
                result = fn(posts)
            except TypeError:
                # Try kwargs form if implemented that way
                try:
                    result = fn(posts=posts)
                except Exception as e:
                    last_err = e
                    continue
            except Exception as e:
                last_err = e
                continue

            # Normalize return
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], list):
                return result
            if isinstance(result, list):
                return result, 0

            # Unexpected return shape; treat as no-op
            return posts, 0

    # If we got here, no callable matched or all failed
    if last_err:
        raise last_err
    return posts, 0
# ----------------------------------------------------------------------------- 

# Time in milliseconds since start_time
def _ms(start_time: float) -> int:
    return int(round((time.time() - start_time) * 1000))


def _safe_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _sanitize_markdown_chunks(chunks: List[Any]) -> List[str]:
    """Return a list of strings suitable for ``"\n\n".join(...)``.

    The markdown builder collects many diagnostic entries, some of which
    originate from optional integrations (GTMC1 raw dumps, prediction-market
    lookups, etc.).  When any of those helpers return ``None`` we previously
    propagated the ``None`` directly into the markdown list.  Later, when we
    attempted to join the chunks we hit ``TypeError: sequence item X: expected
    str instance, NoneType found``.  This helper drops ``None`` entries and
    coerces any remaining values to strings so the join is always safe.
    """

    sanitized: List[str] = []
    for chunk in chunks:
        if chunk is None:
            continue
        if isinstance(chunk, str):
            sanitized.append(chunk)
            continue
        try:
            sanitized.append(str(chunk))
        except Exception:
            # If ``str(chunk)`` itself fails we silently drop the entry; the
            # surrounding debug output already makes it clear something odd
            # happened, and failing to write the human log is worse.
            continue
    return sanitized


def _select_run_question_rows(
    con: duckdb.DuckDBPyConnection,
    hs_run_id: str,
    allowed_iso3s: Set[str],
    limit: Optional[int] = None,
) -> List[tuple]:
    """The active questions an HS run asked for, as (question_id, hs_run_id,
    iso3, hazard_code, metric, target_month, window_start_date,
    window_end_date, wording, track) rows.

    Read through ``run_questions`` (Oct 2026), so a test run in an epoch
    production has already opened finds the production questions it asked
    for; ``hs_run_id`` and ``track`` are the run's own.
    """
    placeholders = ",".join(["?"] * len(allowed_iso3s))
    # Check if track column exists (backward compat with older DBs)
    q_cols = {r[0] for r in con.execute("DESCRIBE questions").fetchall()}
    q_track = "q.track" if "track" in q_cols else "NULL"
    # A run's questions are the ones IT asked for (run_questions),
    # not the ones whose origin names it: a test run in an epoch
    # production has already opened changes nothing on those rows,
    # and the 6 Oct 2026 rehearsal found 2 of its 21 questions that
    # way. hs_run_id and track are the run's own, so the evidence
    # loaders read this run's triage and grounding.
    if run_questions_table_exists(con):
        sql = f"""
            SELECT
                q.question_id, ? AS hs_run_id, q.iso3, q.hazard_code, q.metric,
                q.target_month, q.window_start_date, q.window_end_date, q.wording,
                COALESCE(rq.track, {q_track}) AS track
            FROM questions q
            LEFT JOIN run_questions rq
              ON rq.question_id = q.question_id AND rq.hs_run_id = ?
            WHERE q.status = 'active'
              AND (rq.question_id IS NOT NULL OR q.hs_run_id = ?)
              AND q.iso3 IN ({placeholders})
              AND UPPER(COALESCE(q.hazard_code, '')) <> 'ACO'
            ORDER BY q.iso3, q.hazard_code, q.metric, q.target_month, q.question_id
        """
        params: List[Any] = [hs_run_id, hs_run_id, hs_run_id] + list(allowed_iso3s)
    else:
        sql = f"""
            SELECT
                q.question_id, q.hs_run_id, q.iso3, q.hazard_code, q.metric,
                q.target_month, q.window_start_date, q.window_end_date, q.wording,
                {q_track} AS track
            FROM questions q
            WHERE q.status = 'active'
              AND q.hs_run_id = ?
              AND q.iso3 IN ({placeholders})
              AND UPPER(COALESCE(q.hazard_code, '')) <> 'ACO'
            ORDER BY q.iso3, q.hazard_code, q.metric, q.target_month, q.question_id
        """
        params = [hs_run_id] + list(allowed_iso3s)

    if limit and limit > 0:
        sql += "\n                LIMIT ?"
        params.append(limit)

    return con.execute(sql, params).fetchall()


def _select_hs_run_id_for_forecast(
    con: duckdb.DuckDBPyConnection,
    explicit: Optional[str] = None,
) -> Optional[str]:
    """
    Choose which HS epoch (hs_run_id) to use for SPD v2 forecasting.

    - If `explicit` is provided (CLI --hs-run-id), use that.
    - Else, prefer the latest hs_run_id from hs_runs (generated_at DESC).
    - If hs_runs is empty, fall back to the latest run_id from hs_triage.
    - If nothing found, return None.
    """
    if explicit:
        return explicit

    # Prefer hs_runs if available
    row = con.execute(
        """
        SELECT hs_run_id
        FROM hs_runs
        ORDER BY generated_at DESC
        LIMIT 1
        """
    ).fetchone()
    if row and row[0]:
        return row[0]

    # Fallback: latest run_id in hs_triage
    row = con.execute(
        """
        SELECT run_id
        FROM hs_triage
        ORDER BY rowid DESC
        LIMIT 1
        """
    ).fetchone()
    if row and row[0]:
        return row[0]

    return None


def _write_spd_raw_to_db(
    *,
    run_id: str,
    question_id: str,
    iso3: str,
    hazard_code: str,
    metric: str,
    ens_res: EnsembleResult,
) -> None:
    """
    Write per-model SPD forecasts into forecasts_raw for this question.

    Uses PA buckets for PA metrics and conflict fatalities buckets for metric="FATALITIES"
    on conflict hazards.
    """

    metric_up = (metric or "").upper()
    hz_up = (hazard_code or "").upper()

    class_bins = _spd_class_bins_for(metric_up, hz_up)

    try:
        con = connect(read_only=False)
        ensure_schema(con)
    except Exception as exc:  # noqa: BLE001
        print(
            f"[warn] Failed to open DB for SPD raw write (question_id={question_id}): {type(exc).__name__}: {exc}"
        )
        return

    try:
        for m in ens_res.members:
            model_name = getattr(m, "name", "")
            try:
                con.execute(
                    "DELETE FROM forecasts_raw WHERE run_id = ? AND question_id = ? AND model_name = ?;",
                    [run_id, question_id, model_name],
                )
            except Exception:
                pass

            ok = bool(getattr(m, "ok", False))
            elapsed_ms = getattr(m, "elapsed_ms", 0) or 0
            cost_usd = getattr(m, "cost_usd", 0.0) or 0.0
            prompt_tokens = getattr(m, "prompt_tokens", 0) or 0
            completion_tokens = getattr(m, "completion_tokens", 0) or 0
            total_tokens = getattr(m, "total_tokens", prompt_tokens + completion_tokens) or 0

            if not isinstance(getattr(m, "parsed", None), dict):
                continue

            parsed = _normalize_spd_keys(m.parsed, n_months=6, n_buckets=len(class_bins))
            for month_idx in range(1, 7):
                key = f"month_{month_idx}"
                probs = parsed.get(key) or []
                if not isinstance(probs, (list, tuple)):
                    continue
                for bucket_idx, prob in enumerate(probs, start=1):
                    try:
                        cb = class_bins[bucket_idx - 1] if 0 <= bucket_idx - 1 < len(class_bins) else str(bucket_idx)
                        con.execute(
                            """
                            INSERT INTO forecasts_raw (
                                run_id,
                                question_id,
                                model_name,
                                month_index,
                                bucket_index,
                                probability,
                                ok,
                                elapsed_ms,
                                cost_usd,
                                prompt_tokens,
                                completion_tokens,
                                total_tokens,
                                horizon_m,
                                class_bin,
                                p,
                                is_test
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            [
                                run_id,
                                question_id,
                                model_name,
                                month_idx,
                                bucket_idx,
                                float(prob),
                                ok,
                                elapsed_ms,
                                cost_usd,
                                prompt_tokens,
                                completion_tokens,
                                total_tokens,
                                month_idx,
                                cb,
                                float(prob),
                                _IS_TEST,
                            ],
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"[warn] Failed to write forecasts_raw row for q={question_id} month={month_idx}: {exc}"
                        )
    finally:
        try:
            con.close()
        except Exception:
            pass


def _count_spd_rows(run_id: str, question_id: str) -> tuple[int, int]:
    """Return (ensemble_rows, raw_rows) counts for the SPD question in DuckDB."""

    try:
        con = connect(read_only=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] failed to count SPD rows for {question_id}: {type(exc).__name__}: {exc}")
        return 0, 0

    try:
        ens_n = con.execute(
            "SELECT COUNT(*) FROM forecasts_ensemble WHERE run_id = ? AND question_id = ?",
            [run_id, question_id],
        ).fetchone()[0]
        raw_n = con.execute(
            "SELECT COUNT(*) FROM forecasts_raw WHERE run_id = ? AND question_id = ?",
            [run_id, question_id],
        ).fetchone()[0]
        return int(ens_n or 0), int(raw_n or 0)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] failed to count SPD rows for {question_id}: {type(exc).__name__}: {exc}")
        return 0, 0
    finally:
        try:
            con.close()
        except Exception:
            pass


def _spd_class_bins_for(metric: str, hazard_code: str) -> list[str]:
    metric_up = (metric or "").upper()
    hz_up = (hazard_code or "").upper()
    if metric_up == "FATALITIES" and (hz_up.startswith("CONFLICT") or hz_up in CONFLICT_HAZARD_CODES):
        return SPD_CLASS_BINS_FATALITIES
    if metric_up == "PHASE3PLUS_IN_NEED":
        return SPD_CLASS_BINS_PHASE3
    return SPD_CLASS_BINS_PA


def _write_spd_members_v2_to_db(
    *,
    run_id: str,
    question_row: Any,
    specs_used: list[ModelSpec],
    per_model_spds: list[dict[str, list[float]]],
    raw_calls: list[dict[str, object]],
    resolution_source: str,
    rc_guidance: Optional[str] = None,
    base_rate_block_version: Optional[str] = None,
    recalibrate: bool = False,
    _recalibration_json: Optional[list] = None,
) -> None:
    """Persist SPD v2 member SPDs into forecasts_raw without touching ensemble rows.

    ``recalibrate`` (Track 1 only) applies ``PYTHIA_FAMILY_RECALIBRATION_MODE``
    to what is stored: under ``apply`` the corrected forecast is written under
    the member's name and the uncorrected one as ``<model>__raw``; under
    ``shadow`` (or a group whose factors belong to another prompt version) the
    member's own forecast is written and the corrected one as
    ``<model>__recal``. Each row carries ``recalibration_json``.

    ``rc_guidance`` names the regime-change prompt guidance the members saw
    (``prompts.rc_guidance_version``); NULL means the legacy wording.
    ``base_rate_block_version`` names the base-rate distribution the prompt
    told members to copy as their prior (``prompts.prior_anchor_block_version``);
    NULL means the prompt showed none. When set, each member's trace gains a
    ``prior_anchor_check`` recording how far its declared prior sat from it.
    """

    _anchor_month1: Optional[list] = None
    if base_rate_block_version:
        try:
            from forecaster.prompts import load_prior_anchor

            _sent = conflict_prompt.active(dict(question_row).get("question_id"))
            _anchor = ({"spds": _sent.get("anchor_spds") or {}}
                       if _sent and _sent.get("block_version") == base_rate_block_version
                       else load_prior_anchor(dict(question_row)))
            if _anchor:
                _anchor_month1 = list(_anchor["spds"][1])
        except Exception:  # noqa: BLE001 — a diagnostic never costs a forecast
            _anchor_month1 = None

    qid = str(question_row.get("question_id") or "")
    hz = str(question_row.get("hazard_code") or "").upper()
    metric = str(question_row.get("metric") or "").upper()
    class_bins = _spd_class_bins_for(metric, hz)
    bucket_count = len(class_bins)

    _recal_extras: list[tuple[ModelSpec, dict, dict, str]] = []
    if recalibrate and _recalibration_json is None:
        try:
            per_model_spds, _recalibration_json, _recal_extras = _recalibrate_for_write(
                per_model_spds, raw_calls, specs_used, hz, metric,
                base_rate_block_version=base_rate_block_version, rc_guidance=rc_guidance,
            )
        except Exception as exc:  # noqa: BLE001 - a correction never costs a forecast
            LOG.warning("recalibration skipped for %s: %s", qid, exc)
            _recalibration_json, _recal_extras = None, []

    try:
        con = connect(read_only=False)
        ensure_schema(con)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Failed to open DB for SPD member write (question_id={qid}): {type(exc).__name__}: {exc}")
        return

    def _model_for_index(i: int) -> ModelSpec | None:
        try:
            rc = raw_calls[i]
            ms = rc.get("model_spec") if isinstance(rc, dict) else None
            if isinstance(ms, ModelSpec):
                return ms
        except Exception:
            pass
        if 0 <= i < len(specs_used):
            return specs_used[i]
        return None

    anchor_month = _anchor_month_for_question(question_row)

    def _month_indices(spd: dict[str, list[float]]) -> list[tuple[int, str]]:
        # Month index derived from each label (offset from the window anchor
        # for calendar keys, numeric suffix for month_N keys) — never from
        # sort position, which would shift months when a label is missing.
        pairs: list[tuple[int, str]] = []
        seen: set[int] = set()
        for key in spd.keys():
            idx = _month_index_for_label(str(key), anchor_month)
            if idx is None:
                print(
                    f"[warn] Skipping unmappable member SPD month label {key!r} "
                    f"for q={qid} (anchor={anchor_month})"
                )
                continue
            if idx in seen:
                continue
            seen.add(idx)
            pairs.append((idx, key))
        pairs.sort()
        return pairs

    # Pre-compute safe model names to avoid collisions when providers share a label.
    def _safe_names() -> list[str]:
        base_names: list[str] = []
        specs_for_index: list[ModelSpec | None] = []
        for idx in range(len(per_model_spds)):
            ms = _model_for_index(idx)
            specs_for_index.append(ms)
            base_names.append(getattr(ms, "name", f"model_{idx}"))
        counts = Counter(base_names)
        seen: set[str] = set()
        safe: list[str] = []
        for idx, base in enumerate(base_names):
            ms = specs_for_index[idx]
            name = base
            if counts.get(base, 0) > 1:
                suffix = getattr(ms, "model_id", None) or getattr(ms, "provider", None) or f"dup{idx}"
                name = f"{base} ({suffix})"
            # ensure uniqueness even if suffix repeats
            dedupe_counter = 2
            candidate = name
            while candidate in seen:
                candidate = f"{name}#{dedupe_counter}"
                dedupe_counter += 1
            seen.add(candidate)
            safe.append(candidate)
        return safe

    safe_names_for_idx = _safe_names()

    try:
        for idx, model_spd in enumerate(per_model_spds):
            ms = _model_for_index(idx)
            model_name = safe_names_for_idx[idx] if idx < len(safe_names_for_idx) else getattr(ms, "name", f"model_{idx}")
            usage = {}
            try:
                usage = raw_calls[idx].get("usage") if isinstance(raw_calls[idx], dict) else {}
            except Exception:
                usage = {}
            elapsed_ms = int((usage or {}).get("elapsed_ms") or 0)
            cost_usd = float((usage or {}).get("cost_usd") or 0.0)
            prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)
            completion_tokens = int((usage or {}).get("completion_tokens") or 0)
            total_tokens = int((usage or {}).get("total_tokens") or prompt_tokens + completion_tokens or 0)

            try:
                con.execute(
                    "DELETE FROM forecasts_raw WHERE run_id = ? AND question_id = ? AND model_name = ?;",
                    [run_id, qid, model_name],
                )
            except Exception:
                pass

            # Extract reasoning trace + human explanation from raw_calls.
            _rc_reasoning_trace = None
            _rc_explanation = None
            try:
                _rc_entry = raw_calls[idx]
                if isinstance(_rc_entry, dict):
                    _rt = _rc_entry.get("reasoning_trace")
                    if _rt and _anchor_month1 and isinstance(_rt, dict):
                        try:
                            from forecaster.trace_validation import prior_anchor_check

                            _rt = dict(_rt)
                            _rt["prior_anchor_check"] = prior_anchor_check(
                                _rt, _anchor_month1, str(base_rate_block_version)
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    if _rt:
                        _rc_reasoning_trace = json.dumps(_rt, default=str)
                    _he = _rc_entry.get("human_explanation")
                    if isinstance(_he, str) and _he.strip():
                        _rc_explanation = _he.strip()
            except Exception as exc:
                LOG.warning(
                    "Discarding unserializable reasoning trace for model #%d: %r",
                    idx, exc,
                )

            _recal_meta = None
            if _recalibration_json is not None and idx < len(_recalibration_json):
                _recal_meta = _recalibration_json[idx]

            if not isinstance(model_spd, dict) or not model_spd:
                con.execute(
                    """
                    INSERT INTO forecasts_raw (
                        run_id, question_id, model_name, month_index, bucket_index,
                        probability, ok, elapsed_ms, cost_usd, prompt_tokens,
                        completion_tokens, total_tokens, status, spd_json, human_explanation,
                        is_test, reasoning_trace_json, rc_guidance, base_rate_block_version,
                        recalibration_json
                    ) VALUES (?, ?, ?, NULL, NULL, NULL, NULL, ?, ?, ?, ?, ?, 'no_forecast', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        run_id,
                        qid,
                        model_name,
                        elapsed_ms,
                        cost_usd,
                        prompt_tokens,
                        completion_tokens,
                        total_tokens,
                        json.dumps({"resolution_source": resolution_source, "spds": {}, "member_source": "spd_v2_member_call"}),
                        "No SPD returned for this model.",
                        _IS_TEST,
                        None,
                        rc_guidance,
                        base_rate_block_version,
                        None,
                    ],
                )
                continue

            spd_json_payload: dict[str, object] = {
                "resolution_source": resolution_source,
                "member_source": "spd_v2_member_call",
                "spds": {},
            }
            if is_shadow(ms):
                # Scored like any member, never part of the ensemble.
                spd_json_payload["shadow"] = True
            try:
                _pm = raw_calls[idx].get("parse_mode") if isinstance(raw_calls[idx], dict) else None
            except Exception:  # noqa: BLE001
                _pm = None
            # 'salvaged': the whole answer would not parse and only its spds
            # block was kept (the trace and explanation are lost). Counted
            # by the debug bundle's SPD Ensemble line.
            spd_json_payload["parse_mode"] = _pm or "ok"
            ordered_months = _month_indices(model_spd)
            if len(ordered_months) < 6:
                next_idx = len(ordered_months) + 1
                while len(ordered_months) < 6:
                    ordered_months.append((next_idx, f"month_{next_idx}"))
                    next_idx += 1
            for month_index, month_key in ordered_months[:6]:
                probs_raw = model_spd.get(month_key) or []
                probs_vec = sanitize_mcq_vector(list(probs_raw), n_options=bucket_count)
                if len(probs_vec) != bucket_count:
                    probs_vec = [1.0 / bucket_count] * bucket_count
                spd_json_payload["spds"][month_key] = {"probs": probs_vec}
                for bucket_index, prob in enumerate(probs_vec[:bucket_count], start=1):
                    cb = class_bins[bucket_index - 1] if 0 <= bucket_index - 1 < len(class_bins) else str(bucket_index)
                    con.execute(
                        """
                        INSERT INTO forecasts_raw (
                            run_id, question_id, model_name, month_index, bucket_index,
                            probability, ok, elapsed_ms, cost_usd, prompt_tokens,
                            completion_tokens, total_tokens, status, spd_json, human_explanation,
                            horizon_m, class_bin, p, is_test, reasoning_trace_json, rc_guidance,
                            base_rate_block_version, recalibration_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ok', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            run_id,
                            qid,
                            model_name,
                            month_index,
                            bucket_index,
                            float(prob),
                            True,
                            elapsed_ms,
                            cost_usd,
                            prompt_tokens,
                            completion_tokens,
                            total_tokens,
                            json.dumps(spd_json_payload),
                            _rc_explanation,
                            month_index,
                            cb,
                            float(prob),
                            _IS_TEST,
                            _rc_reasoning_trace,
                            rc_guidance,
                            base_rate_block_version,
                            _recal_meta,
                        ],
                    )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Failed to write SPD member rows for q={qid}: {exc}")
    finally:
        try:
            con.close()
        except Exception:
            pass

    if _recal_extras:
        _write_spd_members_v2_to_db(
            run_id=run_id,
            question_row=question_row,
            specs_used=[e[0] for e in _recal_extras],
            per_model_spds=[e[1] for e in _recal_extras],
            raw_calls=[e[2] for e in _recal_extras],
            resolution_source=resolution_source,
            rc_guidance=rc_guidance,
            base_rate_block_version=base_rate_block_version,
            _recalibration_json=[e[3] for e in _recal_extras],
        )


def _recalibrate_for_write(
    per_model_spds: list,
    raw_calls: list,
    specs_used: list,
    hz: str,
    metric: str,
    *,
    base_rate_block_version: Optional[str],
    rc_guidance: Optional[str],
) -> tuple[list, Optional[list], list]:
    """(spds to store under the members' names, per-member recalibration_json,
    derived rows to store as ``<model>__raw`` / ``<model>__recal``)."""
    from pythia.tools import family_recalibration as fr

    if fr.recalibration_mode() == "off":
        return per_model_spds, None, []
    stored = list(per_model_spds)
    metas: list = []
    extras: list = []
    for idx, spd in enumerate(per_model_spds):
        ms = None
        rc: dict = {}
        if idx < len(raw_calls) and isinstance(raw_calls[idx], dict):
            rc = raw_calls[idx]
            ms = rc.get("model_spec")
        if not isinstance(ms, ModelSpec) and idx < len(specs_used):
            ms = specs_used[idx]
        if not isinstance(ms, ModelSpec) or not isinstance(spd, dict) or not spd or is_shadow(ms):
            metas.append(None)
            continue
        info = fr.lookup(ms.name, hz, metric,
                         base_rate_block_version=base_rate_block_version, rc_guidance=rc_guidance)
        corrected = fr.recalibrate_spd(spd, info["factors"]) if info.get("factors") else None
        if corrected is None:
            metas.append(fr.meta_json(info, False, "member"))
            continue
        derived_rc = dict(rc)
        if info["mode"] == "apply":
            stored[idx] = corrected
            metas.append(fr.meta_json(info, True, "corrected"))
            raw_ms = replace(ms, name=ms.name + fr.RAW_SUFFIX, shadow=True)
            derived_rc["model_spec"] = raw_ms
            extras.append((raw_ms, spd, derived_rc, fr.meta_json(info, False, "raw")))
        else:
            metas.append(fr.meta_json(info, False, "raw"))
            recal_ms = replace(ms, name=ms.name + fr.RECAL_SUFFIX, shadow=True)
            derived_rc["model_spec"] = recal_ms
            extras.append((recal_ms, corrected, derived_rc, fr.meta_json(info, False, "shadow_corrected")))
    return stored, metas, extras


def _stamp_advice_arm(run_id: str, question_id: str, question: Optional[dict] = None) -> None:
    """Record the advice-experiment arm on the question's forecast rows.

    Nothing is touched when the experiment is off (``advice_arm`` is None),
    so the default path writes exactly what it wrote before. Since Oct 2026
    the arm is the one actually APPLIED: a question in the advice arm whose
    prompts carried no advice (no shared advice for its group, no member
    note) is stamped ``advice_empty``, per member row in ``forecasts_raw``
    and for the question in ``forecasts_ensemble``, so the experiment
    compares only questions where a treatment existed.
    """
    arm = advice_arm(question_id)
    if not arm or not question_id:
        return
    hz = str((question or {}).get("hazard_code") or "").upper()
    metric = str((question or {}).get("metric") or "").upper()
    try:
        con = connect(read_only=False)
        try:
            if arm == "advice" and hz and metric:
                members = [
                    str(r[0]) for r in con.execute(
                        "SELECT DISTINCT model_name FROM forecasts_raw "
                        "WHERE run_id = ? AND question_id = ? AND model_name IS NOT NULL",
                        [run_id, question_id],
                    ).fetchall()
                ]
                any_treated = False
                for name in members:
                    member_arm = effective_advice_arm(question_id, hz, metric, (name,))
                    any_treated = any_treated or member_arm == "advice"
                    con.execute(
                        "UPDATE forecasts_raw SET advice_arm = ? "
                        "WHERE run_id = ? AND question_id = ? AND model_name = ?",
                        [member_arm, run_id, question_id, name],
                    )
                q_arm = "advice" if any_treated else effective_advice_arm(question_id, hz, metric)
                con.execute(
                    "UPDATE forecasts_ensemble SET advice_arm = ? WHERE run_id = ? AND question_id = ?",
                    [q_arm, run_id, question_id],
                )
                return
            for table in ("forecasts_raw", "forecasts_ensemble"):
                con.execute(
                    f"UPDATE {table} SET advice_arm = ? WHERE run_id = ? AND question_id = ?",
                    [arm, run_id, question_id],
                )
        finally:
            con.close()
    except Exception as exc:  # noqa: BLE001
        LOG.warning("advice arm not stamped for %s: %s", question_id, exc)


def _stamp_rc_shift_arm(run_id: str, question_id: str, question: Optional[dict] = None) -> None:
    """Record the RC split-test arm on a Track 1 SPD question's member rows.

    ``forecasts_raw.rc_shift_arm`` is ``shift`` or ``control``; nothing is
    written when the test is off or the question is not Track 1, so the
    control arm can be told from history (whose ``rc_guidance`` is also NULL).
    """
    arm = rc_shift_arm(question_id)
    if not arm or not question_id:
        return
    try:
        track = int((question or {}).get("track") or 0)
    except (TypeError, ValueError):
        track = 0
    if track != 1:
        return
    if str((question or {}).get("metric") or "").upper() == "EVENT_OCCURRENCE":
        # The shift guidance is in the SPD prompt only; a binary question
        # never receives it, so it is in neither arm (stamped until 2026-10-08).
        return
    try:
        con = connect(read_only=False)
        try:
            con.execute(
                "UPDATE forecasts_raw SET rc_shift_arm = ? WHERE run_id = ? AND question_id = ?",
                [arm, run_id, question_id],
            )
        finally:
            con.close()
    except Exception as exc:  # noqa: BLE001
        LOG.warning("RC split arm not stamped for %s: %s", question_id, exc)


#: Per-run counts of the adversarial experiment's arms, logged at run end.
_ADVERSARIAL_ARM_COUNTS: dict[str, int] = {}


def _stamp_adversarial_arm(run_id: str, question_id: str, question: Optional[dict] = None) -> Optional[str]:
    """Record the adversarial counter-evidence arm on the question's rows.

    ``shown``/``withheld`` for a question whose SPD prompt was eligible for
    the block (a check loaded and the RC level showed it), ``n/a`` for any
    other question, nothing at all when the experiment is off. Written on
    ``forecasts_raw`` (every member row, Track 2 included) and
    ``forecasts_ensemble``. Returns the arm stamped.
    """
    arm = adversarial_arm_applied(question_id)
    if not arm or not question_id:
        return None
    _ADVERSARIAL_ARM_COUNTS[arm] = _ADVERSARIAL_ARM_COUNTS.get(arm, 0) + 1
    try:
        con = connect(read_only=False)
        try:
            for table in ("forecasts_raw", "forecasts_ensemble"):
                con.execute(
                    f"UPDATE {table} SET adversarial_arm = ? WHERE run_id = ? AND question_id = ?",
                    [arm, run_id, question_id],
                )
        finally:
            con.close()
    except Exception as exc:  # noqa: BLE001
        LOG.warning("adversarial arm not stamped for %s: %s", question_id, exc)
    return arm


def adversarial_arm_summary_line() -> Optional[str]:
    """``eligible / shown / withheld`` for the questions stamped this run."""
    if not _ADVERSARIAL_ARM_COUNTS:
        return None
    shown = _ADVERSARIAL_ARM_COUNTS.get("shown", 0)
    withheld = _ADVERSARIAL_ARM_COUNTS.get("withheld", 0)
    na = _ADVERSARIAL_ARM_COUNTS.get("n/a", 0)
    return (
        f"[adversarial-arm] eligible={shown + withheld} shown={shown} "
        f"withheld={withheld} not_eligible={na}"
    )


def _recalibrate_binary_members(
    all_model_probs: list,
    voting_specs: list,
    member_forecasts: list,
    hz: str,
    metric: str,
    shadow_names: set,
) -> tuple[list, list, dict]:
    """Apply ``PYTHIA_FAMILY_RECALIBRATION_MODE`` to Track 1 binary members.

    Under ``apply`` a member's probabilities are logit-shifted before pooling
    and its uncorrected forecast is kept as ``<model>__raw``; under
    ``shadow`` the shifted one is stored as ``<model>__recal``. Derived rows
    are added to ``shadow_names`` so they never vote. Never raises.
    """
    try:
        from pythia.tools import family_recalibration as fr

        if fr.recalibration_mode() == "off":
            return all_model_probs, member_forecasts, {}
        metas: dict[str, dict] = {}
        new_members = list(member_forecasts)
        new_probs = list(all_model_probs)
        vote_index = {getattr(ms, "name", None): i for i, ms in enumerate(voting_specs)}
        for member_name, probs, usage, rc_note in member_forecasts:
            if member_name in shadow_names:
                continue
            info = fr.lookup(member_name, hz, metric, base_rate_block_version=None, rc_guidance=None)
            corrected = None
            if info.get("factors"):
                corrected = {}
                for month, p in probs.items():
                    c = fr.recalibrate_binary(p, info["factors"])
                    if c is None:
                        corrected = None
                        break
                    corrected[month] = c
            meta = json.loads(fr.meta_json(info, bool(corrected) and info.get("mode") == "apply", "member"))
            metas[member_name] = meta
            if corrected is None:
                continue
            if info["mode"] == "apply":
                i = vote_index.get(member_name)
                if i is not None and i < len(new_probs):
                    new_probs[i] = corrected
                new_members = [
                    (n, corrected if n == member_name else pr, u, r) for n, pr, u, r in new_members
                ]
                raw_name = member_name + fr.RAW_SUFFIX
                new_members.append((raw_name, probs, {}, rc_note))
                shadow_names.add(raw_name)
                metas[raw_name] = json.loads(fr.meta_json(info, False, "raw"))
            else:
                recal_name = member_name + fr.RECAL_SUFFIX
                new_members.append((recal_name, corrected, {}, rc_note))
                shadow_names.add(recal_name)
                metas[recal_name] = json.loads(fr.meta_json(info, False, "shadow_corrected"))
        return new_probs, new_members, metas
    except Exception as exc:  # noqa: BLE001
        LOG.warning("binary recalibration skipped: %s", exc)
        return all_model_probs, member_forecasts, {}


def _recalibrate_voting(
    voting_spds: list,
    voting_specs: list,
    hz: str,
    metric: str,
    *,
    base_rate_block_version: Optional[str],
    rc_guidance: Optional[str],
) -> list:
    """The voting SPDs with APPLIED corrections; unchanged in any other mode."""
    try:
        from pythia.tools import family_recalibration as fr

        if fr.recalibration_mode() != "apply":
            return voting_spds
        out = []
        for spd, ms in zip(voting_spds, voting_specs):
            info = fr.lookup(getattr(ms, "name", ""), hz, metric,
                             base_rate_block_version=base_rate_block_version,
                             rc_guidance=rc_guidance)
            corrected = None
            if info.get("mode") == "apply" and isinstance(spd, dict) and spd:
                corrected = fr.recalibrate_spd(spd, info["factors"])
            out.append(corrected if corrected is not None else spd)
        return out
    except Exception as exc:  # noqa: BLE001
        LOG.warning("recalibration of voting members skipped: %s", exc)
        return voting_spds

def _safe_row_get(row: Any, index: int, name: str) -> Any:
    """
    Safely get a column from a duckdb row that might be:
      - a mapping-like object (supports row[name]), or
      - a tuple/list (positional access only).

    - index: positional index of the column in the SELECT clause.
    - name: column name to try first when row is dict-like.

    This keeps our loader robust whether duckdb returns duckdb.Row or plain tuples.
    """
    try:
        return row[name]  # type: ignore[index]
    except Exception:
        return row[index]


def _row_to_pythia_question(row: Any) -> PythiaQuestion:
    """
    Convert a questions row (duckdb.Row or tuple) into a PythiaQuestion.

    Assumes the SELECT order used in _load_pythia_questions:
      0: question_id
      1: hs_run_id
      2: scenario_ids_json
      3: iso3
      4: hazard_code
      5: metric
      6: target_month
      7: window_start_date
      8: window_end_date
      9: wording
     10: status
     11: pythia_metadata_json
    """

    return PythiaQuestion(
        question_id=_safe_row_get(row, 0, "question_id"),
        hs_run_id=_safe_row_get(row, 1, "hs_run_id"),
        iso3=_safe_row_get(row, 3, "iso3"),
        hazard_code=_safe_row_get(row, 4, "hazard_code"),
        metric=_safe_row_get(row, 5, "metric"),
        target_month=_safe_row_get(row, 6, "target_month"),
        window_start_date=_safe_row_get(row, 7, "window_start_date"),
        window_end_date=_safe_row_get(row, 8, "window_end_date"),
        wording=_safe_row_get(row, 9, "wording"),
        status=_safe_row_get(row, 10, "status"),
        pythia_metadata_json=_safe_row_get(row, 11, "pythia_metadata_json"),
        scenario_ids_json=_safe_row_get(row, 2, "scenario_ids_json"),
    )


def _pythia_question_to_post(question: PythiaQuestion) -> Optional[dict]:
    meta = _as_dict(question.pythia_metadata_json or {})
    if meta.get("source") == "demo":
        return None

    qid = question.question_id
    iso3 = (question.iso3 or "").upper()
    hz = (question.hazard_code or "").upper()
    metric = question.metric or "PA"
    target_month = question.target_month or ""
    wording = question.wording or ""
    hs_run_id = question.hs_run_id

    scenario_ids = _safe_json_load(question.scenario_ids_json or "[]") or []

    question_block = {
        "id": qid,
        "title": wording,
        "type": "spd",
        "possibilities": {"type": "spd"},
    }

    return {
        "id": qid,
        "question": question_block,
        "description": "",
        "pythia_iso3": iso3,
        "pythia_hazard_code": hz,
        "pythia_metric": metric,
        "pythia_target_month": target_month,
        "pythia_status": question.status,
        "pythia_hs_run_id": hs_run_id,
        "pythia_scenario_ids": scenario_ids,
        "pythia_window_start_date": question.window_start_date,
        "pythia_window_end_date": question.window_end_date,
        "pythia_metadata": meta,
        "created_time_iso": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
    }


def _load_pythia_questions(
    limit: Optional[int] = None, iso3_filter: Optional[Set[str]] = None
) -> List[PythiaQuestion]:
    """
    Load questions for Pythia runs with epoch-aware gating:

    - Exclude ACO entirely.
    - Restrict iso3 to iso3_filter if provided; otherwise default to iso3 values
      present in hs_triage. If hs_triage is empty and no filter is provided,
      fall back to all iso3s present in the questions table.
    - For each (iso3, hazard_code, metric), prefer HS-generated questions
      (hs_run_id not null). Among HS questions, only those with the *latest*
      hs_run_id for that (iso3, hazard_code) are kept.
    - Only when no HS-driven questions exist for a triple, fall back to legacy
      static questions (hs_run_id is null/empty), still excluding ACO.
    """

    con = pythia_connect(read_only=True)

    if iso3_filter:
        iso3_allowed = {code.upper() for code in iso3_filter if code}
    else:
        rows = con.execute(
            "SELECT DISTINCT iso3 FROM hs_triage ORDER BY iso3"
        ).fetchall()
        iso3_allowed = {_safe_row_get(r, 0, "iso3") for r in rows}

    if not iso3_allowed:
        LOG.warning(
            "No iso3s found in hs_triage and no iso3 filter provided; "
            "falling back to all iso3s in questions."
        )
        rows = con.execute(
            "SELECT DISTINCT iso3 FROM questions ORDER BY iso3"
        ).fetchall()
        iso3_allowed = {_safe_row_get(r, 0, "iso3") for r in rows}

    if not iso3_allowed:
        LOG.warning("No iso3s available for Pythia loader; returning empty set.")
        con.close()
        return []

    iso3_params = sorted(iso3_allowed)
    placeholders = ",".join(["?"] * len(iso3_params))

    LOG.info("Pythia loader iso3_allowed: %s", iso3_params)

    hs_latest_sql = f"""
        SELECT
            iso3,
            hazard_code,
            MAX(run_id) AS hs_run_id
        FROM hs_triage
        WHERE iso3 IN ({placeholders})
        GROUP BY iso3, hazard_code
    """
    hs_latest_rows = con.execute(hs_latest_sql, iso3_params).fetchall()
    latest_hs_by_iso_hz: Dict[Tuple[str, str], str] = {}
    for row in hs_latest_rows:
        iso3 = _safe_row_get(row, 0, "iso3")
        hz = _safe_row_get(row, 1, "hazard_code")
        hs_run_id = _safe_row_get(row, 2, "hs_run_id")
        key = (iso3, hz)
        latest_hs_by_iso_hz[key] = hs_run_id

    hs_questions: List[PythiaQuestion] = []
    if latest_hs_by_iso_hz:
        hs_all_sql = f"""
            SELECT
                question_id, hs_run_id, scenario_ids_json,
                iso3, hazard_code, metric,
                target_month, window_start_date, window_end_date,
                wording, status, pythia_metadata_json
            FROM questions
            WHERE status = 'active'
              AND hs_run_id IS NOT NULL
              AND hs_run_id <> ''
              AND UPPER(COALESCE(hazard_code, '')) <> 'ACO'
              AND iso3 IN ({placeholders})
        """
        hs_all_rows = con.execute(hs_all_sql, iso3_params).fetchall()
        for row in hs_all_rows:
            q = _row_to_pythia_question(row)
            key_iso_hz = (q.iso3, q.hazard_code)
            latest_hs = latest_hs_by_iso_hz.get(key_iso_hz)
            if latest_hs is not None and q.hs_run_id == latest_hs:
                hs_questions.append(q)

    hs_triples = {(q.iso3, q.hazard_code, q.metric) for q in hs_questions}

    legacy_sql = f"""
        SELECT
            question_id, hs_run_id, scenario_ids_json,
            iso3, hazard_code, metric,
            target_month, window_start_date, window_end_date,
            wording, status, pythia_metadata_json
        FROM questions
        WHERE status = 'active'
          AND (hs_run_id IS NULL OR hs_run_id = '')
          AND UPPER(COALESCE(hazard_code, '')) <> 'ACO'
          AND iso3 IN ({placeholders})
    """
    legacy_rows = con.execute(legacy_sql, iso3_params).fetchall()
    legacy_questions: List[PythiaQuestion] = []
    for row in legacy_rows:
        q = _row_to_pythia_question(row)
        triple = (q.iso3, q.hazard_code, q.metric)
        if triple in hs_triples:
            continue
        legacy_questions.append(q)

    con.close()

    all_questions = hs_questions + legacy_questions

    if limit is not None and limit > 0 and len(all_questions) > limit:
        all_questions = all_questions[:limit]

    selected_ids = sorted({q.question_id for q in all_questions})
    LOG.info(
        "Pythia loader selected %d questions: %s",
        len(selected_ids),
        selected_ids,
    )

    LOG.info(
        "Pythia question loader: %d HS-driven questions (latest per triple), %d legacy fallback questions (ACO excluded).",
        len(hs_questions),
        len(legacy_questions),
    )

    if not all_questions:
        LOG.warning(
            "Pythia question loader returned an empty set. Check HS runs, iso3 filter, and the questions table."
        )

    return all_questions


def _load_research_json(run_id: str, question_id: str) -> Optional[Dict[str, Any]]:
    con = connect(read_only=True)
    try:
        row = con.execute(
            """
            SELECT research_json
            FROM question_research
            WHERE run_id = ? AND question_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            [run_id, question_id],
        ).fetchone()
        if not row:
            return None
        return json.loads(row[0])
    finally:
        con.close()


def _load_question_evidence_pack(run_id: str, question_id: str) -> Optional[Dict[str, Any]]:
    con = connect(read_only=True)
    try:
        row = con.execute(
            """
            SELECT question_evidence_json
            FROM question_research
            WHERE run_id = ? AND question_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            [run_id, question_id],
        ).fetchone()
        if not row or not row[0]:
            return None
        return json.loads(row[0])
    finally:
        con.close()


def _persist_question_evidence_pack(
    run_id: str,
    question_id: str,
    iso3: str,
    hazard_code: str,
    metric: str,
    question_evidence_pack: Dict[str, Any],
) -> None:
    con = connect(read_only=False)
    try:
        ensure_schema(con)
        con.execute(
            """
            INSERT INTO question_research
              (run_id, question_id, iso3, hazard_code, metric, research_json, hs_evidence_json, question_evidence_json, merged_evidence_json, is_test)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                run_id,
                question_id,
                iso3,
                hazard_code,
                metric,
                _json_dumps_for_db({"note": "retriever_only"}),
                _json_dumps_for_db({}),
                _json_dumps_for_db(question_evidence_pack or {}),
                _json_dumps_for_db(question_evidence_pack or {}),
                _IS_TEST,
            ],
        )
    finally:
        con.close()

def _load_hs_country_evidence_pack(hs_run_id: str, iso3: str) -> Optional[Dict[str, Any]]:
    """Load HS country evidence pack (markdown + sources) from DuckDB."""

    iso3_up = (iso3 or "").upper()
    if not hs_run_id or not iso3_up:
        return None

    con = connect(read_only=False)
    try:
        ensure_schema(con)
        row = con.execute(
            """
            SELECT report_markdown, sources_json, grounded, grounding_debug_json, structural_context, recent_signals_json
            FROM hs_country_reports
            WHERE hs_run_id = ? AND iso3 = ?
            LIMIT 1
            """,
            [hs_run_id, iso3_up],
        ).fetchone()
    finally:
        con.close()

    if not row:
        return None

    markdown = row[0] or ""
    sources_raw = row[1] or "[]"
    grounded_val = row[2] if len(row) > 2 else False
    grounding_debug_raw = row[3] if len(row) > 3 else "{}"
    structural_context = row[4] if len(row) > 4 else ""
    recent_signals_raw = row[5] if len(row) > 5 else "[]"
    try:
        sources = json.loads(sources_raw)
    except Exception:
        sources = []
    try:
        grounding_debug = json.loads(grounding_debug_raw)
    except Exception:
        grounding_debug = {}
    try:
        recent_signals = json.loads(recent_signals_raw)
    except Exception:
        recent_signals = []

    return {
        "markdown": markdown,
        "sources": sources if isinstance(sources, list) else [],
        "structural_context": structural_context or "",
        "recent_signals": recent_signals if isinstance(recent_signals, list) else [],
        "grounded": bool(grounded_val) or bool(sources),
        "debug": grounding_debug if isinstance(grounding_debug, dict) else {},
    }


def _truncate_tail_pack_signals(signals: list[str], max_bullets: int) -> list[str]:
    buckets = {
        "TRIGGER": [],
        "DAMPENER": [],
        "BASELINE": [],
        "OTHER": [],
    }
    for item in signals:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text:
            continue
        upper = text.upper()
        if upper.startswith("TRIGGER"):
            buckets["TRIGGER"].append(text)
        elif upper.startswith("DAMPENER"):
            buckets["DAMPENER"].append(text)
        elif upper.startswith("BASELINE"):
            buckets["BASELINE"].append(text)
        else:
            buckets["OTHER"].append(text)

    ordered: list[str] = []
    for key in ("TRIGGER", "DAMPENER", "BASELINE", "OTHER"):
        ordered.extend(buckets[key])

    truncated = ordered[: max(0, max_bullets)]
    LOG.debug(
        "Tail pack signals truncated: in=%d out=%d trigger=%d dampener=%d baseline=%d other=%d",
        len(signals),
        len(truncated),
        len(buckets["TRIGGER"]),
        len(buckets["DAMPENER"]),
        len(buckets["BASELINE"]),
        len(buckets["OTHER"]),
    )
    return truncated


def _load_hs_hazard_tail_pack(
    hs_run_id: str,
    iso3: str,
    hazard_code: str,
    max_signals: int | None = None,
) -> Optional[Dict[str, Any]]:
    iso3_up = (iso3 or "").upper()
    hazard_up = (hazard_code or "").upper()
    if not hs_run_id or not iso3_up or not hazard_up:
        return None

    con = connect(read_only=True)
    try:
        try:
            table_info = con.execute("PRAGMA table_info('hs_hazard_tail_packs')").fetchall()
        except Exception:
            LOG.debug("HS hazard tail pack table missing for %s/%s", iso3_up, hazard_up)
            return None
        if not table_info:
            return None
        row = con.execute(
            """
            SELECT report_markdown, sources_json, grounded, grounding_debug_json, structural_context,
                   recent_signals_json, rc_level, rc_score, rc_direction, rc_window, query, created_at
            FROM hs_hazard_tail_packs
            WHERE hs_run_id = ? AND upper(iso3) = upper(?) AND upper(hazard_code) = upper(?)
            ORDER BY created_at DESC NULLS LAST
            LIMIT 1
            """,
            [hs_run_id, iso3_up, hazard_up],
        ).fetchone()
    finally:
        con.close()

    if not row:
        return None

    sources_raw = row[1] or "[]"
    grounded_val = row[2] if len(row) > 2 else False
    grounding_debug_raw = row[3] if len(row) > 3 else "{}"
    structural_context = row[4] if len(row) > 4 else ""
    recent_signals_raw = row[5] if len(row) > 5 else "[]"
    rc_level = row[6] if len(row) > 6 else None
    rc_score = row[7] if len(row) > 7 else None
    rc_direction = row[8] if len(row) > 8 else None
    rc_window = row[9] if len(row) > 9 else None
    query = row[10] if len(row) > 10 else ""
    created_at = row[11] if len(row) > 11 else None

    try:
        sources = json.loads(sources_raw)
    except Exception:
        sources = []
    try:
        grounding_debug = json.loads(grounding_debug_raw)
    except Exception:
        grounding_debug = {}
    try:
        recent_signals = json.loads(recent_signals_raw)
    except Exception:
        recent_signals = []

    if max_signals is not None and isinstance(recent_signals, list):
        recent_signals = _truncate_tail_pack_signals(recent_signals, max_signals)

    return {
        "query": query or "",
        "report_markdown": row[0] or "",
        "sources": sources if isinstance(sources, list) else [],
        "structural_context": structural_context or "",
        "recent_signals": recent_signals if isinstance(recent_signals, list) else [],
        "grounded": bool(grounded_val) or bool(sources),
        "debug": {
            "rc_level": rc_level,
            "rc_score": rc_score,
            "rc_direction": rc_direction,
            "rc_window": rc_window,
            "created_at": str(created_at) if created_at is not None else None,
            "grounding_debug": grounding_debug if isinstance(grounding_debug, dict) else {},
            "truncated_to": max_signals if max_signals is not None else None,
        },
    }


def _load_structured_data(
    iso3: str,
    hazard_code: str,
    hs_run_id: str | None = None,
    rc_level: int | None = None,
) -> Dict[str, Any]:
    """Load all structured connector data for SPD prompt injection.

    Returns a dict with keys matching what ``build_spd_prompt_v2()``
    expects in its ``structured_data`` parameter. Each source is loaded
    independently; failures are silently skipped.
    """
    sd: Dict[str, Any] = {}

    try:
        from horizon_scanner.reliefweb import load_reliefweb_reports
        rw = load_reliefweb_reports(iso3)
        if rw:
            sd["reliefweb_reports"] = rw
    except Exception:
        pass

    if hazard_code in ("ACE", "DI"):
        try:
            from pythia.acled_political import load_acled_political_events
            pol = load_acled_political_events(iso3)
            if pol:
                sd["acled_political_events"] = pol
        except Exception:
            pass

    try:
        from pythia.food_security import load_food_security
        food_sec = load_food_security(iso3)
        if food_sec:
            sd["fewsnet_food_security"] = food_sec
    except Exception:
        pass

    try:
        from pythia.acaps import load_inform_severity
        inform = load_inform_severity(iso3)
        if inform:
            sd["inform_severity"] = inform
    except Exception:
        pass

    try:
        from pythia.acaps import load_risk_radar
        risks = load_risk_radar(iso3)
        if risks:
            sd["acaps_risk_radar"] = risks
    except Exception:
        pass

    try:
        from pythia.acaps import load_daily_monitoring
        monitoring = load_daily_monitoring(iso3)
        if monitoring:
            sd["acaps_monitoring"] = monitoring
    except Exception:
        pass

    # Conflict forecasts (ACE only)
    if hazard_code.upper() == "ACE":
        try:
            from horizon_scanner.conflict_forecasts import load_conflict_forecasts, format_conflict_forecasts_for_research
            forecasts = load_conflict_forecasts(iso3)
            if forecasts:
                sd["conflict_forecasts"] = format_conflict_forecasts_for_research(forecasts)
        except Exception:
            pass

    # GDELT media conflict indicators (ACE only)
    if hazard_code.upper() == "ACE":
        try:
            from pythia.gdelt import format_gdelt_for_prompt
            gdelt_text = format_gdelt_for_prompt(iso3)
            if gdelt_text:
                sd["gdelt_conflict_indicators"] = gdelt_text
        except Exception:
            pass

    # ICG CrisisWatch (ACE only)
    if hazard_code.upper() == "ACE":
        try:
            from horizon_scanner.crisiswatch import format_crisiswatch_for_prompt
            cw_text = format_crisiswatch_for_prompt(iso3)
            if cw_text:
                sd["crisiswatch"] = cw_text
        except Exception:
            pass

    # HDX Signals (all hazards)
    try:
        from horizon_scanner.hdx_signals import format_hdx_signals_for_prompt
        hdx_text = format_hdx_signals_for_prompt(iso3, hazard_code)
        if hdx_text:
            sd["hdx_signals"] = hdx_text
    except Exception:
        pass

    # Seasonal TC forecasts (TC only)
    if hazard_code.upper() == "TC":
        try:
            from horizon_scanner.seasonal_tc import get_seasonal_tc_context_for_country
            stc = get_seasonal_tc_context_for_country(iso3)
            if stc:
                sd["seasonal_tc_context"] = stc
        except Exception:
            pass

    # ENSO context (all climate hazards)
    if hazard_code.upper() in {"TC", "FL", "DR", "HW"}:
        try:
            from horizon_scanner.enso import get_enso_prompt_context
            enso_ctx = get_enso_prompt_context()
            if enso_ctx:
                sd["enso_context"] = enso_ctx
        except Exception:
            pass

    # GDACS event history for natural hazard PA questions
    if hazard_code.upper() in ("FL", "DR", "TC"):
        try:
            gdacs = _build_gdacs_event_history(iso3, hazard_code)
            if gdacs:
                sd["gdacs_event_history"] = gdacs
        except Exception:
            pass

    # Adversarial check (RC L1+, matching the generation gate in
    # horizon_scanner/adversarial_check.py) — load from DB if available
    # Never for an excluded hazard (ACE since Dec 2026): a check stored by an
    # earlier run must not reach the prompt either.
    try:
        from pythia.adversarial_check import adversarial_applies as _adv_applies

        _adv_ok = _adv_applies(hazard_code)
    except Exception:  # noqa: BLE001
        _adv_ok = True
    if (rc_level is not None and rc_level >= 1) and hs_run_id and _adv_ok:
        try:
            con = connect(read_only=True)
            try:
                row = con.execute(
                    """
                    SELECT payload_json
                    FROM hs_adversarial_checks
                    WHERE hs_run_id = ? AND upper(iso3) = upper(?) AND upper(hazard_code) = upper(?)
                    ORDER BY created_at DESC NULLS LAST
                    LIMIT 1
                    """,
                    [hs_run_id, iso3.upper(), hazard_code.upper()],
                ).fetchone()
            finally:
                con.close()
            if row and row[0]:
                adv = json.loads(row[0])
                if adv:
                    sd["adversarial_check"] = adv
        except Exception:
            pass

    # Load RC/triage grounding evidence if available
    if hs_run_id:
        try:
            tail_pack = _load_hs_hazard_tail_pack(hs_run_id, iso3, hazard_code)
            if tail_pack:
                sd["hazard_grounding"] = tail_pack
        except Exception:
            pass

    return sd


def _build_question_evidence_query(question_row: duckdb.Row, wording: str) -> str:
    iso3 = (question_row.get("iso3") or "").upper()
    hazard = (question_row.get("hazard_code") or "").upper()
    metric = (question_row.get("metric") or "").upper()

    hazard_label = HZ_QUERY_MAP.get(hazard, hazard)
    window_start = question_row.get("window_start_date") or ""
    window_end = question_row.get("window_end_date") or ""

    timeframe = ""
    if window_start:
        timeframe = f" starting {str(window_start)[:7]}"
    elif window_end:
        timeframe = f" through {window_end}"

    country = _country_label(iso3)
    return (
        f"{country} {hazard_label} {metric} outlook{timeframe} — gather recent signals (last 120 days) "
        "and concise structural drivers (max 8 lines). "
        f"Question focus: {wording or ''}"
    )


def _build_question_evidence_queries(
    question_row: duckdb.Row, wording: str, hs_entry: dict[str, Any]
) -> list[str]:
    base_query = _build_question_evidence_query(question_row, wording)
    tier = str(hs_entry.get("tier") or "").lower()
    if tier != "priority":
        return [base_query]

    iso3 = (question_row.get("iso3") or "").upper()
    hazard = (question_row.get("hazard_code") or "").upper()
    metric = (question_row.get("metric") or "").upper()
    hazard_label = HZ_QUERY_MAP.get(hazard, hazard)
    window_start = question_row.get("window_start_date") or ""
    window_end = question_row.get("window_end_date") or ""

    timeframe = ""
    if window_start:
        timeframe = f" starting {str(window_start)[:7]}"
    elif window_end:
        timeframe = f" through {window_end}"

    country = _country_label(iso3)
    targeted_query = (
        f"{country} {hazard_label} {metric} hazard-specific outlook{timeframe} — "
        "focus on targeted drivers, regime shifts, and near-term signals."
    )
    return [base_query, targeted_query]


def _retriever_enabled() -> bool:
    return os.getenv("PYTHIA_RETRIEVER_ENABLED", "0") == "1"


def _retriever_model_id() -> str | None:
    model_id = (os.getenv("PYTHIA_RETRIEVER_MODEL_ID") or "").strip()
    return model_id or None


def _country_label(iso3: str | None) -> str:
    iso3_val = (iso3 or "").strip().upper()
    if not iso3_val:
        return ""
    name = _load_country_names().get(iso3_val)
    if name:
        return f"{name} ({iso3_val})"
    return f"Unknown Country ({iso3_val})"


def _merge_question_evidence_packs(
    packs: list[dict[str, Any]],
    queries: list[str],
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for pack in packs:
        merged = merge_evidence_packs(merged, pack, max_sources=10, max_signals=12)

    recency_days = None
    for pack in packs:
        if pack.get("recency_days"):
            recency_days = pack.get("recency_days")
            break

    error_obj = None
    for pack in packs:
        if pack.get("error"):
            error_obj = pack.get("error")
            break

    merged_pack = {
        "query": " | ".join(queries),
        "recency_days": recency_days or 120,
        "structural_context": merged.get("structural_context", ""),
        "recent_signals": merged.get("recent_signals", []),
        "sources": merged.get("sources", []),
        "unverified_sources": merged.get("unverified_sources", []),
        "grounded": merged.get("grounded", False),
        "debug": {"retriever_queries": queries, "retriever_enabled": _retriever_enabled()},
    }
    if error_obj:
        merged_pack["error"] = error_obj
    return merged_pack


def _build_spd_web_search_query(
    *,
    iso3: str | None,
    hazard_code: str | None,
    metric: str | None,
    anchor_month: str | None,
    wording: str | None,
) -> str:
    iso3_val = (iso3 or "").upper()
    hazard = (hazard_code or "").upper()
    metric_val = (metric or "").upper()
    hazard_label = HZ_QUERY_MAP.get(hazard, hazard)
    timeframe = f" starting {anchor_month}" if anchor_month else ""
    wording_val = wording or ""
    country = _country_label(iso3_val)
    return (
        f"{country} {hazard_label} {metric_val} outlook{timeframe} — gather recent signals (last 120 days) "
        "and concise structural drivers (max 8 lines). "
        f"Question focus: {wording_val}"
    )


def _sanitize_sources(sources: Any) -> list[str]:
    """Return a deduped, order-stable list of real URLs."""

    clean: list[str] = []
    if not sources:
        return clean

    placeholders = {"...", "url", "url1", "url2", "url3"}
    for src in sources:
        if isinstance(src, dict):
            url = src.get("url") or ""
        else:
            url = src
        url = str(url or "").strip()
        if not url or url in placeholders:
            continue
        if not (url.startswith("http://") or url.startswith("https://")):
            continue
        parsed = urlparse(url)
        host = (parsed.netloc or "").lower()
        if not host:
            continue
        if any(bad in host for bad in ("example.com", "example.org", "localhost", "placeholder")):
            continue
        if host in {"127.0.0.1", "0.0.0.0"}:
            continue
        if url not in clean:
            clean.append(url)
    return clean


def _render_verified_sources_block(sources: list[dict[str, Any]] | None, max_sources: int) -> str:
    if not sources:
        return ""
    lines = ["", "VERIFIED SOURCES (web_search_call.action.sources):"]
    count = 0
    for src in sources:
        if count >= max_sources:
            break
        if not isinstance(src, dict):
            continue
        url = str(src.get("url") or src.get("uri") or "").strip()
        if not url:
            continue
        title = str(src.get("title") or url).strip()
        lines.append(f"- {title} — {url}")
        count += 1
    if count == 0:
        return ""
    return "\n".join(lines)


def _normalize_and_enforce_grounding(research_json: Dict[str, Any], merged_pack: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize groundedness: only verified retrieval sources can set grounded=true."""

    research = dict(research_json or {})
    merged = merged_pack or {}

    verified_urls = _sanitize_sources([s.get("url") if isinstance(s, dict) else s for s in (merged.get("sources") or [])])
    pack_unverified = _sanitize_sources(
        [s.get("url") if isinstance(s, dict) else s for s in (merged.get("unverified_sources") or [])]
    )
    model_urls = _sanitize_sources(research.get("sources") or [])
    model_unverified = _sanitize_sources(research.get("unverified_sources") or [])

    unverified_urls: list[str] = []
    for url in pack_unverified + model_urls + model_unverified:
        if url in verified_urls or url in unverified_urls:
            continue
        unverified_urls.append(url)
        if len(unverified_urls) >= 24:
            break

    combined_sources: list[str] = []
    for url in verified_urls + unverified_urls:
        if url not in combined_sources:
            combined_sources.append(url)
        if len(combined_sources) >= 24:
            break

    research["verified_sources"] = verified_urls
    research["unverified_sources"] = unverified_urls
    research["sources"] = combined_sources
    research["grounded"] = bool(verified_urls)
    research["_grounding_enforced"] = True
    research["_grounding_verified_sources_count"] = len(verified_urls)
    research["_grounding_sources_count"] = len(combined_sources)
    return research


def _question_needs_spd(run_id: str, question_row: duckdb.Row) -> bool:
    iso3 = (question_row.get("iso3") or "").upper()
    hazard_code = (question_row.get("hazard_code") or "").upper()
    hs_run_id = question_row.get("hs_run_id") or run_id
    triage = load_hs_triage_entry(hs_run_id, iso3, hazard_code)
    if not triage:
        return True
    if triage.get("need_full_spd", False):
        return True
    # A question a rule asked for sits on a hazard triage turned down; without
    # this the forecaster would skip it and leave no trace.
    return rule_selection(hs_run_id, question_row.get("question_id") or "") is not None


def _should_run_research(run_id: str, question_row: duckdb.Row) -> bool:
    return _question_needs_spd(run_id, question_row)



async def _call_spd_model(
    prompt: str,
    *,
    run_id: str | None = None,
    question_id: str | None = None,
    iso3: str | None = None,
    hazard_code: str | None = None,
    metric: str | None = None,
    anchor_month: str | None = None,
    wording: str | None = None,
) -> tuple[str, Dict[str, Any], Optional[str], ModelSpec]:
    """Async wrapper for the SPD LLM call for v2 pipeline."""

    ms_default: ModelSpec | None = None
    for candidate in SPD_ENSEMBLE:
        if getattr(candidate, "active", False):
            ms_default = candidate
            break
        if ms_default is None:
            ms_default = candidate

    ms = (
        ModelSpec(**ms_default.__dict__)
        if ms_default is not None
        else ModelSpec(name=GEMINI_MODEL_ID, provider="google", model_id=GEMINI_MODEL_ID, active=True, purpose="spd_v2")
    )
    return await _call_spd_model_for_spec(
        ms,
        prompt,
        run_id=run_id,
        question_id=question_id,
        iso3=iso3,
        hazard_code=hazard_code,
        metric=metric,
        anchor_month=anchor_month,
        wording=wording,
    )


# ---------------------------------------------------------------------------
# Prompt-cache warm gate
# ---------------------------------------------------------------------------
#
# Provider prompt caches (OpenAI automatic caching, Anthropic cache_control,
# Gemini implicit caching) can only be READ once the first request carrying
# a prefix has been processed. The synchronous SPD path fires every member
# call of a question at once and works through questions six at a time, so
# when a whole family falls back to sync — the 2026-09-01 run, where all 210
# OpenAI requests did after their batches failed validation — every call in
# a (model, prefix) group is in flight before the first one returns, and the
# cache is never warm for any of them: 0 cached tokens across 210 calls that
# qualified on prefix length alone.
#
# The gate lets the FIRST call per (loop, provider, model, cache key) run
# alone; every later caller waits for it to finish, then proceeds without
# further serialisation. The cost is at most one call's latency per group
# per run; the benefit is that the shared prefix is cached for everything
# that follows. Keyed by event loop because asyncio primitives are bound to
# the loop that created them and the v2 pipeline runs one loop per batch.

#
# Held per LOOP OBJECT, weakly: the key carries a loop token so a reused
# address cannot alias, but a plain module dict kept every closed loop's
# Lock and warmed set for the life of the process (found 2026-10-08).
_CACHE_WARM_GATES: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[tuple, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)
_CACHE_WARMED: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, set[tuple]]" = (
    weakref.WeakKeyDictionary()
)


def _reset_cache_warm_gates() -> None:
    _CACHE_WARM_GATES.clear()
    _CACHE_WARMED.clear()


def _warm_state(loop: asyncio.AbstractEventLoop) -> tuple[dict, set]:
    gates = _CACHE_WARM_GATES.get(loop)
    if gates is None:
        gates = _CACHE_WARM_GATES[loop] = {}
    warmed = _CACHE_WARMED.get(loop)
    if warmed is None:
        warmed = _CACHE_WARMED[loop] = set()
    return gates, warmed


class _prompt_cache_warm_gate:
    """``async with _prompt_cache_warm_gate(key):`` — first caller alone, then all."""

    def __init__(self, key: tuple | None) -> None:
        self._key = key
        self._held: asyncio.Lock | None = None
        self._warmed: set[tuple] = set()

    async def __aenter__(self) -> None:
        key = self._key
        if key is None:
            return
        gates, warmed = _warm_state(asyncio.get_running_loop())
        self._warmed = warmed
        if key in warmed:
            return
        lock = gates.setdefault(key, asyncio.Lock())
        await lock.acquire()
        if key in warmed:
            # Warmed while we waited: release and run concurrently.
            lock.release()
            return
        self._held = lock

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._held is not None:
            self._warmed.add(self._key)
            self._held.release()
            self._held = None


def _cache_warm_key(ms: "ModelSpec", prompt_cache_key: str | None) -> tuple | None:
    """The warm-gate key for one call, or None when caching is off for it."""

    if not prompt_cache_key:
        return None
    try:
        from .providers import _prompt_cache_enabled  # noqa: PLC0415
        if not _prompt_cache_enabled():
            return None
    except Exception:  # noqa: BLE001
        return None
    try:
        # A per-loop token, never id(loop): a later loop at a reused address
        # would otherwise find this loop's Lock (bound to a closed loop) or
        # read its prefix as already warmed.
        from .providers import loop_token  # noqa: PLC0415
        loop_id = loop_token(asyncio.get_running_loop())
    except RuntimeError:
        return None
    return (loop_id, str(ms.provider or "").lower(), str(ms.model_id or ""), prompt_cache_key)


async def _call_spd_model_for_spec(
    ms: ModelSpec,
    prompt: str,
    **kwargs,
) -> tuple[str, Dict[str, Any], Optional[str], ModelSpec]:
    """One ensemble member's call, with that member's own calibration note.

    The shared prompt is built once for every member. The per-model advice
    ``generate_calibration_advice`` writes is appended here, to this member's
    tail only, BEFORE the batch intercept so a batch body and a sync body
    carry the same text; the cached prefix is untouched. Whenever a note was
    added the true sent prompt is stashed as ``sent_prompt_text`` so the
    ``llm_calls`` row records it — a batch replay whose stored prompt equals
    the advised one would otherwise log the base prompt without it.
    """
    from pythia.forecast_names import lane_parts as _lane_parts

    # A prompt lane gets its member's own note, so lane and member differ
    # only by the variant prompt.
    _advice_name = getattr(ms, "name", "") or ""
    _lp = _lane_parts(_advice_name)
    if _lp:
        _advice_name = _lp[0]
    member_note = render_member_calibration_advice(
        load_member_calibration_advice(
            kwargs.get("hazard_code") or "",
            kwargs.get("metric") or "",
            _advice_name,
            question_id=kwargs.get("question_id"),
        )
    )
    arm = advice_arm(kwargs.get("question_id"))
    if arm == "advice" and not member_note:
        # In the advice arm but with no member note: treated only if the
        # shared advice exists for the group (Oct 2026, the honest arm).
        arm = effective_advice_arm(
            kwargs.get("question_id"), kwargs.get("hazard_code") or "", kwargs.get("metric") or "",
        )
    if not member_note:
        text, usage, error, ms_out = await _call_spd_model_for_spec_inner(ms, prompt, **kwargs)
        if arm and isinstance(usage, dict):
            usage = dict(usage)
            usage["advice_arm"] = arm
        return text, usage, error, ms_out
    advised = prompt + member_note
    text, usage, error, ms_out = await _call_spd_model_for_spec_inner(ms, advised, **kwargs)
    if isinstance(usage, dict) and not usage.get("sent_prompt_text"):
        usage = dict(usage)
        usage["sent_prompt_text"] = advised
    if arm and isinstance(usage, dict):
        usage = dict(usage)
        usage["advice_arm"] = arm
    return text, usage, error, ms_out


async def _call_spd_model_for_spec_inner(
    ms: ModelSpec,
    prompt: str,
    *,
    run_id: str | None = None,
    question_id: str | None = None,
    iso3: str | None = None,
    hazard_code: str | None = None,
    metric: str | None = None,
    anchor_month: str | None = None,
    wording: str | None = None,
    batch_family: str | None = None,
    cache_prefix: str | None = None,
    prompt_cache_key: str | None = None,
    **_kwargs,
) -> tuple[str, Dict[str, Any], Optional[str], ModelSpec]:
    """Async wrapper for the SPD LLM call for a given model spec with self-search support.

    ``cache_prefix`` is the V3 static prompt prefix (from
    ``build_spd_prompt_v2(return_parts=True)``): when the prompt still starts
    with it at call time, it is sent as an Anthropic ``cache_control``
    breakpoint segment. ``prompt_cache_key`` is the OpenAI cache-routing
    hint. Both are inert unless PYTHIA_PROMPT_CACHE_ENABLED=1 (checked in
    the body builders).
    """

    if ms.purpose != "spd_v2":
        # Stamp the purpose WITHOUT dropping the per-model params. This used to
        # rebuild the spec field-by-field and silently omit temperature/thinking,
        # so every `thinking:`/`temperature:` in config.yaml's ensemble block was
        # discarded before the provider call — config-derived specs always carry
        # purpose=None, so the branch fires for all of them. Google members were
        # masked by the PYTHIA_GOOGLE_SPD_THINKING_LEVEL_* env fallback; the
        # OpenAI members simply ran at the provider default effort.
        ms = replace(ms, purpose="spd_v2")

    # Batch phases: enqueue (submit) or replay (collect) instead of calling.
    # A None return falls through to the normal sync call — in collect phase
    # that IS the per-item fallback for missing/errored batch results.
    if batch_family:
        batch_short = _try_batch_phase(
            ms,
            prompt,
            batch_family=batch_family,
            question_id=question_id,
            iso3=iso3,
            hazard_code=hazard_code,
            metric=metric,
            anchor_month=anchor_month,
            run_id=run_id,
            cache_prefix=cache_prefix,
            prompt_cache_key=prompt_cache_key,
        )
        if batch_short is not None:
            return batch_short
        if _batch_collect_active() and is_provider_disabled_for_run(ms.provider, run_id):
            # A replay miss that would fall to sync against a provider in
            # cooldown: the breaker applies HERE, to the sync call, never to
            # the replay above (which is why the members list no longer
            # pre-filters on it in the collect phase).
            return "", {"skipped": "provider_disabled"}, "provider disabled (cooldown)", ms

    prompt_with_evidence = prompt
    if (
        model_self_search_enabled()
        and os.getenv("PYTHIA_SPD_WEB_SEARCH_ENABLED", "0") == "1"
        and ms.provider in {"openai", "anthropic"}
    ):
        query = _build_spd_web_search_query(
            iso3=iso3,
            hazard_code=hazard_code,
            metric=metric,
            anchor_month=anchor_month,
            wording=wording,
        )
        try:
            recency_days = int(os.getenv("PYTHIA_WEB_RESEARCH_RECENCY_DAYS", "120"))
        except Exception:
            recency_days = 120
        include_structural = os.getenv("PYTHIA_WEB_RESEARCH_INCLUDE_STRUCTURAL", "1") != "0"
        try:
            timeout_sec = int(os.getenv("PYTHIA_WEB_RESEARCH_TIMEOUT_SEC", "60"))
        except Exception:
            timeout_sec = 60
        try:
            max_results = int(os.getenv("PYTHIA_WEB_RESEARCH_MAX_RESULTS", "10"))
        except Exception:
            max_results = 10
        _, max_sources = self_search_limits()
        pack: dict[str, Any] | None = None
        error_text = None
        try:
            if ms.provider == "openai":
                from pythia.web_research.backends import openai_web_search

                pack = openai_web_search.fetch_via_openai_web_search(
                    query,
                    recency_days=recency_days,
                    include_structural=include_structural,
                    timeout_sec=timeout_sec,
                    max_results=max_results,
                ).to_dict()
            elif ms.provider == "anthropic":
                from pythia.web_research.backends import claude_web_search

                pack = claude_web_search.fetch_via_claude_web_search(
                    query,
                    recency_days=recency_days,
                    include_structural=include_structural,
                    timeout_sec=timeout_sec,
                    max_results=max_results,
                ).to_dict()
        except Exception as exc:  # noqa: BLE001
            error_text = f"forecast_web_research_error: {exc}"
            pack = {
                "query": query,
                "recency_days": recency_days,
                "grounded": False,
                "sources": [],
                "structural_context": "",
                "recent_signals": [],
                "error": {"type": "exception", "message": error_text},
            }

        if pack:
            trimmed_pack = trim_sources(pack, max_sources)
            prompt_with_evidence = append_evidence_to_prompt(prompt, trimmed_pack)
            verified_block = _render_verified_sources_block(
                trimmed_pack.get("sources") if isinstance(trimmed_pack, dict) else None,
                max_sources=min(3, max_sources),
            )
            if verified_block:
                prompt_with_evidence = f"{prompt_with_evidence}\n{verified_block}"
            usage = (pack.get("debug") or {}).get("usage") or {}
            error_obj = pack.get("error") or {}
            if not error_text:
                error_text = error_obj.get("message") if isinstance(error_obj, dict) else None
            if isinstance(error_obj, dict) and error_obj.get("code"):
                code_text = f"error_code={error_obj.get('code')}"
                if error_text:
                    error_text = f"{error_text} ({code_text})"
                else:
                    error_text = code_text
            await log_forecaster_llm_call(
                run_id=run_id or "forecast",
                question_id=question_id or "unknown",
                iso3=iso3,
                hazard_code=hazard_code,
                metric=metric,
                model_spec=ms,
                prompt_text=query,
                response_text=json.dumps(trimmed_pack, ensure_ascii=False),
                usage=usage,
                error_text=error_text,
                phase="forecast_web_research",
                call_type="forecast_web_research",
            )
    if (
        model_self_search_enabled()
        and os.getenv("PYTHIA_SPD_GOOGLE_WEB_SEARCH_ENABLED", "0") == "1"
        and ms.provider == "google"
    ):
        query = _build_spd_web_search_query(
            iso3=iso3,
            hazard_code=hazard_code,
            metric=metric,
            anchor_month=anchor_month,
            wording=wording,
        )
        try:
            recency_days = int(os.getenv("PYTHIA_WEB_RESEARCH_RECENCY_DAYS", "120"))
        except Exception:
            recency_days = 120
        include_structural = os.getenv("PYTHIA_WEB_RESEARCH_INCLUDE_STRUCTURAL", "1") != "0"
        try:
            timeout_sec = int(os.getenv("PYTHIA_WEB_RESEARCH_TIMEOUT_SEC", "60"))
        except Exception:
            timeout_sec = 60
        try:
            max_results = int(os.getenv("PYTHIA_WEB_RESEARCH_MAX_RESULTS", "10"))
        except Exception:
            max_results = 10
        _, max_sources = self_search_limits()
        pack: dict[str, Any] | None = None
        error_text = None
        try:
            from pythia.web_research.backends import gemini_grounding

            model_override = (os.getenv("PYTHIA_SPD_GOOGLE_MODEL_ID") or "").strip()
            pack = gemini_grounding.fetch_via_gemini(
                query,
                recency_days=recency_days,
                include_structural=include_structural,
                timeout_sec=timeout_sec,
                max_results=max_results,
                model_id=model_override or None,
            ).to_dict()
        except Exception as exc:  # noqa: BLE001
            error_text = f"forecast_web_research_error: {exc}"
            pack = {
                "query": query,
                "recency_days": recency_days,
                "grounded": False,
                "sources": [],
                "structural_context": "",
                "recent_signals": [],
                "error": {"type": "exception", "message": error_text},
            }

        if pack:
            trimmed_pack = trim_sources(pack, max_sources)
            prompt_with_evidence = append_evidence_to_prompt(prompt_with_evidence, trimmed_pack)
            verified_block = _render_verified_sources_block(
                trimmed_pack.get("sources") if isinstance(trimmed_pack, dict) else None,
                max_sources=min(3, max_sources),
            )
            if verified_block:
                prompt_with_evidence = f"{prompt_with_evidence}\n{verified_block}"
            usage = (pack.get("debug") or {}).get("usage") or {}
            error_obj = pack.get("error") or {}
            if not error_text:
                error_text = error_obj.get("message") if isinstance(error_obj, dict) else None
            await log_forecaster_llm_call(
                run_id=run_id or "forecast",
                question_id=question_id or "unknown",
                iso3=iso3,
                hazard_code=hazard_code,
                metric=metric,
                model_spec=ms,
                prompt_text=query,
                response_text=json.dumps(trimmed_pack, ensure_ascii=False),
                usage=usage,
                error_text=error_text,
                phase="forecast_web_research",
                call_type="forecast_web_research",
            )

    # Segments are derived HERE, against the prompt actually being sent, so
    # tail appends (web/retriever evidence) can never break the invariant
    # that the segments join to the sent prompt.
    from forecaster.providers import cache_segments_from_prefix

    cache_segments = cache_segments_from_prefix(prompt_with_evidence, cache_prefix)

    start = time.time()
    try:
        async with _prompt_cache_warm_gate(_cache_warm_key(ms, prompt_cache_key)):
            text, usage, error = await call_chat_ms(
                ms,
                prompt_with_evidence,
                temperature=0.2,
                prompt_key="spd.v2",
                prompt_version="1.0.0",
                component="Forecaster",
                run_id=run_id,
                log_call=False,  # rich-logged via log_forecaster_llm_call (spd_v2)
                cache_segments=cache_segments,
                prompt_cache_key=prompt_cache_key,
            )
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = int((time.time() - start) * 1000)
        return "", {"elapsed_ms": elapsed_ms}, f"provider call error: {exc}", ms

    usage = dict(usage or {})
    usage.setdefault("elapsed_ms", int((time.time() - start) * 1000))
    if prompt_with_evidence != prompt:
        # The model's true input differs from the base prompt (appended web
        # evidence). Stash it so the spd_v2/binary_v2 llm_calls row records the
        # exact sent prompt — consumers MUST pop this key before serializing
        # usage into usage_json (see _call_spd_members_v2).
        usage["sent_prompt_text"] = prompt_with_evidence

    query = extract_self_search_query(text or "")
    max_calls, max_sources = self_search_limits()

    if not query:
        return text, usage, error, ms

    if not self_search_enabled() or max_calls <= 0:
        usage["self_search"] = {
            "attempted": False,
            "requested": True,
            "succeeded": False,
            "query": query,
            "reason": "self_search_disabled",
        }
        # The prompt no longer offers the NEED_WEB_EVIDENCE escape when
        # self-search is disabled, but a model may still emit it. Rather than
        # dropping the member (the old behavior), retry once with an explicit
        # no-evidence instruction so the forecast is recovered.
        retry_prompt = (
            f"{prompt_with_evidence}\n\n"
            "WEB EVIDENCE IS UNAVAILABLE THIS RUN. Do NOT output NEED_WEB_EVIDENCE. "
            "Produce the required forecast JSON now using only the evidence provided above."
        )
        try:
            retry_text, retry_usage, retry_error = await call_chat_ms(
                ms,
                retry_prompt,
                temperature=0.2,
                prompt_key="spd.v2",
                prompt_version="1.0.0",
                component="Forecaster",
                run_id=run_id,
                log_call=False,  # usage merged into the rich spd_v2 row
            )
        except Exception:
            return text, usage, error or "self_search_disabled", ms
        if retry_text and not extract_self_search_query(retry_text):
            merged_usage = combine_usage(usage, dict(retry_usage or {}))
            merged_usage["self_search"] = dict(usage["self_search"], retried_without_evidence=True)
            # The returned text came from the retry call, so the retry prompt
            # is the true sent prompt (overrides any earlier stash).
            merged_usage["sent_prompt_text"] = retry_prompt
            return retry_text, merged_usage, retry_error, ms
        return text, usage, error or "self_search_disabled", ms

    self_search_meta: dict[str, Any] = {
        "attempted": True,
        "requested": True,
        "query": query,
        "succeeded": False,
        "n_sources": 0,
    }

    evidence_pack: dict[str, Any] | None = None
    try:
        raw_pack = run_self_search(
            query,
            run_id=run_id,
            question_id=question_id,
            iso3=iso3,
            hazard_code=hazard_code,
            purpose="forecast_self_search",
        )
        evidence_pack = trim_sources(raw_pack or {}, max_sources)
        self_search_meta["succeeded"] = not evidence_pack.get("error")
        self_search_meta["n_sources"] = len(evidence_pack.get("sources") or [])
    except Exception as exc:  # noqa: BLE001
        evidence_pack = {"error": str(exc)}
        self_search_meta["succeeded"] = False
        self_search_meta["error"] = str(exc)

    usage["self_search"] = self_search_meta

    # Append to the prompt the FIRST call actually used — rebuilding from the
    # base `prompt` silently discarded the provider web-search evidence the
    # first call paid for.
    prompt_with_evidence = append_evidence_to_prompt(prompt_with_evidence, evidence_pack or {})

    try:
        text2, usage2, error2 = await call_chat_ms(
            ms,
            prompt_with_evidence,
            temperature=0.2,
            prompt_key="spd.v2.self_search",
            prompt_version="1.0.0",
            component="Forecaster",
            run_id=run_id,
            log_call=False,  # usage merged into the rich spd_v2 row
        )
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = int((time.time() - start) * 1000)
        self_search_meta["succeeded"] = False
        return text, usage, f"self_search_call_error: {exc}", ms

    usage2 = dict(usage2 or {})
    usage2.setdefault("elapsed_ms", int((time.time() - start) * 1000))
    usage2["self_search"] = self_search_meta

    combined_usage = combine_usage(usage, usage2)
    # text2 came from the prompt rebuilt with self-search evidence at line
    # ~2833; the first call's stash (if any) is stale for this return.
    if prompt_with_evidence != prompt:
        combined_usage["sent_prompt_text"] = prompt_with_evidence
    else:
        combined_usage.pop("sent_prompt_text", None)

    query_second = extract_self_search_query(text2 or "")
    if query_second:
        return text2, combined_usage, "self_search_second_request", ms

    return text2, combined_usage, error2, ms


async def _call_spd_members_v2(
    prompt: str,
    specs: list[ModelSpec],
    *,
    run_id: str | None = None,
    question_id: str | None = None,
    iso3: str | None = None,
    hazard_code: str | None = None,
    metric: str | None = None,
    anchor_month: str | None = None,
    wording: str | None = None,
    batch_family: str | None = None,
    cache_prefix: str | None = None,
    prompt_cache_key: str | None = None,
) -> tuple[
    list[dict[str, list[float]]],
    dict[str, object],
    list[dict[str, object]],
    dict[str, object],
]:
    """
    Call active SPD v2 members once and parse per-model SPDs.

    Returns:
      per_model_spds: list of {month: [probs]} dicts (may be empty per model)
      aggregated_usage: summed tokens/cost, max elapsed across models
      raw_calls: [{"model_spec", "text", "usage", "error"}]
      ensemble_meta: {"n_models_active", "n_models_called", "n_models_ok", "failed_providers", "partial_ensemble", "skipped_providers"}
    """

    specs_active = [ms for ms in specs if ms.active]
    # The provider breaker is a statement about SYNC calls. In the collect
    # phase a member's answer is usually already in llm_batch_requests, paid
    # for at batch price — skipping the provider here would orphan it and
    # write a partial ensemble. So collect consults the replay first and
    # applies the breaker only where a sync fallback would actually be made
    # (see _call_spd_model_for_spec).
    if _batch_collect_active():
        skipped_providers: list[str] = []
    else:
        skipped_providers = sorted(
            {ms.provider for ms in specs_active if is_provider_disabled_for_run(ms.provider, run_id)}
        )
    specs_used = [ms for ms in specs_active if ms.provider not in skipped_providers]
    ensemble_meta = {
        "n_models_active": len(specs_active),
        "n_models_called": len(specs_used),
        "n_models_ok": 0,
        "failed_providers": [],
        "partial_ensemble": bool(skipped_providers),
        "skipped_providers": skipped_providers,
    }

    if not specs_used:
        return [], {}, [], ensemble_meta

    tasks = [
        _call_spd_model_for_spec(
            ms,
            prompt,
            run_id=run_id,
            question_id=question_id,
            iso3=iso3,
            hazard_code=hazard_code,
            metric=metric,
            anchor_month=anchor_month,
            wording=wording,
            batch_family=batch_family,
            cache_prefix=cache_prefix,
            prompt_cache_key=prompt_cache_key,
        )
        for ms in specs_used
    ]
    call_results = await asyncio.gather(*tasks)

    per_model_spds: list[dict[str, list[float]]] = []
    raw_calls: list[dict[str, object]] = []

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_cost = 0.0
    max_elapsed_ms = 0

    model_success: list[tuple[str, bool]] = []

    for text, usage, error, ms_val in call_results:
        usage = usage or {}
        # The pop is load-bearing: the multi-KB sent prompt must never be
        # serialized into usage_json — it travels to the log sites via the
        # raw-call entry instead.
        sent_prompt = usage.pop("sent_prompt_text", None) if isinstance(usage, dict) else None
        # Placeholders — populated after JSON parsing below.
        reasoning_trace = None
        human_explanation = ""
        raw_call_entry: dict[str, object] = {
            "model_spec": ms_val,
            "text": text or "",
            "usage": usage,
            "error": error,
            "sent_prompt": sent_prompt,
            "reasoning_trace": None,
            "human_explanation": "",
        }
        raw_calls.append(raw_call_entry)

        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens_val = int(usage.get("total_tokens") or 0)
        cost_usd_val = float(usage.get("cost_usd") or 0.0)
        elapsed_ms_val = int(usage.get("elapsed_ms") or 0)

        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens
        total_tokens += total_tokens_val
        total_cost += cost_usd_val
        max_elapsed_ms = max(max_elapsed_ms, elapsed_ms_val)

        model_spd: dict[str, list[float]] = {}

        if error or not text or not str(text).strip():
            per_model_spds.append(model_spd)
            model_success.append((getattr(ms_val, "provider", ""), False))
            continue

        try:
            spd_obj = _safe_json_loads(text)
        except Exception as exc:  # noqa: BLE001
            # Never swallow this silently: the call succeeded and was billed,
            # so a discarded member is invisible in llm_calls (status='ok') and
            # only shows up as a quietly smaller ensemble. Before discarding,
            # try to keep the one block that becomes a forecast: on 2026-09-01
            # three members were lost to a broken prose field beside a valid
            # spds block.
            salvaged = _salvage_spds_object(str(text))
            if salvaged is not None:
                LOG.warning(
                    "SPD member response failed to parse for %s / %s: %s "
                    "(response %d chars) — salvaged the spds block; the "
                    "reasoning trace and explanation for this member are lost",
                    question_id,
                    getattr(ms_val, "model_id", "") or getattr(ms_val, "name", ""),
                    exc,
                    len(str(text)),
                )
                spd_obj = salvaged
                raw_call_entry["parse_mode"] = "salvaged"
            else:
                LOG.warning(
                    "SPD member response failed to parse for %s / %s: %s "
                    "(response %d chars, discarded)",
                    question_id,
                    getattr(ms_val, "model_id", "") or getattr(ms_val, "name", ""),
                    exc,
                    len(str(text)),
                )
                per_model_spds.append(model_spd)
                model_success.append((getattr(ms_val, "provider", ""), False))
                continue

        if not isinstance(spd_obj, dict):
            LOG.warning(
                "SPD member response parsed to %s (not an object) for %s / %s; discarded",
                type(spd_obj).__name__,
                question_id,
                getattr(ms_val, "model_id", "") or getattr(ms_val, "name", ""),
            )
            per_model_spds.append(model_spd)
            model_success.append((getattr(ms_val, "provider", ""), False))
            continue

        # Extract reasoning trace and human explanation from parsed JSON.
        reasoning_trace = spd_obj.get("reasoning_trace")
        try:
            from forecaster.trace_validation import normalise_rc_shift_in_trace

            reasoning_trace = normalise_rc_shift_in_trace(reasoning_trace)
            _rc_status = (reasoning_trace or {}).get("rc_shift_status") if isinstance(reasoning_trace, dict) else None
            if _rc_status and _rc_status != "ok":
                LOG.info(
                    "rc_shift %s for %s / %s (kept; the forecast stands)",
                    _rc_status,
                    question_id,
                    getattr(ms_val, "model_id", "") or getattr(ms_val, "name", ""),
                )
        except Exception:  # noqa: BLE001 — a trace field must never cost a forecast
            LOG.debug("rc_shift normalisation skipped", exc_info=True)
        human_explanation = spd_obj.get("human_explanation", "")
        raw_call_entry["reasoning_trace"] = reasoning_trace
        raw_call_entry["human_explanation"] = human_explanation

        spds = spd_obj.get("spds")
        if not isinstance(spds, dict):
            per_model_spds.append(model_spd)
            model_success.append((getattr(ms_val, "provider", ""), False))
            continue

        bucket_count = _n_buckets_for_metric(metric)
        for month, payload in spds.items():
            if not isinstance(payload, dict):
                continue
            probs = payload.get("probs")
            if not isinstance(probs, list):
                continue
            if len(probs) != bucket_count:
                # Wrong bucket count is a scheme mismatch; skip the month
                # instead of silently zero-padding/truncating (which would
                # bias the tail buckets).
                print(
                    f"[warn] spd member month {month} has {len(probs)} buckets, "
                    f"expected {bucket_count}; skipping month"
                )
                continue
            vec = sanitize_mcq_vector(list(probs), n_options=bucket_count)
            model_spd[str(month)] = vec

        per_model_spds.append(model_spd)
        model_success.append((getattr(ms_val, "provider", ""), bool(model_spd)))

    aggregated_usage: dict[str, object] = {
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens or (total_prompt_tokens + total_completion_tokens),
        "cost_usd": total_cost,
        "elapsed_ms": max_elapsed_ms,
    }

    failed_providers = sorted({provider for provider, ok in model_success if not ok and provider})
    n_models_ok = sum(1 for _, ok in model_success if ok)
    # A shadow member is called and scored but never votes, so its failure
    # is not a partial ensemble and its success does not fill one.
    shadow_flags = [is_shadow(ms) for ms in specs_used]
    n_voting_ok = sum(
        1 for (_, ok), sh in zip(model_success, shadow_flags) if ok and not sh
    )
    n_voting_active = sum(1 for ms in specs_active if not is_shadow(ms))
    ensemble_meta = {
        "n_models_active": len(specs_active),
        "n_models_called": len(specs_used),
        "n_models_ok": n_models_ok,
        "n_shadow_members": sum(1 for ms in specs_active if is_shadow(ms)),
        "failed_providers": failed_providers,
        "partial_ensemble": n_voting_ok < n_voting_active,
        "skipped_providers": skipped_providers,
    }

    return per_model_spds, aggregated_usage, raw_calls, ensemble_meta


async def _call_spd_members_v2_compat(
    prompt: str,
    specs: list[ModelSpec],
    *,
    run_id: str | None = None,
    question_id: str | None = None,
    iso3: str | None = None,
    hazard_code: str | None = None,
    metric: str | None = None,
    anchor_month: str | None = None,
    wording: str | None = None,
    batch_family: str | None = None,
    cache_prefix: str | None = None,
    prompt_cache_key: str | None = None,
) -> tuple[list[dict[str, list[float]]], dict[str, object], list[dict[str, object]], dict[str, object]]:
    """
    Compatibility wrapper to avoid passing unsupported kwargs to monkeypatched callables in tests.
    """

    fn = _call_spd_members_v2
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        # Non-introspectable test double — call with the legacy minimal args.
        # Only signature inspection is guarded: a broad except around the
        # awaited call itself would retry WITHOUT batch_family on any real
        # error inside the fan-out, silently un-batching every member
        # (full-price sync calls whose results the submit phase discards).
        return await fn(prompt, specs, run_id=run_id)
    kwargs: dict[str, object] = {}
    if "run_id" in sig.parameters:
        kwargs["run_id"] = run_id
    if "question_id" in sig.parameters:
        kwargs["question_id"] = question_id
    if "iso3" in sig.parameters:
        kwargs["iso3"] = iso3
    if "hazard_code" in sig.parameters:
        kwargs["hazard_code"] = hazard_code
    if "metric" in sig.parameters:
        kwargs["metric"] = metric
    if "anchor_month" in sig.parameters:
        kwargs["anchor_month"] = anchor_month
    if "wording" in sig.parameters:
        kwargs["wording"] = wording
    if "batch_family" in sig.parameters:
        kwargs["batch_family"] = batch_family
    if "cache_prefix" in sig.parameters:
        kwargs["cache_prefix"] = cache_prefix
    if "prompt_cache_key" in sig.parameters:
        kwargs["prompt_cache_key"] = prompt_cache_key
    return await fn(prompt, specs, **kwargs)


async def _call_spd_model_compat(
    prompt: str,
    *,
    run_id: str | None = None,
    question_id: str | None = None,
    iso3: str | None = None,
    hazard_code: str | None = None,
    metric: str | None = None,
    anchor_month: str | None = None,
    wording: str | None = None,
) -> tuple[str, dict[str, Any], Optional[str], ModelSpec]:
    """
    Compatibility wrapper to avoid passing unsupported kwargs to monkeypatched callables in tests.
    """

    fn = _call_spd_model
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        # Non-introspectable test double — legacy minimal call. Real errors
        # inside the call must propagate (see _call_spd_members_v2_compat).
        return await fn(prompt)
    kwargs: dict[str, object] = {}
    for key, value in {
        "run_id": run_id,
        "question_id": question_id,
        "iso3": iso3,
        "hazard_code": hazard_code,
        "metric": metric,
        "anchor_month": anchor_month,
        "wording": wording,
    }.items():
        if key in sig.parameters:
            kwargs[key] = value
    return await fn(prompt, **kwargs)



def _voting_members(
    per_model_spds: list[dict[str, list[float]]],
    specs: list[ModelSpec],
) -> tuple[list[dict[str, list[float]]], list[ModelSpec]]:
    """Drop shadow members before aggregation, keeping the lists aligned.

    A shadow member's forecast is written to ``forecasts_raw`` and scored, but
    it must not move ``ensemble_mean_v2`` or ``ensemble_bayesmc_v2``. A zero
    weight cannot do this: the BayesMC aggregator reads ``weight or 1.0``, so
    0.0 becomes 1.0. The member is removed from both lists instead.
    """
    if not any(is_shadow(ms) for ms in specs):
        return per_model_spds, specs
    if len(per_model_spds) != len(specs):
        LOG.warning(
            "shadow filter: %d member SPDs against %d specs; cannot tell which "
            "SPD belongs to the shadow member, so none is dropped",
            len(per_model_spds), len(specs),
        )
        return per_model_spds, specs
    kept = [(spd, ms) for spd, ms in zip(per_model_spds, specs) if not is_shadow(ms)]
    return [k[0] for k in kept], [k[1] for k in kept]


def _build_bayesmc_spd_obj(
    per_model_spds: list[dict[str, list[float]]],
    *,
    anchor_month: str | None,
    specs_used: list[ModelSpec],
    n_buckets: int,
    member_weights: Optional[Dict[str, float]] = None,
) -> tuple[dict[str, object], dict[str, Any]]:
    # Model names use the disambiguated 'Name (model_id)' key so calibration
    # weights resolve per member even when two specs share a display name.
    member_keys = [_member_weight_key(ms) for ms in specs_used]
    spd_by_month, diag = aggregate_spd_v2_bayesmc(
        per_model_spds,
        n_buckets=n_buckets,
        prior_alpha=0.1,
        weights_by_model=member_weights,
        model_names=member_keys,
    )
    if isinstance(diag, dict):
        diag["calibration_weights_applied"] = bool(member_weights)
        if member_weights:
            diag["calibration_weights"] = {
                k: round(v, 4) for k, v in member_weights.items()
            }

    if not isinstance(diag, dict):
        diag = {"status": "unknown"}

    if not spd_by_month:
        diag.setdefault("status", "no_evidence_all_months")
        return {}, diag

    keys = list(spd_by_month.keys())
    normalized: dict[str, list[float]] = {}

    if keys and all(_is_calendar_month_key(k) for k in keys):
        normalized = dict(spd_by_month)
    elif any(_parse_month_offset_key(k) is not None for k in keys):
        if not anchor_month:
            diag["status"] = "missing_anchor_month"
            return {}, diag
        offsets = {k: _parse_month_offset_key(k) for k in spd_by_month.keys()}
        parsed_offsets = [o for o in offsets.values() if o is not None]
        # Canonical SPD keys are 1-based ('month_1' = anchor month). Only
        # treat offsets as 0-based when a 0 key is actually present.
        offset_base = 0 if (parsed_offsets and min(parsed_offsets) == 0) else 1
        for k, vec in spd_by_month.items():
            offset = offsets.get(k)
            if offset is None:
                continue
            ym = _add_months(anchor_month, offset - offset_base)
            if ym:
                normalized[ym] = vec
        for k, vec in spd_by_month.items():
            if _is_calendar_month_key(k):
                normalized[str(k)] = vec
    else:
        diag["status"] = "unknown_month_labels"
        diag["sample_keys"] = sorted([str(k) for k in keys][:5])
        return {}, diag

    if anchor_month:
        expected_months = _expected_months(anchor_month, NUM_HORIZONS)
        missing_months = [m for m in expected_months if m not in normalized]
        if missing_months:
            diag["status"] = "insufficient_month_coverage"
            diag["missing_months"] = missing_months
            return {}, diag

    spd_obj: dict[str, object] = {"spds": {m: {"probs": vec} for m, vec in normalized.items()}}
    spd_obj["bayesmc_diag"] = diag

    return spd_obj, diag


async def _call_spd_bayesmc_v2(
    prompt: str,
    *,
    run_id: str,
    question_id: str,
    hs_run_id: str | None,
    anchor_month: str | None = None,
    specs: list[ModelSpec] | None = None,
    iso3: str | None = None,
    hazard_code: str | None = None,
    metric: str | None = None,
    wording: str | None = None,
    batch_family: str | None = None,
    cache_prefix: str | None = None,
    prompt_cache_key: str | None = None,
    recal_versions: tuple[Optional[str], Optional[str]] | None = None,
) -> tuple[
    dict[str, object],
    dict[str, object],
    list[dict[str, object]],
    dict[str, object],
    list[dict[str, list[float]]],
    list[ModelSpec],
]:
    """
    BayesMC-backed SPD v2 bridge.

    Returns:
      - spd_obj: {"spds": {month_key: {"probs": [...]}}}
      - aggregated_usage: aggregated usage across members
      - raw_calls: list of member call summaries (model_spec, text, usage, error)
      - ensemble_meta: {"n_models_active", "n_models_called", "n_models_ok", "failed_providers", "partial_ensemble", "skipped_providers"}

    BayesMC emits month_* labels; when provided, ``anchor_month`` (the FIRST
    forecast-window month) anchors those labels to YYYY-MM calendar months.
    """
    specs = specs or DEFAULT_ENSEMBLE
    specs_used = [ms for ms in specs if ms.active]

    if not specs_used:
        ensemble_meta: dict[str, object] = {
            "n_models_active": 0,
            "n_models_called": 0,
            "n_models_ok": 0,
            "failed_providers": [],
            "partial_ensemble": False,
            "skipped_providers": disabled_providers_for_run(run_id),
        }
        return {}, {}, [], ensemble_meta, [], []

    per_model_spds, aggregated_usage, raw_calls, ensemble_meta = await _call_spd_members_v2_compat(
        prompt,
        specs_used,
        run_id=run_id,
        question_id=question_id,
        iso3=iso3,
        hazard_code=hazard_code,
        metric=metric,
        anchor_month=anchor_month,
        wording=wording,
        batch_family=batch_family,
        cache_prefix=cache_prefix,
        prompt_cache_key=prompt_cache_key,
    )
    member_raw_by_model_id: dict[str, str] = {}
    for rc in raw_calls:
        try:
            ms = rc.get("model_spec")
            if isinstance(ms, ModelSpec):
                member_raw_by_model_id[ms.model_id] = str(rc.get("text") or "")
        except Exception:
            continue

    voting_spds, voting_specs = _voting_members(per_model_spds, specs_used)
    if recal_versions is not None:
        voting_spds = _recalibrate_voting(
            voting_spds, voting_specs, (hazard_code or "").upper(), (metric or "").upper(),
            base_rate_block_version=recal_versions[0], rc_guidance=recal_versions[1],
        )
    member_weights_by_key, _member_keys, _member_weight_list = _resolve_member_weights(
        voting_specs, hazard_code, metric
    )
    spd_obj, _diag = _build_bayesmc_spd_obj(
        voting_spds,
        anchor_month=anchor_month,
        specs_used=voting_specs,
        n_buckets=_n_buckets_for_metric(metric),
        member_weights=member_weights_by_key,
    )
    try:
        ensemble_meta["bayesmc_diag"] = _diag
    except Exception:
        pass

    if spd_obj:
        _attach_ensemble_meta(spd_obj, ensemble_meta)

    if not spd_obj:
        return {}, aggregated_usage, raw_calls, ensemble_meta, per_model_spds, specs_used

    return spd_obj, aggregated_usage, raw_calls, ensemble_meta, per_model_spds, specs_used


def _format_ensemble_meta(ensemble_meta: dict[str, object]) -> str:
    n_models_active = int(ensemble_meta.get("n_models_active") or 0)
    n_models_ok = int(ensemble_meta.get("n_models_ok") or 0)
    n_models_called = int(ensemble_meta.get("n_models_called") or n_models_active)
    failed = ensemble_meta.get("failed_providers") or []
    skipped = ensemble_meta.get("skipped_providers") or []
    parts = [f"ok={n_models_ok}/{n_models_active}"]
    if n_models_called != n_models_active:
        parts.append(f"called={n_models_called}")
    if skipped:
        parts.append(f"skipped={skipped}")
    parts.append(f"failed={failed}")
    return "ensemble_meta: " + " ".join(parts)


def _append_ensemble_meta(reason: str, ensemble_meta: str) -> str:
    reason = (reason or "").strip()
    ensemble_meta = (ensemble_meta or "").strip()
    if not ensemble_meta:
        return reason
    if not reason:
        return ensemble_meta
    return f"{reason} | {ensemble_meta}"


def _attach_ensemble_meta(spd_obj: dict[str, object], ensemble_meta: dict[str, object]) -> None:
    spd_obj["ensemble_meta"] = ensemble_meta

    suffix = _format_ensemble_meta(ensemble_meta)
    human_explanation = spd_obj.get("human_explanation")
    if isinstance(human_explanation, str) and human_explanation.strip():
        spd_obj["human_explanation"] = f"{human_explanation}\n{suffix}"
    else:
        spd_obj["human_explanation"] = suffix


def _write_spd_raw_text(run_id: str, question_id: str, tag: str, raw_text: str) -> Path:
    out_dir = Path("debug") / "spd_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}__{question_id}_{tag}.txt"
    out_path.write_text(raw_text or "", encoding="utf-8")
    return out_path


def _write_spd_raw_debug(run_id: str, qid: str, suffix: str, text: str) -> Path:
    return _write_spd_raw_text(run_id, qid, suffix, text)


def _calls_summary(calls: list[dict[str, object]]) -> list[str]:
    out: list[str] = []
    for c in calls:
        ms = c.get("model_spec")
        if isinstance(ms, ModelSpec):
            out.append(f"{ms.provider}:{ms.model_id}")
    return out


def _specs_summary(specs: list[ModelSpec]) -> list[str]:
    out: list[str] = []
    for ms in specs:
        out.append(f"{ms.provider}:{ms.model_id}{'' if ms.active else '(inactive)'}")
    return out


def _provider_debug_snapshot() -> dict[str, object]:
    """Return provider active/credential status for diagnostics."""

    snapshot: dict[str, object] = {}
    try:
        for name in sorted(_PROVIDER_STATES.keys()):
            state = _PROVIDER_STATES.get(name, {})
            snapshot[name] = {
                "active": bool(state.get("active")),
                "has_api_key": bool(state.get("api_key")),
                "model": state.get("model", ""),
            }
    except Exception:  # noqa: BLE001
        snapshot = {"error": "provider_snapshot_failed"}
    return snapshot


def _spd_side_status(
    spd_obj: dict[str, object] | None, raw_calls: list[dict[str, object]], specs: list[ModelSpec]
) -> dict[str, object]:
    """
    Return status metadata for one SPD path.
    """

    active_specs = [ms for ms in specs if ms.active]
    if not specs and raw_calls:
        return {
            "status": "specs_empty",
            "reason": "spec list empty; inferred models from raw_calls",
            "n_calls": len(raw_calls),
            "n_active_specs": 0,
            "n_models_in_calls": sum(
                1 for c in raw_calls if isinstance(c.get("model_spec"), ModelSpec)
            ),
        }

    if not active_specs:
        return {
            "status": "no_active_models",
            "reason": "spec list has no active models",
            "n_calls": len(raw_calls),
            "n_active_specs": 0,
        }

    if not spd_obj:
        n_errors = sum(1 for c in raw_calls if c.get("error"))
        return {
            "status": "missing_spds",
            "reason": "no aggregated SPD object produced",
            "n_calls": len(raw_calls),
            "n_active_specs": len(active_specs),
            "n_errors": n_errors,
        }

    vecs = _spd_v2_to_month_vectors(spd_obj)
    if not vecs:
        return {
            "status": "missing_spds",
            "reason": "spd_obj had no usable month vectors",
            "n_calls": len(raw_calls),
            "n_active_specs": len(active_specs),
        }

    return {
        "status": "ok",
        "reason": "",
        "n_calls": len(raw_calls),
        "n_active_specs": len(active_specs),
        "n_months": len(vecs),
    }


def _has_v2_spds(spd_obj: dict[str, object] | None) -> bool:
    """Return True if the SPD v2 payload has any usable month vectors."""

    vecs = _spd_v2_to_month_vectors(spd_obj)
    return bool(vecs)


def _select_spd_specs_for_run() -> tuple[list[ModelSpec], str]:
    """
    Choose active SPD specs, preferring SPD_ENSEMBLE but falling back to DEFAULT_ENSEMBLE.
    Returns (active_specs, source_label).
    """

    specs = list(SPD_ENSEMBLE)
    active = [ms for ms in specs if getattr(ms, "active", False)]
    if active:
        return active, "SPD_ENSEMBLE"

    specs = list(DEFAULT_ENSEMBLE)
    active = [ms for ms in specs if getattr(ms, "active", False)]
    if active:
        return active, "DEFAULT_ENSEMBLE"

    return [], "none"


def _spd_v2_to_month_vectors(spd_obj: dict[str, object] | None) -> dict[str, list[float]]:
    """
    Convert SPD v2 object {"spds": {month: {"probs": [...]}}} into {month: [..]}.
    Defensive: ignores malformed entries.
    """
    if not isinstance(spd_obj, dict):
        return {}
    spds = spd_obj.get("spds")
    if not isinstance(spds, dict):
        return {}

    out: dict[str, list[float]] = {}
    for month, payload in spds.items():
        if not isinstance(payload, dict):
            continue
        probs = payload.get("probs")
        if not isinstance(probs, list) or not probs:
            continue
        try:
            vec = [float(x) for x in probs]
        except Exception:  # noqa: BLE001
            continue
        out[str(month)] = vec
    return out


def _compare_spd_vectors(
    a: dict[str, list[float]],
    b: dict[str, list[float]],
) -> dict[str, object]:
    """
    Compare two month->prob-vector mappings.

    Produces per-month:
      - max_abs_diff
      - l1_diff
      - length mismatch info
    and overall summary stats.
    """
    months_a = set(a.keys())
    months_b = set(b.keys())
    months_union = sorted(months_a | months_b)

    per_month: dict[str, object] = {}
    max_max_abs = 0.0
    max_l1 = 0.0

    for m in months_union:
        va = a.get(m)
        vb = b.get(m)
        if va is None or vb is None:
            per_month[m] = {
                "present_in": "a_only" if vb is None else "b_only",
            }
            continue

        la, lb = len(va), len(vb)
        n = min(la, lb)
        diffs = [abs(va[i] - vb[i]) for i in range(n)]
        max_abs = max(diffs) if diffs else 0.0
        l1 = sum(diffs)

        entry: dict[str, object] = {
            "max_abs_diff": max_abs,
            "l1_diff": l1,
            "len_a": la,
            "len_b": lb,
        }
        if la != lb:
            entry["length_mismatch"] = True
        per_month[m] = entry

        max_max_abs = max(max_max_abs, max_abs)
        max_l1 = max(max_l1, l1)

    return {
        "months_a": sorted(months_a),
        "months_b": sorted(months_b),
        "months_union": months_union,
        "per_month": per_month,
        "summary": {
            "n_months_a": len(months_a),
            "n_months_b": len(months_b),
            "max_max_abs_diff": max_max_abs,
            "max_l1_diff": max_l1,
        },
    }


def _write_spd_compare_artifact(run_id: str, qid: str, payload: dict[str, object]) -> None:
    base = os.getenv("PYTHIA_SPD_COMPARE_DIR", "debug/spd_compare")
    out_dir = Path(base)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}__{qid}.json"
    out_path.write_text(_json_dumps_for_db(payload), encoding="utf-8")



async def _run_research_for_question(run_id: str, question_row: duckdb.Row) -> None:
    """DEPRECATED: question-level web research replaced by structured data injection."""
    LOG.info("Skipping deprecated question-level web research (replaced by structured data injection)")
    qid = question_row["question_id"]
    iso3 = question_row["iso3"]
    hz = question_row["hazard_code"]
    metric = question_row["metric"]
    wording = question_row.get("wording") or question_row.get("title") or ""
    try:
        _infer_resolution_source(hz, metric)

        hs_run_id = question_row["hs_run_id"] or run_id
        hs_entry = load_hs_triage_entry(hs_run_id, iso3, hz)
        _build_history_summary(iso3, hz, metric)  # side-effect: warms cache

        hs_evidence_pack: dict[str, Any] | None = None
        question_evidence_pack: dict[str, Any] | None = None
        # DEPRECATED: web research via fetch_evidence_pack is replaced by structured
        # data injection. The retriever code below is kept for reference but bypassed.
        retriever_enabled = False  # was: _retriever_enabled()
        if retriever_enabled or os.getenv("PYTHIA_HS_RESEARCH_WEB_SEARCH_ENABLED", "0") == "1":
            try:
                hs_evidence_pack = _load_hs_country_evidence_pack(hs_run_id, iso3)
            except Exception as exc:  # noqa: BLE001
                logging.warning("HS evidence pack load failed for %s: %s", iso3, exc)
                hs_evidence_pack = None

            try:
                question_queries = _build_question_evidence_queries(question_row, wording, hs_entry)
                retriever_model_id = _retriever_model_id() if retriever_enabled else None
                packs: list[dict[str, Any]] = []
                for query in question_queries:
                    pack = fetch_evidence_pack(
                        query,
                        purpose="research_question_pack",
                        run_id=run_id,
                        question_id=qid,
                        hs_run_id=question_row.get("hs_run_id"),
                        model_id=retriever_model_id if retriever_enabled else None,
                    )
                    packs.append(pack)
                if packs:
                    question_evidence_pack = _merge_question_evidence_packs(packs, question_queries)
            except Exception as exc:  # noqa: BLE001
                logging.warning("Question evidence pack fetch failed for %s: %s", qid, exc)
                question_evidence_pack = None

        merged_evidence_pack = merge_evidence_packs(hs_evidence_pack, question_evidence_pack)

        # Inject NMME seasonal outlook for climate hazards.
        if hz in CLIMATE_HAZARDS:
            try:
                _seasonal = load_seasonal_forecasts(iso3)
                if _seasonal:
                    if merged_evidence_pack is None:
                        merged_evidence_pack = {}
                    merged_evidence_pack["nmme_seasonal_outlook"] = _seasonal
            except Exception as _exc:
                logging.debug("Seasonal forecast load failed for %s: %s", iso3, _exc)

        # Prediction market signals (if enabled).
        _pm_bundle = None
        try:
            from pythia.prediction_markets.config import is_enabled as _pm_enabled

            if _pm_enabled():
                from pythia.prediction_markets.retriever import get_prediction_market_signals

                _country_name = _load_country_names().get(iso3, iso3)
                _hz_name = HZ_QUERY_MAP.get(hz, hz).replace("_", " ").lower()
                _pm_bundle = await get_prediction_market_signals(
                    question_text=wording,
                    country_name=_country_name,
                    iso3=iso3,
                    hazard_code=hz,
                    hazard_name=_hz_name,
                    forecast_start=str(question_row.get("window_start_date", "")),
                    forecast_end=str(question_row.get("window_end_date", "")),
                    run_id=run_id,
                )
        except Exception as _pm_exc:
            logging.warning("Prediction market retrieval failed for %s: %s", qid, _pm_exc)

        # Build minimal research dict (Researcher LLM removed — evidence now
        # flows via structured_data connectors and HS grounding).
        research: dict[str, Any] = {
            "note": "researcher_removed_v2",
            "sources": [],
            "grounded": False,
        }

        # Inject prediction market signals from dedicated retriever.
        if _pm_bundle is not None and _pm_bundle.questions:
            research["prediction_market_signals"] = _pm_bundle.to_research_dict()

        # Inject NMME seasonal outlook from merged evidence.
        if merged_evidence_pack and "nmme_seasonal_outlook" in merged_evidence_pack:
            research["nmme_seasonal_outlook"] = merged_evidence_pack["nmme_seasonal_outlook"]

        # Manifold snapshot fallback if dedicated PM retriever returned nothing.
        if not research.get("prediction_market_signals"):
            try:
                from pythia.market_snapshot import fetch_market_snapshot

                _snapshot = fetch_market_snapshot(wording)
                if _snapshot:
                    research["prediction_market_signals"] = {
                        "questions": [{
                            "platform": _snapshot["platform"],
                            "title": _snapshot["title"],
                            "url": _snapshot["url"],
                            "probability": _snapshot["prob"],
                        }],
                    }
            except Exception as _ms_exc:  # noqa: BLE001
                logging.debug("Manifold snapshot fallback failed for %s: %s", qid, _ms_exc)

        con = connect(read_only=False)
        try:
            ensure_schema(con)
            con.execute(
                """
                INSERT INTO question_research
                  (run_id, question_id, iso3, hazard_code, metric, research_json, hs_evidence_json, question_evidence_json, merged_evidence_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    run_id,
                    qid,
                    iso3,
                    hz,
                    metric,
                    _json_dumps_for_db(research),
                    _json_dumps_for_db(hs_evidence_pack or {}),
                    _json_dumps_for_db(question_evidence_pack or {}),
                    _json_dumps_for_db(merged_evidence_pack or {}),
                ],
            )
        finally:
            con.close()
    except Exception as exc:  # noqa: BLE001
        logging.error("Research v2 hard failure for %s: %s", qid, exc)
        return


def _write_spd_outputs(
    run_id: str,
    question_row: Any,
    spd_obj: Dict[str, Any],
    *,
    resolution_source: str,
    usage: Dict[str, Any],
    model_name: str = "ensemble",
) -> None:
    rec = _normalize_question_row_for_spd(question_row)

    qid = rec["question_id"]
    iso3 = rec["iso3"]
    hz = rec["hazard_code"]
    metric = rec["metric"]
    bucket_labels = _spd_class_bins_for(metric, hz)

    spds = spd_obj.get("spds") if isinstance(spd_obj, dict) else None
    if not isinstance(spds, dict):
        return

    human_explanation = spd_obj.get("human_explanation") if isinstance(spd_obj, dict) else None
    human_explanation = human_explanation or ""

    reasoning_trace = spd_obj.get("reasoning_trace") if isinstance(spd_obj, dict) else None
    reasoning_trace_json_str = json.dumps(reasoning_trace, default=str) if reasoning_trace else None

    spd_payload = dict(spd_obj)
    spd_payload.setdefault("resolution_source", resolution_source)

    con = connect(read_only=False)
    try:
        con.execute(
            "DELETE FROM forecasts_raw WHERE run_id = ? AND question_id = ? AND model_name = ?;",
            [run_id, qid, model_name],
        )
        con.execute(
            "DELETE FROM forecasts_ensemble WHERE run_id = ? AND question_id = ? AND model_name = ?;",
            [run_id, qid, model_name],
        )
        anchor_month = _anchor_month_for_question(rec)
        for month_label, payload in sorted(spds.items()):
            # Month index derived from the label itself, never from position:
            # a missing/off-window label must not shift the others.
            month_idx = _month_index_for_label(month_label, anchor_month)
            if month_idx is None:
                print(
                    f"[warn] Skipping unmappable SPD month label {month_label!r} "
                    f"for q={qid} (anchor={anchor_month})"
                )
                continue
            probs = payload.get("probs") if isinstance(payload, dict) else None
            if not probs:
                continue
            for bucket_index, prob in enumerate(list(probs)[: len(bucket_labels)], start=1):
                cb = bucket_labels[bucket_index - 1] if 0 <= bucket_index - 1 < len(bucket_labels) else str(bucket_index)
                con.execute(
                    """
                    INSERT INTO forecasts_raw (
                        run_id, question_id, model_name, month_index, bucket_index,
                        probability, ok, elapsed_ms, cost_usd, prompt_tokens, completion_tokens,
                        total_tokens, status, spd_json, human_explanation,
                        horizon_m, class_bin, p, is_test, reasoning_trace_json
                    ) VALUES (?, ?, ?, ?, ?, ?, TRUE, ?, ?, ?, ?, ?, 'ok', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        run_id,
                        qid,
                        model_name,
                        month_idx,
                        bucket_index,
                        float(prob),
                        usage.get("elapsed_ms"),
                        usage.get("cost_usd"),
                        usage.get("prompt_tokens"),
                        usage.get("completion_tokens"),
                        usage.get("total_tokens"),
                        _json_dumps_for_db(spd_payload),
                        human_explanation,
                        month_idx,
                        cb,
                        float(prob),
                        _IS_TEST,
                        reasoning_trace_json_str,
                    ],
                )
                con.execute(
                    """
                    INSERT INTO forecasts_ensemble (
                        run_id, question_id, iso3, hazard_code, metric, model_name,
                        month_index, bucket_index, probability, ev_value, weights_profile, created_at,
                        status, human_explanation, is_test, reasoning_trace_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'ensemble', CURRENT_TIMESTAMP, 'ok', ?, ?, ?)
                    """,
                    [
                        run_id,
                        qid,
                        iso3,
                        hz,
                        metric,
                        model_name,
                        month_idx,
                        bucket_index,
                        float(prob),
                        human_explanation,
                        _IS_TEST,
                        reasoning_trace_json_str,
                    ],
                )
    finally:
        con.close()


def _maybe_write_event_anchored(run_id: str, rec: Dict[str, Any], *, track: int) -> None:
    """Drought and cyclone events and drought Phase 3+: write the anchored
    aggregate (``PYTHIA_EVENT_ANCHORED``, prompt 11 Part F) beside the pooled
    rows, read back from the database once they are all written. Never raises."""
    try:
        from pythia.tools.anchored_events import GROUPS, enabled, write_live

        key = (str(rec.get("hazard_code") or "").upper(), str(rec.get("metric") or "").upper())
        if key not in GROUPS or not enabled():
            return
        con = connect(read_only=False)
        try:
            write_live(con, run_id, rec, track, bool(_IS_TEST))
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        LOG.warning("event anchored write failed for %s", rec.get("question_id"), exc_info=True)


def _maybe_write_anchored(
    run_id: str,
    question_row: Any,
    rec: Dict[str, Any],
    member_mean: Dict[str, list],
    *,
    track: int,
    resolution_source: str,
    usage: Dict[str, Any],
) -> None:
    """Write ``ensemble_anchored_v1`` / ``track2_anchored_v1`` and their
    ``ref_pool_v2`` shadows ``ensemble_anchored_v2`` / ``track2_anchored_v2``
    beside the existing aggregates (``PYTHIA_ANCHORED_POOL``; off writes nothing).

    ``member_mean`` is the calibration-weighted member mean exactly as
    ``aggregate_spd_v2_mean`` returned it. Nothing downstream reads the row
    yet; it is scored and compared in the scored bundle. Never raises.
    """
    try:
        from pythia.forecast_names import EARNED_SUFFIX
        from pythia.tools.anchored_pool import (
            POOL_VERSIONS,
            aggregate_name,
            anchored_for_question,
            anchored_pool_enabled,
        )

        if not anchored_pool_enabled() or not member_mean:
            return
    except Exception:  # noqa: BLE001
        LOG.warning("anchored pool unavailable for %s", rec.get("question_id"), exc_info=True)
        return
    # v1 on the first reference pool, and its ref_pool_v2 shadow (Dec 2026);
    # one pool failing never costs the other.
    for pool in POOL_VERSIONS:
        try:
            con = connect(read_only=False)
            try:
                obj = anchored_for_question(
                    con, question=rec, member_by_label=member_mean, track=track, pool=pool,
                )
            finally:
                con.close()
            if not obj:
                continue
            earned = obj.pop("earned", None)
            _write_spd_outputs(
                run_id,
                question_row,
                obj,
                resolution_source=resolution_source,
                usage={},
                model_name=aggregate_name(track, pool),
            )
            # The published pool's unpublished twin on the fitted weight alone:
            # what the minimum member share costs (pythia/member_share.py).
            if earned:
                _write_spd_outputs(
                    run_id,
                    question_row,
                    earned,
                    resolution_source=resolution_source,
                    usage={},
                    model_name=aggregate_name(track, pool) + EARNED_SUFFIX,
                )
        except Exception:  # noqa: BLE001
            LOG.warning("anchored pool %s write failed for %s", pool, rec.get("question_id"), exc_info=True)


# --- Paired prompt lanes (PYTHIA_PROMPT_LANES, Dec 2026) ----------------------
#: In-process lane spend (realised, or estimated at submit) and the questions
#: whose lane the cap dropped. Reported at run end and in diagnostics.
_LANE_STATE: Dict[str, Any] = {"spent_usd": 0.0, "dropped": [], "written": 0, "unfinished": 0,
                               "skipped_no_anchor": 0, "calls": 0, "by_variant": {},
                               "skipped": [], "dating": {"calls": 0, "cost_usd": 0.0, "failed": 0,
                                                         "items": 0},
                               "dated_items": [], "dated_checks": [], "movecall": {"composed": 0,
                                                                                    "unparsed": 0,
                                                                                    "point_outside": 0}}


def _lane_variant_stat(variant: str, key: str, inc: float = 1) -> None:
    d = _LANE_STATE["by_variant"].setdefault(variant, {})
    d[key] = d.get(key, 0) + inc


def _with_db(fn):
    """``fn(con)`` on a connection opened and closed around it: the prompt
    builder's loaders open and close handles of their own on the same file."""
    con = connect(read_only=False)
    try:
        return fn(con)
    finally:
        con.close()


def rewrite_conflict_prompt(rec: Mapping[str, Any], build: Callable[[], tuple]) -> Dict[str, Any]:
    """The ``ace_v2b`` prompt for one Track 1 ACE/FATALITIES question, or the old one.

    ``build`` returns ``(prefix, suffix)`` as ``build_spd_prompt_v2`` makes it.
    Returns ``prompt``, ``legacy`` (the pair before the transform), ``version``,
    ``reason`` (why the old prompt was kept), ``applied`` and ``data``. The
    transform is the one the lanes and the hindcast use, and it is all or
    nothing: with any replacement missing the question gets the old prompt
    whole. Leaves the question registered in ``pythia.conflict_prompt`` only
    when the new prompt stands. Writes nothing.
    """
    cp = conflict_prompt
    qid = str(rec.get("question_id") or "")
    try:
        from forecaster.prompt_lanes import (
            STRONG_MEMBER_LANE, build_variant_prompt, production_problems, variant_data,
        )
        from .prompts import _forecast_month_keys_from_question

        keys = _forecast_month_keys_from_question(dict(rec), horizon_months=6)
        known_at = os.getenv("PYTHIA_PRIOR_ANCHOR_TODAY", "").strip() or date.today().isoformat()
        data = _with_db(lambda con: variant_data(
            con, iso3=str(rec.get("iso3") or "").upper(),
            window_ym=str(rec.get("window_start_date") or "")[:7],
            known_at=known_at, forecast_keys=keys, variant=STRONG_MEMBER_LANE,
        ))
        # Registered before the build: the base text then carries no
        # regime-change split-test arm (prompts.rc_shift_arm).
        cp.set_active(qid, {"block_version": data.get("block_version"),
                            "anchor_spds": data.get("anchor_spds") or {}})
        legacy = build()
        prefix, suffix, rep = build_variant_prompt(legacy[0], legacy[1], STRONG_MEMBER_LANE, data)
        problems = production_problems(prefix + suffix, rep, data)
        if not problems:
            return {"prompt": (prefix, suffix), "legacy": legacy, "version": cp.V2B, "reason": "",
                    "applied": rep.get("applied"), "data": data}
        reason = "; ".join(problems)
    except Exception as exc:  # noqa: BLE001 - the old prompt always works
        reason = f"{type(exc).__name__}: {exc}"
    cp.clear_active(qid)
    pair = build()
    return {"prompt": pair, "legacy": pair, "version": cp.LEGACY, "reason": reason, "applied": [], "data": {}}


def _track1_production_prompt(
    run_id: str, rec: Mapping[str, Any], hazard: str, metric: str, build: Callable[[], tuple],
) -> Dict[str, Any]:
    """The prompt every Track 1 member of one question is sent
    (``prompt``, ``legacy``, ``version``, ``reason``).

    Outside the switch's scope (``pythia/conflict_prompt.py``) it is what
    ``build`` returns and nothing is recorded. In scope the submit stage stores
    both texts and the collect stage reads them back: a prompt rebuilt a day
    later is not the one the other members answered. A question whose new
    prompt cannot be recorded is sent the old one, since the collect stage
    would not know what to stamp.
    """
    cp = conflict_prompt
    qid = str(rec.get("question_id") or "")
    cp.clear_active(qid)
    if not cp.applies(hazard, metric, 1):
        pair = build()
        return {"prompt": pair, "legacy": pair, "version": cp.LEGACY, "reason": ""}
    if _batch_collect_active():
        have = _with_db(lambda con: cp.load(con, run_id, qid))
        if have and have["version"] == cp.V2B:
            cp.set_active(qid, {"block_version": have["block_version"], "anchor_spds": have["anchor_spds"]})
            try:
                build()  # for its record of what the question was eligible for, not its text
            except Exception:  # noqa: BLE001
                LOG.debug("prompt rebuild skipped for %s", qid, exc_info=True)
            return {"prompt": (have["prompt_prefix"] or "", have["prompt_suffix"] or ""),
                    "legacy": (have["legacy_prefix"] or "", have["legacy_suffix"] or ""),
                    "version": cp.V2B, "reason": ""}
        pair = build()
        return {"prompt": pair, "legacy": pair, "version": cp.LEGACY,
                "reason": (have or {}).get("reason") or "the submit stage recorded no prompt"}
    out = rewrite_conflict_prompt(rec, build)

    def _store(o: Dict[str, Any]) -> None:
        d = o.get("data") or {}
        new = o["version"] == cp.V2B
        _with_db(lambda con: cp.store(
            con, run_id=run_id, question_id=qid, version=o["version"], reason=o["reason"],
            block_version=d.get("block_version") if new else None,
            anchor_spds=d.get("anchor_spds") if new else None, applied=o.get("applied"),
            prompt=o["prompt"], legacy=o["legacy"], is_test=_IS_TEST))

    if out["version"] == cp.V2B:
        try:
            _store(out)
            return out
        except Exception as exc:  # noqa: BLE001
            cp.clear_active(qid)
            pair = build()
            out = {"prompt": pair, "legacy": pair, "version": cp.LEGACY,
                   "reason": f"not recorded: {type(exc).__name__}: {exc}"}
    LOG.warning("[conflict-prompt] %s keeps the old prompt: %s", qid, out["reason"])
    try:
        _store(out)
    except Exception:  # noqa: BLE001
        LOG.warning("[conflict-prompt] version not recorded for %s", qid, exc_info=True)
    return out


def _record_lanes_lost_to_budget(run_id: str, sel: Mapping[str, Any]) -> None:
    """Name the lanes the cycle guard dropped, so the experiments follow-up
    says "not run, budget" and not that their result is missing."""
    if sel.get("reused"):
        return
    from forecaster.lane_selection import lost_to_budget
    from pythia import cycle_budget

    lost = lost_to_budget(sel)
    if not any(lost.values()):
        return
    con = connect(read_only=False)
    try:
        for part, variants in lost.items():
            if variants:
                cycle_budget.record_partial(
                    con, part, dropped=variants, run_id=run_id,
                    reason=f"USD {sel.get('cycle_allowance_usd') or 0:.2f} left in the cycle for prompt lanes")
    finally:
        con.close()


def _init_prompt_lane_selection(run_id: str, questions: Sequence[Mapping[str, Any]]) -> None:
    """``PYTHIA_PROMPT_LANES=auto``: decide (or, in a collect stage, read back)
    which batch 3 variants run in this forecaster run. Never raises; with no
    decision the lanes are ace_v2a and ace_v2b."""
    try:
        from forecaster import prompt_lanes as _pl

        if not _pl.auto_configured():
            return
        from forecaster.lane_selection import select_for_run
        from pythia import cycle_budget
        from forecaster.prompt_variants import VARIANTS

        ace = [q for q in questions
               if _pl.lane_applies(q.get("hazard_code"), q.get("metric"))]
        n_t1 = sum(1 for q in ace if int(q.get("track") or 0) == 1)
        n_q = {"google": len(ace), "anthropic": n_t1}
        n_by_track = {"google": {"1": n_t1, "2": len(ace) - n_t1}, "anthropic": {"1": n_t1}}
        con = connect(read_only=False)
        try:
            # What the cycle leaves for lanes, before the lanes' own caps. inf
            # when the guard cannot say.
            guard = cycle_budget.ask("lanes", con=con, run_id=run_id, estimate=0.0)
            sel = select_for_run(
                con, run_id=run_id, cycle_allowance_usd=guard.allowance_usd, n_questions=n_q, cap_usd=_pl.lanes_max_usd(),
                candidates=list(_pl.BATCH3_LANES),
                opus_fallback=[v for v, d in VARIANTS.items() if d.get("opus_fallback")],
                hindcast_path=os.getenv("PYTHIA_HINDCAST_SUMMARY_PATH") or None,
                is_test=_IS_TEST, explore_cap_usd=_pl.lanes_explore_usd(), n_by_track=n_by_track,
                track1_production=conflict_prompt.configured(),
            )
        finally:
            con.close()
        _pl.set_selection(sel)
        _record_lanes_lost_to_budget(run_id, sel)
        print(f"[prompt-lanes] selection ({sel.get('mode')}): lanes={sel.get('lanes')} "
              f"opus={sel.get('opus_lanes')} projected~${sel.get('projected_usd')}")
        try:
            _diag = Path("diagnostics")
            _diag.mkdir(parents=True, exist_ok=True)
            (_diag / f"prompt_lane_selection__{run_id}.json").write_text(
                json.dumps(sel, indent=2, default=str), encoding="utf-8"
            )
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        LOG.warning("prompt-lane selection failed; running ace_v2a and ace_v2b only", exc_info=True)


def _lane_cost_estimate(ms: ModelSpec, prompt: str) -> float:
    """A conservative cost for one lane call before it is made (batch price
    under the staged pipeline). Used only for the cap."""
    try:
        from forecaster.providers import estimate_cost_usd

        usage = {"prompt_tokens": max(1, len(prompt) // 4), "completion_tokens": 4000}
        if _FORECAST_PHASE != "full":
            usage["service_tier"] = "batch"
        return float(estimate_cost_usd(ms.model_id, usage) or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


async def _run_prompt_lanes(
    *,
    run_id: str,
    rec: Dict[str, Any],
    question: Dict[str, Any],
    prompt_prefix: str,
    prompt_suffix: str,
    specs: list[ModelSpec],
    track: int,
    base_cache_key: Optional[str],
    hs_run_id: Optional[str],
    resolution_source: str,
    anchor_month: Optional[str],
    wording: str,
    production: Optional[str] = None,
) -> None:
    """Call each configured lane for one ACE/FATALITIES question and write it
    as ``<model>__lane_<variant>`` (``prompt_variant`` set). A paired shadow:
    never pooled, weighted, advised or recalibrated. Off (no lane configured)
    does nothing at all. ``prompt_prefix``/``prompt_suffix`` are the prompt
    BEFORE any transform, whatever production sent (``production`` names it):
    a lane is one transform of that text, never a transform of a transform.
    Never raises."""
    try:
        from forecaster.prompt_lanes import (
            LANE_BATCH_FAMILY,
            LEGACY_LANE,
            auto_configured,
            build_variant_prompt,
            configured_lanes,
            lane_applies,
            lane_prompt_cache_key,
            lane_specs,
            lanes_explore_usd,
            lanes_max_usd,
            order_for_cap,
            variant_data,
        )
        from pythia.forecast_names import lane_name

        lanes = configured_lanes()
        if not lanes or not lane_applies(question.get("hazard_code"), question.get("metric")):
            return
        qid = question.get("question_id")
        iso3 = (question.get("iso3") or "").upper()
        hz = (question.get("hazard_code") or "").upper()
        metric = (question.get("metric") or "").upper()
        window = str(question.get("window_start_date") or "")[:7]
        known_at = os.getenv("PYTHIA_PRIOR_ANCHOR_TODAY", "").strip() or date.today().isoformat()
        from .prompts import _forecast_month_keys_from_question

        keys = _forecast_month_keys_from_question(question, horizon_months=6)
        data_by_variant: Dict[str, Dict[str, Any]] = {}
        con = connect(read_only=False)
        try:
            for v in lanes:
                data_by_variant[v] = variant_data(
                    con, iso3=iso3, window_ym=window, known_at=known_at,
                    forecast_keys=keys, variant=v,
                )
            # Every lane that reads dated evidence (ace_dated; prompt 10's ace_v3
            # and ace_v3_plus) shares ONE dating pass per question.
            from forecaster.prompt_lanes import attach_dating as _attach
            from forecaster.prompt_variants import VARIANTS as _VARS

            dating = [v for v in lanes if (_VARS.get(v) or {}).get("dating")
                      and (data_by_variant.get(v) or {}).get("level_ym")]
            if dating:
                first = data_by_variant[dating[0]]
                await _date_lane_evidence(con, run_id=run_id, qid=qid, data=first,
                                          prompt_text=(prompt_prefix or "") + (prompt_suffix or ""),
                                          known_at=known_at)
                for v in dating[1:]:
                    if first.get("dated_items") is not None:
                        _attach(data_by_variant[v], first["dated_items"])
            # prompt 10 Part E: each member's own record, by stored model name.
            tr = [v for v in lanes if (_VARS.get(v) or {}).get("track_record")]
            if tr:
                from forecaster.prompt_variants_p10 import track_records_for

                names = sorted({ms.name for ms in specs} | ({"track2_flash"} if track == 2 else set()))
                recs = track_records_for(con, names, iso3, known_at)
                if track == 2 and "track2_flash" in recs:
                    for ms in specs:
                        recs.setdefault(ms.name, recs["track2_flash"])
                for v in tr:
                    data_by_variant[v]["track_records"] = recs
        finally:
            con.close()
        # The gate's two budgets: gated lanes (PYTHIA_PROMPT_LANES_MAX_USD) and
        # lanes with no evidence of their own (PYTHIA_PROMPT_LANES_EXPLORE_USD).
        cap = lanes_max_usd() + (lanes_explore_usd() if auto_configured() else 0.0)
        _skipped: List[Dict[str, Any]] = []
        _pairs = order_for_cap(lane_specs(specs, track, lanes, skipped=_skipped, production=production))
        for _sk in _skipped:
            _sk.update({"question_id": qid, "track": track})
            _LANE_STATE["skipped"].append(_sk)
        for ms, variant in _pairs:
            data = data_by_variant.get(variant) or {}
            if data.get("track_records") is not None:
                data = {**data, "model_name": ms.name}
            if not data.get("anchor_block"):
                # No reference pool: the variant prompt would not differ
                # where it matters, so there is nothing to compare.
                _LANE_STATE["skipped_no_anchor"] += 1
                continue
            if variant == LEGACY_LANE:
                lp, ls, report = prompt_prefix, prompt_suffix, {}
                data = {**data, "block_version": legacy_prior_anchor_block_version(rec)}
            else:
                lp, ls, report = build_variant_prompt(prompt_prefix, prompt_suffix, variant, data)
            if report.get("missing"):
                LOG.warning("[prompt-lanes] %s %s: anchors not found %s", qid, variant, report["missing"])
            lane_prompt = lp + ls
            est = _lane_cost_estimate(ms, lane_prompt)
            if _LANE_STATE["spent_usd"] + est > cap:
                _LANE_STATE["dropped"].append(
                    {"question_id": qid, "model": ms.model_id, "variant": variant, "track": track}
                )
                LOG.info("[prompt-lanes] cap $%.2f reached: dropped %s %s for %s",
                         cap, ms.model_id, variant, qid)
                continue
            lane_ms = replace(ms, name=lane_name(ms.name, variant), shadow=True)
            per_model, _usage, raw_calls, _meta = await _call_spd_members_v2_compat(
                lane_prompt,
                [lane_ms],
                run_id=run_id,
                question_id=qid,
                iso3=iso3,
                hazard_code=hz,
                metric=metric,
                anchor_month=anchor_month,
                wording=wording,
                batch_family=LANE_BATCH_FAMILY,
                cache_prefix=lp or None,
                prompt_cache_key=lane_prompt_cache_key(base_cache_key, variant),
            )
            _LANE_STATE["calls"] += 1
            _lane_variant_stat(variant, "calls")
            if _batch_submit_active():
                _LANE_STATE["spent_usd"] += est
                _lane_variant_stat(variant, "estimated_usd", est)
                continue
            unfinished = any(
                str(rc.get("error") or "") == _BATCH_SENTINEL_LANE_UNFINISHED
                for rc in raw_calls if isinstance(rc, dict)
            )
            if unfinished:
                _LANE_STATE["unfinished"] += 1
                continue
            per_model = _postprocess_lane_answer(variant, per_model, raw_calls, data, keys, qid)
            for call in raw_calls:
                if not isinstance(call, dict) or not isinstance(call.get("model_spec"), ModelSpec):
                    continue
                from forecaster.prompt_variants import usage_cost

                cost = usage_cost(call["model_spec"].model_id, call.get("usage"))
                _LANE_STATE["spent_usd"] += cost
                _lane_variant_stat(variant, "cost_usd", cost)
                _lane_variant_stat(variant, "elapsed_ms", int(((call.get("usage") or {}).get("elapsed_ms")) or 0))
                await log_forecaster_llm_call(
                    run_id=run_id,
                    question_id=qid,
                    iso3=iso3,
                    hazard_code=hz,
                    metric=metric,
                    model_spec=call["model_spec"],
                    prompt_text=call.get("sent_prompt") or lane_prompt,
                    response_text=str(call.get("text") or ""),
                    usage=call.get("usage") or {},
                    error_text=str(call.get("error")) if call.get("error") else None,
                    phase="spd_v2",
                    call_type=f"spd_lane_{variant}",
                    hs_run_id=hs_run_id,
                )
            if not per_model or not any(per_model):
                continue
            _write_spd_members_v2_to_db(
                run_id=run_id,
                question_row=rec,
                specs_used=[lane_ms],
                per_model_spds=per_model,
                raw_calls=raw_calls,
                resolution_source=resolution_source,
                rc_guidance=legacy_rc_guidance_version(qid) if track < 2 else None,
                base_rate_block_version=None,
                recalibrate=False,
            )
            _stamp_prompt_variant(run_id, qid, lane_ms.name, variant, data.get("block_version"))
            _LANE_STATE["written"] += 1
            _lane_variant_stat(variant, "written")
    except Exception:  # noqa: BLE001
        LOG.warning("prompt lanes failed for %s", rec.get("question_id"), exc_info=True)


async def _date_lane_evidence(con, *, run_id: str, qid: str, data: Dict[str, Any], prompt_text: str,
                              known_at: str) -> None:
    """ace_dated: date the question's evidence items with one cheap call
    (submit or sync run) or read back the dating the submit stage stored
    (collect stage: the replayed answer never depends on the prompt rebuilt
    here, so no second call is paid for). Never raises."""
    from forecaster.prompt_lanes import attach_dating
    from forecaster.prompt_variants import (
        date_items,
        dating_model_spec,
        extract_items,
        load_stored_dating,
        store_dating,
    )

    try:
        stored = load_stored_dating(con, context="live", question_id=qid, source_call_id=run_id)
        if stored is None and _batch_collect_active():
            return
        if stored is None:
            items = extract_items(prompt_text)
            dated, meta = await date_items(items, known_at)
            _LANE_STATE["dating"]["calls"] += 1 if items else 0
            _LANE_STATE["dating"]["cost_usd"] += float(meta.get("cost_usd") or 0.0)
            _LANE_STATE["dating"]["items"] += len(dated)
            _LANE_STATE["spent_usd"] += float(meta.get("cost_usd") or 0.0)
            if meta.get("status") == "error":
                _LANE_STATE["dating"]["failed"] += 1
            store_dating(con, context="live", run_id=run_id, question_id=qid,
                         level_ym=data.get("level_ym") or "", items=dated,
                         model_id=str(meta.get("model_id") or ""), cost_usd=float(meta.get("cost_usd") or 0.0),
                         status=str(meta.get("status") or "ok"), source_call_id=run_id)
            if items and meta.get("prompt"):
                try:
                    await log_forecaster_llm_call(
                        run_id=run_id, question_id=qid, iso3=None, hazard_code="ACE", metric="FATALITIES",
                        model_spec=dating_model_spec(),
                        prompt_text=str(meta.get("prompt") or ""), response_text=str(meta.get("text") or ""),
                        usage=meta.get("usage") or {}, error_text=meta.get("error"),
                        phase="spd_lane_dating", call_type="spd_lane_dating",
                    )
                except Exception:  # noqa: BLE001
                    LOG.debug("dating call log failed", exc_info=True)
            stored = dated
        if len(_LANE_STATE["dated_items"]) < 2000:
            _LANE_STATE["dated_items"].extend({**it, "question_id": qid} for it in stored)
        attach_dating(data, stored)
    except Exception:  # noqa: BLE001
        LOG.warning("lane evidence dating failed for %s", qid, exc_info=True)


def _postprocess_lane_answer(variant: str, per_model: list, raw_calls: list, data: Dict[str, Any],
                             keys: Sequence[str], qid: Any) -> list:
    """Move-call lanes: compose the six-month SPD from the member's ten
    probabilities. Dated lanes: record which evidence group each update
    cites. Never raises; returns the per-model SPD list to write."""
    try:
        from forecaster.prompt_variants import cited_groups, compose_lane_answer, response_kind

        if response_kind(variant) == "move_call":
            out = []
            for call in raw_calls:
                if not isinstance(call, dict) or call.get("error"):
                    out.append({})
                    continue
                spds, trace = compose_lane_answer(str(call.get("text") or ""), data.get("anchor_spds") or {},
                                                  list(keys))
                if spds:
                    call["reasoning_trace"] = trace
                    _LANE_STATE["movecall"]["composed"] += 1
                    if (trace or {}).get("move_call", {}).get("point_outside_most_likely_class"):
                        _LANE_STATE["movecall"]["point_outside"] += 1
                else:
                    _LANE_STATE["movecall"]["unparsed"] += 1
                out.append(spds)
            return out
        if variant == "ace_dated":
            for call in raw_calls:
                if isinstance(call, dict) and isinstance(call.get("reasoning_trace"), dict):
                    chk = cited_groups(call["reasoning_trace"])
                    call["reasoning_trace"] = {**call["reasoning_trace"], "lane_check": chk}
                    _LANE_STATE["dated_checks"].append({"question_id": qid, **chk})
    except Exception:  # noqa: BLE001
        LOG.warning("lane post-processing failed for %s %s", qid, variant, exc_info=True)
    return per_model


def lane_diagnostics() -> Dict[str, Any]:
    """The run's lane record for ``diagnostics/prompt_lanes__<run>.json``:
    spend and outcome per variant, skips, the move-call and dating-pass
    counts, the share of dated-lane updates that cite group A, and the
    dating pass checked on a seeded sample of 50 items."""
    from forecaster.prompt_variants import check_sample

    out = {k: v for k, v in _LANE_STATE.items() if k not in ("dated_items", "dated_checks")}
    checks = _LANE_STATE["dated_checks"]
    n_up = sum(int(c.get("n_updates") or 0) for c in checks)
    n_a = sum(sum(1 for g in (c.get("groups") or []) if g == "A") for c in checks)
    out["dated_lane"] = {"forecasts": len(checks), "updates": n_up,
                         "share_updates_citing_group_a": (n_a / n_up) if n_up else None}
    try:
        chk = check_sample(_LANE_STATE["dated_items"], 50)
        out["dating_check"] = chk
    except Exception as exc:  # noqa: BLE001
        out["dating_check"] = {"error": str(exc)}
    try:
        from forecaster.prompt_lanes import current_selection

        out["selection"] = current_selection()
    except Exception:  # noqa: BLE001
        pass
    return out


def _stamp_prompt_variant(run_id: str, question_id: str, model_name: str,
                          variant: str, block_version: Optional[str]) -> None:
    con = connect(read_only=False)
    try:
        con.execute(
            "UPDATE forecasts_raw SET prompt_variant = ?, base_rate_block_version = ? "
            "WHERE run_id = ? AND question_id = ? AND model_name = ?",
            [variant, block_version, run_id, question_id, model_name],
        )
    except Exception:  # noqa: BLE001
        LOG.warning("prompt_variant stamp failed for %s %s", question_id, model_name, exc_info=True)
    finally:
        con.close()


def prompt_lanes_summary_line() -> Optional[str]:
    s = _LANE_STATE
    if not s["calls"] and not s["dropped"] and not s["skipped_no_anchor"]:
        return None
    return (
        f"[prompt-lanes] calls={s['calls']} written={s['written']} unfinished={s['unfinished']} "
        f"skipped_no_reference_pool={s['skipped_no_anchor']} dropped_by_cap={len(s['dropped'])} "
        f"spent_usd~{s['spent_usd']:.2f}"
    )


def _normalize_question_row_for_spd(question_row: Any) -> Dict[str, Any]:
    """
    Normalise a question row (dict, duckdb.Row, or tuple/list) into a plain dict.

    This keeps `_run_spd_for_question` robust when called from:
      - The main pipeline (where questions are dict-like records)
      - Unit tests that use `con.execute(...).fetchone()` (tuple rows)
    """

    if isinstance(question_row, Mapping):
        return dict(question_row)

    try:
        _ = question_row["question_id"]  # type: ignore[index]
        if hasattr(question_row, "keys"):
            keys = list(question_row.keys())  # type: ignore[attr-defined]
            return {k: question_row[k] for k in keys}  # type: ignore[index]
    except Exception:
        pass

    if isinstance(question_row, (tuple, list)):
        if len(question_row) < 12:
            raise TypeError(
                f"Unsupported questions row shape for SPD; expected >=12 columns, got {len(question_row)}"
            )
        return {
            "question_id": question_row[0],
            "hs_run_id": question_row[1],
            "scenario_ids_json": question_row[2],
            "iso3": question_row[3],
            "hazard_code": question_row[4],
            "metric": question_row[5],
            "target_month": question_row[6],
            "window_start_date": question_row[7],
            "window_end_date": question_row[8],
            "wording": question_row[9],
            "status": question_row[10],
            "pythia_metadata_json": question_row[11],
        }

    raise TypeError(
        f"Unsupported question_row type {type(question_row)!r}; expected Mapping, duckdb.Row, or tuple/list."
    )


# ---------------------------------------------------------------------------
# Binary event forecast support (EVENT_OCCURRENCE questions)
# ---------------------------------------------------------------------------

def _write_binary_outputs(
    run_id: str,
    question_row: Any,
    month_probs: dict[str, float],
    *,
    resolution_source: str,
    usage: dict[str, Any],
    model_name: str = "ensemble",
    write_ensemble: bool = True,
    extra_json: dict[str, Any] | None = None,
) -> None:
    """Write binary forecasts using SPD storage convention.

    ``write_ensemble=False`` writes ``forecasts_raw`` only: that is how a
    Track-1 MEMBER's own forecast is stored (Oct 2026), beside the pooled
    rows, so members can be scored on binary questions. ``extra_json`` is
    merged into each row's ``spd_json`` (the member's ``rc_reconciliation``).

    Convention: bucket_1 = P(yes), bucket_2 = P(no) = 1 - P(yes),
    buckets 3-5 = 0.  This avoids schema changes while keeping binary
    forecasts readable by the scoring pipeline.

    The width of 5 is a deliberate constant, NOT the SPD bucket count:
    EVENT_OCCURRENCE is absent from ``BUCKET_SPECS`` and this writer is
    independent of the July-2026 per-metric restructure (PA/PHASE3PLUS 6,
    FATALITIES 7). ``compute_scores`` reads binary forecasts via
    ``bucket_index = 1`` only, so the padding is inert — do not "fix" it to
    match a metric's bucket count, and do not apply the SPD bucket-set guard
    (``{1..K}``) to these rows.
    """
    rec = _normalize_question_row_for_spd(question_row)
    qid = rec["question_id"]
    iso3 = rec["iso3"]
    hz = rec["hazard_code"]
    metric = rec["metric"]

    # Binary bucket labels (informational only)
    bucket_labels = ["P(event)", "P(no_event)", "unused_3", "unused_4", "unused_5"]

    con = connect(read_only=False)
    try:
        con.execute(
            "DELETE FROM forecasts_raw WHERE run_id = ? AND question_id = ? AND model_name = ?;",
            [run_id, qid, model_name],
        )
        if write_ensemble:
            con.execute(
                "DELETE FROM forecasts_ensemble WHERE run_id = ? AND question_id = ? AND model_name = ?;",
                [run_id, qid, model_name],
            )
        anchor_month = _anchor_month_for_question(rec)
        row_json = {"binary": True, "resolution_source": resolution_source}
        row_json.update(extra_json or {})
        for month_label in sorted(month_probs.keys()):
            # Month index derived from the label itself, never from position:
            # an off-window or missing label must not shift the others.
            month_idx = _month_index_for_label(month_label, anchor_month)
            if month_idx is None:
                print(
                    f"[warn] Skipping off-window binary month {month_label!r} "
                    f"for q={qid} (anchor={anchor_month})"
                )
                continue
            p_yes = float(month_probs[month_label])
            # bucket_1 = P(yes), bucket_2 = P(no), buckets 3-5 = 0
            probs = [p_yes, 1.0 - p_yes, 0.0, 0.0, 0.0]
            for bucket_index, prob in enumerate(probs, start=1):
                cb = bucket_labels[bucket_index - 1]
                con.execute(
                    """
                    INSERT INTO forecasts_raw (
                        run_id, question_id, model_name, month_index, bucket_index,
                        probability, ok, elapsed_ms, cost_usd, prompt_tokens, completion_tokens,
                        total_tokens, status, spd_json, human_explanation,
                        horizon_m, class_bin, p, is_test, reasoning_trace_json
                    ) VALUES (?, ?, ?, ?, ?, ?, TRUE, ?, ?, ?, ?, ?, 'ok', ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    [
                        run_id, qid, model_name, month_idx, bucket_index,
                        float(prob),
                        usage.get("elapsed_ms"),
                        usage.get("cost_usd"),
                        usage.get("prompt_tokens"),
                        usage.get("completion_tokens"),
                        usage.get("total_tokens"),
                        _json_dumps_for_db({**row_json, "p_yes": p_yes}),
                        "",
                        month_idx,
                        cb,
                        float(prob),
                        _IS_TEST,
                    ],
                )
                if not write_ensemble:
                    continue
                con.execute(
                    """
                    INSERT INTO forecasts_ensemble (
                        run_id, question_id, iso3, hazard_code, metric, model_name,
                        month_index, bucket_index, probability, ev_value, weights_profile, created_at,
                        status, human_explanation, is_test, reasoning_trace_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'ensemble', CURRENT_TIMESTAMP, 'ok', ?, ?, NULL)
                    """,
                    [
                        run_id, qid, iso3, hz, metric, model_name,
                        month_idx, bucket_index, float(prob), "", _IS_TEST,
                    ],
                )
    finally:
        con.close()


#: Model names a binary MEMBER row may never carry: they are the pooled
#: aggregates, and a member written under one would overwrite it.
_BINARY_AGGREGATE_NAMES = frozenset(
    {"ensemble", "ensemble_mean_v2", "ensemble_bayesmc_v2", "track2_flash", "sibyl"}
)


def _binary_rc_level(hs_entry: Any) -> int | None:
    """The HS regime-change level for a binary question, as the SPD path reads it."""
    if not isinstance(hs_entry, dict):
        return None
    for value in (
        hs_entry.get("regime_change_level"),
        (hs_entry.get("regime_change") or {}).get("level")
        if isinstance(hs_entry.get("regime_change"), dict) else None,
    ):
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


async def _run_binary_forecast_for_question(
    run_id: str,
    question_row: Any,
    *,
    track: int = 1,
) -> None:
    """Run binary event forecast for an EVENT_OCCURRENCE question.

    Uses the binary prompt builder, calls the same LLM models, parses
    the response as per-month probabilities, aggregates via weighted
    average, and stores using the bucket convention.
    """
    rec = _normalize_question_row_for_spd(question_row)
    qid = rec.get("question_id")
    iso3 = (rec.get("iso3") or "").upper()
    hz = (rec.get("hazard_code") or "").upper()
    metric = rec.get("metric") or "EVENT_OCCURRENCE"
    wording = rec.get("wording") or ""

    try:
        resolution_source = _infer_resolution_source(hz, metric)
        hs_run_id = rec.get("hs_run_id") or run_id
        hs_entry = load_hs_triage_entry(hs_run_id, iso3, hz)
        hs_entry = mark_rule_selection(hs_entry, hs_run_id, qid)
        structured_data = _load_structured_data(iso3, hz, hs_run_id=hs_run_id)
        rc_level = _binary_rc_level(hs_entry)

        # Build binary base rate from facts_resolved
        base_rate = build_binary_base_rate(iso3, hz)

        # Load current GDACS alerts
        current_alerts: list[dict] = []
        try:
            from forecaster.gdacs_history import recent_alert_months

            alert_con = connect(read_only=True)
            # Only Orange/Red event months, each month once with its
            # strongest level (GDACS writes several rows per month, and a
            # list of rows repeated months: see recent_alert_months).
            try:
                current_alerts = recent_alert_months(alert_con, iso3, hz, limit=6)
            finally:
                alert_con.close()
        except Exception as exc:
            # Non-fatal: the prompt just loses recent-alert context — but
            # that degradation must be visible, not silent.
            LOG.warning(
                "Failed to load current GDACS alerts for %s/%s: %r", iso3, hz, exc
            )

        window_start = rec.get("window_start_date")

        prompt = build_binary_event_prompt(
            question={
                "question_id": qid,
                "iso3": iso3,
                "hazard_code": hz,
                "metric": metric,
                # Resolve the human-readable name (the SPD path already does);
                # passing the ISO3 made prompts read "will affect IRN".
                "country_name": _load_country_names().get(iso3, iso3),
                "window_start_date": window_start,
                "wording": wording,
            },
            base_rate=base_rate,
            current_alerts=current_alerts,
            structured_data=structured_data,
            hs_triage_entry=hs_entry,
            today=date.today().isoformat() if date else str(datetime.now().date()),
            gdacs_event_history=structured_data.get("gdacs_event_history"),
            rc_level=rc_level,
        )

        # Select model specs based on track
        if track == 2:
            specs = [TRACK2_MODEL_SPEC]
            model_name = "track2_flash"
        else:
            specs_active, _ = _select_spd_specs_for_run()
            if not specs_active:
                _record_no_forecast(
                    run_id, qid or "", iso3, hz, metric,
                    "binary: no active model specs",
                    model_name="ensemble_mean_v2",
                )
                return
            specs = specs_active
            model_name = "ensemble_mean_v2"

        anchor_month = _anchor_month_for_question(rec)

        # Call models — reuse the same model calling infrastructure. The V3
        # binary prompt's static text (role, task, hazard reasoning, output
        # instructions) is the same for every country of a hazard, so it is
        # the Anthropic cache prefix (Oct 2026; before, binary_v2 sent no
        # breakpoint and read nothing from cache).
        from forecaster.binary_prompts import binary_cache_prefix

        binary_prefix = binary_cache_prefix(prompt)
        per_model_spds, usage, raw_calls, ensemble_meta = (
            await _call_spd_members_v2_compat(
                prompt,
                specs,
                run_id=run_id,
                question_id=qid,
                iso3=iso3,
                hazard_code=hz,
                metric=metric,
                anchor_month=anchor_month,
                wording=wording,
                batch_family="binary_v2",
                prompt_cache_key=f"pythia:binary_v2:{hz}:{metric}:t{track}",
                cache_prefix=binary_prefix,
            )
        )
        if _batch_submit_active():
            # Members enqueued as Batch-API requests; parse/write in collect.
            return

        # Log LLM calls
        for call in raw_calls:
            ms = call.get("model_spec")
            if not isinstance(ms, ModelSpec):
                continue
            await log_forecaster_llm_call(
                run_id=run_id,
                question_id=qid,
                iso3=iso3,
                hazard_code=hz,
                metric=metric,
                model_spec=ms,
                prompt_text=call.get("sent_prompt") or prompt,
                response_text=str(call.get("text") or ""),
                usage=call.get("usage") or {},
                error_text=str(call.get("error")) if call.get("error") else None,
                phase="binary_v2",
                call_type="binary_v2",
                hs_run_id=hs_run_id,
            )

        # Parse binary responses from raw model outputs. Only months inside
        # the question window are kept — an off-window (hallucinated) month
        # label must not enter the aggregation.
        expected_months = _expected_months(anchor_month, NUM_HORIZONS) if anchor_month else []
        expected_set = set(expected_months)
        all_model_probs: list[dict[str, float]] = []
        # (member name, its months, its usage, its rc_reconciliation) — kept
        # so a Track-1 member's own forecast can be stored and scored.
        member_forecasts: list[tuple[str, dict[str, float], dict[str, Any], str | None]] = []
        shadow_names: set[str] = set()
        # The spec behind each entry of all_model_probs (same order), so the
        # pooled mean can apply calibration weights.
        voting_specs: list[Any] = []
        for call in raw_calls:
            raw_text = str(call.get("text") or "")
            if not raw_text:
                continue
            parsed = parse_binary_response(raw_text, expected_months=expected_months or None)
            if parsed and expected_set:
                dropped = sorted(set(parsed) - expected_set)
                if dropped:
                    LOG.warning(
                        "Binary forecast for %s: dropping off-window months %s "
                        "(window %s..%s)",
                        qid, dropped, expected_months[0], expected_months[-1],
                    )
                parsed = {m: p for m, p in parsed.items() if m in expected_set}
            if parsed:
                ms = call.get("model_spec")
                # A shadow member is stored and scored below but never votes.
                if not is_shadow(ms):
                    all_model_probs.append(parsed)
                    voting_specs.append(ms)
                member_name = getattr(ms, "name", None) or ""
                if is_shadow(ms) and member_name:
                    shadow_names.add(member_name)
                rc_note = parse_rc_reconciliation(raw_text)
                if rc_level is not None and rc_level >= 1 and not rc_note:
                    LOG.warning(
                        "Binary forecast for %s: %s gave no rc_reconciliation at RC level %s",
                        qid, member_name or "a member", rc_level,
                    )
                if member_name:
                    member_forecasts.append(
                        (member_name, parsed, call.get("usage") or {}, rc_note)
                    )

        recal_by_member: dict[str, dict] = {}
        if track == 1:
            all_model_probs, member_forecasts, recal_by_member = _recalibrate_binary_members(
                all_model_probs, voting_specs, member_forecasts, hz, metric, shadow_names,
            )

        if not all_model_probs:
            _record_no_forecast(
                run_id, qid or "", iso3, hz, metric,
                "binary: no valid responses parsed",
                model_name=model_name,
            )
            return

        # Aggregate: simple weighted average across models per month
        all_months: set[str] = set()
        for mp in all_model_probs:
            all_months.update(mp.keys())

        # Track 1 applies the members' calibration weights, exactly as the
        # SPD mean does; with no stored weights (or on Track 2's single
        # model) this is the plain average it always was.
        member_weights: Optional[list[float]] = None
        if (
            track == 1
            and len(all_model_probs) > 1
            and all(isinstance(ms, ModelSpec) for ms in voting_specs)
        ):
            _wbk, _keys, member_weights = _resolve_member_weights(
                list(voting_specs), hz, metric
            )

        aggregated: dict[str, float] = {}
        for month in sorted(all_months):
            if member_weights:
                pairs = [
                    (w, mp[month])
                    for w, mp in zip(member_weights, all_model_probs)
                    if month in mp
                ]
                total_w = sum(w for w, _p in pairs)
                if pairs and total_w > 0:
                    aggregated[month] = sum(w * p for w, p in pairs) / total_w
                continue
            probs = [mp[month] for mp in all_model_probs if month in mp]
            if probs:
                aggregated[month] = sum(probs) / len(probs)

        if not aggregated:
            _record_no_forecast(
                run_id, qid or "", iso3, hz, metric,
                "binary: no months in aggregated result",
                model_name=model_name,
            )
            return

        # Never write a partial window: mirror the SPD
        # insufficient_month_coverage convention. (The parser already
        # rejects incomplete models, so this only fires if that guard or
        # the window derivation regresses.)
        if expected_set and set(aggregated) != expected_set:
            _record_no_forecast(
                run_id, qid or "", iso3, hz, metric,
                f"binary: insufficient_month_coverage "
                f"({len(aggregated)}/{len(expected_set)} months)",
                model_name=model_name,
            )
            return

        # Write binary outputs
        _write_binary_outputs(
            run_id,
            question_row,
            aggregated,
            resolution_source=resolution_source,
            usage=usage or {},
            model_name=model_name,
        )

        # Track-1 members: each member's own forecast lands in forecasts_raw
        # (never forecasts_ensemble) under its model name, so compute_scores
        # scores members on binary questions exactly as it does on SPD ones
        # (binary Brier, its own score family). Track 2's single model IS the
        # pooled track2_flash row, so it has no separate member row.
        if track == 1:
            for member_name, member_probs, member_usage, rc_note in member_forecasts:
                if member_name in _BINARY_AGGREGATE_NAMES:
                    continue
                if expected_set and set(member_probs) != expected_set:
                    continue
                extra = {"member": True}
                if member_name in shadow_names:
                    extra["shadow"] = True
                if rc_level is not None:
                    extra["rc_level"] = rc_level
                if rc_note:
                    extra["rc_reconciliation"] = rc_note
                if member_name in recal_by_member:
                    extra["recalibration"] = recal_by_member[member_name]
                _write_binary_outputs(
                    run_id,
                    question_row,
                    member_probs,
                    resolution_source=resolution_source,
                    usage=member_usage,
                    model_name=member_name,
                    write_ensemble=False,
                    extra_json=extra,
                )

        # Also write BayesMC aggregation for Track 1 (needs >1 model)
        if track == 1 and len(all_model_probs) > 1:
            bayesmc_aggregated: dict[str, float] = {}
            for month in sorted(all_months):
                probs = [mp[month] for mp in all_model_probs if month in mp]
                if not probs:
                    continue
                # Use aggregate_binary from aggregate.py
                from .ensemble import EnsembleResult, MemberOutput
                members = [
                    MemberOutput(name=f"model_{i}", ok=True, parsed=p, raw_text="")
                    for i, p in enumerate(probs)
                ]
                ens_res = EnsembleResult(members=members)
                agg_p, _ = aggregate_binary(ens_res)
                bayesmc_aggregated[month] = agg_p

            if bayesmc_aggregated:
                _write_binary_outputs(
                    run_id,
                    question_row,
                    bayesmc_aggregated,
                    resolution_source=resolution_source,
                    usage=usage or {},
                    model_name="ensemble_bayesmc_v2",
                )
            else:
                # BayesMC attempted but produced no results — record failure
                _record_no_forecast(
                    run_id, qid or "", iso3, hz, metric,
                    "binary: BayesMC aggregation produced no months",
                    model_name="ensemble_bayesmc_v2",
                )
        # Track 1 with only 1 model: BayesMC not applicable, no row needed

        _maybe_write_event_anchored(
            run_id, _normalize_question_row_for_spd(question_row), track=1 if track == 1 else 2)

    except Exception:
        LOG.exception("Binary forecast failed for %s", qid)
        _record_no_forecast(
            run_id, qid or "", iso3, hz, metric,
            "binary: exception during forecast",
            model_name="ensemble_mean_v2" if track == 1 else "track2_flash",
        )


def _build_track2_model_spec() -> ModelSpec:
    from pythia.llm_profiles import get_role_model, split_model_ref

    provider, model_id = split_model_ref(get_role_model("track2_spd"))
    # name stays "track2_flash": it is the stable model_name in
    # forecasts_ensemble/scores regardless of which model backs the role.
    return ModelSpec(
        name="track2_flash",
        provider=provider,
        model_id=model_id,
        weight=1.0,
        active=True,
        purpose="track2_spd",
    )


TRACK2_MODEL_SPEC = _build_track2_model_spec()


async def _run_track2_spd_for_question(run_id: str, question_row: Any) -> None:
    """Run single-model SPD forecast for Track 2 questions (track2_spd role model only)."""
    rec = _normalize_question_row_for_spd(question_row)
    qid = rec.get("question_id")
    iso3 = (rec.get("iso3") or "").upper()
    hz = (rec.get("hazard_code") or "").upper()
    metric = rec.get("metric") or "PA"
    wording = rec.get("wording") or rec.get("title") or ""

    # Binary questions use a separate pipeline
    if metric.upper() == "EVENT_OCCURRENCE":
        await _run_binary_forecast_for_question(run_id, question_row, track=2)
        return

    try:
        resolution_source = _infer_resolution_source(hz, metric)
        hs_run_id = rec.get("hs_run_id") or run_id
        hs_entry = load_hs_triage_entry(hs_run_id, iso3, hz)
        hs_entry = mark_rule_selection(hs_entry, hs_run_id, qid)
        history_summary = _build_history_summary(iso3, hz, metric)
        research_json = _load_research_json(run_id, qid)
        if not isinstance(research_json, dict):
            research_json = {
                "note": "missing_research_v2",
                "base_rate_hint": "Use Resolver history + HS triage + model prior.",
                "sources": [],
                "grounded": False,
            }
        else:
            research_json = dict(research_json)

        target_months = rec.get("target_months") or rec.get("target_month")
        # First forecast-window month — NOT the questions-table target_month,
        # which is the 6th window month (see _anchor_month_for_question).
        anchor_month = _anchor_month_for_question(rec)

        # Inject NMME seasonal outlook for climate hazards.
        if hz in CLIMATE_HAZARDS and "nmme_seasonal_outlook" not in research_json:
            try:
                _seasonal = load_seasonal_forecasts(iso3)
                if _seasonal:
                    research_json["nmme_seasonal_outlook"] = _seasonal
            except Exception as _exc:
                logging.debug("Seasonal forecast load failed for %s: %s", iso3, _exc)

        question_evidence_pack = _load_question_evidence_pack(run_id, qid) if qid else None
        structured_data = _load_structured_data(iso3, hz, hs_run_id=hs_run_id)
        prompt_prefix, prompt_suffix = build_spd_prompt_v2(
            question={
                "question_id": qid,
                "iso3": iso3,
                "hazard_code": hz,
                "metric": metric,
                "resolution_source": resolution_source,
                "wording": wording,
                "window_start_date": rec.get("window_start_date"),
                "target_months": target_months,
            },
            history_summary=history_summary,
            hs_triage_entry=hs_entry,
            research_json=research_json,
            structured_data=structured_data,
            model_name=TRACK2_MODEL_SPEC.name,
            track=2,
            return_parts=True,
        )
        prompt = prompt_prefix + prompt_suffix
        if question_evidence_pack:
            prompt = append_retriever_evidence_to_prompt(prompt, question_evidence_pack)

        # Single model call with the track2_spd role model
        per_model_spds, usage, raw_calls, ensemble_meta = (
            await _call_spd_members_v2_compat(
                prompt,
                [TRACK2_MODEL_SPEC],
                run_id=run_id,
                question_id=qid,
                iso3=iso3,
                hazard_code=hz,
                metric=metric,
                anchor_month=anchor_month,
                wording=wording,
                batch_family="track2_spd",
                cache_prefix=prompt_prefix or None,
                prompt_cache_key=f"pythia:track2_spd:{hz}:{metric}:t2",
            )
        )
        await _run_prompt_lanes(
            run_id=run_id,
            rec=rec,
            question={
                "question_id": qid, "iso3": iso3, "hazard_code": hz, "metric": metric,
                "window_start_date": rec.get("window_start_date"),
            },
            prompt_prefix=prompt_prefix,
            prompt_suffix=prompt_suffix,
            specs=[TRACK2_MODEL_SPEC],
            track=2,
            base_cache_key=f"pythia:track2_spd:{hz}:{metric}:t2",
            hs_run_id=hs_run_id,
            resolution_source=resolution_source,
            anchor_month=anchor_month,
            wording=wording,
        )
        if _batch_submit_active():
            # Member enqueued as a Batch-API request; parse/write in collect.
            return

        # Log LLM calls
        for call in raw_calls:
            ms = call.get("model_spec")
            if not isinstance(ms, ModelSpec):
                continue
            await log_forecaster_llm_call(
                run_id=run_id,
                question_id=qid,
                iso3=iso3,
                hazard_code=hz,
                metric=metric,
                model_spec=ms,
                prompt_text=call.get("sent_prompt") or prompt,
                response_text=str(call.get("text") or ""),
                usage=call.get("usage") or {},
                error_text=str(call.get("error")) if call.get("error") else None,
                phase="spd_v2",
                call_type="spd_v2",
                hs_run_id=hs_run_id,
            )

        if not per_model_spds:
            _record_no_forecast(
                run_id, qid, iso3, hz, metric,
                "track2: no SPD from single model",
                model_name="track2_flash",
            )
            return

        # Use mean aggregation (effectively identity for single model)
        spd_mean = aggregate_spd_v2_mean(
            per_model_spds, n_buckets=_n_buckets_for_metric(metric)
        )
        spd_obj = {"spds": {m: {"probs": vec} for m, vec in spd_mean.items()}}
        _attach_ensemble_meta(spd_obj, ensemble_meta)

        if _has_v2_spds(spd_obj):
            _write_spd_outputs(
                run_id,
                question_row,
                spd_obj,
                resolution_source=resolution_source,
                usage=usage or {},
                model_name="track2_flash",
            )
            _maybe_write_anchored(
                run_id, question_row, rec, spd_mean,
                track=2, resolution_source=resolution_source, usage=usage or {},
            )
            _maybe_write_event_anchored(run_id, rec, track=2)
        else:
            _record_no_forecast(
                run_id, qid, iso3, hz, metric,
                "track2: missing spds from single model",
                model_name="track2_flash",
            )

        # Also write per-model raw data
        _write_spd_members_v2_to_db(
            run_id=run_id,
            question_row=rec,
            specs_used=[TRACK2_MODEL_SPEC],
            per_model_spds=per_model_spds,
            raw_calls=raw_calls,
            resolution_source=resolution_source,
            base_rate_block_version=prior_anchor_block_version(rec),
        )

    except Exception:
        LOG.exception("Track 2 SPD failed for %s", qid)
        _record_no_forecast(
            run_id, qid or "", iso3, hz, metric,
            "track2: exception during SPD",
            model_name="track2_flash",
        )


async def _run_spd_for_question(run_id: str, question_row: Any) -> None:
    _maybe_log_default_ensemble()

    rec = _normalize_question_row_for_spd(question_row)
    member_spds_snapshot: list[dict[str, list[float]]] | None = None
    member_specs_snapshot: list[ModelSpec] | None = None
    member_raw_calls_snapshot: list[dict[str, object]] | None = None
    members_written = False

    qid = rec.get("question_id")
    iso3 = (rec.get("iso3") or "").upper()
    hz = (rec.get("hazard_code") or "").upper()
    metric = rec.get("metric") or "PA"
    wording = rec.get("wording") or rec.get("title") or ""

    # Binary questions use a separate pipeline
    if metric.upper() == "EVENT_OCCURRENCE":
        await _run_binary_forecast_for_question(run_id, question_row, track=1)
        return

    try:
        resolution_source = _infer_resolution_source(hz, metric)

        hs_run_id = rec.get("hs_run_id") or run_id
        hs_entry = load_hs_triage_entry(hs_run_id, iso3, hz)
        hs_entry = mark_rule_selection(hs_entry, hs_run_id, qid)
        history_summary = _build_history_summary(iso3, hz, metric)
        research_json = _load_research_json(run_id, qid)
        if not isinstance(research_json, dict):
            research_json = {
                "note": "missing_research_v2",
                "base_rate_hint": "Use Resolver history + HS triage + model prior.",
                "sources": [],
                "grounded": False,
            }
        else:
            research_json = dict(research_json)

        def _coerce_float(value: Any) -> float | None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        def _coerce_int(value: Any) -> int | None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        rc_level = _coerce_int(hs_entry.get("regime_change_level"))
        rc_score = _coerce_float(hs_entry.get("regime_change_score"))
        if rc_level is None:
            rc_payload = hs_entry.get("regime_change")
            if isinstance(rc_payload, dict):
                rc_score = rc_score if rc_score is not None else _coerce_float(rc_payload.get("score"))
                rc_level = _coerce_int(rc_payload.get("level"))

        # (Tail-pack research_json injection removed July 2026 — RC/triage
        # grounding evidence reaches SPD prompts via sd["hazard_grounding"]
        # in _load_structured_data, and counter-evidence via the RC L1+
        # adversarial-check inject.)

        # Inject NMME seasonal outlook for climate hazards.
        if hz in CLIMATE_HAZARDS and "nmme_seasonal_outlook" not in research_json:
            try:
                _seasonal = load_seasonal_forecasts(iso3)
                if _seasonal:
                    research_json["nmme_seasonal_outlook"] = _seasonal
            except Exception as _exc:
                logging.debug("Seasonal forecast load failed for %s: %s", iso3, _exc)

        target_months = rec.get("target_months") or rec.get("target_month")
        # First forecast-window month — NOT the questions-table target_month,
        # which is the 6th window month (see _anchor_month_for_question).
        anchor_month = _anchor_month_for_question(rec)

        question_evidence_pack = _load_question_evidence_pack(run_id, qid) if qid else None
        # DEPRECATED: question-level web research via fetch_evidence_pack is replaced
        # by structured data injection (conflict forecasts, ReliefWeb, HDX Signals,
        # HS grounding evidence). The retriever code below is kept for reference but
        # bypassed — structured data now flows via _load_structured_data().
        if False and question_evidence_pack is None and _retriever_enabled():  # noqa: SIM223
            try:
                question_queries = _build_question_evidence_queries(rec, wording, hs_entry)
                retriever_model_id = _retriever_model_id()
                packs: list[dict[str, Any]] = []
                for query in question_queries:
                    pack = fetch_evidence_pack(
                        query,
                        purpose="research_question_pack",
                        run_id=run_id,
                        question_id=qid,
                        hs_run_id=hs_run_id,
                        model_id=retriever_model_id if _retriever_enabled() else None,
                    )
                    packs.append(pack)
                if packs:
                    question_evidence_pack = _merge_question_evidence_packs(packs, question_queries)
                    if qid:
                        _persist_question_evidence_pack(
                            run_id,
                            qid,
                            iso3,
                            hz,
                            metric,
                            question_evidence_pack,
                        )
            except Exception as exc:  # noqa: BLE001
                logging.warning("SPD retriever evidence pack fetch failed for %s: %s", qid, exc)
                question_evidence_pack = None

        structured_data = _load_structured_data(
            iso3, hz, hs_run_id=hs_run_id, rc_level=rc_level,
        )
        # return_parts: under V3 order the prefix is the static block shared
        # by every question of this (hazard, metric, track) group — the
        # Anthropic cache_control anchor. Under legacy order it is "" and
        # caching stays off. Evidence appends below only touch the tail.
        def _build_prompt() -> tuple:
            return build_spd_prompt_v2(
                question={
                    "question_id": qid,
                    "iso3": iso3,
                    "hazard_code": hz,
                    "metric": metric,
                    "resolution_source": resolution_source,
                    "wording": wording,
                    "window_start_date": rec.get("window_start_date"),
                    "target_months": target_months,
                },
                history_summary=history_summary,
                hs_triage_entry=hs_entry,
                research_json=research_json,
                structured_data=structured_data,
                return_parts=True,
            )

        # ACE/FATALITIES may be sent the rewritten prompt (PYTHIA_ACE_T1_PROMPT);
        # every other question gets _build_prompt() as it is.
        sent = _track1_production_prompt(run_id, rec, hz, metric, _build_prompt)
        prompt_prefix, prompt_suffix = sent["prompt"]
        prompt = prompt_prefix + prompt_suffix
        spd_cache_prefix = prompt_prefix or None
        base_prompt_cache_key = f"pythia:spd_v2:{hz}:{metric}:t1"
        spd_prompt_cache_key = base_prompt_cache_key
        if sent["version"] != conflict_prompt.LEGACY:
            spd_prompt_cache_key = f"{base_prompt_cache_key}:{sent['version']}"
        if question_evidence_pack:
            prompt = append_retriever_evidence_to_prompt(prompt, question_evidence_pack)

        dual_run = os.getenv("PYTHIA_SPD_V2_DUAL_RUN", "0") == "1"
        use_bayesmc = os.getenv("PYTHIA_SPD_V2_USE_BAYESMC", "0") == "1"
        write_both = os.getenv("PYTHIA_SPD_V2_WRITE_BOTH", "0") == "1"

        if dual_run:
            specs_active, specs_source = _select_spd_specs_for_run()
            specs_used_summary = _specs_summary(specs_active)
            n_active_specs = len(specs_active)
            specs_source_len = (
                len(SPD_ENSEMBLE)
                if specs_source == "SPD_ENSEMBLE"
                else len(DEFAULT_ENSEMBLE)
                if specs_source == "DEFAULT_ENSEMBLE"
                else len(SPD_ENSEMBLE) + len(DEFAULT_ENSEMBLE)
            )
            if not specs_active:
                reason = (
                    f"{specs_source} has no active model specs"
                    if specs_source != "none"
                    else "SPD_ENSEMBLE and DEFAULT_ENSEMBLE have no active model specs"
                )
                diff = {
                    "error": "no_active_models",
                    "reason": reason,
                    "n_specs": specs_source_len,
                    "n_active_specs": n_active_specs,
                    "specs_source": specs_source,
                    "providers": _provider_debug_snapshot(),
                }
                payload = {
                    "run_id": run_id,
                    "question_id": qid,
                    "iso3": iso3,
                    "hazard_code": hz,
                    "metric": metric,
                    "hs_run_id": hs_run_id,
                    "write_path": "bayesmc" if use_bayesmc else "v2_ensemble",
                    "specs_used": specs_used_summary,
                    "v2_ensemble": {
                        "models": [],
                        "usage": {},
                        "status_info": {
                            "status": "no_active_models",
                            "reason": reason,
                            "n_calls": 0,
                            "n_active_specs": n_active_specs,
                        },
                    },
                    "bayesmc": {
                        "models": [],
                        "usage": {},
                        "status_info": {
                            "status": "no_active_models",
                            "reason": reason,
                            "n_calls": 0,
                            "n_active_specs": n_active_specs,
                        },
                    },
                    "specs_source": specs_source,
                    "diff": diff,
                }
                _write_spd_compare_artifact(run_id, qid, payload)
                return
            try:
                per_model_spds, aggregated_usage, raw_calls, ensemble_meta = (
                    await _call_spd_members_v2_compat(
                        prompt,
                        specs_active,
                        run_id=run_id,
                        question_id=qid,
                        iso3=iso3,
                        hazard_code=hz,
                        metric=metric,
                        anchor_month=anchor_month,
                        wording=wording,
                    )
                )
                if member_spds_snapshot is None:
                    member_spds_snapshot = per_model_spds
                    member_specs_snapshot = specs_active
                    member_raw_calls_snapshot = raw_calls
                voting_spds, voting_specs = _voting_members(per_model_spds, specs_active)
                voting_spds = _recalibrate_voting(
                    voting_spds, voting_specs, hz, metric.upper(),
                    base_rate_block_version=prior_anchor_block_version(rec),
                    rc_guidance=rc_guidance_version(track=1, question_id=rec.get("question_id")),
                )
                member_weights_by_key, _member_keys, member_weight_list = (
                    _resolve_member_weights(voting_specs, hz, metric)
                )
                spd_mean = aggregate_spd_v2_mean(
                    voting_spds,
                    n_buckets=_n_buckets_for_metric(metric),
                    member_weights=member_weight_list,
                )
                spd_v2 = {"spds": {m: {"probs": vec} for m, vec in spd_mean.items()}}
                _attach_ensemble_meta(spd_v2, ensemble_meta)

                spd_bm, diag_bm = _build_bayesmc_spd_obj(
                    voting_spds,
                    anchor_month=anchor_month,
                    specs_used=voting_specs,
                    n_buckets=_n_buckets_for_metric(metric),
                    member_weights=member_weights_by_key,
                )
                if spd_bm:
                    spd_bm.setdefault("bayesmc_diag", diag_bm)
                    _attach_ensemble_meta(spd_bm, ensemble_meta)

                vec_v2 = _spd_v2_to_month_vectors(spd_v2)
                vec_bm = _spd_v2_to_month_vectors(spd_bm)

                diff = _compare_spd_vectors(vec_v2, vec_bm)

                vectors: dict[str, dict[str, object]] = {}
                for m in diff["months_union"]:
                    va = vec_v2.get(m)
                    vb = vec_bm.get(m)
                    entry: dict[str, object] = {}

                    if va is not None:
                        entry["v2_probs"] = va
                        if len(va) > 0:
                            top_idx = int(max(range(len(va)), key=lambda i: va[i]))
                            entry["v2_top"] = {"idx": top_idx + 1, "p": va[top_idx]}
                        entry["v2_sum"] = sum(va)

                    if vb is not None:
                        entry["bayesmc_probs"] = vb
                        if len(vb) > 0:
                            top_idx = int(max(range(len(vb)), key=lambda i: vb[i]))
                            entry["bayesmc_top"] = {"idx": top_idx + 1, "p": vb[top_idx]}
                        entry["bayesmc_sum"] = sum(vb)

                    vectors[m] = entry

                payload: dict[str, object] = {
                    "run_id": run_id,
                    "question_id": qid,
                    "iso3": iso3,
                    "hazard_code": hz,
                    "metric": metric,
                    "hs_run_id": hs_run_id,
                    "write_path": "bayesmc" if use_bayesmc else "v2_ensemble",
                    "specs_used": specs_used_summary,
                    "v2_ensemble": {
                        "models": _calls_summary(raw_calls),
                        "usage": aggregated_usage,
                        "status_info": _spd_side_status(spd_v2, raw_calls, specs_active),
                    },
                    "bayesmc": {
                        "models": _calls_summary(raw_calls),
                        "usage": aggregated_usage,
                        "status_info": _spd_side_status(spd_bm, raw_calls, specs_active),
                    },
                    "diff": diff,
                    "vectors": vectors,
                }
                _write_spd_compare_artifact(run_id, qid, payload)
            except Exception:  # noqa: BLE001
                LOG.exception("[debug] SPD dual-run compare failed for %s", qid)

        # CI contract (forecaster/tests/test_spd.py):
        # - On successful SPD v2 run: must write >=1 row to forecasts_ensemble for (run_id, question_id).
        # - Must also log >=1 row to llm_calls with call_type='spd_v2' for (run_id, question_id).
        # - If response JSON is missing 'spds': must record no_forecast w/ reason containing 'missing spds'
        #   and write debug/spd_raw/{run_id}__{question_id}_missing_spds.txt.

        spd_obj: Dict[str, Any] | None = None
        usage: Dict[str, Any] = {}
        text = ""
        raw_calls: list[dict[str, object]] = []

        if write_both:
            specs_active, specs_source = _select_spd_specs_for_run()

            per_model_spds, usage, raw_calls, ensemble_meta = await _call_spd_members_v2_compat(
                prompt,
                specs_active,
                run_id=run_id,
                question_id=qid,
                iso3=iso3,
                hazard_code=hz,
                metric=metric,
                anchor_month=anchor_month,
                wording=wording,
                batch_family="spd_v2",
                cache_prefix=spd_cache_prefix,
                prompt_cache_key=spd_prompt_cache_key,
            )
            await _run_prompt_lanes(
                run_id=run_id,
                rec=rec,
                question={
                    "question_id": qid, "iso3": iso3, "hazard_code": hz, "metric": metric,
                    "window_start_date": rec.get("window_start_date"),
                },
                prompt_prefix=sent["legacy"][0],
                prompt_suffix=sent["legacy"][1],
                specs=specs_active,
                track=1,
                production=sent["version"],
                base_cache_key=base_prompt_cache_key,
                hs_run_id=hs_run_id,
                resolution_source=resolution_source,
                anchor_month=anchor_month,
                wording=wording,
            )
            if _batch_submit_active():
                # Members were enqueued as Batch-API requests; parsing,
                # aggregation and writes happen in the collect phase.
                return
            if member_spds_snapshot is None:
                member_spds_snapshot = per_model_spds
                member_specs_snapshot = specs_active
                member_raw_calls_snapshot = raw_calls

            if (not raw_calls) and (not per_model_spds):
                reason = (
                    f"no active ensemble models ({specs_source})"
                    if specs_source != "none"
                    else "no active ensemble models (SPD_ENSEMBLE and DEFAULT_ENSEMBLE inactive)"
                )
                _record_no_forecast(
                    run_id,
                    qid,
                    iso3,
                    hz,
                    metric,
                    reason,
                    model_name="ensemble_mean_v2",
                )
                _record_no_forecast(
                    run_id,
                    qid,
                    iso3,
                    hz,
                    metric,
                    reason,
                    model_name="ensemble_bayesmc_v2",
                )
                return

            specs_used_for_bayesmc = specs_active
            if not specs_used_for_bayesmc and raw_calls:
                inferred: list[ModelSpec] = []
                for rc in raw_calls:
                    ms = rc.get("model_spec") if isinstance(rc, dict) else None
                    if isinstance(ms, ModelSpec):
                        inferred.append(ms)
                if inferred:
                    specs_used_for_bayesmc = inferred
                    specs_source = "inferred_from_raw_calls"

            if not members_written:
                _write_spd_members_v2_to_db(
                    run_id=run_id,
                    question_row=rec,
                    specs_used=member_specs_snapshot or specs_active,
                    per_model_spds=member_spds_snapshot or per_model_spds,
                    raw_calls=member_raw_calls_snapshot or raw_calls,
                    resolution_source=resolution_source,
                    rc_guidance=rc_guidance_version(track=1, question_id=rec.get("question_id")),
                    base_rate_block_version=prior_anchor_block_version(rec),
                    recalibrate=True,
                )
                members_written = True

            raw_texts = [str(rc.get("text") or "") for rc in raw_calls if isinstance(rc, dict)]
            debug_written = False

            logged_any_spd_call = False
            for call in raw_calls:
                ms = call.get("model_spec")
                if not isinstance(ms, ModelSpec):
                    continue
                await log_forecaster_llm_call(
                    run_id=run_id,
                    question_id=qid,
                    iso3=iso3,
                    hazard_code=hz,
                    metric=metric,
                    model_spec=ms,
                    prompt_text=call.get("sent_prompt") or prompt,
                    response_text=str(call.get("text") or ""),
                    usage=call.get("usage") or {},
                    error_text=str(call.get("error")) if call.get("error") else None,
                    phase="spd_v2",
                    call_type="spd_v2",
                    hs_run_id=hs_run_id,
                )
                logged_any_spd_call = True

            if not logged_any_spd_call:
                fallback = raw_calls[0] if raw_calls else {}
                await log_forecaster_llm_call(
                    run_id=run_id,
                    question_id=qid,
                    iso3=iso3,
                    hazard_code=hz,
                    metric=metric,
                    model_spec=fallback.get("model_spec")
                    if isinstance(fallback.get("model_spec"), ModelSpec)
                    else None,
                    prompt_text=fallback.get("sent_prompt") or prompt,
                    response_text=str(fallback.get("text") or ""),
                    usage=fallback.get("usage") or {},
                    error_text=(
                        str(fallback.get("error"))
                        if fallback.get("error")
                        else "bayesmc: no ensemble members"
                    ),
                    phase="spd_v2",
                    call_type="spd_v2",
                    hs_run_id=hs_run_id,
                )

            ensemble_meta_str = _format_ensemble_meta(ensemble_meta)
            if specs_source:
                ensemble_meta_str = f"{ensemble_meta_str} | specs_source={specs_source}"

            # Validate reasoning traces (diagnostic only — never blocks).
            try:
                from forecaster.trace_validation import validate_reasoning_traces as _validate_traces

                trace_validations = _validate_traces(
                    raw_calls=raw_calls,
                    base_rate_summary=history_summary,
                    hazard_code=hz,
                    metric=metric,
                )
                ensemble_meta["trace_quality"] = trace_validations
                avg_quality = sum(v.get("trace_quality_score", 0) for v in trace_validations) / max(len(trace_validations), 1)
                LOG.info(
                    "Trace quality for %s: avg=%.2f models_with_trace=%d/%d",
                    qid,
                    avg_quality,
                    sum(1 for v in trace_validations if v.get("has_trace")),
                    len(trace_validations),
                )
            except Exception:  # noqa: BLE001
                LOG.debug("Trace validation skipped for %s", qid, exc_info=True)

            voting_spds, voting_specs = _voting_members(per_model_spds, specs_used_for_bayesmc)
            voting_spds = _recalibrate_voting(
                voting_spds, voting_specs, hz, metric.upper(),
                base_rate_block_version=prior_anchor_block_version(rec),
                rc_guidance=rc_guidance_version(track=1, question_id=rec.get("question_id")),
            )
            member_weights_by_key, _member_keys, member_weight_list = (
                _resolve_member_weights(voting_specs, hz, metric)
            )
            if member_weights_by_key:
                LOG.info(
                    "Applying calibration weights for %s (%s/%s): %s",
                    qid,
                    hz,
                    metric,
                    {k: round(v, 3) for k, v in member_weights_by_key.items()},
                )
            spd_mean = aggregate_spd_v2_mean(
                voting_spds,
                n_buckets=_n_buckets_for_metric(metric),
                member_weights=member_weight_list,
            )
            spd_mean_obj = {"spds": {m: {"probs": vec} for m, vec in spd_mean.items()}}
            if _has_v2_spds(spd_mean_obj):
                _attach_ensemble_meta(spd_mean_obj, ensemble_meta)

            spd_bm_obj, diag_bm = _build_bayesmc_spd_obj(
                voting_spds,
                anchor_month=anchor_month,
                specs_used=voting_specs,
                n_buckets=_n_buckets_for_metric(metric),
                member_weights=member_weights_by_key,
            )
            if _has_v2_spds(spd_bm_obj):
                spd_bm_obj.setdefault("bayesmc_diag", diag_bm)
                _attach_ensemble_meta(spd_bm_obj, ensemble_meta)

            missing_months: list[str] = []
            if isinstance(diag_bm, dict):
                missing_months = diag_bm.get("missing_months") or []

            mean_has_spds = _has_v2_spds(spd_mean_obj)
            bayesmc_has_spds = _has_v2_spds(spd_bm_obj)

            if not bayesmc_has_spds and mean_has_spds:
                fallback_diag: dict[str, object] = {
                    "status": "fallback_to_mean",
                    "original_bayesmc_status": diag_bm.get("status") if isinstance(diag_bm, dict) else None,
                }
                if missing_months:
                    fallback_diag["missing_months"] = missing_months
                explanation_parts = [
                    "fallback_to_mean: BayesMC produced no SPD; wrote mean SPD as fallback.",
                    f"bayesmc_status={fallback_diag.get('original_bayesmc_status')}",
                ]
                if missing_months:
                    explanation_parts.append(f"missing_months={missing_months}")
                spd_bm_obj = {
                    "spds": spd_mean_obj.get("spds"),
                    "bayesmc_diag": fallback_diag,
                    "human_explanation": " ".join(explanation_parts),
                }
                _attach_ensemble_meta(spd_bm_obj, ensemble_meta)
                bayesmc_has_spds = _has_v2_spds(spd_bm_obj)

            debug_tag = "insufficient_month_coverage" if missing_months else "missing_spds"
            debug_payload = raw_texts[0] if raw_texts else ""
            if not debug_payload:
                debug_payload = json.dumps(
                    {
                        "missing_months": missing_months,
                        "bayesmc_diag": diag_bm,
                        "ensemble_meta": ensemble_meta,
                    }
                )

            insufficient_coverage = int(ensemble_meta.get("n_models_ok") or 0) < 2
            coverage_reason = "insufficient ensemble coverage" if insufficient_coverage else "missing spds"

            if mean_has_spds:
                _write_spd_outputs(
                    run_id,
                    question_row,
                    spd_mean_obj,
                    resolution_source=resolution_source,
                    usage=usage or {},
                    model_name="ensemble_mean_v2",
                )
                _maybe_write_anchored(
                    run_id, question_row, rec, spd_mean,
                    track=1, resolution_source=resolution_source, usage=usage or {},
                )
            else:
                reason_mean = _append_ensemble_meta(coverage_reason, ensemble_meta_str)
                _write_spd_raw_text(run_id, qid, debug_tag, debug_payload)
                debug_written = True
                _record_no_forecast(
                    run_id,
                    qid,
                    iso3,
                    hz,
                    metric,
                    reason_mean,
                    model_name="ensemble_mean_v2",
                    raw_debug_written=debug_written,
                )

            if bayesmc_has_spds:
                _write_spd_outputs(
                    run_id,
                    question_row,
                    spd_bm_obj,
                    resolution_source=resolution_source,
                    usage=usage or {},
                    model_name="ensemble_bayesmc_v2",
                )
            else:
                reason_bm = coverage_reason
                tag = debug_tag
                if missing_months:
                    reason_bm = f"BayesMC produced insufficient month coverage; missing_months={missing_months}"
                    tag = "insufficient_month_coverage"
                reason_bm = _append_ensemble_meta(reason_bm, ensemble_meta_str)
                _write_spd_raw_text(run_id, qid, tag, debug_payload)
                debug_written = True
                _record_no_forecast(
                    run_id,
                    qid,
                    iso3,
                    hz,
                    metric,
                    reason_bm,
                    model_name="ensemble_bayesmc_v2",
                    raw_debug_written=debug_written,
                )

            _maybe_write_event_anchored(run_id, rec, track=1)
            return

        if use_bayesmc:
            specs_active, specs_source = _select_spd_specs_for_run()
            spd_obj, usage, raw_calls, ensemble_meta, per_model_spds_bm, specs_used_bm = await _call_spd_bayesmc_v2(
                prompt,
                run_id=run_id,
                question_id=qid,
                hs_run_id=hs_run_id,
                anchor_month=anchor_month,
                specs=specs_active,
                iso3=iso3,
                hazard_code=hz,
                metric=metric,
                wording=wording,
                batch_family="spd_v2",
                cache_prefix=spd_cache_prefix,
                prompt_cache_key=spd_prompt_cache_key,
                recal_versions=(prior_anchor_block_version(rec), rc_guidance_version(track=1, question_id=rec.get("question_id"))),
            )
            if _batch_submit_active():
                # Members were enqueued as Batch-API requests; parsing,
                # aggregation and writes happen in the collect phase. Without
                # this guard the bayesmc-only path ran every member SYNC at
                # full price in the submit phase and the collect phase then
                # paid for the whole ensemble a second time.
                return
            if member_spds_snapshot is None:
                member_spds_snapshot = per_model_spds_bm
                member_specs_snapshot = specs_used_bm
                member_raw_calls_snapshot = raw_calls

            if not members_written:
                _write_spd_members_v2_to_db(
                    run_id=run_id,
                    question_row=rec,
                    specs_used=member_specs_snapshot or specs_used_bm,
                    per_model_spds=member_spds_snapshot or per_model_spds_bm,
                    raw_calls=member_raw_calls_snapshot or raw_calls,
                    resolution_source=resolution_source,
                    rc_guidance=rc_guidance_version(track=1, question_id=rec.get("question_id")),
                    base_rate_block_version=prior_anchor_block_version(rec),
                    recalibrate=True,
                )
                members_written = True
            raw_texts = [str(rc.get("text") or "") for rc in raw_calls if isinstance(rc, dict)]
            text = json.dumps(spd_obj)

            ensemble_meta_str = _format_ensemble_meta(ensemble_meta)
            if specs_source:
                ensemble_meta_str = f"{ensemble_meta_str} | specs_source={specs_source}"
            bayesmc_diag = {}
            try:
                diag_from_meta = ensemble_meta.get("bayesmc_diag")
                if isinstance(diag_from_meta, dict):
                    bayesmc_diag = diag_from_meta
            except Exception:
                bayesmc_diag = {}

            # If BayesMC yields no SPD months, treat as missing spds (same contract as v2 path).
            if int((ensemble_meta or {}).get("n_models_ok") or 0) < 2:
                if raw_texts and raw_texts[0].strip():
                    _write_spd_raw_text(run_id, qid, "missing_spds", raw_texts[0])
                    reason = "missing spds"
                else:
                    diag = {
                        "status": "no_active_models_or_no_calls",
                        "reason": "BayesMC had <2 ok models and no raw model text captured",
                        "n_raw_calls": len(raw_calls or []),
                        "ensemble_meta": ensemble_meta or {},
                    }
                    _write_spd_raw_text(run_id, qid, "no_active_models", json.dumps(diag))
                    reason = "no active ensemble models"

                reason = _append_ensemble_meta(reason, ensemble_meta_str)
                _record_no_forecast(
                    run_id,
                    qid,
                    iso3,
                    hz,
                    metric,
                    reason,
                    model_name="ensemble_bayesmc_v2",
                    raw_debug_written=True,
                )
                return

            if not spd_obj:
                first_text = ""
                if raw_texts:
                    first_text = raw_texts[0]
                elif text:
                    first_text = str(text)
                missing_months = []
                if isinstance(bayesmc_diag, dict):
                    missing_months = bayesmc_diag.get("missing_months") or []
                if missing_months:
                    reason = f"BayesMC produced insufficient month coverage; missing_months={missing_months}"
                    diag_text = json.dumps(
                        {
                            "missing_months": missing_months,
                            "bayesmc_diag": bayesmc_diag,
                        }
                    )
                    _write_spd_raw_text(
                        run_id,
                        qid,
                        "insufficient_month_coverage",
                        diag_text if diag_text else first_text,
                    )
                else:
                    reason = "missing spds"
                    _write_spd_raw_text(run_id, qid, "missing_spds", first_text)

                reason = _append_ensemble_meta(reason, ensemble_meta_str)
                _record_no_forecast(
                    run_id,
                    qid,
                    iso3,
                    hz,
                    metric,
                    reason,
                    model_name="ensemble_bayesmc_v2",
                    raw_debug_written=True,
                )
                return

            logged_any_spd_call = False

            for call in raw_calls:
                ms = call.get("model_spec")
                if not isinstance(ms, ModelSpec):
                    continue
                await log_forecaster_llm_call(
                    run_id=run_id,
                    question_id=qid,
                    iso3=iso3,
                    hazard_code=hz,
                    metric=metric,
                    model_spec=ms,
                    prompt_text=call.get("sent_prompt") or prompt,
                    response_text=str(call.get("text") or ""),
                    usage=call.get("usage") or {},
                    error_text=str(call.get("error")) if call.get("error") else None,
                    phase="spd_v2",
                    call_type="spd_v2",
                    hs_run_id=hs_run_id,
                )
                logged_any_spd_call = True

            if not logged_any_spd_call:
                fallback = raw_calls[0] if raw_calls else {}
                await log_forecaster_llm_call(
                    run_id=run_id,
                    question_id=qid,
                    iso3=iso3,
                    hazard_code=hz,
                    metric=metric,
                    model_spec=fallback.get("model_spec")
                    if isinstance(fallback.get("model_spec"), ModelSpec)
                    else None,
                    prompt_text=fallback.get("sent_prompt") or prompt,
                    response_text=str(fallback.get("text") or ""),
                    usage=fallback.get("usage") or {},
                    error_text=(
                        str(fallback.get("error"))
                        if fallback.get("error")
                        else "bayesmc: no ensemble members"
                    ),
                    phase="spd_v2",
                    call_type="spd_v2",
                    hs_run_id=hs_run_id,
                )
        else:
            if _batch_submit_active():
                # This single-model branch has no batch family, so its call
                # would run synchronously at full price INSIDE the submit
                # phase and then write a forecast the collect phase pays for
                # again. Only reachable when PYTHIA_SPD_V2_WRITE_BOTH and
                # PYTHIA_SPD_V2_USE_BAYESMC are both off, which the production
                # workflow never does; guarded so a config change cannot
                # double-charge the ensemble silently.
                LOG.warning(
                    "SPD submit phase: %s would take the un-batched single-model path; "
                    "skipping it here (set PYTHIA_SPD_V2_WRITE_BOTH=1 to batch it)",
                    qid,
                )
                return
            text, usage, error, ms = await _call_spd_model_compat(
                prompt,
                run_id=run_id,
                question_id=qid,
                iso3=iso3,
                hazard_code=hz,
                metric=metric,
                anchor_month=anchor_month,
                wording=wording,
            )

            sent_prompt_direct = (
                usage.pop("sent_prompt_text", None) if isinstance(usage, dict) else None
            )
            await log_forecaster_llm_call(
                run_id=run_id,
                question_id=qid,
                iso3=iso3,
                hazard_code=hz,
                metric=metric,
                model_spec=ms,
                prompt_text=sent_prompt_direct or prompt,
                response_text=text or "",
                usage=usage,
                error_text=str(error) if error else None,
                phase="spd_v2",
                hs_run_id=hs_run_id,
            )

            if error or not text or not text.strip():
                _record_no_forecast(
                    run_id,
                    qid,
                    iso3,
                    hz,
                    metric,
                    f"LLM error or empty response: {error or 'no text'}",
                )
                return

            try:
                spd_obj = _safe_json_loads(text)
            except json.JSONDecodeError as exc:
                raw_dir = Path("debug/spd_raw")
                raw_dir.mkdir(parents=True, exist_ok=True)
                raw_path = raw_dir / f"{run_id}__{qid}.txt"
                raw_path.write_text(text or "", encoding="utf-8")
                logging.error(
                    "SPD JSON decode failed for %s: %s (saved to %s)", qid, exc, raw_path
                )
                _record_no_forecast(run_id, qid, iso3, hz, metric, f"bad SPD JSON: {exc}")
                return

        if not isinstance(spd_obj, dict) or "spds" not in spd_obj:
            first_text = text or ""
            if raw_calls:
                first_text = str(raw_calls[0].get("text") or "")
            raw_path = _write_spd_raw_text(run_id, qid, "missing_spds", first_text)
            LOG.error(
                "SPD JSON missing 'spds' key for %s (saved raw text to %s)",
                qid,
                raw_path,
            )
            _record_no_forecast(
                run_id,
                qid,
                iso3,
                hz,
                metric,
                "missing spds",
                raw_debug_written=True,
            )
            return

        spds = spd_obj.get("spds") or {}
        if not spds:
            raw_dir = Path("debug/spd_raw")
            raw_dir.mkdir(parents=True, exist_ok=True)
            raw_path = raw_dir / f"{run_id}__{qid}_empty_spds.txt"
            raw_path.write_text(text or "", encoding="utf-8")
            LOG.error(
                "SPD JSON contained empty 'spds' for %s (saved raw text to %s)",
                qid,
                raw_path,
            )
            _record_no_forecast(run_id, qid, iso3, hz, metric, "empty spds")
            return

        _write_spd_outputs(
            run_id,
            question_row,
            spd_obj,
            resolution_source=resolution_source,
            usage=usage or {},
            model_name="ensemble_bayesmc_v2" if use_bayesmc else "ensemble",
        )

    except Exception:
        LOG.exception("SPD v2 failed for question_id=%s", qid)

def _maybe_dump_raw_gtmc1(content: str, *, run_id: str, question_id: str) -> Optional[str]:
    """
    If PYTHIA_DEBUG_RAW=1, write the raw LLM JSON-ish text we received for the
    GTMC1 actor table to a file in gtmc_logs/ and return the path. Otherwise None.
    """
    if os.getenv("PYTHIA_DEBUG_RAW", "0") != "1":
        return None
    try:
        os.makedirs("gtmc_logs", exist_ok=True)
        path = os.path.join("gtmc_logs", f"{run_id}_q{question_id}_actors_raw.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path
    except Exception:
        return None


def _resolve_member_weights(
    specs_used: list[ModelSpec],
    hazard_code: str,
    metric: str,
) -> tuple[Optional[Dict[str, float]], list[str], Optional[list[float]]]:
    """Resolve calibration weights for the given ensemble members.

    Returns ``(weights_by_key, keys, weights_list)`` where ``keys`` is the
    disambiguated member key per spec (index-aligned with ``specs_used``),
    ``weights_by_key`` maps those keys to weights for BayesMC, and
    ``weights_list`` is the same weights index-aligned for the mean
    aggregation. Both weight values are ``None`` when weighting is disabled
    or no stored weight matches any member.

    Stored calibration weights are keyed by member display name — the plain
    spec name ('Claude') or the disambiguated 'Name (model_id)' form used
    when two specs share a name; both are tried. Members without a stored
    weight take a family predecessor's weight when one is stored, otherwise
    the mean of the matched weights (neutral). Weights are rescaled to mean 1.0 across
    members so the total BayesMC evidence mass stays comparable to the
    unweighted case (softmax weights sum to 1 and would otherwise shrink
    the evidence relative to the prior).
    """
    keys = [_member_weight_key(ms) for ms in specs_used]
    if not specs_used or not _calibration_weights_enabled():
        return None, keys, None

    cache_key = ((hazard_code or "").upper(), (metric or "").upper())
    with _CALIB_WEIGHTS_LOCK:
        if cache_key not in _CALIB_WEIGHTS_CACHE:
            try:
                _CALIB_WEIGHTS_CACHE[cache_key] = _load_calibration_weights_db(
                    hazard_code, metric
                )
            except Exception:
                _CALIB_WEIGHTS_CACHE[cache_key] = None
        stored = _CALIB_WEIGHTS_CACHE[cache_key]
    if not stored:
        return None, keys, None

    try:
        from pythia.llm_profiles import family_predecessors as _family_predecessors
    except Exception:  # noqa: BLE001
        _family_predecessors = lambda _mid: []  # noqa: E731

    raw: list[Optional[float]] = []
    matched = 0
    for ms, key in zip(specs_used, keys):
        w = stored.get(key)
        if w is None:
            w = stored.get(getattr(ms, "name", ""))
        if w is None:
            # A new version of a model family takes its predecessor's stored
            # weight until calibration has run with it in the lineup.
            for pred in _family_predecessors(getattr(ms, "model_id", "")):
                if stored.get(pred) is not None:
                    w = stored.get(pred)
                    LOG.info(
                        "Calibration weight for %s carried over from %s", key, pred
                    )
                    break
        if w is None:
            raw.append(None)
        else:
            try:
                raw.append(max(float(w), 0.0))
                matched += 1
            except Exception:
                raw.append(None)

    if matched == 0:
        return None, keys, None

    # A member with no stored weight takes the mean of the matched members'
    # weights, i.e. neutral. It used to take 1.0 against stored shares that
    # sum to 1 across the lineup (about 0.2 each), so after rescaling an
    # unknown member outweighed each known one about fivefold.
    known = [w for w in raw if w is not None]
    neutral = sum(known) / len(known)
    raw = [neutral if w is None else w for w in raw]

    mean_w = sum(raw) / len(raw)
    if mean_w <= 0.0:
        return None, keys, None
    scaled = [w / mean_w for w in raw]

    weights_by_key = {k: w for k, w in zip(keys, scaled)}
    return weights_by_key, keys, scaled


def _expected_spd_model_ids() -> list[str]:
    spec_override = os.getenv("PYTHIA_SPD_ENSEMBLE_SPECS", "").strip()
    specs = parse_ensemble_specs(spec_override) if spec_override else SPD_ENSEMBLE
    model_ids = sorted({spec.model_id for spec in specs if getattr(spec, "model_id", "")})
    return list(model_ids)


def _load_calibration_advice_db(
    hazard_code: str,
    metric: str,
) -> Optional[str]:
    try:
        from resolver.db import duckdb_io
    except Exception:
        return None

    hz = (hazard_code or "").upper().strip()
    mt = (metric or "").upper().strip()
    if not hz or not mt:
        return None
    from forecaster.prompts import _advice_blocked

    if _advice_blocked(hz, mt):
        return None

    db_url = _pythia_db_url_from_config() or os.getenv("RESOLVER_DB_URL", "").strip()
    if not db_url:
        return None

    conn = None
    try:
        conn = duckdb_io.get_db(db_url)
    except Exception:
        return None

    try:
        row = conn.execute(
            """
            SELECT advice
            FROM calibration_advice
            WHERE hazard_code = ? AND metric = ?
            ORDER BY as_of_month DESC
            LIMIT 1
            """,
            [hz, mt],
        ).fetchone()
        if not row:
            return None
        advice = row[0]
        return str(advice)
    except Exception:
        return None
    finally:
        try:
            duckdb_io.close_db(conn)
        except Exception:
            pass

def _choose_weights_for_question(
    calib: Dict[str, Any],
    class_primary: str,
    qtype: str,
    ensemble_specs: List[ModelSpec] | None = None,
) -> Tuple[Dict[str, float], str]:
    model_names = [ms.name for ms in (ensemble_specs or DEFAULT_ENSEMBLE)]
    # 1) class-conditional
    try:
        by_class = calib.get("by_class", {})
        w = by_class.get(class_primary or "", {}).get(qtype, {})
        if isinstance(w, dict) and w:
            out = {m: float(w.get(m, 0.0)) for m in model_names}
            s = sum(out.values()) or 0.0
            if s > 0:
                return out, f"class_conditional:{class_primary}:{qtype}"
    except Exception:
        pass
    # 2) global
    try:
        glob = calib.get("global", {})
        w = glob.get(qtype, {})
        if isinstance(w, dict) and w:
            out = {m: float(w.get(m, 0.0)) for m in model_names}
            s = sum(out.values()) or 0.0
            if s > 0:
                return out, f"global:{qtype}"
    except Exception:
        pass
    # 3) uniform
    return ({m: 1.0 for m in model_names}, "uniform")

# --------------------------------------------------------------------------------
# Shape helpers
# --------------------------------------------------------------------------------

def _get_possibilities(q: dict) -> dict:
    return (q.get("possibilities") or q.get("range") or {})

def _get_options_list(q: dict) -> List[str]:
    if isinstance(q.get("options"), list):
        out = []
        for opt in q["options"]:
            if isinstance(opt, dict):
                out.append(str(opt.get("label") or opt.get("name") or ""))
            else:
                out.append(str(opt))
        return out
    poss = _get_possibilities(q)
    if isinstance(poss.get("options"), list):
        return [str(x.get("name") if isinstance(x, dict) else x) for x in poss["options"]]
    if isinstance(poss.get("scale", {}).get("options"), list):
        return [str(x.get("name") if isinstance(x, dict) else x) for x in poss["scale"]["options"]]
    return []

def _is_discrete(q: dict) -> bool:
    poss = _get_possibilities(q)
    q_type = (poss.get("type") or q.get("type") or "").lower()
    if q_type == "discrete":
        return True
    if q_type == "numeric" and isinstance(poss.get("scale", {}).get("values"), list):
        return True
    return False

def _discrete_values(q: dict) -> List[float]:
    poss = _get_possibilities(q)
    values = poss.get("scale", {}).get("values") or poss.get("values")
    if not values:
        return []
    return [float(v) for v in values]

# --------------------------------------------------------------------------------
# Simple, no-BMC fallback aggregators for the diagnostic variant "no_bmc_no_gtmc1"
# --------------------------------------------------------------------------------

def _simple_average_binary(members: List[MemberOutput]) -> Optional[float]:
    vals = [float(m.parsed) for m in members if m.ok and isinstance(m.parsed, (int, float))]
    if not vals:
        return None
    return float(np.mean([max(0.0, min(1.0, v)) for v in vals]))

def _simple_average_mcq(members: List[MemberOutput], n_opts: int) -> Optional[List[float]]:
    vecs: List[List[float]] = []
    for m in members:
        if m.ok and isinstance(m.parsed, list) and len(m.parsed) == n_opts:
            v = np.asarray(m.parsed, dtype=float)
            v = np.clip(v, 0.0, 1.0)
            s = float(v.sum())
            if s > 0:
                vecs.append((v / s).tolist())
    if not vecs:
        return None
    mean = np.mean(np.asarray(vecs), axis=0)
    mean = np.clip(mean, 1e-9, 1.0)
    mean = mean / float(mean.sum())
    return mean.tolist()

def _simple_average_numeric(members: List[MemberOutput]) -> Optional[Dict[str, float]]:
    p10s, p50s, p90s = [], [], []
    for m in members:
        if m.ok and isinstance(m.parsed, dict):
            d = m.parsed
            if "P10" in d and "P90" in d:
                p10s.append(float(d["P10"]))
                p90s.append(float(d["P90"]))
                p50s.append(float(d.get("P50", 0.5*(float(d["P10"]) + float(d["P90"])))))
    if not p10s:
        return None
    return {
        "P10": float(np.mean(p10s)),
        "P50": float(np.mean(p50s)) if p50s else 0.5 * (float(np.mean(p10s)) + float(np.mean(p90s))),
        "P90": float(np.mean(p90s)),
    }

# ==============================================================================
# CLI entrypoint
# ==============================================================================

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Forecaster runner")
    p.add_argument(
        "--mode",
        default="pythia",
        choices=["pythia", "test_questions"],
        help=(
            "Question source: 'pythia' (DuckDB questions table) or "
            "'test_questions' (local JSON)."
        ),
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help=(
            "Max questions to forecast. If <= 0, no limit is applied (all questions "
            "from the current HS epoch)."
        ),
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help=(
            "Optional batch size for SPD v2. If > 0, Research/SPD/Scenario will "
            "run in batches of this many questions; otherwise all questions are "
            "processed in a single batch."
        ),
    )
    p.add_argument("--purpose", default="ad_hoc", help="String tag recorded in CSV/logs")
    p.add_argument(
        "--questions-file",
        default="data/test_questions.json",
        help="When --mode test_questions, path to JSON payload",
    )
    p.add_argument(
        "--iso3",
        type=str,
        default="",
        help=(
            "Optional comma-separated list of ISO3 codes to forecast "
            "(e.g. 'ETH,SOM'). If omitted, SPD v2 defaults to all countries "
            "present in hs_triage for the chosen HS epoch."
        ),
    )
    p.add_argument(
        "--hs-run-id",
        type=str,
        default="",
        help=(
            "Optional HS run id (hs_run_id) to use as epoch for SPD v2. "
            "If omitted, the latest hs_run_id in hs_runs/hs_triage is used."
        ),
    )
    p.add_argument(
        "--phase",
        default="full",
        choices=["full", "submit", "collect"],
        help=(
            "Batch-API phasing: 'full' (default) runs everything synchronously "
            "as before; 'submit' builds prompts and submits provider Batch-API "
            "requests then exits; 'collect' replays collected batch results "
            "(sync fallback per missing item) and writes forecasts. submit/"
            "collect also require PYTHIA_BATCH_API_ENABLED=1 to batch anything."
        ),
    )
    p.add_argument(
        "--pipeline-id",
        type=str,
        default="",
        help=(
            "Staged-pipeline id shared by the submit and collect phases "
            "(minted as pl_<epoch-seconds> by submit when omitted)."
        ),
    )
    return p.parse_args()

def main() -> None:
    global _IS_TEST, _FORECAST_PHASE, _BATCH_PIPELINE_ID
    _IS_TEST = is_test_mode()

    args = _parse_args()
    # A minimum member share outside 0 to 1 stops the run here: the writers
    # below swallow their own errors and would publish the fallback instead.
    from pythia import config as _pythia_config
    from pythia import member_share as _member_share

    _member_share.validate_config(_pythia_config.load())
    _member_share.env_share()
    _FORECAST_PHASE = getattr(args, "phase", "full") or "full"
    _BATCH_PIPELINE_ID = (getattr(args, "pipeline_id", "") or "").strip() or None
    if _FORECAST_PHASE == "submit" and not _BATCH_PIPELINE_ID:
        _BATCH_PIPELINE_ID = f"pl_{int(time.time())}"
    if _FORECAST_PHASE == "collect" and not _BATCH_PIPELINE_ID:
        # Custom ids are pipeline-scoped; a collect without the pipeline id
        # would miss every replay and silently re-run the whole ensemble
        # synchronously at full price.
        print("[fatal] --phase collect requires --pipeline-id")
        return
    print("🚀 Forecaster ensemble starting…")
    print(f"Mode: {args.mode} | Limit: {args.limit} | Purpose: {args.purpose}")
    if _FORECAST_PHASE != "full":
        print(f"[batch] phase={_FORECAST_PHASE} pipeline_id={_BATCH_PIPELINE_ID}")

    def _run_v2_pipeline():
        ensure_schema()
        # Weights may have been recomputed since this process started.
        _reset_calibration_weights_cache()
        reset_member_calibration_advice_cache()

        # Parse iso3 filter from CLI
        iso3_filter: Optional[set[str]] = None
        if args.iso3:
            iso3_filter = {
                code.strip().upper()
                for code in args.iso3.split(",")
                if code.strip()
            } or None

        # Determine HS epoch (hs_run_id) to use
        con = connect(read_only=True)
        try:
            hs_run_id = _select_hs_run_id_for_forecast(
                con,
                explicit=(args.hs_run_id or None),
            )
            if not hs_run_id:
                print("[fatal] No HS epoch (hs_run_id) found; cannot run SPD v2.")
                return

            print(f"[v2] Using HS epoch hs_run_id={hs_run_id}")
            rows = con.execute(
                """
                SELECT DISTINCT iso3
                FROM hs_triage
                WHERE run_id = ?
                ORDER BY iso3
                """,
                [hs_run_id],
            ).fetchall()
            epoch_iso3s = {row[0] for row in rows}

            if iso3_filter:
                allowed_iso3s = (
                    epoch_iso3s & iso3_filter if epoch_iso3s else iso3_filter
                )
            else:
                allowed_iso3s = epoch_iso3s

            if not allowed_iso3s:
                print(
                    f"[fatal] No iso3s to forecast for hs_run_id={hs_run_id} (allowed_iso3s empty)."
                )
                return

            raw_rows = _select_run_question_rows(
                con, hs_run_id, allowed_iso3s, limit=args.limit
            )
        finally:
            con.close()

        questions = [
            dict(
                zip(
                    [
                        "question_id",
                        "hs_run_id",
                        "iso3",
                        "hazard_code",
                        "metric",
                        "target_month",
                        "window_start_date",
                        "window_end_date",
                        "wording",
                        "track",
                    ],
                    row,
                )
            )
            for row in raw_rows
        ]

        if not questions:
            print("[fatal] No questions selected for SPD v2; nothing to forecast.")
            return

        run_id = f"fc_{int(time.time())}"
        if _batch_collect_active() and _BATCH_PIPELINE_ID:
            run_id = _collect_phase_ingest(
                _batch_con(),
                pipeline_id=_BATCH_PIPELINE_ID,
                run_id=run_id,
                hs_run_id=hs_run_id,
            )
        os.environ["PYTHIA_FORECASTER_RUN_ID"] = run_id
        reset_provider_failures_for_run(run_id)
        # Which HS run this forecaster run served: the bundles, Sibyl and the
        # interpreter map a forecaster run back to its HS run through this.
        try:
            _link_con = connect()
            try:
                stamp_forecaster_run(
                    _link_con,
                    hs_run_id=hs_run_id,
                    forecaster_run_id=run_id,
                    question_ids=[q["question_id"] for q in questions],
                )
            finally:
                _link_con.close()
        except Exception as exc:  # noqa: BLE001 - a link must never stop a forecast
            print(f"[warn] run_questions: forecaster run not stamped: {exc}")
        n_track1 = sum(1 for q in questions if q.get("track") == 1)
        n_track2 = sum(1 for q in questions if q.get("track") == 2)
        print(f"[v2] run_id={run_id} | questions={len(questions)} (track1={n_track1}, track2={n_track2})")
        _init_prompt_lane_selection(run_id, questions)

        async def _run_v2_pipeline_async() -> None:
            spd_sem = asyncio.Semaphore(MAX_SPD_WORKERS)
            question_start_ms: dict[str, int] = {}
            expected_model_ids = _expected_spd_model_ids()

            def _record_question_run_metrics(q: dict, *, start_ms: int) -> None:
                qid = str(q.get("question_id") or "")
                if not qid:
                    return
                finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
                wall_ms = int(time.time() * 1000) - int(start_ms)
                started_at = datetime.utcfromtimestamp(start_ms / 1000.0)
                cost_usd = 0.0
                ok_model_ids: list[str] = []
                con = pythia_connect(read_only=False)
                try:
                    ensure_schema(con)
                    row = con.execute(
                        """
                        SELECT COALESCE(SUM(cost_usd), 0.0)
                        FROM llm_calls
                        WHERE run_id = ? AND question_id = ?
                        """,
                        [run_id, qid],
                    ).fetchone()
                    if row:
                        cost_usd = float(row[0] or 0.0)
                    ok_rows = con.execute(
                        """
                        SELECT DISTINCT model_id
                        FROM llm_calls
                        WHERE run_id = ?
                          AND question_id = ?
                          AND call_type IN ('spd_v2', 'binary_v2')
                          AND (error_text IS NULL OR error_text = '')
                          AND model_id IS NOT NULL
                          AND model_id <> ''
                        ORDER BY model_id
                        """,
                        [run_id, qid],
                    ).fetchall()
                    ok_model_ids = [str(r[0]) for r in ok_rows if r and r[0]]
                    # A billed call whose output never became a forecast is
                    # NOT an ok member: on 2026-09-01 three members failed
                    # JSON parsing after status='ok' calls and the metrics
                    # still said 5/5. Require a complete, ok SPD in
                    # forecasts_raw (every window month) for the model to
                    # count. Track 2 and legacy DBs (no rows for this
                    # question) keep the llm_calls answer.
                    try:
                        raw_rows = con.execute(
                            """
                            SELECT model_name, COUNT(DISTINCT month_index)
                            FROM forecasts_raw
                            WHERE run_id = ? AND question_id = ?
                              AND status = 'ok' AND month_index IS NOT NULL
                            GROUP BY model_name
                            """,
                            [run_id, qid],
                        ).fetchall()
                        complete = {
                            str(r[0]) for r in raw_rows
                            if r and r[0] and int(r[1] or 0) >= NUM_HORIZONS
                        }
                        any_member_rows = con.execute(
                            "SELECT COUNT(*) FROM forecasts_raw WHERE run_id = ? AND question_id = ?",
                            [run_id, qid],
                        ).fetchone()
                        if any_member_rows and int(any_member_rows[0] or 0) > 0:
                            ok_model_ids = [m for m in ok_model_ids if m in complete]
                    except Exception as exc:  # noqa: BLE001
                        LOG.debug("forecasts_raw completeness probe failed for %s: %s", qid, exc)
                    missing_model_ids = sorted(set(expected_model_ids) - set(ok_model_ids))
                    con.execute(
                        "DELETE FROM question_run_metrics WHERE run_id = ? AND question_id = ?",
                        [run_id, qid],
                    )
                    con.execute(
                        """
                        INSERT INTO question_run_metrics (
                            run_id, question_id, iso3, hazard_code, metric,
                            started_at_utc, finished_at_utc, wall_ms, cost_usd,
                            n_spd_models_expected, n_spd_models_ok, missing_model_ids_json, is_test
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            run_id,
                            qid,
                            (q.get("iso3") or ""),
                            (q.get("hazard_code") or ""),
                            (q.get("metric") or ""),
                            started_at,
                            finished_at,
                            wall_ms,
                            cost_usd,
                            len(expected_model_ids),
                            len(ok_model_ids),
                            json.dumps(missing_model_ids, ensure_ascii=False),
                            _IS_TEST,
                        ],
                    )
                finally:
                    con.close()

            # DEPRECATED: _run_research_for_question is no longer called. Scheduled for removal.
            async def _research_task(q: dict) -> None:
                qid = str(q.get("question_id") or "")
                iso3 = (q.get("iso3") or "").upper()
                hz = (q.get("hazard_code") or "").upper()
                metric = q.get("metric") or "PA"
                # Persist minimal placeholder — no web search calls
                try:
                    con = connect(read_only=False)
                    ensure_schema(con)
                    # Delete-first: the staged pipeline runs this task in BOTH
                    # the submit and collect phases under the same run_id (and
                    # a re-dispatched collect runs it again) — a bare INSERT
                    # accumulates duplicate placeholder rows.
                    con.execute(
                        "DELETE FROM question_research WHERE run_id = ? AND question_id = ?",
                        [run_id, qid],
                    )
                    con.execute(
                        """
                        INSERT INTO question_research
                          (run_id, question_id, iso3, hazard_code, metric, research_json,
                           hs_evidence_json, question_evidence_json, merged_evidence_json, is_test)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [run_id, qid, iso3, hz, metric,
                         '{"note": "researcher_retired"}', '{}', '{}', '{}', _IS_TEST],
                    )
                    con.close()
                except Exception:
                    pass

            async def _spd_task(q: dict) -> None:
                qid = str(q.get("question_id") or "")
                if qid and qid not in question_start_ms:
                    question_start_ms[qid] = int(time.time() * 1000)
                if not _question_needs_spd(run_id, q):
                    start_ms = question_start_ms.get(qid or "")
                    if start_ms is not None:
                        _record_question_run_metrics(q, start_ms=start_ms)
                    return
                async with spd_sem:
                    track_val = q.get("track")
                    if track_val == 2:
                        await _run_track2_spd_for_question(run_id, q)
                    else:
                        await _run_spd_for_question(run_id, q)
                    _stamp_advice_arm(run_id, qid, q)
                    _stamp_rc_shift_arm(run_id, qid, q)
                    _stamp_adversarial_arm(run_id, qid, q)
                if not qid:
                    return
                start_ms = question_start_ms.get(qid)
                if start_ms is None:
                    return
                _record_question_run_metrics(q, start_ms=start_ms)

            if args.batch_size and args.batch_size > 0:
                batch_size = max(1, args.batch_size)
            else:
                batch_size = len(questions) or 1

            for start_idx in range(0, len(questions), batch_size):
                batch = questions[start_idx : start_idx + batch_size]
                print(
                    f"[v2] Processing batch {start_idx // batch_size + 1} "
                    f"({len(batch)} question(s)) / total {len(questions)}"
                )

                await asyncio.gather(*(_research_task(q) for q in batch))
                await asyncio.gather(*(_spd_task(q) for q in batch))

        asyncio.run(_run_v2_pipeline_async())
        _adv_line = adversarial_arm_summary_line()
        if _adv_line:
            print(_adv_line)
        _lane_line = prompt_lanes_summary_line()
        if _lane_line:
            print(_lane_line)
            try:
                _diag = Path("diagnostics")
                if _diag.is_dir():
                    (_diag / f"prompt_lanes__{run_id}.json").write_text(
                        json.dumps(lane_diagnostics(), indent=2, default=str), encoding="utf-8"
                    )
            except Exception:  # noqa: BLE001
                pass
        if _batch_collect_active():
            # Lane batches still running at the end of collect are cancelled
            # and their lanes stay unfinished: a paired shadow never pays twice.
            try:
                from forecaster.prompt_lanes import collect_lane_batches

                print(f"[batch] prompt-lane final: {collect_lane_batches(_batch_con(), _BATCH_PIPELINE_ID, final=True)}")
            except Exception as exc:  # noqa: BLE001
                LOG.warning("prompt-lane final collection skipped: %s", exc)

        if _batch_submit_active():
            # Submit the enqueued member calls as provider batches and stop —
            # the poller dispatches the collect phase when they finish.
            from pythia import llm_batch  # noqa: PLC0415

            con_b = _batch_con()
            created: list[str] = []
            n_groups = 0
            n_failed = 0
            for family in ("spd_v2", "binary_v2", "track2_spd", "spd_lane"):
                report = llm_batch.submit_pending_report(
                    con_b,
                    family=family,
                    pipeline_id=_BATCH_PIPELINE_ID or run_id,
                    stage="fc_submit",
                    run_id=run_id,
                    hs_run_id=hs_run_id,
                )
                created += report.created
                n_groups += report.n_groups
                n_failed += len(report.failed)
                if report.n_groups:
                    print(report.summary_line())
            print(f"[batch] submitted {len(created)} of {n_groups} provider batch(es): {created}")
            if n_failed:
                # A submit that created fewer batches than it wanted must say
                # so where a person looks: the rows stay pending, the collect
                # stage re-batches them, and the fallback after that is full
                # price. The stage itself stays green (the DB is its output).
                llm_batch.gh_annotation(
                    "warning",
                    "Batch submit incomplete",
                    f"{n_failed} of {n_groups} provider batch(es) could not be submitted "
                    f"({len(created)} created); their rows stay pending and the collect "
                    "stage re-batches them before any sync fallback",
                )
            # Machine-readable markers for the workflow step.
            print(f"BATCH_PIPELINE_ID={_BATCH_PIPELINE_ID or run_id}")
            print(f"FC_RUN_ID={run_id}")
            return

        from pythia import cycle_budget

        if cycle_budget.ask("scenarios", run_id=run_id).run:
            run_scenarios_for_run(run_id)

    try:
        _run_v2_pipeline()
    except KeyboardInterrupt:
        print("Interrupted by user.")
    except Exception as e:
        print(f"[fatal] {type(e).__name__}: {str(e)[:200]}")
        raise
    finally:
        # Checkpoint the batch-state writes before the workflow uploads the
        # DB (the staged artifact excludes the .wal file).
        global _BATCH_CON
        if _BATCH_CON is not None:
            try:
                _BATCH_CON.close()
            except Exception:  # noqa: BLE001
                pass
            _BATCH_CON = None


if __name__ == "__main__":
    main()
