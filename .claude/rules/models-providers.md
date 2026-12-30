---
paths:
  - "pythia/config.yaml"
  - "pythia/model_costs.json"
  - "pythia/llm_profiles.py"
  - "pythia/forecast_names.py"
  - "forecaster/providers.py"
  - "forecaster/cli.py"
  - "forecaster/ensemble.py"
  - "forecaster/aggregate.py"
  - "forecaster/aggregators.py"
  - "forecaster/llm_logging.py"
  - "horizon_scanner/llm_logging.py"
  - "pythia/web_research/backends/**"
  - "scripts/ci/provider_preflight.py"
---

# Models, providers, prices and ensemble members

Governs model swaps, request bodies, prices, truncation and member weights. The stories behind these rules are in `docs/failure_modes/`.

- A provider refusal that a pause cannot clear (a usage limit, a refused key) is TERMINAL: no credit-retry pause, and every later call to that provider in the process returns at once (`providers.classify_provider_error`, `TERMINAL_PROVIDER_ERRORS`). It is asked BEFORE a run spends anything (`scripts/ci/provider_preflight.py`), and a blocked provider's member is dropped through `PYTHIA_BLOCK_PROVIDERS`, carried stage to stage in the batch state.
- An Anthropic cache breakpoint sits at the end of the text a whole (hazard, metric, track) group SHARES, never only at the end of the static prefix: the prefix's method and calibration blocks vary with the RC-shift and advice arms, so one breakpoint at its end wrote a separate entry per arm variant (13 Oct 2026: 63 Anthropic SPD calls wrote 287,410 cache tokens and read 19,468). `providers.cache_segments_from_prefix` is the one splitter, used by the sync and batch bodies alike, and binary_v2 marks its static text too (`binary_prompts.binary_cache_prefix`).
- A price that ends on a date carries the date and the price after it (`promo_until`, `list`), so the ledger moves to list on the day without an edit; a promotion written as the price is a price that is wrong from the day it ends.
- An OpenAI answer is read with its `finish_reason`, and a non-terminal one is an error (`truncated: OpenAI finish_reason=length`) the collect stage retries once synchronously, as for Gemini; forecast purposes send an explicit `max_completion_tokens` (`PYTHIA_OPENAI_SPD_MAX_OUTPUT_TOKENS`, 65536), the same in batch and sync bodies. A member kept by salvaging its spds block is stored `spd_json.parse_mode = 'salvaged'` and counted on the bundle's SPD Ensemble line.
- A prompt cache can only be read once one call carrying the prefix has finished — when a family runs synchronously, the first call per (model, prefix) must finish before the rest start, or the hit rate is zero by construction.
- A model answer is read WHOLE and its finish reason is kept: both Gemini readers took `parts[0]`, so five members of the 1 Oct 2026 run were billed in full and stored cut mid-JSON with status ok. A non-terminal finish reason is an error (`truncated: Gemini finishReason=...`) the collect stage retries once synchronously, and the debug bundle names every ok forecast call whose answer will not parse.
- A feature flag that changes REQUESTS must be verified by response telemetry, not by the flag being set.
- A parse failure downstream of a billed LLM call must be logged — `llm_calls.status='ok'` means the HTTP call succeeded, not that the output was used.
- Every ensemble member's own forecast is stored so it can be scored — binary as well as SPD. A member pooled and discarded cannot be told apart from the members that were right.
- A member counts as present only with a complete ok SPD in `forecasts_raw`; any "N/N models" health figure must be computed from what was WRITTEN, never from which calls returned.
- When a response fails to parse, salvage the block that becomes the forecast (`spds`) before discarding the whole — a broken prose field must not cost a paid forecast.
- A shadow ensemble member is removed from the aggregation LISTS, never given weight 0: `aggregate_spd_v2_bayesmc` reads `weight or 1.0`, so a zero weight silently restores the member to full weight. A shadow member is called, written and scored, and it never counts toward `partial_ensemble` or the expected-member count.
- A retired version of a model family leaves the calibration softmax, and its successor inherits its record as a prior worth `CALIBRATION_FAMILY_PRIOR_QUESTIONS` questions, at compute time AND at lookup: a member with no stored weight took 1.0 against stored shares near 0.2, so after rescaling a new version outweighed every known member about fivefold. A member with no weight and no predecessor takes the mean of the matched weights.
- A model swap leaves the new member unscored until its first forecasts resolve; the Performance page must still show it as active (a placeholder row from `active_models`, never absence).
- Never rebuild a `ModelSpec` field-by-field — use `dataclasses.replace()`, or new params are silently dropped at that seam.
- A model swap checks the new model's DEFAULTS as well as what it rejects: Opus 5.5 defaults to effort `medium` where Opus 5 defaulted to `high`, so every call site that relied on the default (the SPD member, Sibyl) pins the level explicitly, and a test holds it there. A swap that changes depth changes every forecast while every forecast still parses.
- A new provider GENERATION is checked against every per-generation gate in the shared body builder before it ships: thinking gate, family classification (timeouts, env fallbacks), accepted levels, sampling params, output ceiling, explicit-cache fields. `_is_gemini_3_family` would have dropped Gemini 4 Argon's `thinking: medium` with no error, and `_google_model_family` would have given it no timeout; the gates are literal prefix tuples (`_GEMINI_THINKING_LEVEL_PREFIXES`, `_GEMINI_NO_SAMPLING_PREFIXES`, `_GEMINI_ALLOWED_THINKING_LEVELS`) and a test holds each new id to them.
- A provider redirect is a model swap: when a provider retires a model id and reroutes its traffic, switch the alias, the fallbacks and the cost entry to the model that answers, and append it to `llm.model_families`, or every row names and prices a model that no longer runs.
- An OpenAI major-version bump extends BOTH literal-prefix tables — `_OPENAI_NO_TEMPERATURE_PREFIXES` in `forecaster/providers.py` and `_REASONING_MODEL_PREFIXES` in `openai_web_search.py` — because "gpt-5" does not match "gpt-6": the first miss 400s every call that sends no effort (the JSON repair), the second lets a reasoning model spend a non-reasoning token ceiling on thinking and return nothing.

## See also

- Batches must hold one model: `batch-pipeline.md`. Which aggregate is published: `references.md`. Corrections fitted per prompt version: `scoring.md`.
