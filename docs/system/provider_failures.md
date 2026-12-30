# Provider refusals, credit retries and the Brave breaker

How this part of Fred works. Moved word for word from `CLAUDE.md` at commit `9f03b7e47f4c`.

## LLM credit-retry safety net

When LLM providers return billing/quota-exhaustion errors (distinct from transient rate limits), a credit-retry wrapper pauses and retries, waiting for auto-recharge. Implemented in `forecaster/providers.py` inside `call_chat_ms`, wrapping the existing transient-retry inner loop.

**Provider-specific config** (`_CREDIT_RETRY_CONFIG`):
- OpenAI: 900s pause, 3 retries (worst-case 45min)
- Anthropic: 300s pause, 3 retries (worst-case 15min)
- Google: 600s pause, 3 retries (worst-case 30min)
- Providers outside the table (none currently) get no credit retry

**Detection** (`_is_billing_error`): Conservative per-provider rules that distinguish billing errors from rate limits. OpenAI: 429 + quota/billing keywords but NOT "rate limit". Anthropic: 400/403 + insufficient/billing/blocked. Google: 429 + RESOURCE_EXHAUSTED + quota/billing. Returns False when uncertain.

**Env-var overrides**: `PYTHIA_CREDIT_RETRY_PAUSE_{PROVIDER}` (seconds), `PYTHIA_CREDIT_RETRY_MAX_{PROVIDER}` (count). E.g. `PYTHIA_CREDIT_RETRY_PAUSE_OPENAI=600` reduces OpenAI pause to 10 minutes.

**Usage tracking**: `credit_retries_used`, `credit_retry_pauses_sec`, `billing_error_detected` fields added to the usage dict when billing errors are detected.

**Terminal refusals (Oct 2026)**: `classify_provider_error(provider, text, status)` returns `usage_limit` (Anthropic's "You have reached your specified API usage limits ... regain access on ...", or any spend-limit wording), `invalid_key` (HTTP 401 or invalid-key wording), `billing` (the `_is_billing_error` rules) or None. `usage_limit` and `invalid_key` skip the credit-retry pause, record the provider in `_TERMINAL_PROVIDERS`, and every later `call_chat_ms` to that provider returns at once with `usage["terminal_provider_error"]`. Sibyl calls `call_anthropic` directly, so `sibyl.agent.note_provider_refusal` records the same refusal and `sibyl.run` skips every question not yet started (`skip_reason = provider_refused`, `provider_refused` on the run record).

**Provider preflight (Oct 2026)**: `scripts/ci/provider_preflight.py` makes one minimal call per provider on the cheapest model the registry names for it (`grounding_claude`, `grounding_openai_fallback`, `grounding_gemini`; `PYTHIA_PREFLIGHT_MODELS=provider:model,...` overrides; `PYTHIA_PREFLIGHT_TIMEOUT_SEC`, 60), classifies each answer (`ok`, `usage_limit`, `invalid_key`, `billing`, `missing_key`, `error`; a truncated answer is ok) and writes `diagnostics/provider_preflight.json`, step outputs `blocked_providers`, `<provider>_ok` and `reason`, an `::error` per blocked provider and a step-summary table. With `--apply-block` it appends blocked providers to `PYTHIA_BLOCK_PROVIDERS` in `$GITHUB_ENV`. It always exits 0. Runs at the first stage of `pythia_pipeline_stage.yml` (hs_submit, and fc_submit for that entry): the blocked list becomes the new `block_providers` dispatch input, carried by `emit_batch_state` (`dispatch_inputs.block_providers`) and re-supplied by the poller, so every later stage drops the same member (`_apply_provider_block` on `DEFAULT_ENSEMBLE`). `run_sibyl.yml` runs it for anthropic and openai before the gate: when Anthropic is blocked the gate emits `eligible=0` and the combined interpreter step does not start, each with an `::error` and a step-summary line naming the reason. `compute_calibration_pythia.yml` does the same for the post-mortems and the scored interpreter report. The debug bundle reads the report (`PYTHIA_PROVIDER_PREFLIGHT_PATHS`, default `diagnostics/provider_preflight.json`) and the stage context's `block_providers`, copies the report into `provider_preflight__<run>.json`, and writes a "Provider Preflight" health line: FAIL when a provider was blocked, WARN when one answered with another error. Tests: `scripts/ci/tests/test_provider_preflight.py`, `test_a_usage_limit_stops_new_questions` in `tests/test_sibyl_oct14.py`.

## Brave Search circuit breaker

Thread-safe circuit breaker (`pythia/web_research/brave_circuit_breaker.py`) that tracks consecutive Brave API failures across all call sites. When 3 consecutive raw API calls return errors, the breaker trips and all subsequent Brave calls are short-circuited (return immediately with `circuit_breaker_tripped` error). The fallback chain (OpenAI → Gemini) takes over grounding.

**Safety gate**: When the breaker is tripped, `_write_hs_triage` checks whether each hazard received grounding evidence (via `_hazard_has_grounding()` querying `llm_calls`). Hazards without grounding are blocked from forecasting (`need_full_spd = False`, `data_quality.brave_budget_gate = "blocked_no_grounding"`). Hazards that completed grounding before the breaker tripped proceed normally.

**Lifecycle**: Breaker resets at the start of each HS run (`main()` → `reset_brave_breaker()`). Stats logged at run end. `HS_BRAVE_BREAKER_TRIPPED` emitted as workflow output.
