# Testing, building, test mode and code conventions

How this part of Fred works. Moved word for word from `CLAUDE.md` at commit `9f03b7e47f4c`.

## Testing

```bash
# Run all pythia tests (skip fastapi-dependent tests if not installed)
python3 -m pytest pythia/tests/ --ignore=pythia/tests/test_api_question_bundle.py -v

# Run cross-module tests (skip fastapi/openai-dependent tests)
python3 -m pytest tests/ --ignore-glob='tests/test_api_*' --ignore=tests/test_web_research.py -v

# Run RC calibration tests
python3 -m pytest resolver/tests/test_rc_calibration.py -v

# Run resolver tests
python3 -m pytest resolver/tests/ -v
```

**pytest config** (`pytest.ini`): 120s timeout, thread-based, log_cli enabled.
**Markers**: `@pytest.mark.db`, `@pytest.mark.allow_network`, `@pytest.mark.slow`, `@pytest.mark.nightly`, `@pytest.mark.legacy_freeze`.

Some test files require `fastapi` or `openai` which may not be installed locally — exclude them with `--ignore` as shown above.

## Test mode

Test mode runs the identical pipeline as production. The only difference is that every row written during a test run carries `is_test = TRUE` in a dedicated boolean column. The website hides test data by default; users can opt in via the "Test ON/OFF" toggle in the navigation bar.

**Architecture:**
- `pythia/test_mode.py` — single source of truth; `is_test_mode()` reads `PYTHIA_TEST_MODE` env var
- `is_test BOOLEAN DEFAULT FALSE` column on all pipeline tables (hs_runs, hs_scenarios, hs_triage, hs_country_reports, hs_hazard_tail_packs, hs_adversarial_checks, questions, forecasts_ensemble, forecasts_raw, llm_calls, question_research, question_run_metrics, scenarios, question_context, run_provenance, resolutions, scores, eiv_scores)
- API endpoints accept `?include_test=true` query parameter (default: hidden)
- Calibration (`compute_calibration_pythia`, `generate_calibration_advice`) excludes test data automatically
- Downloads include an `is_test` column
- `scripts/mark_test_runs.py` retroactively marks existing runs as test data
- `.github/workflows/mark_test_runs.yml` workflow wraps the script for CI use
- `scripts/reconcile_llm_calls_is_test.py` self-heals `llm_calls.is_test` (flips FALSE→TRUE for calls whose run_id/hs_run_id belongs to a test run — repairs the historical forecaster stamping gap so test costs don't leak into non-test cost views); idempotent, wired into `compute_calibration_pythia.yml` every cycle. The forward fix is `log_forecaster_llm_call` inheriting `is_test_mode()` by default in `forecaster/llm_logging.py`

**Triggering test mode:**
- Set `PYTHIA_TEST_MODE=1` in environment (or `true`/`yes`)
- `run_horizon_scanner.yml` has a `test_mode` checkbox input
- `manual_test.yaml` always sets `PYTHIA_TEST_MODE=1`

## Build and run

```bash
# Install dependencies
pip install -r python_library_requirements.txt

# Initialize DB schema
python3 -c "from pythia.db.schema import ensure_schema; ensure_schema()"

# Run Resolver pipeline (fetch facts from ACLED + IDMC -> DuckDB)
python3 -m resolver.tools.run_pipeline
# Or specific connectors: python3 -m resolver.tools.run_pipeline --connectors acled idmc

# Ingest ALL structured data (conflict forecasts, ACAPS, IPC, ReliefWeb, NMME)
python3 -m pythia.tools.ingest_structured_data
# Filter by source: python3 -m pythia.tools.ingest_structured_data --sources conflict acaps ipc
# Valid sources: views, conflictforecast, acledcast, acaps_inform_severity,
#   acaps_risk_radar, acaps_daily_monitoring, acaps_humanitarian_access, ipc, reliefweb, acled_political, nmme, gdacs, fewsnet_ipc, ipc_api, gdelt
# Aliases: acaps (all 4 ACAPS sources), conflict (views+conflictforecast+acledcast)

# Standalone entry points (still work independently):
python3 -m resolver.tools.ingest_nmme                        # NMME only
python3 -m resolver.tools.fetch_conflict_forecasts            # conflict forecasts only
python3 -m resolver.tools.fetch_conflict_forecasts --sources views conflictforecast_org acled_cast

# Refresh CrisisWatch data — CI path (Wayback Machine, no browser needed)
python3 -m scripts.refresh_crisiswatch --source wayback --only-if-newer --max-age-days 60 --expect-edition-by-day 7
# Local live-site path (requires Playwright: pip install playwright && playwright install chromium)
python3 -m scripts.refresh_crisiswatch [--output PATH] [--verbose] [--channel chrome]

# Run Horizon Scanner
python3 -m horizon_scanner.horizon_scanner

# Run Forecaster
python3 -m forecaster.cli --mode pythia

# Post-forecast pipeline
python3 -m pythia.tools.compute_resolutions
python3 -m pythia.tools.compute_scores
python3 -m pythia.tools.compute_calibration_pythia
python3 -m pythia.tools.generate_calibration_advice

# API server
uvicorn pythia.api.app:app --reload --port 8000

# Dashboard
cd web && npm install && npm run dev
```

## Code conventions

- Copyright header on every file: `# Pythia / Copyright (c) 2025 Kevin Wyjad`
- License: Pythia Non-Commercial Public License v1.0
- DuckDB is the only database backend (no Postgres/SQLite)
- `pythia/db/schema.py` is authoritative for Pythia tables; `resolver/db/schema.sql` for Resolver tables
- Config loaded via `pythia.config.load()` which reads `pythia/config.yaml`
- LLM providers abstracted through `forecaster/providers.py` (OpenAI, Google, Anthropic — xAI/Kimi/DeepSeek support removed 2026-07-07)
- All LLM calls logged to `llm_calls` table with cost, tokens, latency, error tracking. This includes RC/triage LLM passes (logged by providers module), grounding calls (logged explicitly in `_run_grounding_for_hazard` via `log_hs_llm_call` with `hazard_code=grounding_{hazard}`), and adversarial checks (logged by `web_research` module for evidence fetches and by providers module for synthesis calls).
- Env vars override config defaults; threshold env vars use `_env_float()` pattern
- Structured data connectors follow a standard pattern: `fetch_*()` → `store_*()` → `load_*()` → `format_*_for_prompt()` / `format_*_for_spd()`
- **Reasoning traces** are required in SPD output JSON for Track 1 (full ensemble). The `reasoning_trace` object captures the prior SPD, sequential evidence updates with numeric deltas, point estimate, and RC assessment. Track 2 requires only `prior` and `rc_assessment`. Traces are stored in `reasoning_trace_json` columns on `forecasts_raw` and `forecasts_ensemble`, validated by `forecaster/trace_validation.py` (diagnostic only), and analyzed by `generate_calibration_advice.py` for prior anchoring diagnostics.
- **Question-level web research pipeline is deprecated**: The `fetch_evidence_pack` / `_build_question_evidence_queries` / `_merge_question_evidence_packs` flow is bypassed. SPD prompts now receive structured data directly via `_load_structured_data()`: conflict forecasts, ReliefWeb, HDX Signals, HS grounding evidence (RC/triage grounding packs from `hs_hazard_tail_packs`, rendered as "HS GROUNDING EVIDENCE"), ACAPS, IPC, ACLED political, NMME, ENSO, seasonal TC, GDACS event history (FL/DR/TC), GDELT (ACE), CrisisWatch (ACE), adversarial checks (RC L1+). The `question_research` table is no longer populated by the pipeline (only placeholder rows). Env vars `PYTHIA_RETRIEVER_ENABLED`, `PYTHIA_WEB_RESEARCH_ENABLED`, `PYTHIA_SPD_WEB_SEARCH_ENABLED`, `PYTHIA_FORECASTER_SELF_SEARCH` are set to "0" in the workflow.
- HS pipeline is per-hazard: each hazard gets its own RC grounding, RC call, triage grounding, and triage call (single pass each by default on gemini-3.8-flash; `PYTHIA_HS_RC_PASSES`/`PYTHIA_HS_TRIAGE_PASSES=2` restore the 2-pass merge — only useful with a distinct pass-2 model)
- **Grounding backend order**: Brave Search API is the primary grounding backend (direct, deterministic, $5/1K queries); OpenAI GPT-4.1-mini web search is the first fallback; Gemini Google Search grounding is the second fallback. Override with `PYTHIA_GROUNDING_PRIMARY_BACKEND=openai` or `=gemini` to change the primary. All three backends are attempted in order until one returns sources. RC, triage, and adversarial grounding all use this three-tier chain. Triage grounding calls are logged to `llm_calls` with `hazard_code=TRIAGE_GROUNDING_{hazard}` (RC grounding logged as `grounding_{hazard}`).
- RC and triage grounding use different signal categories and recency windows (RC: TRIGGER/DAMPENER/BASELINE; triage: SITUATION/RESPONSE/FORECAST/VULNERABILITY)
- **Grounding recency windows**: RC grounding uses moderate windows (ACE=30d, DR=60d, FL=30d, HW=30d, TC=60d) balancing change signal detection with sufficient search coverage for a monthly forecast cycle. Triage grounding uses wider windows (ACE=60d, DR=90d, FL=60d, HW=60d, TC=60d) for the operational picture. Both are defined in their respective `RECENCY_DAYS` dicts.
- **Grounding source steering**: All 10 grounding prompts (5 RC + 5 triage) include a `PRIORITIZE THESE SOURCES` section with hazard-specific source priority lists and a `RECENCY FILTER` instruction. RC prompts prioritize wire services and specialist sources for novelty; triage prompts elevate OCHA/humanitarian sources for the operational picture.
