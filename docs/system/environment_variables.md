# Environment variables

How this part of Fred works. Moved word for word from `CLAUDE.md` at commit `9f03b7e47f4c`.

## Common environment variables

| Variable | Purpose |
|----------|---------|
| `PYTHIA_DB_URL` | DuckDB connection URL |
| `PYTHIA_LLM_PROFILE` | LLM profile: `prod` |
| `PYTHIA_TEST_MODE` | Pipeline test mode flag (1/true/yes = stamp all output as test data) |
| `PYTHIA_LLM_CONCURRENCY` | Max concurrent LLM calls |
| `PYTHIA_API_TOKEN` | Admin API auth token |
| `PYTHIA_WEB_RESEARCH_ENABLED` | Enable shared retriever (0/1) |
| `HS_MAX_WORKERS` | HS concurrent country workers |
| `FORECASTER_RESEARCH_MAX_WORKERS` | Research phase concurrency |
| `FORECASTER_SPD_MAX_WORKERS` | SPD phase concurrency |
| `PYTHIA_HS_RC_LEVEL*_*` | RC threshold overrides |
| `PYTHIA_HS_RC_DIST_WARN_*` | RC distribution warning thresholds |
| `PYTHIA_HS_ADVERSARIAL_MAX_PER_COUNTRY` | Max RC-promoted hazards per country given adversarial checks (default 2) |
| `PYTHIA_HS_RC_PASSES` | RC LLM passes per hazard (default 1, max 2; 2 only adds signal with a distinct `PYTHIA_RC_MODEL_PASS2`) |
| `PYTHIA_HS_TRIAGE_PASSES` | Triage LLM passes per hazard (default 1, max 2; 2 only adds signal with a distinct `PYTHIA_TRIAGE_MODEL_PASS2`) |
| `PYTHIA_ADVERSARIAL_CHECK_ENABLED` | Enable adversarial checks for RC L1+ (0/1, default 1) |
| `PYTHIA_GROUNDING_PRIMARY_BACKEND` | Primary grounding backend: `brave` (default), `openai`, or `gemini` |
| `BRAVE_SEARCH_API_KEY` | Brave Search API subscription token (required for Brave grounding) |
| `PYTHIA_RC_GROUNDING_MAX_SOURCES` / `PYTHIA_TRIAGE_GROUNDING_MAX_SOURCES` / `PYTHIA_ADVERSARIAL_GROUNDING_MAX_SOURCES` | Sources a Brave grounding pack keeps, per stage (default 10). Sets prompt length, not the Brave bill |
| `PYTHIA_RC_GROUNDING_MAX_QUERIES` / `PYTHIA_TRIAGE_GROUNDING_MAX_QUERIES` / `PYTHIA_ADVERSARIAL_GROUNDING_MAX_QUERIES` | Query formulations sent per pack (RC/triage) or adversarial queries per check (default 0 = all). Brave bills per query |
| `PYTHIA_BRAVE_MAX_RPS` | Max Brave Search API requests per second (default: 15, paid limit is 20) |
| `PYTHIA_HS_RESEARCH_WEB_SEARCH_ENABLED` | Enable web search for the legacy country-level RC evidence packs (0/1, **default 0** at every read site). The HS caller (`_maybe_build_country_evidence_pack`) is marked DEPRECATED and no longer called; the live readers are `forecaster/cli.py` and the debug bundle |
| `PYTHIA_PREDICTION_MARKETS_ENABLED` | Enable the prediction market retriever (0/1). **Unset falls through to `pythia/config.yaml`'s `prediction_markets.enabled: true`, so the code default is ON** — it is off in production only because both workflows pin it to "0" (see known failure modes) |
| `PYTHIA_GOOGLE_SPD_TIMEOUT_FLASH_SEC` | Gemini Flash SPD timeout (default 300s) |
| `PYTHIA_GOOGLE_SPD_TIMEOUT_PRO_SEC` | Gemini 3.x Pro SPD timeout (default 300s); Gemini 4 Argon uses `PYTHIA_GOOGLE_ARGON_TIMEOUT_SEC` |
| `ANTHROPIC_MAX_OUTPUT_TOKENS` | Anthropic max output tokens for SPD calls (default 16384) |
| `PYTHIA_OPENAI_SPD_MAX_OUTPUT_TOKENS` | Explicit `max_completion_tokens` on OpenAI forecast calls (`spd_v2`, `binary_v2`, `track2_spd`), batch and sync alike (default 65536; 0 sends none). Reasoning tokens share it |
| `PYTHIA_ACE_PA_LADDER_MIN_RESOLVED` | Horizon-months of the `ace_pa_ladder` scoring class that must resolve before the class counts in calibration, advice, recalibration and skill (default 6) |
| `PYTHIA_PRICING_DATE` | Day the cost table is priced for (YYYY-MM-DD; default today). A `promo_until` entry prices at its `list` block after that day |
| `PYTHIA_ANTHROPIC_SPD_MAX_TOKENS` | Anthropic SPD-specific max tokens override (default `max(ANTHROPIC_MAX_OUTPUT_TOKENS, 32768)` = **32768** — deliberately above the 16384 general ceiling because Opus 5 charges adaptive thinking against the same budget; there is no separate thinking budget in the API). It does NOT govern the PA machine's extraction calls, whose answer budget is the rulebook's `extraction.max_output_tokens` (8000) |
| `ACAPS_USERNAME` / `ACAPS_PASSWORD` | ACAPS API credentials (the username var is `ACAPS_USERNAME`, not an email-named one) |
| `GDACS_MONTHS` | Number of months of GDACS history to fetch (default 3; 135 for full backfill to 2015) |
| `GDACS_REQUEST_DELAY` | Seconds between GDACS API requests per worker (default 1.0) |
| `GDACS_ENRICH_WORKERS` | Thread-pool size for GDACS per-event RSS enrichment (default **1**; the PA machine passes the rulebook's value instead) |
| `GDACS_ENRICH_MIN_INTERVAL_SEC` | Process-wide floor on the interval between any two per-event GDACS requests (default 2.0), held whatever the worker count is |
| `GDACS_ENRICH_MAX_SECONDS` | Wall-clock ceiling on one enrichment pass (0 = none for the connector path; the machine passes `flood.gdacs.enrich_max_seconds`, 900). Events not reached keep the cache's figure and the next run asks for them |
| `GDACS_ENRICH_DELAY` / `GDACS_ENRICH_ATTEMPTS` | Per-worker pause and retry depth for GDACS per-event enrichment |
| `GDACS_USER_AGENT` | User-Agent the GDACS session sends (default a browser-shaped string; the session also sends `Accept`) |
| `DFO_USER_AGENT` | User-Agent the Dartmouth Flood Observatory fetch sends (default a browser-shaped string; the request also sends `Accept`). floodobservatory.colorado.edu answers a bare `python-requests` request 403 |
| `GDACS_FORCE_RSS` | Force static RSS feed path ("1" to enable; overrides auto-detection) |
| `GDACS_FORCE_JSON` | Force JSON search API path ("1" to enable; overrides auto-detection) |
| `FEWSNET_MONTHS` | Number of months of FEWS NET IPC history to fetch (default 12; 120 for backfill to 2016) |
| `FEWSNET_REQUEST_DELAY` | Seconds between FEWS NET API retries (default 1.0) |
| `IPC_API_KEY` | API key for api.ipcinfo.org (required for the IPC connector; OPTIONAL for the PA machine's drought path, which falls back to the `phase3plus_in_need` rows already in `facts_resolved`) |
| `EMDAT_API_KEY` | EM-DAT GraphQL API bearer token (PA resolution machine, ladder rung 1). Unset → the rung falls back to the cached window where one exists (STALE, recorded as `served_from_cache`) and reports UNAVAILABLE only when the cache is empty too |
| `ANTHROPIC_API_KEY` | Also backs the PA machine's `hazard_extraction` role (ladder rung 2, Haiku-class document transcription) |
| `IDMC_API_KEY` | IDMC IDU client id, sent as the `client_id` query param (PA resolution machine, lower-bound rung). **Falls back to `IDMC_HELIX_CLIENT_ID`** — the same IDMC credential, same `client_id` param, same `helix-tools-api.idmcdb.org/external-api/idus/` host (this rung uses `/all/`, the ingestion path `/last-180-days/`) — so one secret serves both. **Not** `IDMC_API_TOKEN`: that is a bearer token for `backend.idmcdb.org`, and its presence is a feature flag (`run_connectors.py` derives `RESOLVER_SKIP_IDMC` from it), so it must never be repurposed. Neither set → the rung reports UNAVAILABLE, recorded on the row |
| `RELIEFWEB_APPNAME` | ReliefWeb `appname` parameter for the silence sweep (falls back to `pythia-resolution-machine` with a warning) |
| `IPC_API_MONTHS` | Number of months of IPC API history to fetch (default 24; IPC analyses are infrequent) |
| `IPC_API_REQUEST_DELAY` | Seconds between IPC API retries (default 1.0) |
| `GDELT_EVENTS_DAYS` | Number of days of GDELT 1.0 daily exports to fetch (default 90) |
| `GDELT_EVENTS_REQUEST_DELAY` | Seconds between GDELT daily file downloads (default 1.0) |
| `ACLED_USER_AGENT` | User-Agent sent on the ACLED OAuth token requests (default a browser-shaped string). The grants also send `Accept: application/json`; a bare `python-requests` UA with no Accept header is the shape a WAF hands the website to |
| `ACLED_TOKEN_CACHE_PATH` | Where the cross-process ACLED token cache lives (default `<tempdir>/pythia_acled_token.json`, deliberately outside the checkout so no artifact upload sweeps it up; empty string disables it). One token per run: every ACLED process reads it before asking for a token and writes it after obtaining one |
| `PYTHIA_ISSUES_TODAY` | Overrides "today" for the run issue register's `review_by` expiry (ISO date; tests only — the register must not be a function of the calendar) |
| `PYTHIA_RUN_LOG_DIR` | Directory for the run-scoped evidence streams the resolver debug bundle reads (HTTP requests, response envelopes, the hazard cell + figure ledgers). **Unset = recording OFF**, which is the code default and what keeps local runs and tests unchanged; `resolver_update.yml` sets it to `diagnostics/run_log` |
| `PYTHIA_HAZ_BACKCAST_EXTRACTION_SHARE` | Raise the backcast's share of the calendar month's extraction allowance for ONE dispatch (`haz_backcast.yml`'s `backcast_extraction_share` input). Unset = the rulebook's `extraction.backcast_max_calls_per_month`. Clamped to the monthly total less `extraction.live_reserve_calls`; a live run ignores it. Never raise the rulebook default to clear a backlog |
| `PYTHIA_CONFLICT_EXTRACTION_MONTHLY_CAP` | Raise the conflict displacement extraction's monthly call cap for ONE dispatch (the `displacement_backfill` step sets 6000). Unset = the rulebook's `conflict_displacement.extraction.max_calls_per_month` (2000). Counted over `conflict_doc_extractions` only; never the PA machine's budget |
| `DTM_API_KEY` / `DTM_API_PRIMARY_KEY` | IOM DTM API v3 key, sent in the `Ocp-Apim-Subscription-Key` header by `resolver/ingestion/dtm_conflict.py` and the DTM probe. Unset = no DTM lower bounds refreshed (a `::warning`) |
| `ACAPS_PAGE_BUDGET_SECONDS` | Wall clock for ALL ACAPS paging in one process (default 1200, under the ACAPS step's 30 minutes). A walk stopped by it names the endpoint and the shortfall against the envelope's `count` |
| `PYTHIA_HTTP_RECORD` | Set to 0 to keep the HTTP recorder off while the other streams record (default 1 when `PYTHIA_RUN_LOG_DIR` is set) |
| `PYTHIA_RUN_STARTED_AT` | Run start stamp the resolver debug bundle reports (written by the workflow's diagnostics-prep step) |
| `PYTHIA_STEP_TIMINGS_JSON` | Path to a per-step timing JSON the resolver debug bundle renders as `run/step_timings.csv` (absent = the CSV is empty and says so) |
| `PYTHIA_BUNDLE_KEEP_STAGING` | Keep the resolver debug bundle's staging tree after the zip is written (0/1, default 0; for debugging the builder itself) |
| `PYTHIA_BUNDLE_WORKFLOW_LOGS` | Capture the cycle's Actions logs into the debug bundle (0/1, default 1; needs `GITHUB_TOKEN` + `GITHUB_REPOSITORY`, degrades to a recorded problem without them) |
| `PYTHIA_BUNDLE_FETCH_PROVIDER_OBJECTS` | Fetch the raw provider batch objects into the debug bundle (0/1, default 1; needs the provider keys, degrades to a recorded skip without them) |
| `CALIBRATION_FAMILY_PRIOR_QUESTIONS` | How many questions a retired family version's Brier record counts for when it seeds its successor's calibration weight (default 10; 0 disables the carry-over) |
| `PYTHIA_INTERPRETER_MAX_PACK_TOKENS` | Cap on the whole prompt of either report (default 250000, estimated from characters at the measured rate for each report; sections are cut in rank order and the prompt names what was left out; low-ranked question records truncated, recorded in the manifest) |
| `PYTHIA_INTERPRETER_RESCORE_MIN_SHARE` | Share of scored questions whose outcome must have changed or become known before a cycle earns a second scored report (default 0.10) |
| `PYTHIA_CYCLE_BUDGET_USD`, `PYTHIA_CYCLE_WARN_USD` | The monthly cycle's budget and warning mark (defaults 100 and 80, from `app.cycle_budget_usd` and `app.cycle_warn_usd`; `docs/system/cycle_budget.md`) |
| `PYTHIA_ONE_OFF` | Names a job whose spend is not the monthly cycle's (a backfill, a hindcast, a replay); stamped on `llm_calls.one_off` |
| `PYTHIA_INTERPRETER_TOP_N` | Attention list length for the current-run bundle's deltas (default 8) |
| `PYTHIA_INTERPRETER_PER_CAPITA_FLOOR` | Absolute `eiv_nominal` floor for the per-capita attention ranking (default 10000) |
| `PYTHIA_INTERPRETER_ENABLED` | Interpreter kill switch (default 1) |
| `PYTHIA_INTERPRETER_MODEL_ID` | Purpose-specific override, wins over the config `interpreter` role |
| `PYTHIA_INTERPRETER_TEMPLATE_VERSION` | Interpreter template version (default v7: v6 plus the minimum model share; v6 stated every movement against the usual level, never as "has risen", with full country names in the change section) |
| `PYTHIA_INTERPRETER_MAX_ENTRIES` | How many entries the whole report carries (default 5; split 60/40 worsening/heavy-burden, either side handing unused slots to the other) |
| `PYTHIA_INTERPRETER_UNUSUAL_PERCENTILE` | The "unusual" key: a forecast's divergence percentile among the run's forecasts of the same hazard and metric (default 0.80; run-wide before Dec 2026) |
| `PYTHIA_INTERPRETER_MINPROB` (and `_MINPROB_{METRIC}`) | The heavy-burden LEVEL key: probability above the threshold in ANY horizon (default 0.25). Also the binary movement threshold, in probability points |
| `PYTHIA_INTERPRETER_GATE_MODE` | `delta` (v4: the movement key) or `level` (the pre-v4 rollback, without a deploy) |
| `PYTHIA_INTERPRETER_RANK_MODE` | `multiple` (default, Dec 2026: lists ranked by multiples of the action size) or `raw` (by people or deaths, the earlier ordering) |
| `PYTHIA_INTERPRETER_MAX_WATCHLIST` | Watchlist lines PER HAZARD before the rest are left to the appendix question table (default 4; 10 over the whole run before Dec 2026) |
| `PYTHIA_INTERPRETER_MAX_TENSIONS_PER_ENTRY` | Reconciled contradictions per entry (default 2) |
| `PYTHIA_INTERPRETER_GENERIC_PHRASE_MAX` | Sections a stock phrase may appear in before the lint flags it (default 3) |
| `PYTHIA_INTERPRETER_NOVEL_EVIDENCE_SCOPE` | `disagreement` (default) or `all` — novel evidence from a second reader that agreed is a research note, and covering all ten questions ran to two pages |
| `PYTHIA_INTERPRETER_THRESHOLD_{PA,FATALITIES,PHASE3}` + `_POP_SHARE` | What counts as an impact worth mobilising against; the share exists so a flat 50,000 floor does not exclude every small island state |
| `PYTHIA_INTERPRETER_BASERATE_MIN_OBS` | Below this many observations an anchor is thin: demoted, labelled, never dropped (default 12) |
| `PYTHIA_INTERPRETER_LEAD_TIME_{HAZARD}` | Months between a decision and the month it covers, for the decision calendar (DR 3, ACE 2, FL/TC 1) |
| `PYTHIA_INTERPRETER_SIBYL_{DISAGREEMENT_RATIO,UNSETTLED_SHARE,NOVEL_FACTS}` | The second reader's section (defaults 1.5, 0.25, 2) |
| `PYTHIA_INTERPRETER_SECTOR_{LIST_SIZE,MIN_RANK_GAP}` | The ACAPS rank-gap lists (defaults 5, 5) |
| `PYTHIA_INTERPRETER_MIN_RESOLVED_FOR_SKILL` / `_SKILL_BOOTSTRAP` | Part B's small-sample floor and bootstrap size (defaults 100, 2000) |
| `PYTHIA_PUBLIC_BASE_URL` | Base URL for absolute question links in the PDF (default https://forecaster-fred.onrender.com since 15 Dec 2026: fredforecaster.org has no DNS record) |
| `PYTHIA_INTERPRETER_THINKING` | Anthropic `output_config.effort` level for the interpreter call (default high) |
| `PYTHIA_INTERPRETER_MAX_OUTPUT_TOKENS` | Interpreter max_tokens — thinking shares this budget (default 32768) |
| `PYTHIA_INTERPRETER_STRICT_VALIDATION` | When 1, a validation failure suppresses publication (Phase 4 consumer; default 0) |
| `PYTHIA_INTERPRETER_VALIDATION_RETRIES` | Correction passes after a failed validation (default 1; 0 disables) |

| `PYTHIA_HS_ONLY_COUNTRIES` | Restrict HS to specific countries (comma-separated ISO3s) |
| `PYTHIA_HS_FALLBACK_MODEL_SPECS` | Fallback model for HS triage (default from profile `hs_fallback`) |
| `PYTHIA_HS_LLM_MAX_ATTEMPTS` | Max retry attempts for HS triage LLM calls (default 3) |
| `PYTHIA_HS_GEMINI_TIMEOUT_SEC` | Gemini timeout for HS triage (default 120s) |
| `PYTHIA_DUCKDB_MEMORY_LIMIT` | DuckDB memory limit for API (default "150MB"; applied to the read connection, the db_sync introspection connection, and ui_runs writes) |
| `PYTHIA_COMPUTE_DUCKDB_MEMORY_LIMIT` / `PYTHIA_COMPUTE_DUCKDB_THREADS` | DuckDB runaway guard on the COMPUTE path (defaults "4GB" / "4", applied by `_db_utils.apply_compute_memory_guard` in compute_resolutions/scores/calibration/advice, the AI bundles and the interpreter — deliberately generous; without any limit DuckDB takes ~80% of runner RAM and an OOM-killed step leaves a stale WAL) |
| `PYTHIA_DUCKDB_THREADS` | DuckDB thread count for API (default "2") |
| `PYTHIA_MAX_CONCURRENT_HEAVY` | Max concurrent heavy API queries (default "1" since 2026-10-10, was "2"; covers export *build* time, question bundles and `/v1/llm_call_text`) |
| `PYTHIA_ALLOW_INPROCESS_RUN` | Allow `/v1/run` to launch the HS+forecaster pipeline inside the API process (0/1, default 0 — must stay off on Render; local dev sets 1) |
| `PYTHIA_EXPORT_TMP_DIR` | Directory for spilled/cached download exports (default: system tmp + `/pythia-exports`; must NOT point at the Render persistent disk `/data`) |
| `PYTHIA_CORS_ALLOW_ORIGINS` | CORS allowed origins for API (default "*") |
| `PYTHIA_GATE_ATTEMPTS` / `PYTHIA_GATE_BACKOFF_SEC` | Attempts and first backoff for the pipeline gate's and the canonical guard's Actions API reads (defaults 4 / 15 s, doubling) |
| `PYTHIA_CLIENT_IP_HEADER` | The one request header the rate limiter trusts to name the client (default `cf-connecting-ip`, which Cloudflare, Render's edge, overwrites on every request; empty = the socket peer only). A value that does not parse as an IP address falls back to the socket peer; `X-Forwarded-For` is never read |
| `PYTHIA_RATE_LIMIT_SCALE` | Multiplies every API rate-limit bucket (default 1; 0 disables; under pytest the default is 0 so suites are not throttled) |
| `PYTHIA_FORCE_SYNC_COOLDOWN_S` | Minimum seconds between two `/v1/admin/force_sync` runs (default 300) |
| `PYTHIA_API_DOCS` | Serve `/docs`, `/redoc` and `/openapi.json` (0/1, default 0) |
| `PYTHIA_API_EXTERNAL_ACCESS` | Leave DuckDB external access ON for the serving connection (0/1, default 0; for local debugging only) |
| `PYTHIA_SYNC_FROM_ARTIFACTS` | Enable DB sync from GitHub artifacts on API startup |
| `PYTHIA_ANALYSIS_REPORTS_TAG` | Release tag the API reads the analysis reports from (default `analysis-reports`; repo from `PYTHIA_DATA_REPO`). Set on Render only to point at a different release |
| `PYTHIA_DATA_BACKGROUND_SYNC` | API polls the data release on its own thread and swaps the read connection (default 1; 0 restores request-driven sync only) |
| `PYTHIA_API_BASE_URL` | Repo variable read by `scripts/ci/check_dashboard_sync.py` (default `https://pythia-vdu3.onrender.com`) and the publish workflow's optional `force_sync` poke |
| `GPT5_CALL_TIMEOUT_SEC` | GPT-5.x SPD call timeout (default 300s) |
| `PYTHIA_GOOGLE_ARGON_MAX_OUTPUT_TOKENS` | `maxOutputTokens` sent to Gemini 4 (Argon) bodies, sync and batch (default 32768, Argon's non-streaming REST cap; thinking counts against it). Gemini 3.x bodies send none |
| `PYTHIA_GOOGLE_ARGON_TIMEOUT_SEC` | Sync SPD timeout for Gemini 4 Argon (default 1200; Google advises at least 20 minutes). Batch is the normal route; this guards the sync fallback |
| `GEMINI_CALL_TIMEOUT_SEC` | Gemini SPD call timeout (default 300s) |
| `PYTHIA_SPD_ENSEMBLE_SPECS` | Override SPD ensemble at runtime (comma-separated `provider:model_id`) |
| `PYTHIA_USE_CALIBRATION_WEIGHTS` | Apply calibration weights to SPD ensemble aggregation (0/1, default 1); since 2026-09-29 also the binary Track 1 mean |
| `PYTHIA_PRIOR_ANCHOR_SPD` | ACE/FATALITIES SPD prompts (Track 1 and 2) show the level-and-volatility BASE-RATE DISTRIBUTION for months 1 and 6 after the cache prefix and tell members in Step 1 to copy it as their prior (0/1, code default 0; **"1" in `pythia_pipeline_stage.yml` and `run_horizon_scanner.yml` from the 2026-10-01 run**, kept in lockstep). Off = byte-identical prompts. `PYTHIA_PRIOR_ANCHOR_TODAY` overrides the forecast date it reads the level at (tests) |
| `PYTHIA_PRIOR_ANCHOR_BLOCK_VERSION` | Wording of the prior-anchor block when `PYTHIA_PRIOR_ANCHOR_SPD` is on: unset/`v1` = `prior_anchor_v1` (pooled move shares), `v2` = `prior_anchor_v2` (stay / up / down read off the printed vector). Same distribution either way; recorded as `forecasts_raw.base_rate_block_version`. **`"v2"` in `pythia_pipeline_stage.yml` and `run_horizon_scanner.yml` (lockstep) from the run on 13 October 2026** (owner decision 2026-10-06; the October runs go ahead on the 11th and 13th, owner decision 2026-10-08): v1's Spread sentence quotes pooled move shares that disagree with the vector it prints at the edge buckets, and both versions hand the member the same distribution, so family recalibration fits and applies the two as one group and October's v1 evidence still corrects v2 forecasts. Code default stays v1 |
| `ACLED_TODAY` | Overrides "today" for `acled_to_duckdb`'s skip of the month in progress (tests only) |
| `PYTHIA_HS_RC_INPUTS_V2` | `1` sends the repaired data blocks in the regime-change and triage prompts (`horizon_scanner/rc_inputs.py`); default `0`, byte-identical to the earlier prompts. Kept in lockstep in both production workflows |
| `PYTHIA_RC_SHADOW_ENABLED` / `PYTHIA_RC_SHADOW_MODEL` / `PYTHIA_RC_SHADOW_THINKING` / `PYTHIA_RC_SHADOW_MAX_USD` / `PYTHIA_RC_SHADOW_WAIT_SEC` | The RC shadow arm (see "RC shadow arm" under Regime Change): on by default in production, off in test mode and under pytest unless set; model default role `rc_shadow` (`openai:gpt-6.1-sol`), effort default `medium` (config `role_params`); per-run spend cap 15 USD (`"15"` in both production workflows); a stage waits at most 600 s at its end for sync shadow calls |
| `PYTHIA_ANCHORED_POOL` | Write `ensemble_anchored_v1`/`track2_anchored_v1` for ACE/FATALITIES (0/1, code default 0; **"1" in both production workflows from the 13 Dec 2026 run**). Off writes nothing |
| `PYTHIA_EVENT_ANCHORED` | Write the anchored aggregates for DR/TC events and DR Phase 3+ (`pythia/tools/anchored_events.py`) beside the pooled rows (0/1; env wins over config `forecaster.event_anchored`, **"1" in both production workflows from the 13 Dec 2026 run**, held equal by a test). Published only where a primary override names one |
| `PYTHIA_MIN_MEMBER_WEIGHT` | Overrides `forecaster.min_member_weight` for every group (0 to 1; 0 restores the fitted weights; anything else stops the run at start). Set in no workflow |
| `PYTHIA_EVENT_ANCHORED_ASOF` | Backfills and reference scores read the database as it stood on each forecast date (default 1; 0 reads today's rows, the optimistic reading) |
| `PYTHIA_EVENT_REF_VERSION` | Which event reference version the live and scored references use (unset: `event_reference.DEFAULT_VERSION`, drought 3 since prompt 12 and cyclone 1; 1 the prompt 11 reference; 2 adds NMME / Phase 3+ change or basin activity; 3, drought only, features known on the 13th, `pythia/tools/drought_known.py`) |
| `PYTHIA_PHASE3_KNOWN_RULE` | When the Phase 3+ reference counts a projection as known: `published` (default: the source's own date, else the day Fred stored it, else the three-month assumption) or `lead` (prompt 11's assumption alone) |
| `PYTHIA_ACE_T1_PROMPT` | The prompt every Track 1 member gets on ACE/FATALITIES: `v2b` (the `ace_v2b` rewrite, `pythia/conflict_prompt.py`) or `legacy`, the earlier prompt byte for byte. Code default `legacy`; **`v2b` in both production workflows from the 13 January 2027 run**. To go back, set `legacy` in both |
| `PYTHIA_PROMPT_LANES` | Comma-separated prompt lanes (`prompt_lanes.LANE_IDS`) the same model answers again on each ACE/FATALITIES SPD question, or `auto`: the lanes `lane_selection` admits for the run, per model and track (with `PYTHIA_ACE_T1_PROMPT=v2b`, `ace_legacy` and not `ace_v2b` on Track 1) (code default empty; **`auto` in both production workflows from 13 Dec 2026**). Empty = no lane call, no row, byte-identical prompts |
| `PYTHIA_PRIMARY_AGGREGATE_ACE_FATALITIES_T1` / `_T2` | Which pooled forecast stands as Fred's forecast for ACE/FATALITIES on that track (an aggregate name). **`ensemble_anchored_v2` / `track2_anchored_v2` in both production workflows from the 13 Dec 2026 run**, matching `pythia/config.yaml`'s overrides; the env wins over the config |
| `PYTHIA_ACE_ROUTING` | `rc` (the regime-change flag decides Track 1, unless the date gate below says otherwise) or `baseline_uncertainty` (forces uncertainty routing for every run). **`rc` in both production workflows** |
| `PYTHIA_ACE_ROUTING_FROM` | First window month (YYYY-MM) routed by uncertainty (`pythia/tools/ace_routing.py`); earlier runs keep the flag; `off` disables. **`2027-02` in both production workflows and in `pythia/config.yaml` (`forecaster.ace_routing.from`) since 4 Dec 2026**, so the 13 January 2027 run is the first routed. The anchored fit reads the config to keep the two routed populations apart |
| `PYTHIA_ESCALATION_QUESTIONS` / `PYTHIA_ESCALATION_WATCH` / `PYTHIA_ESCALATION_JUDGE` | The escalation layer's uses (prompt 9, `pythia/escalation_flags.py`): off \| shadow \| on; env > `forecaster.escalation` in config > off. Production: questions "off", watch "off", judge "shadow", in both production workflows and config (held equal by a test). Questions and watch act only while the newest screen model passed its backtest |
| `FIRMS_MAP_KEY` / `FIRMS_SOURCE` | NASA FIRMS MAP_KEY for the fire early signal (secret; unset = skipped with a warning) and the sensor family (default `MODIS`) |
| `PYTHIA_LOCAL_NEWS_MAX_USD` | Spend cap per run for the local-language news signal, Brave queries included (default 3) |
| `PYTHIA_ESCALATION_QUESTIONS_TOP_N` / `PYTHIA_ESCALATION_JUDGE_TOP_N` / `PYTHIA_ESCALATION_JUDGE_MAX_USD` | Top N per event for added questions (8), countries put to the judge (12), the judge's spend cap per run (5) |
| `PYTHIA_ADVERSARIAL_EXCLUDED_HAZARDS` | Hazards the adversarial counter-evidence step never runs for (comma list; unset = `ACE`; `none` = every hazard). Not set in the workflows |
| `PYTHIA_CRISISWATCH_BACKFILL_MAX_DOWNLOADS` / `_DEADLINE_SEC` | The CrisisWatch edition backfill's budgets (defaults 40 / 1200); Resolver Update raises them to 300 / 6000 for one dispatch with `only_connector=crisiswatch_deep` |
| `PYTHIA_PROMPT_LANES_MAX_USD` | Per-process spend cap for the lanes, also the projected-spend cap the selection admits gated variants against (default 8; "8" in both production workflows since 30 Dec 2026, 3 in the 13 December run; the Opus lanes and the lowest-ranked variants are dropped first) |
| `PYTHIA_PROMPT_LANES_EXPLORE_USD` | What lanes with no hindcast evidence of their own may spend per run, on the flash model on Track 2 only (default 1.5; "1.5" in both production workflows since 30 Dec 2026, 0.5 in the 13 December run). Added to `PYTHIA_PROMPT_LANES_MAX_USD` for the per-process cap |
| `PYTHIA_HINDCAST_SUMMARY_PATH` | Where the forecaster finds the newest hindcast summary to load into `hindcast_summary` before choosing lanes (set by both production workflows to `diagnostics/hindcast_latest/hindcast_summary.csv`; missing file = the selection uses what the DB already holds) |
| `PYTHIA_RELATIVE_RECALIBRATION_MODE` | `off` \| `shadow`: write `<model>__recal_rel` and `ensemble_anchored_v1__recal_rel` for ACE/FATALITIES (code default `off`; **`shadow` in both production workflows from 13 Dec 2026**). Never pooled |
| `PYTHIA_CRISISWATCH_BACKFILL_PAUSE_SEC` | Seconds between two snapshot downloads of the CrisisWatch backfill, doubled after a download that fetched nothing (code default 0; "5" in `resolver_update.yml` and `crisiswatch_history_backfill.yml`) |
| `PYTHIA_CRISISWATCH_BACKFILL_MONTHS` | How far back the Resolver Update's CrisisWatch backfill asks for missing editions (code default 12; **60** in `resolver_update.yml` since Dec 2026), newest first, within the walk's existing budgets |
| `PYTHIA_RC_SHIFT_SHARE` | Share of Track 1 SPD questions (salted hash of the question id) given the RC shift guidance while `PYTHIA_RC_SHIFT_GUIDANCE` is off (0..1, code default 0; **"0.5" in both production workflows since 2026-10-05**). Arm recorded on `forecasts_raw.rc_shift_arm`. Questions sent the `ace_v2b` prompt carry no arm |
| `PYTHIA_ADVERSARIAL_WITHHELD_SHARE` | Share of questions eligible for the adversarial counter-evidence block (a check loaded and RC level 1+) whose SPD member prompts withhold it (salted hash of the question id; 0..1, **code default 0.5**, "0.5" in both production workflows from the 13 Dec 2026 run; 0 switches the experiment off and shows the block to all). Arm on `adversarial_arm` |
| `PYTHIA_TRIAGE_PLACEHOLDER_LABEL` | Forecast prompts say a hazard the regime-change flag selected was never triaged, instead of printing its placeholder `triage_score` 0.0 (0/1, code default 0; **"1" in both production workflows from the 13 Jan 2027 run**). Off = byte-identical prompts |
| `PYTHIA_TRIAGE_STANDING_CRISIS_FROM`, `PYTHIA_TRIAGE_CONFLICT_CALL_OFF_FROM`, `PYTHIA_TRIAGE_SEASONAL_ANCHORS_SHADOW_FROM`, `PYTHIA_TRIAGE_SEASONAL_ANCHORS_LIVE_FROM` | The first window month (YYYY-MM) of each triage change, over `triage:` in `pythia/config.yaml`; `off` stops it. Set in no workflow |
| `PYTHIA_RC_SHIFT_GUIDANCE` | Track 1 SPD prompts ask members to SHIFT the SPD in the RC direction with a base-rate sharpness anchor instead of widening it, and add `reasoning_trace.rc_shift` (0/1, code default 0; "0" in `pythia_pipeline_stage.yml` and `run_horizon_scanner.yml`, kept in lockstep). Off = byte-identical prompts |
| `PYTHIA_ADVICE_FAMILY_CARRYOVER` | Members with fewer than 20 own questions are shown their model family's calibration findings as observations, decayed by their own count (0/1, code default 0; **"1" in `pythia_pipeline_stage.yml` and `run_horizon_scanner.yml`**) |
| `PYTHIA_ADVICE_EXPERIMENT_SHARE` | Share of questions (hash of the question id) given no calibration advice at all, so the advice can be measured (0..1, code default 0; **"0.5" in both production workflows**) |
| `PYTHIA_FAMILY_RECALIBRATION_MODE` | `off` \| `shadow` \| `apply` per-family correction of Track 1 members before pooling (code default `off`; **`shadow` in both production workflows** since 30 December 2026; a group whose factors were fitted under other prompt versions is shadowed) |
| `PYTHIA_MEMBER_ADVICE` | Append each member's own calibration advice to its prompt tail (0/1, default 1) |
| `PYTHIA_ADVICE_BLOCK_GROUPS` | Comma-separated `HAZARD/METRIC` groups whose calibration advice is neither generated nor injected into prompts (default empty). Used to withhold advice learned from outcomes known to be wrong, e.g. `ACE/FATALITIES` while its battles-only resolutions were being replaced. Unset in both production workflows: checked 2026-10-06, the shared-advice repair (#974) renders observations and drops the prior-anchoring line under `PYTHIA_PRIOR_ANCHOR_SPD`, so the stored ACTION text no longer reaches the prompt |
| `PYTHIA_BLOCK_PROVIDERS` | Comma-separated provider names to exclude from ensemble |
| `PYTHIA_RC_MODEL_PASS1` / `PYTHIA_RC_MODEL_PASS2` | Override RC LLM model per pass |
| `PYTHIA_PREFLIGHT_MODELS` / `PYTHIA_PREFLIGHT_TIMEOUT_SEC` | Provider preflight: `provider:model,...` override of the model each provider is asked on, and the per-call timeout (default 60) |
| `PYTHIA_BILLING_DIFF_WARN_PCT` | Billing reconciliation: how far the ledger may sit from a provider's billed figure before the row is `mismatch` (default 15) |
| `PYTHIA_BUNDLE_LOCAL_LOGS` | Comma list of this job's teed log files or directories the debug bundle copies into `workflow_logs/current_job/` (default `sibyl_stdout.txt,gate_out.txt,diagnostics/job_logs`) |
| `PYTHIA_PROVIDER_PREFLIGHT_PATHS` | Comma list of preflight reports the debug bundle reads (default `diagnostics/provider_preflight.json`) |
| `PYTHIA_CREDIT_RETRY_PAUSE_{PROVIDER}` | Credit-retry pause in seconds per provider (default: OpenAI=900, Anthropic=300, Google=600) |
| `PYTHIA_CREDIT_RETRY_MAX_{PROVIDER}` | Credit-retry max attempts per provider (default: 3 for all) |
| `PYTHIA_BATCH_API_ENABLED` | Master switch for provider Batch-API submission (0/1, default 0) |
| `PYTHIA_BATCH_PROVIDERS` | Providers allowed to batch (default "openai,anthropic,google"; others stay sync) |
| `PYTHIA_BATCH_MAX_WAIT_H` | Max hours to wait on a provider batch before cancel + sync fallback (default 24) |
| `PYTHIA_OPENAI_BATCH_FILE_WAIT_SEC` / `PYTHIA_OPENAI_BATCH_VALIDATE_WAIT_SEC` / `PYTHIA_OPENAI_BATCH_SUBMIT_BUDGET_MIN` | OpenAI submit-time guards (defaults 60 / 120 / 20): wait for the uploaded JSONL to report `processed`, watch the new batch leave `validating`, and on a file-access rejection retry on a backoff ladder (30, 60, 120, 300 s, last rung repeats) within a budget shared across the process — the first retry against the SAME file, later ones re-uploading. The pipeline workflow sets the budget to 20 on submit stages and 10 on collect stages |
| `PYTHIA_BATCH_RESUBMIT_AT_COLLECT` / `PYTHIA_BATCH_RESUBMIT_WAIT_MIN` / `PYTHIA_BATCH_RESUBMIT_POLL_SEC` | Collect-stage re-batch (defaults 1 / 90 / 60): before the sync fallback, re-submit every request that never got a batch result and wait in-process up to the minutes given (never past `PYTHIA_BATCH_MAX_WAIT_H` from the original submit); stragglers are cancelled and their completed items salvaged. `0` switches it off without a code change |
| `PYTHIA_BATCH_CANCEL_SETTLE_SEC` | How long `cancel_and_salvage` waits for a provider cancel to SETTLE before it collects the completed items (default 720, OpenAI's documented ten-minute `cancelling` ceiling plus margin). Every cancel site — the wait cap, the re-batch deadline, the in-flight drain — goes through it |
| `PYTHIA_PROMPT_V3_ORDER` | Static-first prompt assembly for cache-friendly prefixes (0/1, code default 0; set to 1 in the three production workflows since 2026-07-27) |
| `PYTHIA_PROMPT_CACHE_ENABLED` | Anthropic cache_control blocks + OpenAI prompt_cache_key (0/1, code default 0; set to 1 in the three production workflows since 2026-07-27) |
| `PYTHIA_SPD_V2_USE_BAYESMC` / `PYTHIA_SPD_V2_WRITE_BOTH` | Gate whether `ensemble_bayesmc_v2` is produced at all (both default "0" in `forecaster/cli.py`) — with both off, Track 1 writes only the mean aggregation |
| `PYTHIA_HS_PRIORITY_THRESHOLD` | Triage-score cutoff for the "priority" tier that routes RC-0 questions to Track 2 (default 0.50) |
| `PYTHIA_PROVIDER_FAILURE_THRESHOLD` / `PYTHIA_PROVIDER_COOLDOWN_SECONDS` | Provider-level circuit breaker in `forecaster/providers.py` (defaults 6 consecutive failures / 60s cooldown) — separate from, and in addition to, the Brave breaker |
| `PYTHIA_LLM_RETRIES` / `PYTHIA_GOOGLE_SPD_RETRIES` | Transient-retry depth for SPD calls (defaults 3 and 1; the pipeline pins the Google one to 1) |
| `PYTHIA_TRIAGE_MODEL_PASS1` / `PYTHIA_TRIAGE_MODEL_PASS2` | Override the triage LLM model per pass |
| `PYTHIA_SCENARIO_MODEL_ID`, `PYTHIA_TRACK2_MODEL_ID`, `PYTHIA_GROUNDING_MODEL_ID`, `PYTHIA_WEB_RESEARCH_MODEL_ID`, `HS_MODEL_ID` | The purpose-specific overrides that win over the config `roles` block (see the model-registry section) |
| `PYTHIA_SPD_HARD_FAIL` | Make SPD failures fatal to the in-process pipeline runner |
| `CANONICAL_DB_ARTIFACT_NAME` / `CANONICAL_DB_RUN_ID` / `CANONICAL_DB_WORKFLOW` | Steer the API's canonical-DB artifact discovery (`pythia/api/db_sync.py`) |
| `PYTHIA_POPULATION_CSV_PATH` | Population table backing per-capita risk-index normalization |

Provider API keys: `OPENAI_API_KEY`, `GEMINI_API_KEY` (`GOOGLE_API_KEY` is accepted as a fallback), `ANTHROPIC_API_KEY`. Canonical DB sealing: `CANONICAL_DB_KEY` (a passphrase; see docs/SECRETS.md). Connector auth: `ACLED_USERNAME`/`ACLED_PASSWORD` (or `ACLED_REFRESH_TOKEN`), `GO_API_TOKEN` (IFRC), `IDMC_API_TOKEN`, `ACAPS_USERNAME`/`ACAPS_PASSWORD`, `IPC_API_KEY`, `BRAVE_SEARCH_API_KEY`. API auth accepts `PYTHIA_API_TOKEN` or `PYTHIA_API_KEY`.
