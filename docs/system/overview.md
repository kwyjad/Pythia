# Fred: overview, pipelines and layout

How this part of Fred works. Moved word for word from `CLAUDE.md` at commit `9f03b7e47f4c`.

## Project overview

Pythia is an end-to-end AI forecasting system for humanitarian crises. It scans countries for emerging hazards, produces triage signals, generates research briefs, runs LLM ensembles for probabilistic forecasts (SPDs), scores and calibrates them, and serves outputs via a FastAPI API and Next.js dashboard.

**Core pipeline:**
```
Resolver facts/base rates -> Horizon Scanner per-hazard pipeline (RC grounding → RC → triage grounding → triage)
  -> Structured data connectors (ReliefWeb, ACAPS, IPC, ACLED political, ENSO, seasonal TC, HDX Signals, ACLED CAST, GDACS, GDACS event history, FEWS NET IPC)
  -> Adversarial checks (RC L1+) -> Forecaster SPD ensemble
  -> Sibyl parallel track (15 questions: 13 regime-change picks with a conflict focus, plus 2 no-RC ACE controls; two trials each, one with the structured-data pack; agentic web research)
  -> DuckDB -> FastAPI API -> Next.js Dashboard + CSV/Excel exports
```

**Post-forecast pipeline:**
```
compute_resolutions (ground truth from Resolver) -> resolutions table
  -> compute_scores (Brier, log loss, CRPS per horizon) -> scores table
  -> compute_calibration (weights per hazard/metric) -> calibration_weights
  -> generate_calibration_advice (per-hazard/metric prompt guidance) -> calibration_advice
```

## Repository layout

```
Pythia/
  horizon_scanner/     # Country/hazard triage via LLM (per-hazard RC + triage, reliefweb)
    enso/              #   ENSO index ladder + computed phase (indices.py); IRI Quick Look for decoration
    seasonal_tc/       #   Seasonal TC forecast scrapers (TSR, NOAA CPC, BoM) + country-basin mapping
    rc_prompts.py      #   Per-hazard RC prompt builders (ACE, DR, FL, TC; an HW builder exists but HW is blocked)
    hs_triage_prompts.py  # Per-hazard triage prompt builders
    rc_grounding_prompts.py  # RC-specific grounding queries
    hs_triage_grounding_prompts.py  # Triage-specific grounding queries
    hdx_signals.py     #   HDX Signals (OCHA automated crisis monitoring) connector
    conflict_forecasts.py  # Unified conflict forecast loader (VIEWS + CF.org + ACLED CAST)
  forecaster/          # LLM ensemble for SPD forecasts (structured data + SPD phases)
  sibyl/               # Parallel deep-research forecasting track (agentic open-web research)
  resolver/            # Fact ingestion, resolution, and ground truth DB
    connectors/        #   Connector protocol + registry (ACLED, IDMC, IFRC Montandon, GDACS, FEWS NET IPC, IPC API) + forecast registry (VIEWS, CF.org, ACLED CAST)
    diagnostics/       #   Run-scoped evidence: redaction, JSONL streams, the shared HTTP recorder
    hazard_resolution/ #   PA resolution machine (rulebook.yaml, haz_* schema, population loader; Phase 1: cyclone detection + zeros — IBTrACS, ReliefWeb silence sweep, vendored NE boundaries; Phase 2: GDACS flood detection + the impact ladder — EM-DAT/IFRC GO/IDMC IDU connectors, deterministic reconciler; Phase 3: ladder rung 2 — ReliefWeb document selection, LLM figure transcription, deterministic post-processing; Phase 4: drought — IPC Phase 3+ delta gated by drought indicators, no ladder and no LLM; Phase 5: backcast + base rates + DFO cross-check + acceptance report; Phase 6: the base-rate block injected into PA forecast prompts)
    ingestion/         #   Source-specific fetch/normalise clients (acled_client, idmc/)
    transform/         #   Adapters, normalisation, source resolution
    tools/             #   Pipeline orchestrator (run_pipeline.py), precedence, deltas, enrichment
    db/                #   DuckDB schema + helpers
  pythia/
    api/               # FastAPI service (50+ endpoints)
    db/                # DuckDB schema definitions + migrations (schema.py is authoritative)
    tools/             # Post-forecast compute scripts (resolutions, scores, calibration, calibration advice)
    web_research/      # Shared retriever backends (Brave [primary], OpenAI, Gemini, Claude). NB: the Exa/Perplexity
                       #   branches in web_research.py are unimplemented stubs returning `backend_unimplemented`
    prediction_markets/  # Prediction market signal retriever (Metaculus, Polymarket, Manifold)
    acaps.py           # ACAPS unified connector (INFORM, Risk Radar, Daily Monitoring, Access)
    acled_political.py # ACLED event-level political data connector
    adversarial_check.py # Counter-evidence checks for RC Level 1+ cases
    food_security.py   # Unified food security loader (FEWS NET primary, IPC API fallback)
    fewsnet_food_security.py  # Backward-compat shim → food_security.py
    market_snapshot.py # Manifold prediction market snapshot utility
    tests/             # Pythia-specific tests
  interpreter/         # Plain-language report generator (Opus 5.5 explains, never calculates; Phases 0-6 built and fully wired — see docs/interpreter.md)
  web/                 # Next.js 16 dashboard (React 19, TypeScript, Tailwind 3; Node 22)
  tests/               # Cross-module integration tests
  docs/                # Component documentation
  scripts/             # Operational scripts
  .github/workflows/   # CI + scheduled pipelines
```

## Supported hazards and metrics

Hazards allowed (from `config.yaml`): FL, DR, TC, HW, ACE, DI, CU, EC, PHE. MULTI/OT disabled; ACO retired in favor of ACE.

**Active pipeline hazards**: Only **ACE, DR, FL, TC** are processed by the pipeline. DI, CU, and HW are fully silenced — they are blocked at the hazard catalog level (`BLOCKED_HAZARDS` in `db_writer.py`) and never enter RC assessment, triage, grounding, or question generation. This saves all LLM/grounding calls previously spent on these unforecastable hazards. The pipeline processes exactly 4 hazards per country (minus seasonal screen-outs for TC).

Question generation (`scripts/create_questions_from_triage.py`) supports:
- **ACE**: FATALITIES, and PA only for a regular IDMC reporter (since 2026-10-08)
- **DR**: PHASE3PLUS_IN_NEED, EVENT_OCCURRENCE (PA remapped to PHASE3PLUS_IN_NEED for FEWS NET countries)
- **FL**: PA, EVENT_OCCURRENCE
- **TC**: PA, EVENT_OCCURRENCE
