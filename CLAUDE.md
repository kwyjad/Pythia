# CLAUDE.md

What every session needs. The detail loads or is opened only when needed:

- `.claude/rules/<subsystem>.md`: the rules, each learned from a production failure. A file loads by itself when you open a file it governs.
- `docs/system/<part>.md`: how each part works.
- `docs/failure_modes/<subsystem>.md`: the post-mortems. Start at `docs/failure_modes/INDEX.md`.

**Before you change a subsystem, open its rules file and its `docs/system/` page** (the map below names both). When something breaks, search `docs/failure_modes/` first; it has probably broken before.

## What Fred is

Fred (the code calls it Pythia) is an end-to-end AI forecasting system for humanitarian crises. Each month it scans about 120 countries for emerging hazards (conflict, drought, floods, tropical cyclones), asks questions about the next six months, runs an ensemble of language models to put probabilities on people affected, deaths and events, then scores itself against what happened. DuckDB is the only database. A FastAPI service and a Next.js dashboard serve the results to the public.

```
Resolver facts -> Horizon Scanner (grounding, regime change, triage) -> questions
  -> structured data, counter-evidence -> Forecaster ensemble -> Sibyl (deep research)
  -> Interpreter report -> release -> API -> dashboard
Outcomes: compute_resolutions -> compute_scores -> compute_calibration -> advice -> next run
```

## How to work here

- New branch, commit as you go, open a pull request, wait for CI and Lint to be green, then merge. Leave branches in place.
- Nothing merges, and no canonical-database workflow is dispatched, from the 10th to the 14th of a month.
- Production runs unattended: the Resolver on the 11th, the forecast on the 13th. Nothing may need a person each month.
- Every experiment goes in `docs/experiments_register.yml` before it runs, with a results note.
- Never rewrite a stored forecast, score or primary-aggregate stamp.
- Say when a secret, site or file cannot be reached. Never guess or substitute.
- The repository is public. So are its artifacts and its logs.

## Rules that apply everywhere

Each is also in its rules file, in the same words.

**Secrets**
- A credential never travels in a URL. The Gemini key goes in the `x-goog-api-key` header: requests quotes the URL in every connection error and HTTPError, and that text is stored in tables the public release carries. A source whose API only takes a query-string key (IPC) has its errors scrubbed before they are logged or stored.
- Error, usage and debug text is scrubbed where it is WRITTEN (`pythia.secret_scrub.scrub_text`, applied in the `llm_calls` writers, `llm_batch.py`, `grounding_debug_json` and the IPC paths), and scrubbed BEFORE it is truncated, or a key cut in half survives the pattern. Prompts and responses are not rewritten at write time.
- Nothing personal travels in the repository: no personal email, account name or provider organisation id in code, tests or documentation (a test fixture uses `org-EXAMPLE...`), no other organisation's name in a template or default (the ReliefWeb appname placeholder is `your-approved-reliefweb-appname`), no credential is tracked (ci-lint's `scripts/ci/tests/test_repo_secret_scan.py` applies `pythia/secret_scrub.py`'s shapes to every tracked text file, with a reasoned allow-list of fixtures), no local database copy, run log or build cache is tracked (`.gitignore`: `data/*.duckdb*`, `/logs/`, `.tmp/`, `*.tsbuildinfo`), and no credential-shaped file is tracked (`.gitignore` covers `.env.*`, `*.pem`, `*.key`, `.cdsapirc`, `.netrc`, `.streamlit/secrets.toml`, keeping the `.template`/`.example`/`.sample` files). A vulnerability is reported privately through GitHub (`SECURITY.md`), which also says what is public by design.

**The canonical database**
- Every DuckDB this repo installs is bounded below 2 (`"duckdb>=1.4,<2"`, or the constraints file), and every FRESH database file it builds is attached with `STORAGE_VERSION 'v1.4.0'` (`build_release_db._attach_fresh`): DuckDB 2.0 writes a new file in storage version 999, which no 1.x opens, while a 2.0 process writing into an existing 1.x file leaves its format alone. The release builder exits 3 on a file above storage version 68, `db_sync` refuses to swap in a release this process cannot open, and the serving connection answers 503 with `/v1/health` naming `db_unreadable`. `resolver/tests/test_ci_shell_sanity.py` fails any unbounded `pip install duckdb`.
- Inside the pipeline, never open a raw read-only `duckdb.connect` on the Pythia DB path — use `pythia.db.schema.connect` (or `duckdb_io.get_db`).
- Never assume a `duckdb_io` handle survives a call into forecaster/pythia loader code — re-acquire it, don't reopen once and hope. Anything holding a `get_db()` connection across `_load_structured_data` (or the food_security/acaps loaders) must reopen afterwards: those loaders `close_db()` the shared cached handle.
- `TransactionContext Error: Current transaction is aborted` is a statement about the *previous* statement — never convert it into an answer about the object being probed.
- A canonical producer never uploads over a NEWER canonical DB: every `pythia-resolver-db` upload (through `.github/actions/upload-canonical-db`) is IMMEDIATELY preceded by `.github/actions/guard-canonical-upload`, a step of its own because chain diagnostics read its outcome, which compares the artifact the run downloaded (the staged pipeline records it in `canonical_lineage` at its first stage) with the newest canonical artifact and stops RED when another run uploaded after it. The concurrency group serialises runs; it says nothing about which DB each run started from.
- Nothing in CI may `git push` to `main`: branch protection rejects it (GH006). A workflow that needs to publish state writes it to the canonical DB, which already travels in the artifact. The one exception is `spei3_refresh.yml`, which commits its feed with `SPEI3_COMMIT_TOKEN` because it must stay out of the canonical DB's concurrency group.

**Publishing something false**
- A backfilled score is named apart from a live one (`ensemble_anchored_v1_backfill`): a backfill fitted with hindsight read as a live forecast is the shortcut that decides an experiment before it ran.
- A placeholder is never a measurement: a column that is NOT NULL gets a placeholder, and the label beside it (`tier = 'rc_promoted'`) must say so, because a tier derived from the placeholder reads as a verdict nobody reached.
- A question counted once is counted from its FORECAST OF RECORD, the latest PRODUCTION run that forecast it (`pythia/tools/forecast_of_record.py`), never from `MAX(run_id)` over every run and never once per run: question ids are epoch-keyed, so a rerun in the same epoch re-asks them. A question a rerun did not re-ask keeps its earlier forecast; every run's rows stay stored.
- An `is_test` parameter must default to None-and-inherit, never to `False` — a `= False` default converts a forgetful caller into silent production data.
- Any query that picks a "latest" run, or joins a test-stampable table (`questions`, `hs_runs`, `hs_triage`, `forecasts_ensemble`, `scores`) for a default dashboard view, must thread `include_test` and filter every table it touches.
- On the dashboard, a soft-fail must never look identical to "no data" — degrade visibly.
- A question's base rate must be drawn from the same source class and quantity definition that will resolve it. Precedence may operate WITHIN a definitional class; it must never operate ACROSS classes.
- `in_need` is modelled population exposure (GDACS: hazard footprint × population), never reported impact — it must never enter a PA series, in a base rate or in a resolution.
- "The source said nothing happened" and "we could not read the source" are different facts — a connector that blurs them manufactures a zero out of an outage. Every connector returns an outcome, never raises, and an unread rung is recorded as unread.

**Spending money unseen**
- Any provider batch must contain exactly one model — group by `(provider, model_id)`, never by provider alone.
- A feature flag that changes REQUESTS must be verified by response telemetry, not by the flag being set.
- A parse failure downstream of a billed LLM call must be logged — `llm_calls.status='ok'` means the HTTP call succeeded, not that the output was used.

## When you create something new

No matching file is open yet, so no rule loads. Read these first.

| Creating | Read first | The part people miss |
|---|---|---|
| a workflow | `.claude/rules/ci-workflows.md` | `permissions:`, actions pinned by SHA, no `$` in `run:`, a watchdog entry if silence costs data |
| a job that uploads the canonical DB | `.claude/rules/ci-workflows.md`, `docs/system/canonical_db.md` | the guard and seal actions, all three discovery lists, the concurrency group on the writing job |
| a database table | `.claude/rules/duckdb.md`, `.claude/rules/release-archive.md` | `PUBLISHED_TABLES` or `EXCLUDED_TABLES`; stamp write times explicitly |
| a test file | `.claude/rules/testing.md` | name it in a workflow's pytest command, or it runs nowhere |
| an experiment, arm or lane | `.claude/rules/experiments.md` | the register entry, its own hash salt, a comparison group |
| a model, provider or LLM call | `.claude/rules/models-providers.md` | a price in `pythia/model_costs.json`; one rich `llm_calls` row |
| an LLM phase | `.claude/rules/web.md` | the cost buckets in `resolver/query/costs.py` and on the dashboard |
| a connector or fetch | `.claude/rules/connectors.md` | "nothing happened" and "could not read" are different outcomes |
| a prompt, or data shown in one | `.claude/rules/prompts.md` | snapshot first; check something renders it |
| a Resolver Update step | `.claude/rules/resolver-diagnostics.md` | tee its log; declare it in `resolver/diagnostics/writer_steps.py` |
| a scheduled job that commits a file | `.claude/rules/spei3.md` | merge on the feed's key; gate before replacing |
| an API route | `.claude/rules/security.md` | validate parameters, cap lists, filter test rows |

## Commands

```bash
pip install -r python_library_requirements.txt
python3 -c "from pythia.db.schema import ensure_schema; ensure_schema()"
python3 -m pytest forecaster/tests/ -v          # also: horizon_scanner interpreter pythia resolver
python3 -m pytest tests/ -v                      # cross-module, Sibyl included
uvicorn pythia.api.app:app --reload --port 8000
cd web && npm install && npm run dev             # npm run lint, npm test, npm run build
# what ci-lint runs on every pull request, in part:
python3 -m pytest --noconftest resolver/tests/test_ci_shell_sanity.py scripts/ci/tests/test_repo_secret_scan.py scripts/ci/tests/test_claude_md_size.py
python3 scripts/ci/check_test_wiring.py
```

API tests need `fastapi`, some others `openai`. More in `docs/system/development.md`. Set `PYTHIA_TEST_MODE=1` for any run that is not production.

## Map

Rules are in `.claude/rules/`, pages in `docs/system/`, key files in `docs/system/key_files/`.

| Directory | What | Rules | Pages |
|---|---|---|---|
| `.github/` | workflows | `ci-workflows`, `testing`, `batch-pipeline` | `workflows`, `schedule_and_backfill`, `canonical_db` |
| `calibration/`, `data/`, `outputs/`, `vendor/` | small tracked data, legacy output, a wheel placeholder | none | none |
| `docs/` | overview, decks, prompts, experiments register | `experiments`, `prompts` | `editing_guides`; key files `docs` |
| `forecaster/` | the ensemble, SPD and binary prompts | `models-providers`, `prompts`, `batch-pipeline`, `experiments` | `model_registry`, `regime_change_and_tracks`, `batch_pipeline`; key files `forecaster` |
| `horizon_scanner/` | regime change, triage, ENSO, cyclones, CrisisWatch | `horizon-scanner`, `prompts`, `crisiswatch`, `enso-seasonal-tc` | `regime_change_and_tracks`, `provider_failures`; key files `horizon_scanner` |
| `interpreter/` | the monthly report | `interpreter` | key files `interpreter`; `docs/interpreter.md` |
| `pythia/` | schema, config, connectors, batches | `duckdb`, `models-providers`, `connectors`, `test-mode` | `databases`, `overview`, `cycle_budget`; key files `pythia` |
| `pythia/api/` | the public API | `security`, `web`, `test-mode` | `dashboard`; key files `pythia` |
| `pythia/tools/` | resolutions, scores, references, signals | `scoring`, `references`, `experiments`, `conflict-displacement` | `scoring_calibration`, `conflict_displacement`; key files `pythia_tools_*` |
| `resolver/` | fact ingestion, diagnostics | `connectors` and one per source, `resolver-diagnostics` | `resolver`; key files `resolver` |
| `resolver/hazard_resolution/` | the people-affected machine | `pa-machine`, `pa-drought`, `pa-backcast`, `connectors-gdacs` | `pa_machine` |
| `scripts/` | CI tools, bundles, question creation | `bundles`, `release-archive`, `spei3`, `ci-workflows` | `diagnostics_and_bundles`, `archive_and_reports`; key files `scripts` |
| `sibyl/` | the deep-research track | `sibyl` | `sibyl` |
| `tests/` | cross-module and Sibyl tests | `testing` | `development` |
| `tools/` | read-only probes | `connectors` | key files `tools` |
| `web/` | the dashboard | `web` | `dashboard`; key files `web` |

## Where the old sections went

Code comments cite the old file by section name. The last full version is `CLAUDE.md` at commit `9f03b7e47f4cc4c99703fffc53accb115bdf93f9`.

| Old section | Now |
|---|---|
| Invariants: Security | `security`, `ci-workflows`, `release-archive`, `web` rules |
| Invariants: Batch pipeline and LLM cost | `batch-pipeline`, `models-providers`, `sibyl`, `horizon-scanner` rules |
| Invariants: Verification and telemetry | `references`, `experiments`, `scoring`, `resolver-diagnostics`, `bundles`, `spei3`, `pa-machine`, `prompts`, `sibyl` rules |
| Invariants: Test-mode and dashboard correctness | `test-mode`, `web`, `conflict-displacement` rules |
| Invariants: DuckDB; Prompts and model configuration | `duckdb` rules; `prompts`, `models-providers`, `experiments` rules |
| Invariants: Connectors and upstream data | `connectors`, `connectors-acled`, `connectors-gdacs`, `crisiswatch`, `enso-seasonal-tc`, `scoring` (partial months) rules |
| Invariants: Ground truth and base rates | `scoring`, `conflict-displacement` rules |
| Invariants: PA resolution machine; Interpreter report | `pa-machine`, `pa-drought`, `pa-backcast` rules; `interpreter` rules |
| Invariants: Release publishing; CI wiring | `release-archive` rules; `ci-workflows`, `testing`, `batch-pipeline` rules |
| Known failure modes, or an entry cited by date or run | `docs/failure_modes/INDEX.md` |
| Project overview, Repository layout, pipelines, Supported hazards | `docs/system/overview.md` |
| Key files, do-not-move lists, resolver debug bundle | `docs/system/key_files/` |
| Databases | `docs/system/databases.md` |
| Resolver architecture, DB-first context data, Structured data bulk ingest | `docs/system/resolver.md` |
| People-affected resolution machine | `docs/system/pa_machine.md` |
| Per-horizon architecture, month anchoring, Calibration, family recalibration | `docs/system/scoring_calibration.md` |
| Dashboard redesign, Phase 4 | `docs/system/dashboard.md` |
| Regime Change (RC) scoring, RC shadow arm, CRITICAL sync constraint, Track 1 / Track 2 | `docs/system/regime_change_and_tracks.md` |
| ACE/PA: the conflict displacement ladder | `docs/system/conflict_displacement.md` |
| Sibyl (starting pack, critic loop, lanes and controls, shadow arm) | `docs/system/sibyl.md` |
| Batch-API staged pipeline, prompt caching | `docs/system/batch_pipeline.md` |
| Testing, Test mode, Build and run, Code conventions | `docs/system/development.md` |
| Common environment variables | `docs/system/environment_variables.md` |
| Prompt editing, Overview editing, Deck editing | `docs/system/editing_guides.md` |
| LLM credit-retry safety net, Brave Search circuit breaker | `docs/system/provider_failures.md` |
| Canonical DB artifact discovery | `docs/system/canonical_db.md` |
| Consolidated backfill workflow, Monthly cadence (the 11th/13th schedule), forecast of record | `docs/system/schedule_and_backfill.md` |
| Run health diagnostics, Debug bundle, Cycle diagnostics bundle, Scored-forecast and attribution bundles | `docs/system/diagnostics_and_bundles.md` |
| Drive archive, Analysis reports | `docs/system/archive_and_reports.md` |
| LLM model registry and ensemble configuration | `docs/system/model_registry.md` |
| GitHub Actions workflows | `docs/system/workflows.md` |
| Post-Edit Documentation Requirements | below |

## After a change: where the words go

This file once held everything and reached 1.36 million characters, because every session was told to add to it. Now:

- A new lesson goes in the rules file for its subsystem, in one or two sentences.
- Its story goes in `docs/failure_modes/`, with a line in `docs/failure_modes/INDEX.md`.
- How something works goes in `docs/system/`.
- `CLAUDE.md` changes only when something true of every session changes.
- When a fix makes old text wrong, edit the old text. Do not add a second version.

`scripts/ci/tests/test_claude_md_size.py` (ci-lint) fails when this file passes 200 lines or 20,000 characters, or a rules file passes 30,000.

Other documents, for changes of substance only:

- `README.md`: setup, dependencies, usage, file structure, how to run.
- `docs/fred_overview.md`: what Fred does, in plain English for readers who do not code. Run `bash scripts/snapshot_overview.sh "" "<what is about to change>"` first; its shape and rules are in `docs/system/editing_guides.md`.
- `docs/decks/`: a change that earns an entry in the overview's "Changes in this Version" also means checking the decks `docs/decks/manifest.json` maps to it.
