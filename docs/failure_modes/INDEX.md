# Failure modes: index

Every post-mortem, by subsystem. The date is the first one the entry states; "undated" means it states none. Search this folder when something breaks, and before reporting something as new. `docs/audit_2026-07.md` lists what was looked at and found not to be a bug.

A new entry goes at the top of its file, with a line here.

## [Security](security.md)

- 2026-12-16: Files a public repository should not carry, no secret scan, and actions on moving tags
- 2026-12-16: The rate limiter trusted a header the visitor writes
- 2026-10-02: Personal details and a credential-shaped file would have gone public with the repository
- 2026-10-02: A fork's pull request could have chosen what the pipeline ran
- 2026-10-02: What a model chose could reach the runner
- 2026-10-02: The API and dashboard trusted every caller
- 2026-10-02: The public release could carry the Gemini key, and redistributed licensed source data
- 2026-07: SQL injection via `iso3`/`forecaster_run_id` API query params

## [The API and the dashboard](api_and_dashboard.md)

- 2026-12-16: The dashboard ran a framework that no longer got security fixes
- 2026-10-10: A question page ran the API out of memory every week or two
- 2026-10-02: The dashboard served the DB it booted with: every release since the last restart was downloaded and ignored
- 2026-08-03: A degraded API blanked the whole homepage, and that blank was misread as data loss
- 2026-08-03: run_summary's Sibyl block had no test filter and fell back to the newest row in the table
- 2026-08-03: `core._test_filter` had no column guard, so a missing `is_test` zeroed the dashboard ONLY with Test OFF
- 2026-08-03: The dashboard reported "6 / 5" ensemble models — Sibyl counted as a member
- 2026-07-15: Test toggle OFF still showed test-run data on Countries/Forecasts pages; "Last updated" advanced on test publishes
- 2026-07-16: Costs page: Sibyl spend absorbed into "other", `sibyl_ms` always 0, and phase-less generic rows unattributable
- 2026-07-13: Run Results dashboard showed "0 forecasts but $X cost" with Test OFF, and leaked test costs into production cost views
- 2026-07: DuckDB per-path instance caching defeated every API connection reopen
- 2026-07: `/v1/version` staleness probes and download-export cache pinned pre-refresh data
- 2026-07: API OOM-killed on the 2GB Render instance
- undated: Legacy blocked-hazard questions retired from diagnostics endpoints

## [The API and the dashboard, earlier archive](api_and_dashboard_archive.md)

- undated (archive): DuckDB cache key mismatch
- undated (archive): API stale DB connection after sync
- undated (archive): API stale DB connection after sync — flag-only gate unreliable
- undated (archive): `/v1/admin/force_sync` had the same flag-only blind spot
- undated (archive): API frozen on stale DB by a wedged temp path (`[Errno 21] Is a directory`)
- undated (archive): API `_refresh_latest_runs` used cached connection
- undated (archive): DuckDB WAL replay crash on startup
- undated (archive): Resolver page IFRC/IDMC/ACLED showing "No data"

## [The public release and the canonical database](release_and_canonical_db.md)

- 2026-12-16: The working database was downloadable by anyone, and carried more than the release
- 2026-12-16: Any new table shipped in the public release by default
- 2026-11-19: The dashboard answered 500 on every data route for five days: the release was written by DuckDB 2.0
- 2026-10-13: The 11 October 2026 resolutions chain was refused at upload, and no artifact said what had happened
- 2026-10-12: The 11 October 2026 resolutions chain was refused at upload, and nothing was published
- 2026-10-08: Every flood zero carried the whole GDACS cache, twice
- 2026-10-07: The canonical DB grew 18 GB -> 30.6 GB in nine days, 40% of it an audit table
- 2026-10-06: A skipped Resolver Update started a chain, and that chain overwrote a newer canonical DB
- 2026-08-26: The calibration summary step could kill the whole publish over a diagnostics read
- 2026-09-01: A wall clock inside the hashed payload turned every raw cache into an append-only log — 3.0 GB to 17.7 GB in 26 nights
- 2026-08-06: The canonical DB outgrew GitHub's release-asset limit, and the publish path deleted the working asset before finding out
- 2026-07-28: Every publish went red AFTER successfully uploading the release — inline DB inspect had no checkout
- 2026-07: `inspect_resolver_duckdb.yml` crashed on a fresh/reset DB (`NoneType.__format__`)
- 2026-07: `publish_latest_data.yml` regression guard hard-fails on a fresh reset DB — by design
- 2026-07: Manual dispatch of Compute Resolutions / Compute SPD Scores always failed
- undated: Post-calibration DB never published — workflow_run chain too deep
- undated (archive): DuckDB WAL replay crash on artifact download
- undated (archive): Calibration workflow manual dispatch broken
- undated (archive): Calibration workflow stuck on March "repaired DB"
- undated (archive): Publish workflow can overwrite newer release with stale DB
- undated (archive): Publish workflow auto-trigger noise from upstream workflow_run
- undated (archive): Publish workflow default-dispatch hard-fails on stale candidate
- undated (archive): Post-pipeline DB never propagates back into upstream workflows
- undated (archive): Publish workflow row-count guard blocks fresher DBs with fewer rows

## [CI and schedules](ci_and_schedules.md)

- 2026-11-24: Both Phase 2.6 conflict displacement steps crashed on every scheduled Resolver Update and read green
- 2026-10-08: Thirty-nine test files ran in no workflow, and one test passed or failed with test order
- 2026-09-03: Pre-flight audit of the Resolver Update workflow before the September 2026 dispatch
- 2026-08-28: A single late cron tick cost six weeks of ground truth, and nothing anywhere reported it
- 2026-07-30: The workflow sanity checks were never triggered by workflow changes
- 2026-07-29: A test guards the directory it IMPORTS from, not the directory it lives in — and ten of them were wired to nothing
- 2026-07-30: workflow_dispatch BOOLEAN inputs are not reliably typed when a stage is dispatched over the REST API
- 2026-07: Resolver Update reset run canceled at the 2-hour job timeout
- 2026-07: `resolver_update.yml` reset input silently ignored

## [The staged batch pipeline and its poller](batch_pipeline.md)

- 2026-10-08: A refused re-arm ended the poller chain
- 2026-10-07: The poller chain stopped twice during the 7 Oct 2026 rehearsal with batches still in flight
- 2026-10-07: The poller re-dispatched the final stage of three finished pipelines
- 2026-09-15: The re-batch's salvage fetched before the cancel had settled, a flaky poll cost a family its discount, and a tripped breaker blocked every hazard
- 2026-09-15: The OpenAI batch rejection was an incident, not a race, and the pipeline had one move for it: full price
- 2026-09-01: The 2026-09-01 run: four OpenAI batches rejected their own input file, three member forecasts were lost to a prose field, and the CrisisWatch edition was three months old
- 2026-08-03: The poller's cron is unreliable at ignition, and stage 4 threw away the one post-run diagnostic that mattered
- 2026-07-29: An OpenAI batch returned zero results and the reason was unrecoverable
- 2026-07-31: The poller's self-chain died 6 hours before the ceiling it exists to outlive
- 2026-07-30: The batch-economics reporter blamed providers for spend that was never batchable
- 2026-07-30: A staged pipeline whose submit stage created zero provider batches died at the next stage
- 2026-07-30: The poller dropped every run-shaping dispatch input, so a smoke run became a full production run at stage 2
- 2026-07-28: Batch state was not pipeline-scoped — month 2 would replay month 1's LLM outputs verbatim

## [Models and providers](models_and_providers.md)

- 2026-11-26: The December 2026 lineup: Gemini 4 Argon would have run without its thinking level, its timeout, or a true record of its temperature
- 2026-10-14: Anthropic's usage limit was found one call at a time
- 2026-10-14: The 13 Oct 2026 run wrote fifteen times more Anthropic cache than it read, priced Gemini Flash from a promotion that ends, and stored one OpenAI answer cut mid-JSON
- 2026-10-12: Gemini 3.5 Flash was deprecated and silently redirected to 3.6 Flash
- 2026-10-08: RC-arm balance, binary arm stamps, the warm-gate leak, the upper-bound sentence and the poller's groups
- 2026-09-27: The GPT-5.6 -> GPT-6 swap: a temperature guard that named the wrong major version, and a grounding call that could think its whole budget away
- 2026-09-27: The Opus 5 -> 5.5 swap would have lowered Claude's thinking depth in silence, and the OpenAI prices were two cuts out of date
- 2026-07-28: Prompt caching was enabled in production but wired to no forecaster call site
- 2026-07-27: Per-model `thinking`/`temperature` never reached the SPD provider call
- 2026-07-27: A model swap that misses the sampling-param guard 400s every call
- 2026-07-27: Opus 5 thinking shares the `max_tokens` budget
- 2026-07-27: Failed grounding logged as a model named "unknown"
- 2026-07-14: llm_calls double-write: every generation call logged twice; adversarial synthesis invisible
- 2026-07: JSON-repair fallback dead — gpt-5.4 sent `temperature`
- undated (archive): Gemini SPD timeouts
- undated (archive): Gemini 2.5 Flash Lite retired
- undated (archive): Anthropic SPD max_tokens not wired through

## [Sibyl](sibyl.md)

- 2026-10-14: Sibyl cost $5.04 a question on 13 October 2026 and its cap bound halfway
- 2026-10-03: Sibyl's whole scored record rested on a run whose searches all failed
- 2026-10-02: Sibyl's top 10 let one hazard take the run, its tiebreak never broke a tie, and its selector ran in no workflow
- 2026-07: Sibyl found 0 eligible questions on test-mode HS runs

## [Experiments and references](experiments_and_references.md)

- 2026-12-30: Two prompt lanes shared one batch request, and one answer would have been stored as both
- 2026-12-30: On Track 2 the prompt lanes named each question's prompt version in the scored bundle
- 2026-12-15: The experiments follow-up misreported seven ways
- 2026-12-08: The nowcast was chosen on break months, the early-signal test chose its countries knowing the outcome, and the hindcast cap kept the oldest sources
- 2026-12-08: The break-month lane gate raised spending and admitted lanes worse on all months
- 2026-12-08: The early signals reached 11 months of a 12-year record, and the nowcast never saw them
- 2026-12-08: Live prompt lanes were ranked against `ace_v2b` while every Track 1 lane lost to what Fred publishes
- 2026-12-08: Drought alerts reached Fred weeks late, and the November drought miss was mostly alerts nobody could see
- 2026-12-08: Drought and cyclone events and Phase 3+ on a statistical base; a drought reference that only looked good with tomorrow's database
- 2026-12-08: Track 1 conflict: the anchored weight could not reach zero, and the GDACS block was checked on two paths only
- 2026-12-04: The routing and the flag had never been scored against the events they were for
- 2026-12-04: Before the 13 December run: the published v2 rescored with three bands, and the Interpreter's "unusual" cut kept within each hazard
- 2026-12-04: The published conflict-death figure became the anchored pool, and an env-only switch would have reached only the forecast job
- 2026-11-30: The dashboard's primary-forecast fallback would have shown Sibyl or a shadow as Fred's forecast on Track 2
- 2026-11-30: Conflict batch 2: statistics on stored data
- 2026-11-30: Every layer above the mechanical baseline made conflict-death forecasts worse
- 2026-09-30: Advice nobody could measure, counted in rows, and lost at every model swap
- 2026-09-29: Track 1 conflict-death forecasts lost to climatology, and the suspected cause was not the cause

## [Resolution, scoring and calibration](scoring_and_calibration.md)

- 2026-12-30: Recalibration went live before anyone had tested it, and its own rows were read backwards
- 2026-11-27: ACE/PA lower bounds were scored as the answer
- 2026-10-02: A test run's scores on a production question were stamped production
- 2026-10-02: ACLED history began in August 2025, a partial month could still resolve a question, and the prior-anchor text contradicted its own numbers
- 2026-09-30: The 1 August and 1 September 2026 prompts read a partial month as "last month", and the conflict prior was never shown as a distribution
- 2026-09-29: The scoring and calibration chain of 28 Sept 2026 went green and calibrated nothing
- 2026-09-29: The scored bundle could not say whether a forecast beat standing still, counted a nine-times-forecast question nine times, and lost every outcome revision
- 2026-09-29: 27 of 32 August conflict questions were scored against battle deaths alone
- 2026-09-29: The scored bundle could not say what a forecast was made with, a model swap outweighed the lineup, and RC-promoted hazards were stored as quiet
- 2026-08-04: GDACS modelled exposure was served to models as IFRC reported-affected history
- 2026-07-30: `_table_exists` answered about the CONNECTION, not the table — calibration could still silently no-op on DuckDB ≥ 1.5
- 2026-07: Conflict base rate treated the current partial month as complete
- 2026-07: FATALITIES zero-defaults for countries outside ACLED's universe
- 2026-07: Binary BayesMC aggregation always crashed with >1 model
- 2026-07: Binary forecasts could be written with partial month coverage
- 2026-03-21: SPD forecasts anchored +5 months late (runs 2026-03-21 → 2026-07-01)
- undated (archive): Writers assigned month_index by sort position, not by label
- undated (archive): Binary NULL-model ensemble score was nondeterministic; NULL-model convention retired
- undated (archive): CRPS was a nonstandard /K variant
- undated (archive): Zero-defaults had no left-edge/gap coverage guard
- undated (archive): Calibration weights computed but never used; aggregates polluted the weight pool
- undated (archive): Calibration pipeline silently no-ops on DuckDB 1.5.2 due to transaction-aborted state
- undated (archive): EMA centroid update duplicate-key crash
- undated (archive): Calibration advice dual-constraint failures
- undated (archive): Calibration advice hardcoded bucket thresholds
- undated (archive): Calibration advice silent exception swallowing
- undated (archive): False-zero resolution contamination

## [Conflict displacement (ACE/PA)](conflict_displacement.md)

- 2026-11-27: Five places conflict displacement figures were lost
- 2026-10-14: The conflict displacement ladder had no record of its own, and a DTM stock rise could make a country "regular"
- 2026-10-12: ACE/PA could not resolve the biggest conflict crises, because IDMC records them as multi-month figures
- 2026-10-12: ACE/PA resolved nothing, and the crises that most needed it were invisible to its only source
- 2026-10-08: The run_questions backfill would have re-asked every question the run decided not to ask
- 2026-10-06: Conflict displacement outcomes were mostly false zeros, and the loop learned them
- 2026-10-05: Conflict displacement questions read every cause of displacement and never resolved
- undated (archive): IDMC displacement hazard code mismatch

## [The people-affected resolution machine](pa_machine.md)

- 2026-11-24: ReliefWeb figures about other years, other hazards and household conversions resolved September and October 2026
- 2026-10-12: 57,004 frozen flood and cyclone NO_DATA rows were written under the withdrawn sweep rule, and the freeze kept them
- 2026-10-12: Flood and cyclone people-affected questions resolved from IFRC GO alone while the resolution machine already held the answers
- 2026-09-17: The ReliefWeb silence sweep manufactured 62,304 detections, and four smaller faults beside it
- 2026-09-04: The drought path wrote nothing for nine years, ignored a table it had just loaded, lost its main feed, and zeroed a month that had not happened
- 2026-09-08: The drought gate had no observation before its own ingests began
- 2026-09-08: 60,014 flagged rows said the machine doubted them and not why
- 2026-09-08: A worker count re-derived ten years of cyclone history
- 2026-09-07: 510 cyclone cells owed an answer, with no lever to clear them and no price on the bill
- 2026-09-07: A flag that named nothing, a ceiling that named the rule instead of the event, and 59,967 rows silent about a rejected key
- 2026-09-06: A conversion factor missing from 303 ledger rows, 71 unverifiable quotes, 558 unattributed figures and 36 countries with no denominator
- 2026-09-06: Tropical cyclone was missing eleven months, and the acceptance report presented one month as a year
- 2026-09-06: Drought resolved nothing for nine years: a semicolon read as a comma, a write stamp that never moved, 76 countries absent from a mask, and base rates published from no observations
- 2026-09-04: Three distinct ceilings across 310 ledger rows, two wrong-country documents, and a unit column that lied
- 2026-08-26: One malformed GDACS event killed four backcast months a night for eleven consecutive nights, and the discard loop hid every night's work
- 2026-08-05: The PA resolution machine shipped complete, tested, and entirely unrun — and its extraction path had five bugs that would have surfaced on the first real run

## [Connectors and upstream data](connectors.md)

- 2026-12-30: The local news signal read nothing and stored fifteen quiet countries
- 2026-12-15: The first FIRMS backfill read nothing: every request asked for 10 days and FIRMS accepts 5
- 2026-10-12: DR Phase 3+ questions were asked where the source had stopped publishing
- 2026-10-01: ACLED moved to cursor pagination; offset `page` dies on 27 October 2026
- 2026-09-10: EM-DAT stood down: six refused requests a run, and the record that had to survive it
- 2026-09-04: EM-DAT locked out and named nowhere, a scorer that matched nothing for a year, five tables written by nobody, and facts published in 2027
- 2026-09-08: The exposure figure was asked for on the one route entitled to refuse
- 2026-09-07: The flood archive refused a caller that would not say who it was
- 2026-09-07: A diagnostic probe counted as a connector failure, and a page walk that stopped on our own boundary
- 2026-09-07: GDACS refused 552 of 727 requests, and the cache that could have prevented them was read after every one
- 2026-09-07: One ACLED 403 threw away an entire monthly ingest
- 2026-09-06: The publication-date repair died on the first collision and left 296 rows dated in the future
- 2026-09-06: Three Phase-1 connectors reported rows they could not be shown to have written
- 2026-09-06: GDACS refused half its own enrichment requests, dropped seventeen cyclones for want of a coordinate, and recorded a ceiling nowhere
- 2026-09-04: ACLED: seven refresh failures a run, three token requests, web pages read as empty results, and a CAST vintage nine months frozen served as "leads 1 to 3"
- 2026-09-04: The September Resolver Update died in Phase 1: an HTTP 200 that was not JSON, and a tier-0 connector that went green with nothing
- 2026-08-04: The canonical adapter contract dropped every connector's publication date, provenance and confidence
- 2026-08-04: `resolve_sources` kept the FIRST field report of a country-month and discarded every later revision
- 2026-07-15: fewsnet_countries.json / ipc_countries.json overwritten with only the current fetch window's countries
- 2026-07-15: acled_political stored NOTHING for ~14 countries — ACLED name forms missing from the alias table
- 2026-07-15: VIEWS conflict forecasts 75 days stale with no warning
- 2026-07-14: ACLED CAST year filter could hide the freshest issue at the year boundary
- 2026-07: ACLED political events globally cross-contaminated
- 2026-07-12: ACLED political events stored NOTHING (contamination guard over-rejected)
- 2026-07-12: ACLED CAST conflict forecasts stuck at a Dec-2025 vintage
- 2026-07: Precedence policy silently non-functional in the pipeline path
- 2026-07-15: ACLED OAuth password grant missing `scope=authenticated` → HTTP 415
- 2026-07: ACLED connector (`fetch_events`) path SIGKILLed at the 900s wrapper
- undated: FEWS NET "zero PA-eligible matches" in `diagnose_pa_resolution_coverage.py` is NOT a connector bug
- undated: IPC API now integrated as supplementary source
- undated (archive): ACAPS iso3 list values
- undated (archive): ACLED CAST expired token passthrough
- undated (archive): ACAPS Humanitarian Access field names
- undated (archive): conflictforecast.org wrong value column
- undated (archive): NMME regionmask low country count
- undated (archive): ACLED OAuth credential whitespace
- undated (archive): ACLED read timeout kills resolver_update Phase 1
- undated (archive): acled_political missing from default ingest
- undated (archive): ACLED client silent stdout
- undated (archive): IDMC double-run in backfill workflow
- undated (archive): Precedence engine dropping connector metadata

## [CrisisWatch](crisiswatch.md)

- 2026-10-03: Palestine had no CrisisWatch entry, a third of conflict prompts said nothing about CrisisWatch, and the schedule move that would have fixed edition age was stopped by its own measurement
- 2026-09-07: The edition backfill walked the whole archive to find nine editions, and the step timeout killed it after two
- 2026-09-03: A regional CrisisWatch heading overwrote a country's own arrow, and the loader reported one fewer deteriorating country than the scraper found
- 2026-08-03: A transient archive.org refusal silently cost a whole CrisisWatch edition
- undated (archive): CrisisWatch Cloudflare block
- undated (archive): CrisisWatch empty raw_text from fetch_via_gemini

## [ENSO and seasonal cyclone outlooks](enso_and_seasonal_tc.md)

- 2026-09-04: 56 outlook rows for 8 outlooks, an August update dated May, a category that changed between runs, "October 2025" in a date column, and no NOAA release reachable
- 2026-09-06: One TSR document filed under two categories, an ENSO ladder down to its corroboration floor, and a module loaded twice
- 2026-09-04: Four `enso_state` rows still said Neutral with nothing behind them, 919 history rows called themselves fresh, and one index source was alive
- 2026-09-03: A scraped word said Neutral through a strong El Niño, and four other sources lost data the same way
- 2026-07-14: NOAA CPC scraper had the same tercile None-crash fixed for TSR in #794
- 2026-07-12: Seasonal TC (Tropical Cyclone) forecasts wrote 0 rows — TSR None-tercile crash + BoM 403
- 2026-07: Seasonal TC basin coverage: SWI + NIO sourced July 2026; ENP/CP remain sourceless

## [The SPEI-3 producer](spei3.md)

- 2026-09-11: The refusal named nothing, so the enum had to be asked for a second way
- 2026-09-14: The first intermediate run worked, and its own gate could not say what it had measured
- 2026-09-12: The switch to the intermediate release, and the two holes it opened on the way
- 2026-09-11: A token with no expiry guarded by an expiry date, and an enum literal nobody could read
- 2026-09-10: A producer that needs a click a month, a threshold one month from crying wolf, and a rung refusing six requests a run
- 2026-09-10: The index saturated and the run reported it as a git error
- 2026-09-10: The reduce read 128 months and then died on a dependency the requirements file did not name
- 2026-09-10: The dataset serves a zip whatever you ask for, and the file it wrote was named `.nc`
- 2026-09-10: The feed meant to fill nine years of the drought hole was written to be run by hand, and Pythia runs unattended

## [Resolver diagnostics](resolver_diagnostics.md)

- 2026-11-24: Six hygiene faults from the November 2026 resolver review
- 2026-09-29: Resolver Update 36401252026 (28 Sept 2026) ran green, and its register said three untrue things
- 2026-09-10: The register reported one EM-DAT lockout five times, and a `ceiling_exceeded` count read as the machine distrusting its own record
- 2026-09-09: A register that never expires, a refusal rate that cannot say what kind of no, and a flood ceiling made of a different quantity
- 2026-09-09: A run finished green carrying two failed checks, an unread EM-DAT rung and a broken flood ceiling, and none of it reached anybody
- 2026-09-04: The reconciliation called an idempotent upsert a failure and could not tell three sources on one table apart
- 2026-09-07: Six small faults, each of which cost rows or cost attention
- 2026-09-07: Three checks that could never pass, a stamp never written, and a cache that forgot its document
- 2026-09-06: Housekeeping that cost runtime, lied in the logs, or froze a source in place
- 2026-09-05: Seven small faults from run 33841370196, each of which put a wrong or missing row behind a green step
- 2026-09-03: The resolver artifact could not answer any of the seven questions a reader actually has

## [Bundles and telemetry](bundles_and_telemetry.md)

- 2026-11-24: The attribution taxonomy called a truce collapse a de-escalation
- 2026-10-14: The 13 October bundle left out Sibyl, read a shallow checkout as having no history, and called every run dirty
- 2026-10-14: Four in ten update signals were "other", and binary calls read as missing traces
- 2026-10-08: Small faults from the 7 October rehearsal
- 2026-09-03: The bundle described a healthy run and a wrecked one identically
- 2026-08-03: 49 of 122 countries were reported "degraded" because ACE was deliberately skipped
- 2026-08-03: Three diagnostics that were technically true and practically misleading
- 2026-07-29: A test run's grounding packs were written as production data
- undated (archive): Debug bundle health check false statuses
- undated (archive): Vestigial "Export Facts: facts.csv rows: 0" in summary
- undated (archive): Grounding detail CSV case sensitivity and missing data
- undated (archive): Debug bundle seasonal_tc_loaded always False
- undated (archive): Debug bundle grounding stats report 100% failure
- undated (archive): Adversarial check Brave calls invisible in health report
- undated (archive): Grounding detail CSV missed compact JSON format

## [Prompts and the Horizon Scanner](prompts_and_horizon_scanner.md)

- 2026-12-30: The regime-change prompts mislabelled their own data
- 2026-12-30: Half the largest food crises were never asked about, and a question added by a rule would have been skipped in silence
- 2026-12-30: Forecast prompts printed a zero nobody had scored, and models used it to discount the regime-change flag
- 2026-11-20: The GDACS history fix of 29 Sept 2026 was never checked on a production prompt, and the alert list beside it still repeated months
- 2026-10-14: Two of every three HS grounding queries were bought and thrown away
- 2026-10-07: Rainfall was labelled by a fixed mm/day cut, the advice loaders ignored `PYTHIA_DB_URL`, and fifteen tests ran nowhere and had gone red
- 2026-10-06: The rehearsal's prompt artifact did not show what members are sent
- 2026-10-06: The Phase 3+ prompt printed a range's floor as the figure, and no group's advice arm gets advice text
- 2026-10-05: The shared advice gave orders beside an instruction to copy the prior, and the RC guidance had no comparison group
- 2026-10-05: The NMME drought threshold was absolute, and CPC's dry-season mask would have read as "not dry"
- 2026-10-03: Five pipeline-integrity faults from the 1 Oct 2026 run
- 2026-10-03: Five prompt injects stated figures the data did not support
- 2026-09-29: Five drought event questions resolved "yes" against 1.7% to 15%, beside a history that was not one
- 2026-08-03: The LLM prompt artifact rendered only the FIRST hazard; DR/FL/TC reported "no triage data" against 122 rows each
- 2026-08-03: A single `+0.25` in a delta array silently destroyed a whole SPD forecast
- 2026-07-14: Binary EVENT_OCCURRENCE prompt: phantom "?" event names, Green rows as "Active alerts", hardcoded "2015–present", headerless ReliefWeb
- 2026-07-13: LLM prompt artifact never captured any SPD or Scenario prompt
- 2026-07: FEWS NET Phase 3+ history always rendered "0% coverage" in production
- 2026-07: CrisisWatch loaded but never rendered in SPD prompts
- 2026-07: Prompt offered a NEED_WEB_EVIDENCE escape the executor refused
- 2026-07: Brave breaker gate bypassed for priority hazards
- undated: Binary probability floor lowered 0.01 → 0.001
- undated: RC degradation without data sources
- undated: Prediction market retriever
- undated: DI, CU, HW hazards fully silenced
- undated: OpenAI web search nondeterministic — Brave Search primary
- undated (archive): Adversarial checks / tail packs silenced by PYTHIA_WEB_RESEARCH_ENABLED=0
- undated (archive): Gemini grounding unreliable — OpenAI primary
- undated (archive): Triage grounding calls invisible in telemetry
- undated (archive): Adversarial checks gated behind deprecated flags
- undated (archive): Triage grounding jargon queries returning 0 sources
- undated (archive): Adversarial check queries too verbose
- undated (archive): RC grounding JSON truncation miscounts sources as failures
- undated (archive): RC grounding queries return 0 sources for many country-hazard pairs
- undated (archive): RC grounding Gemini fallback uses same failing query
- undated (archive): Triage grounding logging markdown truncation

## [The Interpreter](interpreter.md)

- 2026-12-30: The scored report was bought twice for a write time, and its token limit counted wrong
- 2026-10-14: The 13 Oct 2026 report failed validation for citing questions it was right to cite
- 2026-08-11: The materiality key tested the LEVEL, so a permanent crisis read as a worsening one every month
- 2026-08-10: The selection gate shipped, was tested, and read nothing — the pack builder's SELECT was never widened

## [Questions, runs and test data](questions_and_test_runs.md)

- 2026-10-08: A same-epoch rerun would have counted re-asked questions twice, and test runs stood in as the forecast of record
- 2026-10-07: A test run could not forecast questions that already existed
- 2026-10-05: Five small faults found reviewing October 2026
- 2026-07-14: Same-epoch question reuse kept the test run's `is_test=TRUE`
- 2026-03 (archive): Question overwrite bug destroying run provenance
