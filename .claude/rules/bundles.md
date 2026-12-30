---
paths:
  - "scripts/dump_pythia_debug_bundle.py"
  - "scripts/debug_bundle/**"
  - "scripts/ai_bundle/**"
  - "scripts/ci/stage_health.py"
  - "scripts/ci/write_stage_context.py"
  - "scripts/ci/sibyl_bundle_context.py"
  - "scripts/ci/batch_economics.py"
  - "scripts/build_resolver_debug_bundle.py"
  - "docs/bundles.md"
---

# Debug, scored and attribution bundles

Governs what a bundle collects, says and leaves out. The stories behind these rules are in `docs/failure_modes/`.

- A diagnostic built in one job reports the settings of the job that did the work, carried in the stage context, never its own environment: the debug bundle is built in the Sibyl job, which does not set `PYTHIA_BATCH_PROMPT_CACHE`, and its prompt-cache table reported the flag unset beside a stage that ran with it on. `prompt_cache.resolve_flags` reads `stage_context.cache_flags`, then the context's env snapshot, then this job's environment, and the `flags_source` column says which.
- A component of a score that cannot be computed is left out and SAID to be left out, never filled with a constant: the scored bundle's trace prior was 0.7 for every member, 40% of every `trace_quality_score`, because the bundle had no base-rate summary to compare against; it is compared with `base_rate_shown` now, and marked `compared: false` where nothing was shown.
- A check given no run to scope it DESCRIBES the database and never judges it: `stage_health` in the calibration workflow, called with no run id, read eleven test runs beside four production ones as an INCONSISTENT stage and printed $363 of lifetime spend as "run to date", every cycle.
- A run's LLM calls are ONE clause (`scripts/debug_bundle/run_comparison.run_llm_where`: the forecaster, HS and Sibyl runs by `run_id`, and every row stamped with the HS run), read by the bundle's call tables, its cost total, `run_comparison` and the dashboard's `/v1/diagnostics/run_summary` alike, so two totals of one run cannot disagree. A cost breakdown is grouped from the same rows as its headline through `resolver.query.costs.phase_group`, rows summing to the total to the cent and Brave named inside each stage. A batch-tier share is over the work a batch family could carry, never over all spend.
- A diagnostic bundle must lead with what failed; enumerations that are useful but long belong in a second file, because a hundred lines of quiet pairs above a batch collapse is how a batch collapse goes unread.
- A collector added to the debug bundle must never fail the phase: a failure writes a stub naming the error, because an absent file and a file with nothing to say are indistinguishable and want different responses.
- Staleness is reported per EDITION, not only as a latest: two editions four months apart in one table is months that never landed, and a single "latest" field hides it.
- Any diagnostic that exists only in a job log does not exist — logs expire, artifacts are the record.
- A diagnostic bundle must be regenerable outside CI and must degrade rather than fail: a missing database, missing CI variables or missing phase logs each cost their own section and are recorded as problems, never raised.
- A bundle assembled for a chat window is scanned for every secret in the build environment before it is written, and a hit FAILS the build — capture-time redaction is the first line, never the guarantee. The leak report names the fingerprint, never the value.
- When a size ceiling binds, code is dropped before evidence and every drop and truncation is recorded in the manifest with the original size — a bundle that silently loses half its content is worse than one that says it had to.
- A section of an analysis bundle that cannot be computed writes a stub naming its reason (a CSV whose only column is `stub_reason`, or `{"stub": true, "reason": ...}`) and the manifest lists it; the builder still exits 0. An absent file and a file with nothing to say are different statements.
- A dated archive is never overwritten: a second snapshot on the same day writes `DATE-2`, because the morning's copy is the only "before" there is.
- A scored bundle states what each forecast was made WITH (`inject_status`, `lineup`, `resolution_series`) and says WHY where it cannot (`spd_prompt_missing_reason`, `calibration_status.csv`): an empty field and an unknown one are different statements.
- The operational debug bundle is dumped from exactly ONE workflow (`run_sibyl.yml`, the cycle's terminus); a stage whose environment or DB signatures the bundle must describe ships them forward as `pythia-stage-context`, and a bundle collector that reads the job it runs in must never be moved between jobs without its context following it.
- A taxonomy regex wrapped as `\b(...)\b` cannot match a stem: `fatalit\b` never matches "fatality", so the trailing `\b` is left off and a pattern starts on a word boundary only. Taxonomy 1.0 had it on every row, which is half of why 40% of the 13 Oct 2026 signals read `other`. And an absence that is by design (a binary member's trace) is recorded under its own class, never counted with the absences that are faults.
- A word that names a de-escalation is not a de-escalation when the sentence says it broke: "truce collapse" is escalation. A higher-priority `conflict_escalation` row (taxonomy 2.1) claims a ceasefire or truce that collapses, is violated, breaks down, fails, unravels or ends, so `conflict_deescalation` keeps only truces that hold or are being made.
- Attribution parsed from a model's reasoning trace is CLAIMED, never measured; any artifact that tabulates it says so where the reader cannot miss it, and `attribution_id`'s recipe is pinned because a downstream bundle will join on it.
- A bundle query is checked against the schema it runs on: `every_bundle_query_runs_against_this_database` runs every `DB_QUERIES` entry whose tables exist, because a binder error (`MIN(ym)` on a table whose column is `month`) lands as one line in problems.md and a silently absent CSV.

## See also

- The resolver bundle, its checks and the issue register: `resolver-diagnostics.md`. Experiment follow-up: `experiments.md`.
