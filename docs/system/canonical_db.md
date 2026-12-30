# The canonical database artifact

How this part of Fred works. Moved word for word from `CLAUDE.md` at commit `9f03b7e47f4c`.

## Canonical DB artifact discovery

**What the `pythia-resolver-db` concurrency group guarantees, and what it does not (2026-10-06).** It guarantees that two jobs carrying it never RUN at once, and that at most one more waits. It does not guarantee: (1) that a run starts from the newest canonical DB, since a run picks its DB when it starts (a chain's Path A took its trigger's artifact whatever had been uploaded since, until 2026-10-12; it now takes the newest canonical uploaded after the trigger's); (2) that a waiting run survives, since a third arrival cancels the pending one; (3) anything about a run outside the group (the poller, a probe) or about the staged pipeline between stages, which holds the group only while a stage job runs; (4) that a chain started by a run which did nothing does nothing. (1) is closed by the upload guard (`scripts/ci/canonical_guard.py upload-guard`, run through `.github/actions/guard-canonical-upload` before every canonical upload; a forced download is the operator's choice and is not compared; an unreadable API warns and uploads), (4) by the trigger check (`canonical_guard trigger-did-work`), (2) by the gates and by keeping the group on the writing job. The staged pipeline records the canonical run it forked from at `hs_submit`/`fc_submit` (`canonical_guard record`, table `canonical_lineage`, rows older than six days ignored) so its final stage can be guarded across days.

The `pythia-resolver-db` DuckDB artifact is shared across multiple workflows. **Discovery is centralized in the composite action `.github/actions/download-canonical-db`** (July 2026) — it is the single home of the candidate list:

1. **Horizon Scanner Triage** (`run_horizon_scanner.yml`)
2. **Pythia Pipeline Stage** (`pythia_pipeline_stage.yml`) — only its final stage uploads the canonical artifact; other stage runs upload `pythia-resolver-db-staged` and are skipped naturally when the canonical download fails
3. **Sibyl Deep Research** (`run_sibyl.yml`)
4. **Resolver Update** (primary ingestion: single-job workflow with 5 phases + Phase 2.5)
5. **Ingest Structured Data** (`ingest-structured-data.yml`) (mid-cycle refresh for fast-changing sources)
6. **Hazard Backcast** (`haz_backcast.yml`) (nightly PA-machine backcast chunk)
7. **Interpreter Backfill** (`interpreter_backfill.yml`)
8. **Compact Resolver DB** (`compact_resolver_db.yml`) (one-shot raw-cache compaction; re-uploads canonical)
9. **Purge HS Run** (`purge_hs_run.yml`) (maintenance — edits + re-uploads canonical)
10. **Mark runs as test** (`mark_test_runs.yml`) (maintenance — edits + re-uploads canonical; in the `pythia-resolver-db` concurrency group since 2026-08-26)
10a. **Billing Reconciliation** (`billing_reconciliation.yml`) (the 1st; writes `billing_reconciliation`)
10b. **RC Recall Check** (`rc_recall_check.yml`) (the 12th; writes `rc_recall_check`, and `hs_rc_shadow` on a replay)
10c. **CrisisWatch History Backfill** (`crisiswatch_history_backfill.yml`) (weekly until the five-year window is complete; writes `crisiswatch_entries`)
10d. **Escalation Features Backfill** (`escalation_features_backfill.yml`) (dispatch only; ACLED event features, conflictforecast.org history, calendar triggers)
11. **Pythia — Compute Resolutions** (`compute_resolutions.yml`)
12. **Pythia — Compute SPD Scores** (`compute_scores.yml`)
13. **Pythia — Compute Calibration Weights & Advice** (`compute_calibration_pythia.yml`)

Candidates are sorted by `createdAt` descending; the first one that downloads successfully (and passes the optional per-candidate `validate-cmd`, used for the db_signature check) is used. The action supports: **forced mode** (`force-run-id` from an operator input — exact run or fail, no fallback), **Path A** (`run-id` = the triggering `workflow_run.id` — tried first, falls back to discovery when empty/expired; this is why manual `workflow_dispatch` of Compute Resolutions/Scores/Calibration works), **Path B** (canonical discovery), `extra-workflows` (self-inclusion for producers that must resume their own work: Hazard Backcast, Interpreter Backfill, Compact Resolver DB), and `include-failed-runs-from` (a producer whose run can go red AFTER its canonical upload names itself here so the artifact stays discoverable: Hazard Backcast, and since 2026-09-03 Resolver Update). Consumers of the action: compute_resolutions, compute_scores, compute_calibration_pythia, run_sibyl, resolver_update, ingest-structured-data, purge_hs_run, haz_backcast, interpreter_backfill, compact_resolver_db, pythia_pipeline_stage, probe_montandon, publish_latest_data. **Two consumers are intentionally bespoke** (marked with comments): `run_horizon_scanner.yml` (entangled with db_run_id/db_artifact_name overrides, DB_SOURCE mapping, bootstrap-reset ensure_schema) and `publish_latest_data.yml` (resolve outputs feed the regression guard). **When a new workflow starts producing `pythia-resolver-db`, add it to the composite action's list AND the two bespoke blocks.**
