---
paths:
  - "scripts/ci/build_release_db.py"
  - "scripts/ci/release_table_scan.py"
  - "scripts/ci/drive_archive.py"
  - "scripts/ci/check_drive_archive.py"
  - "scripts/ci/check_dashboard_sync.py"
  - "scripts/ci/analysis_reports.py"
  - "scripts/ci/build_cycle_diagnostics.py"
  - "scripts/ci/db_growth.py"
  - "scripts/ci/db_table_sizes.py"
  - "pythia/api/db_sync.py"
  - "pythia/api/routes/analysis_reports.py"
  - ".github/workflows/publish_*.yml"
  - ".github/workflows/archive_to_drive.yml"
  - ".github/workflows/sync_analysis_reports.yml"
  - ".github/workflows/compact_resolver_db.yml"
---

# The public release and the Drive archive

Governs what is published, how, and what is kept for ever. The stories behind these rules are in `docs/failure_modes/`.

- The release is a public copy, so `build_release_db` drops what may not be republished (`EXCLUDED_TABLES`: raw ACLED events, EM-DAT, ACAPS narrative products, `facts_raw`, Batch-API state, `ui_runs`, and `sibyl_evidence`, the third-party page text Sibyl's trials read) and scrubs every text column; credential-shaped text left after the scrub exits 2 before the clobber upload. A non-zero scrub count means a key reached the canonical DB: rotate it. The release is also an ALLOW list (Dec 2026): a table ships only when `PUBLISHED_TABLES` names it; a table in neither list is dropped, named in `::warning title=Unclassified table::`, written to the manifest's `unclassified_tables` and counted by the cron watchdog, and the publish still succeeds. ci-lint's `scripts/ci/tests/test_release_tables_classified.py` fails the pull request that creates a table in neither list (`scripts/ci/release_table_scan.py`: the schema pass on an empty DB plus a source scan of `CREATE [OR REPLACE] TABLE [IF NOT EXISTS]`, resolving `{CONSTANT}` names from the same file), and fails when the API or dashboard reads a table the release does not publish.
- The dashboard API never reads Google Drive and holds no Drive credential: the analysis reports reach it only through the `analysis-reports` GitHub release, which `sync_analysis_reports.yml` fills with a read-only remote of its own (`fred_reports`, `drive.readonly`). That release is separate from the data release; the sync never touches `pythia-data-latest`, the canonical DB, or the archive's `drive.file` remote, which cannot see files another app wrote.
- The published DB is built by `scripts/ci/build_release_db.py`, never uploaded raw. It keeps only `PUBLISHED_TABLES`, strips the whole `haz_` family and the `EXCLUDED_TABLES` (licensed rows and pipeline internals), drops any unclassified table with a warning, scrubs credentials from every text column, and compacts; its non-zero exit (1 over the size limit, 2 on credential text left after the scrub, 3 on a storage format DuckDB 1.x cannot read) is the guard that stops a publish BEFORE anything is clobbered.
- Never let a `--clobber` upload be the first thing that discovers an asset is unpublishable: validate size before the destructive step, because `gh release upload --clobber` deletes the old asset first.
- Only the API's own consumers belong in the published DB — the canonical ARTIFACT is the system of record, the release is a serving copy.
- The interpreter PDF is published from the newest report that exists, not only from the publish's source run — and never regresses the release, because an artifact expires at 90 days while a release asset does not.
- A publish step that cannot run because it is unconfigured must WARN, not echo: a silent skip on a green run is the same failure as no diagnostic at all.
- A content-hash dedup key must cover CONTENT ONLY: a wall clock inside the hashed payload silently converts an idempotent cache into an append-only log.
- Every canonical download checks the disk room it needs straight after the download and every canonical upload records the bytes the run added (`scripts/ci/db_growth.py`, in `download-canonical-db` and `guard-canonical-upload`; `db_growth_log` travels in the DB): a runner that dies of a full disk mid-upload must not be how a jump in size is discovered. Compaction runs on a schedule, never only by hand.
- A size crisis you cannot attribute is one you fix twice: any size guard must report per-table sizes, and any estimate must print its unattributed remainder rather than let the numbers silently not sum.
- Every finished chain gets a permanent copy in Drive (`archive_to_drive.yml`, `scripts/ci/drive_archive.py`), because GitHub artifacts expire in 14 to 90 days: one zip per Publish run built by `build_cycle_diagnostics --full` (no size ceiling, nothing dropped, nested bundles kept whole, Sibyl's six large artifacts included, the credential scan unchanged), loose README / CYCLE_SUMMARY / manifest / executive summary / health report / interpreter report beside it, and after a forecast chain the canonical DB as a zstd snapshot that is decompressed, compared by SHA-256 and opened before it is uploaded. No DB ever goes inside a zip.
- Archive names come from ONE pure function (`drive_archive.archive_names`): the UTC date the chain's first run started in full `YYYY-MM-DD`, the chain kind and the run ids (`pythia_<date>__forecast__<fc_run_id>__gh<publish>.zip`, `pythia_<date>__scoring__gh<publish>.zip`, `pythia_resolver_db_<date>__<fc_run_id>__gh<sibyl>.duckdb.zst`, `__TEST` for a test chain). A Publish run whose files are all in Drive is never archived twice.
- Archive zips are never deleted. DB snapshots are thinned by the date in their name (`drive_archive.thinning_plan`): all from the last 365 days, the newest per calendar quarter before that, never fewer than 6, through the Drive trash, every deletion logged.
- A run's workflow is read from its `path`, never its `name`: the Actions API puts a workflow's `run-name` in `name`, so a lookup by name never recognised a Pythia Pipeline Stage run and the cycle zip held one stage of four (`build_cycle_diagnostics.workflow_name`, Nov 2026).

## See also

- File size and rebuilds: `duckdb.md`. Raw caches and evidence snapshots: `pa-machine.md`. Workflow order and guards: `ci-workflows.md`.
