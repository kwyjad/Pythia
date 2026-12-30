---
paths:
  - "pythia/db/**"
  - "resolver/db/**"
  - "pythia/api/core.py"
  - "pythia/api/db_sync.py"
  - "pythia/tools/_db_utils.py"
  - "resolver/hazard_resolution/schema.py"
  - "resolver/hazard_resolution/retention.py"
  - "resolver/tools/repair_*.py"
  - "resolver/tools/load_and_derive.py"
  - "horizon_scanner/hdx_signals.py"
  - "scripts/ci/db_*.py"
  - "scripts/ci/build_release_db.py"
  - "scripts/ci/check_dashboard_sync.py"
  - "scripts/debug_bundle/connector_freshness.py"
  - "scripts/sync_db.py"
---

# DuckDB: connections, schemas, stamps and file size

Governs how a DuckDB file is opened, written, stamped and shrunk. The stories behind these rules are in `docs/failure_modes/`.

- Every DuckDB this repo installs is bounded below 2 (`"duckdb>=1.4,<2"`, or the constraints file), and every FRESH database file it builds is attached with `STORAGE_VERSION 'v1.4.0'` (`build_release_db._attach_fresh`): DuckDB 2.0 writes a new file in storage version 999, which no 1.x opens, while a 2.0 process writing into an existing 1.x file leaves its format alone. The release builder exits 3 on a file above storage version 68, `db_sync` refuses to swap in a release this process cannot open, and the serving connection answers 503 with `/v1/health` naming `db_unreadable`. `resolver/tests/test_ci_shell_sanity.py` fails any unbounded `pip install duckdb`.
- A reader writes nothing: no `ensure_schema`/CREATE inside a read function, because on a read-only connection the DDL fails and a reader that catches its own errors then returns an empty result that looks like no data (the conflict ladder's lower rungs, 2026-10-14).
- A table nothing writes is not declared: creating it on every connection so a migration can drop it a moment later is churn an end-state assertion cannot see, and it teaches the empty-table check to be ignored.
- DuckDB's `INSERT OR REPLACE` keeps every column the statement does not name, so a write stamp left to its column default NEVER moves for a row that already existed: stamp it explicitly, and report the rows the table HOLDS carrying this run's stamp rather than the length of the list handed to the writer.
- A write stamp added to a table by an ALTER carries no column DEFAULT, so a plain INSERT that does not name it writes NULL: every loader stamps the write-time columns explicitly at write time, and the source's own dates (`as_of_date`, `publication_date`) are never confused with them.
- An empty table is a claim about a writer, and the check that reads it must know the writer: the bundle keeps a registry of the tables this workflow writes (FAIL when empty) and the tables another workflow carries in the same file (reported, with the writer's own reason where it can be re-derived), because "scores is empty" after a Resolver Update is not this run's fault and `calibration_weights` is legitimately empty below twenty resolved questions.
- A table nothing has ever written is dropped when empty (`pythia.db.schema.DEAD_TABLES`, and `meta_runs` in the resolver schema) — a table created on every startup and written by none teaches the empty-table check to be ignored.
- A text date column is never ordered by SQL MAX: "Oct2026" sorts before "Sep2026". Parse the distinct values and take the newest date (`connector_freshness._max_observation`).
- A table's write stamp must be a column its own writers SET, and a DATE-typed stamp is compared as a DATE: `enso_state` carried only `created_at` with a column default, so an `INSERT OR REPLACE` that did not name it kept the earlier run's stamp and a second run on the same `fetch_date` was invisible; and `fetch_date` cast to a timestamp is midnight, so a same-day run start is always later and such a table can never say it was touched.
- `PRAGMA table_info` yields `(cid, name, ...)` — the NAME is column 1. Reading column 0 gives the ordinal, and every column lookup then silently answers "absent".
- Inside the pipeline, never open a raw read-only `duckdb.connect` on the Pythia DB path — use `pythia.db.schema.connect` (or `duckdb_io.get_db`).
- Never assume a `duckdb_io` handle survives a call into forecaster/pythia loader code — re-acquire it, don't reopen once and hope. Anything holding a `get_db()` connection across `_load_structured_data` (or the food_security/acaps loaders) must reopen afterwards: those loaders `close_db()` the shared cached handle.
- A long-lived process that swaps a DuckDB file under a path must release EVERY handle on that path first, pooled ones included: `pythia.db.schema.connect().close()` returns the connection to the pool still OPEN, DuckDB hands any new connection to that path the instance already open there, and the API therefore served the DB it booted with until it restarted. The API opens through a per-version hard link (`core._serving_path`) so no stale handle can pin a new file, and calls `schema.close_pooled_connections()` on every swap.
- "Downloaded" is not "served": a sync status compares the release with the DB the open connection reads (`sync_status.served_key`), never with the file last written to disk — the October 2026 API reported `in_sync: true` while answering from September.
- `TransactionContext Error: Current transaction is aborted` is a statement about the *previous* statement — never convert it into an answer about the object being probed.
- A table's key carries every dimension its writer emits and its readers filter on. `hdx_signals` keyed without `hazard_code` collided one signal's hazards against each other, and the losing hazard's prompt lost the signal outright.
- A repair that moves a value inside a UNIQUE key must be collision-safe: where the repaired row's key is already held, MERGE — the correct row is there and the broken one is the same fact wearing an impossible date — and never raise, because a raise leaves the tables after it in the list unrepaired while the step reports completed. A table whose repair fails never costs the other tables theirs.
- Deleting rows never shrinks a DuckDB file — it reuses freed blocks but never truncates, so only a copy to a fresh database reclaims space. Collapse rows FIRST, then copy, or the copy's source is the un-shrunk file.
- A rewrite of a table larger than the runner's memory is a REBUILD in committed batches, never one UPDATE: DuckDB keeps every old version until the transaction commits, and the first applied revision collapse ran out of memory at 12.4 GiB and changed nothing on a green run. Batches are windows of physical rows, and per-row JSON work too heavy for DuckDB is done in Python with the writer's own function.

## See also

- A new table must be classified for the public release: `release-archive.md`. Steps that open the travelling database in a workflow: `ci-workflows.md`. The `haz_` tables: `pa-machine.md`.
