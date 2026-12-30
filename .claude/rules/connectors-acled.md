---
paths:
  - "resolver/ingestion/acled*.py"
  - "resolver/connectors/acled*.py"
  - "resolver/transform/adapters/acled.py"
  - "resolver/ingestion/utils/iso_normalize.py"
  - "resolver/cli/acled_to_duckdb.py"
  - "resolver/data/countries.csv"
  - "pythia/acled_political.py"
  - "sibyl/resolver_reading.py"
  - "scripts/ci/diagnose_acled_*.py"
---

# ACLED

Governs every read of ACLED and ACLED CAST. The stories behind these rules are in `docs/failure_modes/`.

- A history backfill states what the source served PER YEAR (`ACLEDClient.year_summary`, `diagnostics/acled/acled_fetch_by_year.json`): an account tier can cap how far back it reads, and a year that came back empty folded into a total reads as a quiet year. One refused year costs only itself; every year refused is a read failure.
- Never trust an ACLED request-side filter — verify by the returned rows' own country fields.
- An event is attributed by any identifier the source STATED, in order of what it says about identity: an explicit ISO3 under any spelling (matched case-insensitively), then the NUMERIC country code the request already filtered on, then the country name, which has to survive our alias table to mean anything. A key read that is exact-match only answers "absent" for a field that is right there, and a name-only fallback is what cost GIN, COG, BIH, KOR and TLS every one of their events.
- Attribute ACLED events with the multi-key + name-fallback resolver, never a single `.get("iso3")`; and test connectors against the REAL response shape (`#country+code`/name-only), not a mocked `iso3` key.
- When a "0/N events resolve" warning appears for a country, check the ACLED name form against `countries.csv`/aliases first.
- Every ACLED read that pages walks by CURSOR through `acled_auth.advance_cursor`: start at `cursor=0`, follow `next_cursor` (body field for JSON, `X-Next-Cursor` header for CSV) until it is null, and never send `page`, which ACLED deprecates on 27 Oct 2026. A full page with no cursor stated, or a cursor that does not move, raises `AcledPaginationError` rather than ending the walk, because a truncated record set read as complete is worse than a failed read. `export_type=monadic` does not support cursors; nothing here uses it.
- Keep `_password_grant`'s params in lockstep with ACLED's documented curl example — the gateway reports missing/malformed params as 415, not 400.
- `AcledResponseError` IS a `RuntimeError`, so a bare `except RuntimeError: return []` around a fetch collapses a WAF block, a dead credential and a quiet month into one empty list — the connector then prints "rows=0 (no data collected)" and exits 0. Catch the described error FIRST and re-raise it; only a genuinely empty window returns `[]`.
- A client whose constructor authenticates must be built INSIDE the try that names an auth failure — `ACLEDClient()` sat above it, so an unreachable ACLED ended a monthly ingest on a bare traceback rather than a described error and an exit code.
- An HTML body from ACLED is a named connector failure whatever the status code says, never zero records: the gateway serves its "Unauthorized" page with a 200 even to a request that asked for JSON. Every ACLED response goes through `acled_auth.parse_json_response`, and the bundle fails a run that received a web page while reporting the connector ok.
- One ACLED token per run, shared across processes through a file outside the checkout; and a code path whose normal, expected outcome is an error line (the ~14-day refresh token on a monthly cadence) is deleted or reordered, never left to train the reader to skip errors.

## See also

- Rules for any connector: `connectors.md`. Partial months and the all-event-types series: `scoring.md`.
