---
paths:
  - "pythia/api/**"
  - "pythia/secret_scrub.py"
  - "resolver/diagnostics/redaction.py"
  - "scripts/debug_bundle/redaction.py"
  - "scripts/ci/tests/test_repo_secret_scan.py"
  - "SECURITY.md"
  - "docs/SECRETS.md"
  - ".gitignore"
  - ".env.template"
---

# Security: secrets, the public API, what the repository may hold

Governs credentials, scrubbing, the public API and what may be tracked in a public repository. The stories behind these rules are in `docs/failure_modes/`.

- A credential never travels in a URL. The Gemini key goes in the `x-goog-api-key` header: requests quotes the URL in every connection error and HTTPError, and that text is stored in tables the public release carries. A source whose API only takes a query-string key (IPC) has its errors scrubbed before they are logged or stored.
- Error, usage and debug text is scrubbed where it is WRITTEN (`pythia.secret_scrub.scrub_text`, applied in the `llm_calls` writers, `llm_batch.py`, `grounding_debug_json` and the IPC paths), and scrubbed BEFORE it is truncated, or a key cut in half survives the pattern. Prompts and responses are not rewritten at write time.
- One list of credential shapes (`pythia/secret_scrub.py`), anchored on word boundaries and compiled identically by Python and DuckDB's RE2; a query-parameter credential needs 12 or more characters, because research traces quote public URLs carrying short `&Key=` ids. The debug bundle imports the same list.
- A token travels in a header, never a URL, and is compared with `hmac.compare_digest`: `/v1/admin/force_sync` refuses `?token=` even when it is right (400), because a query string lands in every access log between the caller and the API. A forced sync downloads the whole release, so it runs once per `PYTHIA_FORCE_SYNC_COOLDOWN_S` (300) and answers 429 otherwise.
- The API's serving connection runs with `enable_external_access=false` (`core._open_duckdb_connection`): it reads its one DuckDB file and cannot `read_csv`, `COPY`, `ATTACH` or reach the network, and DuckDB refuses to turn that back on for the instance's life. Anything the API needs from another file is read with pandas or by a separate connection, never through the serving one (`PYTHIA_API_EXTERNAL_ACCESS=1` is the escape hatch).
- The public API limits by client and route group in process (`pythia/api/security.py`: per-IP token buckets keyed on ONE header the edge writes itself, `CF-Connecting-IP` (`PYTHIA_CLIENT_IP_HEADER`), parsed as an IP address, else the socket peer; never any hop of `X-Forwarded-For`, whose first hop the visitor writes; the heavy groups (downloads, bundle, forecasts, diagnostics) also carry a ceiling over all clients together, five times one client's bucket; `/v1/health` exempt so a 429 can never restart the instance; `/v1/diagnostics/memory` counts requests keyed by header and by peer, no address), caps every list it returns (`/v1/questions` and `/v1/forecasts/*` at 20,000 rows), runs the many-query diagnostics routes under the heavy-request semaphore (`core._heavy`), and caches an export on disk only for a bounded key set. A free-text parameter that becomes a cache key is a way to fill the disk.
- A page view sends no transcript text: the question page fetches a stage's prompts and responses from `/v1/llm_call_text` (at most 25 call ids, by `call_id IN (...)`) only when a reader opens that panel, and asks only for the text the panel shows. Sending every transcript with the bundle ran the 2 GB Render instance out of memory (2026-10-10). A query DuckDB cannot prune (an `OR` of `UPPER(...)`/`LIKE` filters) reads the text columns far beyond the rows it keeps, so text is always read by id; a DuckDB out-of-memory answers 503, and one heavy request runs at a time (`PYTHIA_MAX_CONCURRENT_HEAVY` defaults to 1).
- Nothing describes the API to a stranger that does not need to: `/docs`, `/redoc` and `/openapi.json` are off unless `PYTHIA_API_DOCS=1`, `/v1/diagnostics/memory` needs the debug token, error details are generic with the cause logged server-side, and `sync_status.last_error` is scrubbed and cut to 300 characters. `db_sync` refuses a manifest whose `db_sha256` is not a sha256, because that digest is the only thing tying the file it serves to the one the publish built.
- Nothing personal travels in the repository: no personal email, account name or provider organisation id in code, tests or documentation (a test fixture uses `org-EXAMPLE...`), no other organisation's name in a template or default (the ReliefWeb appname placeholder is `your-approved-reliefweb-appname`), no credential is tracked (ci-lint's `scripts/ci/tests/test_repo_secret_scan.py` applies `pythia/secret_scrub.py`'s shapes to every tracked text file, with a reasoned allow-list of fixtures), no local database copy, run log or build cache is tracked (`.gitignore`: `data/*.duckdb*`, `/logs/`, `.tmp/`, `*.tsbuildinfo`), and no credential-shaped file is tracked (`.gitignore` covers `.env.*`, `*.pem`, `*.key`, `.cdsapirc`, `.netrc`, `.streamlit/secrets.toml`, keeping the `.template`/`.example`/`.sample` files). A vulnerability is reported privately through GitHub (`SECURITY.md`), which also says what is public by design.

## See also

- What the public release may carry: `release-archive.md`.
- Workflow tokens, forks, expressions in shell and sealed artifacts: `ci-workflows.md`.
- Links written by a model, and the dashboard framework: `web.md`. URLs a model chose: `sibyl.md`. The report PDF fetcher: `interpreter.md`. Archive size caps and XML: `connectors.md`.
