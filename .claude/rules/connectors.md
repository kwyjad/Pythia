---
paths:
  - "resolver/ingestion/**"
  - "resolver/connectors/**"
  - "resolver/transform/**"
  - "resolver/tools/run_pipeline.py"
  - "resolver/tools/repair_*.py"
  - "resolver/hazard_resolution/sources.py"
  - "resolver/hazard_resolution/dfo.py"
  - "resolver/hazard_resolution/emdat.py"
  - "resolver/hazard_resolution/ifrc_go.py"
  - "resolver/hazard_resolution/idmc_idu.py"
  - "resolver/hazard_resolution/reliefweb_docs.py"
  - "resolver/hazard_resolution/drought_indicators.py"
  - "resolver/hazard_resolution/ibtracs.py"
  - "pythia/acaps.py"
  - "pythia/gdelt.py"
  - "pythia/acled_political.py"
  - "pythia/food_security.py"
  - "pythia/tools/ingest_structured_data.py"
  - "pythia/tools/phase3_eligibility.py"
  - "pythia/tools/early_signals.py"
  - "pythia/tools/local_news_signal.py"
  - "pythia/web_research/backends/brave_search.py"
  - "horizon_scanner/hdx_signals.py"
  - "horizon_scanner/conflict_forecasts.py"
  - "horizon_scanner/reliefweb.py"
  - "scripts/create_questions_from_triage.py"
---

# Connectors and upstream data

Governs every fetch from an outside source, whatever the source. The stories behind these rules are in `docs/failure_modes/`.

- A downloaded archive is read no further than a cap one byte past its limit, whatever size its header claims (`drought_indicators._MAX_UNZIPPED_BYTES` 200 MB, `gdelt._MAX_UNZIPPED_BYTES` 1 GB, `build_spei3_country_means.MAX_UNPACKED_MEMBER_BYTES` 5 GB); an XML feed that declares a DOCTYPE or entities is refused unparsed (GDACS declares none); and a setting that turns TLS verification off (`IDMC_HTTP_VERIFY`) says so as a `::warning` every process.
- An empty answer from a source that publishes on its own calendar is classified before it is raised: `no_new_vintage` (info) when the listing names a vintage already stored or a current or previous-month vintage is held, a failure (degraded) otherwise, with the fetch's own errors kept on the run summary either way. A known-issues entry past its review date is raised by the run itself (`no_known_issue_is_past_its_review_date`, info), whether or not its fault fired.
- A page walk follows the server's own `next` link to exhaustion, and a cap that binds is announced against the `count` the envelope states; a hardcoded page number is our boundary read as the source's. The remaining guard is a runaway ceiling and a wall clock, spent across the PROCESS rather than per walk, because a per-walk budget multiplies by the walk count and outruns its step.
- A `drop_duplicates(keep="last")` with no sort is ordered by the file, not by the data: sort on the period first, and drop a surviving row whose period is not the file's newest, because every row is about to be stamped with one issue date.
- A value is stored in a unit that survives its own rounding, and the unit is stored on the row: CPC publishes the NMME precipitation anomaly in mm/s, the ingest rounded that to four decimals, and all 21,294 prate rows sat within 0.0002 of zero while every prompt called them sigma. Read the unit off the file, convert before rounding, and check that a variable is not almost all zero.
- An endpoint is read for the quantity it carries, not for the quantity its name suggests: ACAPS's INFORM "country-log" is a log of the index's component indicators (CPI, BTI, HIIK, population), so a severity trend built from its `value` field mixed 652230.0 with 9.2. A change is computed only between like observations (the snapshot one and three months earlier), and a figure off the index's own scale (0 to 10) is never stored.
- A request parameter a source bounds is held to the bound in a test, not only in a stub that accepts anything: FIRMS takes a day range of 1 to 5, the fetcher asked for 10, and a 36,085-month backfill read nothing on a green run.
- A grid-cell mask names only the countries containing a cell CENTRE: a country smaller than a cell is ABSENT from the mask, not skipped, and is invisible in every skip counter — it is sampled from the nearest cell instead.
- A run that could not READ a figure must never overwrite a stored one with nothing: an append-only raw cache whose readers take the newest revision turns a throttled refresh into data loss, so a missing exposure is filled from the cache and labelled as cache-served.
- A monthly window is stepped in calendar months, never in thirty-day jumps: `- timedelta(days=i * 30)` asked ACAPS for Mar, Jan, Dec, Dec, so February was never requested and a country whose only snapshot was February read as a country with no data.
- A "0 of N resolve" warning names the KEYS the response actually carried: a changed field name, a country missing from the alias table and a filter the gateway ignored all read as zero, and only the keys say which of the three repairs is wanted.
- A figure that is one end of a published range is stored WITH the other end and called what it is: FEWS NET's `value` is the lower bound of a range (975 of 999 rows), and a prompt that printed 1,000,000 alone told the model a floor was the figure. The upper bound travels as `value_high` and every Phase 3+ block says the figure is the lower bound.
- A DR Phase 3+ question is only generated where the DB holds `phase3plus_in_need` rows for the country — the curated monitoring lists say who is watched, not who is published.
- A question is asked only where its resolving source still publishes: a DR Phase 3+ question needs the country's newest Current Situation row (FEWS NET or IPC) within `PHASE3_MAX_STALENESS_MONTHS` (9) of the window's first month, and the IPC connector excludes a FEWS NET country only while FEWS NET's own rows are that recent. "Has a row in the last three years" asked 13 horizon-months nobody would ever publish (`pythia/tools/phase3_eligibility.py`).
- A repair is done when the next run leaves correct rows in the table, not when it logs that rows are wrong: prefer rewriting a row in place, prefer writing a correct value over nothing, and where no value can be established DELETE the row — an absent row is honest, a defaulted one is not. Every repair pass is idempotent, runs on every scheduled Resolver Update, logs repaired / deleted / untouched counts, and has a contradiction check that fails when the fault returns.
- A source address is a candidate LIST, not a string — a portal that moves its download route has not lost its data, and a moved route should cost a YAML edit rather than an outage.
- Every outbound session this repo builds names itself — a real User-Agent and an `Accept` — not only the ones that have already been refused. The GDACS session sent neither and went out as `python-requests`, which is the shape a bot filter is freest to refuse.
- A fix lands in the path PRODUCTION runs, and a duplicated helper is where that goes wrong twice: `pythia/tools/ingest_structured_data.py::_bulk_fetch_inform_severity` carries its OWN country-log parsing and month arithmetic and never calls `pythia/acaps.py::fetch_inform_severity`, so Group H4's trend fallback AND its successor both shipped into a function the workflow does not use, and `_month_labels_back`'s thirty-day-jump bug survived in the copy that matters. In a BULK path the fallback is fetched globally — six requests for every country, not six per country.
- A fallback gated on "the source returned nothing" never fires when the source returns plenty of STALE rows: `acaps_inform_severity_trend` stood at 2024-01-29 for 952 days while ACAPS served 3,000 country-log records, because two-or-more old entries satisfied the count test. Gate on recency as well as count, and let newer beat longer.
- An HTTP 200 is not an answer: a body that will not parse must raise the same described error a non-200 does, naming the status, the content type, the URL reached AFTER redirects and a redacted body snippet. A WAF page, a moved route, content negotiation and a dead credential are four different repairs behind one `JSONDecodeError`.
- An outbound API request asks for what it wants: `Accept: application/json` and a real User-Agent, or a gateway is free to hand it the website.
- A tier-0 connector that could not READ its source exits NON-ZERO; a deliberate skip and a genuinely empty window exit 0. A bool returned into a `__main__` that discards it is not an exit code.
- A stale forecast vintage is flagged on the ROW (`is_stale_vintage`, `vintage_age_days`), re-stamped every write, and a prompt reader filters on the TARGET month, never on `lead_months`, which is computed from a possibly frozen issue date.
- A fallback that would serve older data as current is worse than no data: an empty result stays empty, and any fallback pull must be ordered newest-first and verified by its maximum timestamp before a row is written.
- A country-month or a record that leaves a pipeline silently is the same fault as a figure that vanishes silently: deduplicate before any SUM and log the distinct-key count beside the raw count; name every dropped country-month with its reason; log the target months a vintage actually carries rather than inferring them from a horizon constant.
- A publication date is what the source STATED, or the day we first saw the row; it is never the end of the period the figure describes, and it is never after today. `as_of_date` is a period end and may lie in the future (an IPC projection window, the current month); copying it into `publication_date` says a document was published on a day that has not happened.
- A rejected credential is a failure class of its own (`emdat.FAILURE_AUTH`): it never recovers on a re-run, it is announced with a `::error::` naming the secret, it is recorded on the `source_fetches` run-log stream, and the bundle fails a run that configured a key and read nothing.
- When collapsing revisions of one fact, the LATEST informed report wins: source priority, then non-null value, then most-recent publication. `drop_duplicates(keep="first")` after an all-ascending sort keeps the earliest — check the sort direction before trusting it.
- An adapter can only carry what `CANONICAL_COLUMNS` lists (`resolver/transform/adapters/base.py`), and `load_and_derive` drops anything outside its own copy of that list — check both before assuming connector metadata reaches `facts_resolved`.
- Brave accepts 37 country codes and a fixed list of languages, and refuses anything else with HTTP 422: hints pass through `brave_search.supported_hints`. Its wrapper returns an EMPTY pack for a refusal, so a caller reads `debug["status_code"]` before it calls an empty answer quiet.

## See also

- By source: `connectors-acled.md`, `connectors-gdacs.md`, `crisiswatch.md`, `enso-seasonal-tc.md`, `spei3.md`, `conflict-displacement.md`.
