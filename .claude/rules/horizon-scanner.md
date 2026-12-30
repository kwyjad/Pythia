---
paths:
  - "horizon_scanner/*.py"
  - "pythia/web_research/**"
  - "pythia/adversarial_check.py"
  - "scripts/ci/grounding_citation.py"
---

# Horizon Scanner: grounding, triage and status

Governs search spend, the grounding gate and per-country status. The stories behind these rules are in `docs/failure_modes/`.

- A search query is sent only while its results can still reach the pack: a grounding pack keeps the first `max_results` unique URLs in query order, so a formulation sent after the pack is full is paid for and dropped (`brave_search.fetch_via_brave_search` stops early; `debug.queries_skipped_pack_full` counts them). Each stage's sources and queries are set by `PYTHIA_<STAGE>_GROUNDING_MAX_SOURCES` / `_MAX_QUERIES` (RC, TRIAGE, ADVERSARIAL), and `scripts/ci/grounding_citation.py` reports, every Sibyl job, what each stage's sources were cited for.
- A gate whose query fails must not answer quietly, and it binds every predicate it computes: `_hazard_has_grounding` computed `iso3_up` and never bound it (so it asked whether ANY country had grounding), and filtered on `success = true` against a table that has no such column — DuckDB raised, the bare `except` returned False, and with the Brave breaker tripped EVERY hazard of EVERY country was blocked as ungrounded. No test hit the SQL, because the breaker tests patch the function; the gate now runs against a real `llm_calls` in a test.
- A per-country timing or grounding view must attribute HS calls by `call_type`, never by `phase` — every HS row carries `phase='hs_triage'`.
- A skip is not a failure; any status roll-up must run over the same list that decided what to actually do.

## See also

- Prompt text and enum answers: `prompts.md`. Staged batches: `batch-pipeline.md`. The RC-promoted placeholder tier: `scoring.md` (a placeholder is never a measurement).
