---
paths:
  - "horizon_scanner/*.py"
  - "pythia/web_research/**"
  - "pythia/adversarial_check.py"
  - "scripts/ci/grounding_citation.py"
  - "scripts/create_questions_from_triage.py"
  - "pythia/tools/standing_crisis.py"
  - "pythia/triage_settings.py"
---

# Horizon Scanner: grounding, triage and status

Governs search spend, the grounding gate and per-country status. The stories behind these rules are in `docs/failure_modes/`.

- A search query is sent only while its results can still reach the pack: a grounding pack keeps the first `max_results` unique URLs in query order, so a formulation sent after the pack is full is paid for and dropped (`brave_search.fetch_via_brave_search` stops early; `debug.queries_skipped_pack_full` counts them). Each stage's sources and queries are set by `PYTHIA_<STAGE>_GROUNDING_MAX_SOURCES` / `_MAX_QUERIES` (RC, TRIAGE, ADVERSARIAL), and `scripts/ci/grounding_citation.py` reports, every Sibyl job, what each stage's sources were cited for.
- A gate whose query fails must not answer quietly, and it binds every predicate it computes: `_hazard_has_grounding` computed `iso3_up` and never bound it (so it asked whether ANY country had grounding), and filtered on `success = true` against a table that has no such column — DuckDB raised, the bare `except` returned False, and with the Brave breaker tripped EVERY hazard of EVERY country was blocked as ungrounded. No test hit the SQL, because the breaker tests patch the function; the gate now runs against a real `llm_calls` in a test.
- A per-country timing or grounding view must attribute HS calls by `call_type`, never by `phase` — every HS row carries `phase='hs_triage'`.
- A skip is not a failure; any status roll-up must run over the same list that decided what to actually do.
- A question asked by a rule sits on a hazard triage turned down: anything that decides per question must read `run_questions.tier` before `hs_triage.need_full_spd`, or it drops the question in silence (`_question_needs_spd` did).
- A selection rule that cannot read its source returns `unread`, never an empty list, and a model call is retired only while the rule standing in for it can be read (`standing_crisis.conflict_call_retired`).
- A triage score chooses questions for a window that opens next month: its anchors must score that window, not the day of the scan.

## See also

- Prompt text and enum answers: `prompts.md`. Staged batches: `batch-pipeline.md`. The RC-promoted placeholder tier: `scoring.md` (a placeholder is never a measurement).
