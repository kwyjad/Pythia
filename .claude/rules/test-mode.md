---
paths:
  - "pythia/test_mode.py"
  - "pythia/run_questions.py"
  - "pythia/tools/question_repairs.py"
  - "pythia/tools/forecast_of_record.py"
  - "scripts/create_questions_from_triage.py"
  - "scripts/mark_test_runs.py"
  - "scripts/reconcile_llm_calls_is_test.py"
  - "horizon_scanner/db_writer.py"
  - "horizon_scanner/llm_logging.py"
  - "forecaster/llm_logging.py"
  - "forecaster/cli.py"
  - "pythia/api/**"
  - "resolver/query/**"
---

# Runs, question sets and test data

Governs which run a question belongs to and how test rows are kept apart. The stories behind these rules are in `docs/failure_modes/`.

- A repair whose cause still travels in the DB runs where the damage is read, not only where it was made: `repair_questions_pointing_at_test_scans` runs at question creation AND at the start of `compute_resolutions` (`pythia/tools/question_repairs.py`), because 28 production questions in the October 2026 release still named a test scan after the creation-time repair shipped.
- A run's question SET is read from `run_questions`, never from `questions.hs_run_id` alone: the latter is a question's ORIGIN, and a test run in an epoch production has already opened owns none of its questions' rows, so the 6 Oct 2026 rehearsal forecast 2 of its 21 questions. Question creation links every question to the run for every run; the forecaster, scenario writer, Sibyl selection and the bundles read the link (with the origin as a fallback), and take `hs_run_id` and `track` as THAT run saw them.
- A test run changes nothing on a production question: `_upsert_question` returns untouched when the existing row is production and the run is a test run, because same-epoch test scans re-pointed 28 production questions' `hs_run_id` and metadata at themselves. A run is a test run by its OWN rows' `is_test`, never by its questions', and a report's previous run is the latest earlier production run of the SAME window epoch (the run it supersedes), else the latest production run of the previous epoch (rule widened 2026-10-08).
- An `is_test` parameter must default to None-and-inherit, never to `False` — a `= False` default converts a forgetful caller into silent production data.
- Any query that picks a "latest" run, or joins a test-stampable table (`questions`, `hs_runs`, `hs_triage`, `forecasts_ensemble`, `scores`) for a default dashboard view, must thread `include_test` and filter every table it touches.

## See also

- The forecast of record, and when a score is test data: `scoring.md`. A test run's report: `interpreter.md`.
