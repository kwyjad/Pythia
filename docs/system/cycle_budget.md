# The cycle guard: one month stays under USD 100

Owner decision, 30 December 2026: "One full monthly cycle stays under USD 100, and as low as possible without hurting the forecasts. The ensemble is never cut to save money." The guard is `pythia/cycle_budget.py`.

## What a cycle is

The 11th of one month to the 11th of the next, UTC: the Resolver, grading, news reading, the scan, the ensemble, prompt tests, Sibyl, every shadow test and the written reports. Test runs are out. Spend is read from `llm_calls` (web searches included). Batches submitted and not yet collected are added from `llm_batch_requests` at last month's cost a call; once collected, a request has its own `llm_calls` row and leaves that estimate.

One-off work is totalled apart, under its own name, and never uses the cycle's allowance. A job says so with `PYTHIA_ONE_OFF=<name>`, which is stamped on `llm_calls.one_off`. The nightly backcast, the hindcast, the regime-change replay, the escalation backfill and `interpreter_backfill.yml` set it. Rows from before the stamp are recognised by run id, or as a report written a second time hours after the first.

## Who runs and who is dropped

`PARTS` lists every part in the order it runs.

- **Required, never asked:** outcome extraction, the scan, the ensemble and binary questions, the old conflict prompt (`ace_legacy`), one scored and one combined report, Sibyl's control questions.
- **Optional, dropped in this order:** the escalation judge's second model and the second scan reader; Sibyl's critic; prompt lanes without evidence, then the other lanes; evidence desks (not built); scenarios; Sibyl's selected questions, lowest regime-change score first.
- **Unranked:** paid work the owner's list names neither way (the first escalation judge, escalation news, Sibyl's post-mortems and GPT trials, local news). It is counted and keeps to its own cap.

An optional part calls `cycle_budget.ask(part)` before it starts and runs only if

    spent + required work still to come + optional work ranked above it + its own estimate <= budget

and nothing ranked above it has already been dropped this cycle. Estimates are the last production cycle's tokens at today's prices, scaled to this cycle's questions once they exist; lanes, the critic and local news are held at their own caps where those are higher. Lanes and Sibyl's picks shrink rather than stop.

A cost check never stops a forecast. When the database or the estimate cannot be read, every part runs under its own cap and a warning is printed. The answer is stored in `cycle_budget_log` per part and run, so a stage that resumes gets the same answer.

## Where it shows

`python -m pythia.cycle_budget --db <file> [--cycle YYYY-MM]` prints the table. `scripts/ci/stage_health.py` prints it in the job summary and warns past USD 80; it is in the health report, the debug bundle (`cycle_cost`) and on the Costs page (`GET /v1/costs/cycle`).

An experiment that loses its run says so: `experiment_followup.csv` reads `not_run_budget` with the cycles in `cycles_not_run_budget`, a skipped Sibyl question carries `skip_reason = 'not run, budget'`, and `hs_triage_shadow` has `skipped_budget`.

## Settings

`app.cycle_budget_usd` (100) and `app.cycle_warn_usd` (80) in `pythia/config.yaml`; `PYTHIA_CYCLE_BUDGET_USD` and `PYTHIA_CYCLE_WARN_USD` override them.

A new paid part needs a line in `PARTS` and a branch in `classify`; until it has one its cost shows as "Not recognised".

## December 2026, replayed

USD 58.71 for the cycle and 6.64 of one-off work (4.29 for a combined report written again by hand on the 17th, 2.35 for reading September 2024 again). `pythia/tests/test_cycle_budget.py` replays it from `pythia/tests/data/cycle_2026_12_llm_calls.csv`.
