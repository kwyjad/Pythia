---
paths:
  - "pythia/primary_aggregate.py"
  - "pythia/member_share.py"
  - "pythia/config.yaml"
  - "pythia/tools/anchored_*.py"
  - "pythia/tools/event_reference.py"
  - "pythia/tools/phase3_reference.py"
  - "pythia/tools/drought_known.py"
  - "pythia/tools/gdacs_arrival.py"
  - "pythia/tools/scorecard.py"
  - "pythia/tools/score_baselines.py"
  - "pythia/tools/base_rate_spd.py"
  - "pythia/tools/conflict_backtest.py"
  - "pythia/tools/conflict_asof_audit.py"
  - "pythia/tools/ref_pool_v2_oos.py"
  - "forecaster/gdacs_history.py"
  - "pythia/tools/compute_resolutions.py"
  - "resolver/ingestion/*_history.py"
---

# References, anchored pools and the published aggregate

Governs what stands as Fred's forecast and every reference it is judged against. The stories behind these rules are in `docs/failure_modes/`.

- "Fred's forecast" is chosen by ONE map (`pythia/primary_aggregate.py`, `forecaster.primary_aggregate` in config, env override for ACE/FATALITIES per track), read by every reader that picks a primary aggregate; a run's choice is stamped (`primary_aggregate_stamp`) and a stamp outranks a later change of map. Its default chain leads with the simple average since 15 Dec 2026 (BayesMC before); a forecast created before a change of default is stamped with the chain of its own day (`default_chain_on`), never today's. A SQL fallback is never `MIN(model_name)`: `sibyl` and `track2_anchored_v1` sort before `track2_flash`.
- A backfilled score is named apart from a live one (`ensemble_anchored_v1_backfill`): a backfill fitted with hindsight read as a live forecast is the shortcut that decides an experiment before it ran.
- A reference that is scored or backfilled reads the database AS IT STOOD on the forecast date (rows with `created_at` before it), and the forecast date is the run of record's own minting time (`fc_<epoch>`), never `MAX(created_at)` of the question's rows, which a backfill written today moves: GDACS drought alerts for a level month often reach the database weeks later, so read with today's rows the drought event reference scored Brier 0.048 against Fred's 0.307 and read as it stood it scored 0.281 (prompt 11, Dec 2026). A backtest over history loaded in one go cannot be read that way and says so.
- A switch of the published aggregate decided now for a later run is a DATED override (`{model, from}` in `forecaster.primary_aggregate.overrides`, applied by the question's window month), never an edit someone must remember to make; the stamp records which applied.
- A calibration step fitted on a validation period with (almost) no events is not fitted: Platt scaling on zero positives sends every probability to the floor (`event_reference.MIN_CALIBRATION_EVENTS`).
- A GDACS drought alert month is incomplete for about 107 days, because GDACS places drought alerts backward into episodes published weeks or months later: a history block marks such a month "(provisional)" and leaves it out of every rate (`forecaster.gdacs_history.PROVISIONAL_DAYS`), a drought event outcome resolves only 120 days after the month ends (`compute_resolutions.EVENT_FINAL_DAYS`, earlier resolutions withdrawn), and a reference or backtest reads only alerts visible on the forecast date (`drought_known`). Of the November 2026 drought misses under 5%, 45 of 48 had the level month in alert in today's data, stored after the forecast.
- A table that overwrites a source's value keeps, beside it, every value it has held and when, wherever anything is judged as of a past date (`acled_monthly_history`, `gdacs_alert_history`): `acled_monthly_fatalities` could not say what a month read on an earlier date, so the conflict switch's audit had to rebuild past counts from prompt text.
- A forecast's time is its own run's earliest row that is not a backfill (`score_baselines._forecast_time`), never `MAX(created_at)` over a question: backfills write rows under past run ids with today's date, which would have built every conflict reference as of the scoring day.
- The switch rule for every hazard and metric (prompt 12): the reference is NOT WORSE than climatology on its own test period (the interval includes zero or lies below it), and the anchored aggregate beats the published primary on resolved questions read as of each forecast date, interval clear of zero. "Beats climatology" was too strict where Fred itself loses to climatology.
- A projection counts as known from its source's own date (`facts_resolved.published_at`: FEWS NET `reporting_date`, IPC `analysis_date`), else from the day Fred stored it after the July 2026 bulk load; only history with neither falls back to an assumption, and every use says which rule decided it (`phase3_reference.KNOWN_USES`).
- A model must EARN its FITTED weight in a pooled forecast (the published figure adds a minimum on top since 29 Dec 2026, see `member_share`): a fitted member weight is shrunk toward the weight the evidence supports when there is little of it (Track 1 conflict: 0, because the members' best weight was 0 in every horizon group), never toward a default that guarantees them a share. A shrinkage target is changed only on leave-one-month-out RPS, all months and breaks (`anchored_pool.target_comparison`).
- A floor on the models' share is applied where a live PUBLISHED forecast reads its weights, never in the fit, a stored weight or a backfill, and it is written with a scored twin on the fitted weight alone (`<name>_earned`), so its price is measured every month (`pythia/member_share.py`, owner decision 29 Dec 2026). A report never says the models earned a share the floor gave them.
- A run is held to its OWN lineup (`llm_profiles.lineup_for_run`): five answers in a five-member run are complete after the panel went to four, and a family with no answer still reads as missing. A list of non-member names is imported from `pythia/forecast_names.py`, never copied: two bundle copies had missed the event and Phase 3+ aggregates and read them as members.
- A backfill that stands in for a live figure is weighted by the live fit's own rule (`FIT_INCLUDES_PARTIAL`): the anchored-pool backfill left out partial-input forecasts the live fit admits, so every backfilled pair carried the 0.25 default while the published figure carries 0.05 to 0.20.
- A switch of the published aggregate is made in `pythia/config.yaml`, not only in workflow env: the map is read by the Sibyl job's Interpreter pack, the calibration chain and the API on Render, none of which carries the forecast workflow's env. A published aggregate is written whole or not at all per question, and a question without it falls back to the default chain, counted per run.
- A reference that would borrow its spread from pairs that started somewhere else writes NOTHING for that horizon (`__ext_level_transition`): a country at zero inheriting the downward moves of busier months is a statement about other months, not about this level.
- A reference scored months after a forecast reads the inputs as they stood at forecast time: the level-and-volatility reference takes the last month that had settled `ACLED_SETTLE_DAYS` (11 on the 11th/13th cycle; 14 before it, which picks the same month for a forecast on the 1st or the 15th) days before the forecast, because by scoring time every month before the window is complete and a reference that reads one more month than the forecaster could is not the same forecast.

## See also

- Scores and what is learned from them: `scoring.md`. Tests of a method or a signal: `experiments.md`. Sibyl's own reference: `sibyl.md`.
