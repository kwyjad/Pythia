---
paths:
  - "pythia/tools/compute_*.py"
  - "pythia/tools/score_*.py"
  - "pythia/tools/generate_calibration_advice.py"
  - "pythia/tools/family_recalibration.py"
  - "pythia/tools/relative_recalibration.py"
  - "pythia/tools/scoring_class.py"
  - "pythia/tools/source_coverage.py"
  - "pythia/tools/forecast_of_record.py"
  - "pythia/tools/base_rate_spd.py"
  - "pythia/buckets.py"
  - "forecaster/scoring.py"
  - "scripts/ai_bundle/error_attribution.py"
  - "resolver/transform/resolve_sources.py"
  - "resolver/tools/fetch_conflict_forecasts.py"
  - "resolver/tools/precedence*"
---

# Resolution, scoring and what is learned from outcomes

Governs resolutions, scores, calibration weights, advice and recalibration. The stories behind these rules are in `docs/failure_modes/`.

- A date column is described by what it holds, per metric, wherever a reader can take it for something else: `resolutions.source_snapshot_ym` is the SOURCE row's date (an ACLED pull, a GDACS fact's ingest days before the run), never the run date, and "new this round" is `observed_month` against the round's calendar cutoff. Read as the run date it miscounted the November 2026 report.
- A completeness check counts only what the writer WRITES, and moves when the writer does. Until Oct 2026 `EVENT_OCCURRENCE` stored one pooled forecast per month, and a per-member expectation read as 1,590 of 1,602 "missing forecasts" against a real loss of 12; since then a Track-1 binary question stores the pooled mean PLUS a `forecasts_raw` row per member, and that is what the check expects. The binary and SPD families are always counted apart, and a check that cannot pass is not shipped.
- A forecast built on a partial-month input is marked on every row (`input_partial_month`) and never pooled with complete-input forecasts in a rollup or a history: the 1 August and 1 September 2026 conflict prompts read a part-month as "last month", and a mean over both runs answers neither.
- A placeholder is never a measurement: a column that is NOT NULL gets a placeholder, and the label beside it (`tier = 'rc_promoted'`) must say so, because a tier derived from the placeholder reads as a verdict nobody reached.
- Skill against a reference is computed on PAIRED scores: the same (question, horizon) scored by both, per track. A model's mean over its own questions divided by climatology's mean over every question in the hazard and metric compares two different sets of questions, and read Track 2 drought-event skill as +0.80 where the paired figure was +0.74.
- A tolerance test against bucket boundaries uses the FINITE interior boundaries only: 5% of `inf` is `inf`, so an open top bucket made 84 of 160 resolved values "edge cases" including 210 and 781 deaths.
- A score is test data when the FORECAST it scores is: a same-epoch test run forecasting a production question wrote 473 production-stamped scores on 6 questions (Sibyl's among them), and a "latest run" rule that does not skip test runs makes a later test forecast the one that stands.
- Feedback shown to a model is measured per distinct QUESTION, with intervals that resample whole questions: a Sibyl question's six resolved months share one forecast and are one piece of evidence.
- A question counted once is counted from its FORECAST OF RECORD, the latest PRODUCTION run that forecast it (`pythia/tools/forecast_of_record.py`), never from `MAX(run_id)` over every run and never once per run: question ids are epoch-keyed, so a rerun in the same epoch re-asks them. A question a rerun did not re-ask keeps its earlier forecast; every run's rows stay stored.
- Advice is counted in DISTINCT questions (the latest run of each), follows the model FAMILY across a version swap with its weight decaying as the new version builds its own record, and is rendered as observations beside the line "treat these as tendencies to check": an order is applied mechanically, and a correction the pipeline already applies arithmetically must never be asked of the model as well.
- A correction fitted on member forecasts is applied only to forecasts made under the SAME prompt versions (`base_rate_block_version`, `rc_guidance`), and two versions count as the same only where they hand the member the SAME distribution and an explicit equivalence says so (`family_recalibration.BLOCK_VERSION_EQUIVALENCE`: `prior_anchor_v1` and `_v2` only; NULL is always its own group); the member row keeps the version it actually saw and the factor row names every contributing version with its question count; otherwise it is computed, stored beside the forecast and never votes. It is fitted on the uncorrected forecast (`<model>__raw`), never on its own output, and the copies it stores are scored and never weighted, advised, counted as members or fitted as themselves.
- A row for a month still in progress is a partial count, never a month: the writer skips the month in progress, every reader of a monthly series takes rows written after their month ended, and a check fails on a partial row left behind. On 1 August 2026 the conflict prompt's "last month" was a median 28% of the settled count.
- A partial row is not a resolution and does not cover a month: `compute_resolutions` (the value, the freshness cutoff) and `source_coverage` (the zero-default month gate) apply `base_rate_spd.ACLED_COMPLETE_MONTH_SQL`, imported rather than copied, and a horizon whose only row was written before its month ended stays unresolved and is counted as such, never zero-defaulted. A reader that skips the rule beside readers that keep it scores a forecast against a fraction of a month.
- A filter literal must match what the writer writes, for EVERY column it compares: `score_views` compared `source = 'views'` against a column holding `'VIEWS'` and scored nothing for a year while logging "nothing to score" and going green; the fix left `metric = 'FATALITIES'` beside it against a column holding `views_predicted_fatalities`, and it scored nothing for another month. Compare case-insensitively, pin every literal against the connector's own output in the scorer's test, and log the filtered row count before the join.
- Retention of a table a scorer reads outlives the longest horizon it scores, and the number is derived where it is declared: `conflict_forecasts` kept two vintages, which deleted the vintage that forecast a window before its second horizon resolved (`KEEP_VINTAGES_PER_SOURCE`). It is 60 since Dec 2026: the outside-forecast hit rates and the batch 3 lanes read past vintages as a history, so a store that keeps the newest few cannot answer what a source has been worth.
- A lower bound is scored as a lower bound: an outcome known only to be "at least bucket k" is scored on that event (`brier_censored`, `log_censored`, `crps_censored`), never as exactly bucket k and never pooled with the exact types, and every reader that learns from outcomes leaves it out. Scored as the answer, the IOM DTM rung rewarded mass on the floor and penalised mass above it, where the truth is. This covers the IDMC displacement rung of flood and cyclone people-affected questions too (2026-11-30), and the prompt tells members such a month is scored only on reaching at least its bucket, never that the floor IS the answer.
- A question's base rate must be drawn from the same source class and quantity definition that will resolve it. Precedence may operate WITHIN a definitional class; it must never operate ACROSS classes.
- `in_need` is modelled population exposure (GDACS: hazard footprint × population), never reported impact — it must never enter a PA series, in a base rate or in a resolution.
- ACE/FATALITIES resolves from `acled_monthly_fatalities` (deaths over ALL ACLED event types) and nothing else, because that is the series the question, the prompt base rate and the climatology reference are all defined on. The battles-only series keeps its own name (`fatalities_battle_month`) at every layer: an adapter that renames one quantity to another's name is how a resolver reads the wrong series with no error anywhere.
- Calibration advice is advice to MODELS about OUTCOMES: reference forecasters (`__ext_*`) are never ranked or advised, a question counts once (its latest run), a group whose outcomes are known to be wrong is withheld (`PYTHIA_ADVICE_BLOCK_GROUPS`, or the generator's own pre-fix guard), and a question never falls back to another hazard's advice.
- A learned value updated "once a month" must be updated once a month however often the job runs: the EMA centroid update blended from its own output on a second run in a month and deleted the value the month started from, so `bucket_centroids` keeps `prior_centroid` and a same-month run blends from it.
- An EMA-learned value learned from a wrong quantity is RESET to its seed, never re-run: the EMA blends each run into the current value, so a plain re-run keeps nine tenths of the error.
- Every summary of scores counts ONE run per question, its forecast of record (the latest PRODUCTION run that forecast it, `pythia/tools/forecast_of_record.py`): a question forecast in nine runs weighs nine times in any mean that does not say otherwise. Raw per-run rows may be kept, marked as such (`is_latest_run`).
- A ground truth that can be revised keeps its earlier values: re-resolution REPLACES the row, so the first resolution and its later vintages are kept apart (`resolution_vintages`), never overwritten.
- A question resolves on the source class its prompt is told about, and where the machine is that source its silence is the verdict: FL/PA and TC/PA read `haz_resolutions` alone (a value or a zero resolves, provisional or frozen; NO_DATA or no row is unresolved), never falling back to the IFRC rows the machine's ladder already read, and a resolution an earlier path wrote for such a horizon is deleted. A displacement figure that wins the ladder answers the question, is labelled a lower bound in `source_desc`, the prompt block, the question wording and the Sibyl card, and since 2026-11-30 is scored as one (the censored types, "at least this bucket").

## See also

- ACE/PA outcomes: `conflict-displacement.md`. How the machine reaches its flood and cyclone answers: `pa-machine.md`. Weights across a model swap: `models-providers.md`. Which reference and which aggregate: `references.md`.
