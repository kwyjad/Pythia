---
paths:
  - "forecaster/*prompt*.py"
  - "pythia/conflict_prompt.py"
  - "forecaster/history_loaders.py"
  - "forecaster/gdacs_history.py"
  - "horizon_scanner/*prompts*.py"
  - "horizon_scanner/seasonal_context.py"
  - "horizon_scanner/conflict_forecasts.py"
  - "horizon_scanner/hdx_signals.py"
  - "pythia/adversarial_check.py"
  - "pythia/food_security.py"
  - "resolver/hazard_resolution/prompt_block.py"
  - "scripts/ci/check_gdacs_prompt_blocks.py"
  - "scripts/ci/snapshot_prompt_artifact.py"
  - "resolver/ingestion/conflict_displacement_extract.py"
  - "resolver/hazard_resolution/extract.py"
  - "docs/prompts/**"
---

# Prompts and what they are told

Governs prompt text, injected data blocks and the prompt artifact. The stories behind these rules are in `docs/failure_modes/`.

- A GDACS history block is checked on EVERY path that sends it (SPD and binary on both tracks, Sibyl's pack) and month by month, not only by its total: a timeline can match the event count and still be wrong, and a timeline two countries share is a fault only where the database tells them apart (twelve quiet months, or one regional drought, are legitimately shared).
- A history is counted in the SOURCE's calendar months, never in the country's rows: every month the source covered counts once, a covered month with no row is a quiet month, and a window shorter than the rule needs (`forecaster.gdacs_history.MIN_HISTORY_MONTHS`) prints "history unavailable", never a rate. "2026-05 to 2026-07 ... 0 of 9 months" was nine rows over three months and was read as a confident 0%.
- A fix to a prompt block is verified on the prompts the run SENT, never on a rebuild from today's database: `inject_status` rebuilt the GDACS history and read clean while 40 of 84 stored drought prompts repeated months. `scripts/ci/check_gdacs_prompt_blocks.py` reads `llm_calls.prompt_text` every forecast cycle, and the reader of a block lives beside its writer (`forecaster.gdacs_history.parse_gdacs_prompt_block`). A list of recent months is one line per MONTH, never per row.
- A stored placeholder never reaches a prompt as a value: `triage_score` 0.0 on a regime-change selection was read as "low risk" by members on 13 of 41 yes/no questions. A prompt prints a triage row through `forecaster.hs_utils.triage_for_prompt`, which says in words that no triage was run.
- A prompt that states a reading states WHEN it was observed, in its header: an undated ENSO block is read as current.
- A sentence in a prompt that describes a distribution states numbers read off the vector beside it, never statistics of the raw inputs before clipping and flooring: v1's "stayed in the same bucket 42%" sat beside 71% on zero, because moves past the end are clipped onto the end bucket. `prior_anchor_v2` reads stay / up / down off the rows it prints; a wording change is a new `base_rate_block_version`, never a silent edit, because corrections are fitted per version.
- A hypothesis about what a prompt makes models DO is tested on the stored reasoning traces before the prompt changes production: "a regime-change flag makes members widen" was refuted at the update step (entropy +0.02 bits, shift -0.01 buckets on ACE/FATALITIES Track 1) and the loss sat in the prior, so the shift guidance shipped off.
- A rainfall outlook in a prompt is read from probabilities relative to the climatology (the chance of a dry and of a wet month beside 1 in 3), never from a category cut at a fixed mm/day: the same 0.5 mm/day is the whole of a Sahel dry-season month and noise in a Central American wet season, and a lead with no probability says so in words.
- A missing field from the model is a parse defect, never an answer: a blank `cumulative_or_new` was read as "not new" and lost 360 conflict displacement figures; it is `flag_missing` now, and the documents are read again.
- A prompt that asks a model for an enum validates the answer against it and stamps the prompt version on the stored row: the adversarial check offered "moderate", models wrote "moderate_counter", nothing checked either, and the prompt never said what a regime change is a change in.
- When adding an `sd[...]` inject, grep `prompts.py` for a consumer — loading without rendering fails silently.
- A count in a prompt is named for the rows it counts: "Political violence events" counted a table of protests and strategic developments (Ukraine 286 against 92,143), and "IFRC" impact history read GDACS `in_need` one line per row. Check a block's label against the query behind it (`horizon_scanner/rc_inputs.py`).
- Never hardcode a coverage-era label in a prompt — derive it from the rows.
- A prior the prompt tells a member to adopt is shown as a DISTRIBUTION, and the scoring reference is the same distribution: six months of trajectory beside a thirty-six-month climatology asked every member to build its own prior, and they built it lower and wider than the base rate. The block is per-question data after the cache prefix, the Step 1 instruction is static text inside it, and `forecasts_raw.base_rate_block_version` records which members saw it.
- A prompt sentence that promises a figure is written only when the figure is there: the Phase 3+ block said the upper bound follows "to" while no row carried one.
- A prompt change is shipped behind a flag whose OFF state is byte-identical to the previous prompt, tested, with the static half inside the V3 cache prefix and the per-question half in the data tail (`PYTHIA_RC_SHIFT_GUIDANCE`).
- Advice written for a reader nobody wires in is not advice: per-model calibration advice was generated every cycle and read by no prompt, because Track 1 builds one prompt for all members. A last-resort fallback is scoped too — "any most-recent row" handed a flood prompt another hazard's, a retired model's or a benchmark's advice.
- A source the prompt did not receive is stated as absent, never omitted, in EVERY formatter that renders it: a closing paragraph describing three forecasts when the model was handed two tells it evidence exists that it never saw, and a rule honoured on the RC path and not the SPD path is a rule that covers half the prompts. `format_conflict_forecasts_for_prompt` stated ACLED CAST's absence on all 120 ACE regime-change prompts of the 2026-09-15 cycle while `format_conflict_forecasts_for_research` mentioned it in none of the 234 ACE SPD prompts.
- A prompt parameter no caller fills is a prompt that says the opposite of the truth: `build_rc_prompt_ace`/`build_triage_prompt_ace` have taken an `acled_summary` since they were written and nothing ever passed one, so every ACE prompt opened its ACLED section with "unavailable ... do not assume either" a few lines above RESOLVER FEATURES carrying the ACLED numbers. Grep for a live caller when adding an optional inject, exactly as `sd[...]` injects are grepped for a consumer.
- A diagnostic that cannot show the thing it is read for is worse than none. The prompt artifact renders one question per METRIC, PA first, with the injects production sends: each prompt's history from production's `_build_history_summary`, the NMME outlook for climate hazards, the ACE-only injects, the question's track, its RC-split and advice arms, and the pipeline's prompt-shaping flags (held equal by a test).
- A monthly-edition inject must state its own age in the prompt once it is more than two editions old — a "(June 2026)" label beside an October forecast is not a warning.
- One base-rate anchor per prompt: where the PA machine's block is present the IFRC-only profile is not printed beside it, and an empty profile is one line saying the record holds no report, never a table of zeros under "(0 years)".
- A prompt rewritten by replacing named sections is sent whole or not at all: if any replacement a Track 1 conflict question needs is missing (`prompt_lanes.production_problems`), all four members get the old prompt, the question is stamped and counted on the health report's Conflict Prompt line. The text sent is stored at submit (`spd_prompt_version`) and read back at collect, because a prompt rebuilt a day later is not the one the other members answered.
- A new prompt starts with nothing learned under the old one: its own `base_rate_block_version` and `rc_guidance`, so no recalibration factor or advice fitted before reaches it, no arm of an experiment whose wording it replaces, and its own cache key.

## See also

- Before editing prompt text, run `bash scripts/snapshot_prompts.sh` (`docs/system/editing_guides.md`).
- Prompt lanes and experiment arms: `experiments.md`. The base-rate block of the people-affected machine: `pa-backcast.md`. CrisisWatch wording: `crisiswatch.md`. Prompt versions and fitted corrections: `scoring.md`.
