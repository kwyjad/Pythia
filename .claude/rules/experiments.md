---
paths:
  - "docs/experiments_register.yml"
  - "scripts/ai_bundle/experiment*.py"
  - "scripts/ci/experiment_arms.py"
  - "scripts/ci/check_results_note.py"
  - "forecaster/lane_selection.py"
  - "forecaster/prompt_lanes.py"
  - "forecaster/prompt_variants*.py"
  - "pythia/tools/hindcast*.py"
  - "pythia/tools/escalation*.py"
  - "pythia/escalation_flags.py"
  - "pythia/tools/early_signals*.py"
  - "pythia/tools/local_news_signal.py"
  - "pythia/tools/nowcast_backtest.py"
  - "pythia/tools/acled_nowcast.py"
  - "pythia/tools/acled_extended.py"
  - "pythia/tools/ace_routing.py"
  - "pythia/tools/conflict_*.py"
  - "pythia/tools/rc_*.py"
  - "pythia/tools/departure_weight.py"
  - "pythia/tools/signal_hit_rates.py"
  - "pythia/tools/outside_forecasts.py"
  - "pythia/tools/ref_pool_v2_oos.py"
  - "docs/*_results.md"
---

# Experiments, lanes, hindcasts and signals

Governs anything registered in the experiments register, prompt lanes, hindcasts and escalation signals. The stories behind these rules are in `docs/failure_modes/`.

- A comparison of conflict-death forecasts is also reported on the months that LEFT the level month's bucket (`pythia/tools/conflict_breaks.py`), because most months stay and an all-months average is carried by them; a split under ten paired months carries its number and count and is never called. Where the all-months and breaks-only verdicts point opposite ways, the digest says so.
- A model's gain over the forecast that was live is read for leakage by WHERE it falls (`hindcast_rescore.leak_diagnostic`): a gain concentrated on stay months, or on outcomes far from the distribution shown, is the pattern remembered outcomes leave; a gain spread across months is read as model improvement; small cells say "cannot tell".
- An experiment is registered before it runs, and every scoring round says where it stands: `docs/experiments_register.yml` names the hypothesis, arms, flag, first run, metric and stopping rule (`review_by` included), the scored bundle writes `experiment_followup.csv` (`wait`, `decide_now`, `overdue`, `unregistered`, `no_data`, `not_running`), the calibration chain raises a warning per overdue, unregistered or no-data row, and forecaster-ci fails when an arm column or a production experiment flag has no entry. A stopping rule nobody wrote is marked `proposed: true`, never invented silently.
- A follow-up counts what the experiment could have produced: rounds in decide start no earlier than the first run; a run-less reference pairs with the forecast of record; a lane is claimed per (lane, model, track), and one the gate left out reads `not_running` with the gate's reason, never `no_data`; an escalation signal is judged on distinct onset and major-escalation episodes (the smaller against `min_n_per_arm`), never on its own row count; a paired comparison whose join waits on outcomes counts the treatment's own rows (`stamped_sql`); an absent table is said in words, never as a CatalogException.
- A share's interval is a score interval (Wilson; Newcombe for a difference of two shares), never a bootstrap of the outcomes: resampling a column of zeros has no spread, and a bootstrap called 0 upward moves in 13 flagged questions a separation from a 13% base rate (`rc_transition.separation_interval`, Dec 2026). And below ten samples a cell is reported, never called a separation.
- Coverage made of stored spans is the UNION of the spans, never one span at a time: a fetch log written a calendar year per row covers a window across 1 January only when the two rows are joined (`early_signals._covered`), and testing each alone left the early signals 11 months of a 12-year record. And a module run as `python -m` is `__main__`: a registry another module fills by importing it by name fills a second copy, so a CLI that reads a registry registers into itself (`nowcast_backtest.main`).
- A use that rests on a model's ranking acts only while that model passes its own backtest, checked in code where the use acts (`pythia.escalation_flags.active`: the flag on AND `escalation_screen_models.passes`), never by a flag alone; and features chosen on a validation period are judged only on a test period they never saw, so a screen that wins on validation and loses on test (major escalation, 5 Dec 2026) is a failed screen.
- A signal is tested on a population chosen WITHOUT its outcomes (`early_signals.covered_countries`, `early_signals_clean`): a country set drawn from the whole record puts every onset country in by construction. A method is chosen on ALL months with the months that moved as a check, never on the moved months alone (`nowcast_backtest.choose`). A capped comparison drops whole units at random with a fixed seed, never a tail of the plan's order (`hindcast.cap_by_source`).
- A signal meant to catch an event is scored against that event, defined once (`pythia/tools/escalation_events.py`), before it is described as catching it. A probability compared with a calibrated signal is calibrated the same way first, or the comparison measures the calibration. A weight fitted per track reads one routed population (`anchored_pool.routing_population`), because a fit on the mix describes neither.
- A reference scored retroactively on every resolved question is judged LIVE only on windows it could not have been tuned on (`window_from` in the register's measure): `ref_pool_v2`'s weight was chosen on a backtest whose outcomes overlap the questions resolved before it existed.
- A backtest that reaches before 2018 reads the extended ACLED series only by opting in (`extended=True`), and only for months before `acled_monthly_fatalities`' first month: production references never read it, and a country ACLED did not yet cover is dark, never a quiet zero. And a scored experiment changes with a results note in the same PR (`scripts/ci/check_results_note.py`, skip label `no-results-note` for a pure refactor).
- A hindcast works from the prompt that was SENT (`llm_calls.prompt_text`), never a rebuild off today's database; a model is eligible only with a knowledge cutoff from its provider's own documentation (URL recorded in `pythia/config.yaml` `llm.knowledge_cutoffs`), a question-horizon only when its target month starts a month after that cutoff, no hindcast call searches, and a variant is compared with a control re-asked today, never with the live forecast. Hindcast evidence chooses which lanes run live; it never promotes a prompt on its own.
- Which prompt lanes run live is decided by a rule recomputed every forecaster run, never by hand, and judged against what Fred PUBLISHES. Under `PYTHIA_PROMPT_LANES=auto` every lane (`ace_v2a`/`ace_v2b` included) runs on a track only if its hindcast there is not worse than `ref_pool_v2` on all months (`minus_ref_pool_v2`, comparison `ref_pool_v2_all`) AND on break months (`vs_ref_pool_v2_breaks`): point estimate at or below zero or the 90% interval reaching zero, at least 10 pairs each (`lane_selection.combined_gate`; either half failing excludes the lane, either half missing is no evidence). With `ace_v2b` in Track 1 production (`PYTHIA_ACE_T1_PROMPT=v2b`) its lane does not run there and `ace_legacy`, the prompt it replaced, runs on the Claude member, paid for first. A lane that passes runs on the model the hindcast was made on, ranked by its paired difference from `ace_v2b` within `PYTHIA_PROMPT_LANES_MAX_USD` (8); a (lane, model, track) with no evidence runs only on the flash model on Track 2 (`EXPLORE_ON`) inside `PYTHIA_PROMPT_LANES_EXPLORE_USD` (1.5). The decision is stored per forecaster run (`prompt_lane_selection`, with `gate_json`, `live_on_track_json` and `track1_json`), so a collect stage reads the one its submit stage made.
- A paired prompt lane (`<model>__lane_<variant>`, `forecasts_raw.prompt_variant`) is a shadow: called on the same question by the same model, written and scored, and never pooled, weighted, advised, recalibrated, counted as a member or shown on the question page; `pythia.forecast_names.is_non_member` is the one rule, and the lane's prompt is the UNTRANSFORMED prompt (`legacy`) with named sections replaced (`forecaster.prompt_lanes.build_variant_prompt`), never a transform of a transform. Its batch family (`spd_lane`) is non-blocking and never falls back to a synchronous call.
- When a lane's prompt becomes production, every comparison that named the lane must follow the answer: `pythia.conflict_prompt.v2b_reference_sql` reads the `ace_v2b` answer from the lane until December 2026 and from the member's production row, before recalibration, where production sent that prompt. A lane-minus-production difference is never pooled across two production prompts (`prompt_lanes.csv` `production_prompt`), and the hindcast's `control` stays the old prompt, read from `spd_prompt_version`, never rebuilt.
- Anything fitted on member forecasts must be able to tell which prompt guidance produced them: `forecasts_raw.rc_guidance` names it, and a correction fitted on one guidance is never applied to forecasts made under another.
- Two experiments that run at once draw their arms from DIFFERENT hashes (a salted key per test), or every question in one arm of the first sits in one arm of the second and neither can be read; and a question recorded in a treatment arm received the treatment, or it is stamped as having received none (`advice_empty`).
- An experiment arm is stamped only where the treatment can reach: the RC shift guidance is in the SPD prompt, so a binary question is in neither arm. The 7 Oct 2026 rehearsal stamped four EVENT_OCCURRENCE questions; the bundles' arm splits leave those stamps out.
- A change whose effect is uncertain ships with a comparison group: a share of questions is held out by a hash of the question id, the arm is recorded on the rows, and no effect is reported below ten questions an arm.
- A new paid part of the cycle gets a line in `pythia/cycle_budget.py` (`PARTS`, `classify`): required, or optional with its place in the order. An optional one asks `cycle_budget.ask` before it starts, and a run it loses is recorded "not run, budget", never left as a missing result. The ensemble never asks.

## See also

- References and the published aggregate: `references.md`. A second model family in shadow, and Sibyl variants: `sibyl.md`. Shadow batch families never hold up a stage: `batch-pipeline.md`.
