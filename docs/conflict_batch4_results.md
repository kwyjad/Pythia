# Conflict forecasting batch 4: results (4 December 2026)

What changed for the 13 December 2026 run, and four analyses that needed no new
outcomes. Measured on the canonical database of 3 December 2026 (artifact of
run 47198238924). RPS is the score stored as `crps`; negative differences
favour the first-named forecast. Intervals are 90%.

## What is published

From the 13 December 2026 run the published ACE/FATALITIES forecast is the
anchored pool on the second reference pool: `ensemble_anchored_v2` on Track 1
and `track2_anchored_v2` on Track 2 (owner decision 4 December 2026). It is set
in `pythia/config.yaml` (`forecaster.primary_aggregate.overrides`), which every
reader loads, and in both production workflows. BayesMC, the mean and
`track2_flash` are still written and scored; the register watches the switch
(`anchored_primary_live_t1`, `_t2`).

A question is written whole or not at all; one with no anchored row falls back
to BayesMC (or `track2_flash`), counted per run. On the 13 November run, with
the backfill rows standing in for live ones, 39 of 39 conflict questions had an
anchored row: zero fallbacks.

## Part B: the member weight

The fit now admits forecasts that read a partial ACLED month. Fitted on the
canonical database (v2 pool, three bands, as of 2026-12):

| Track | months 1 | month 2 | months 3-6 |
|---|---|---|---|
| 1 | 0.05 (62 questions: 16 complete, 46 partial input) | 0.10 (39: 16, 23) | 0.10 (16; inherited from month 2) |
| 2 | 0.20 (49: 16, 33) | 0.20 (32: 16, 16) | 0.20 (16; inherited) |

Unshrunk, the best Track 1 weight is 0 in every group; the shrinkage toward
0.25 (20-question prior) gives 0.05 and 0.10. Partial input handicapped the
members, so admitting it can only understate their weight. The v1 pool fits
0.05 / 0.10 / 0.10 and 0.30 / 0.20 / 0.20. The prompt for this batch quoted
Track 2 weights of 0.40 to 0.70; the database gives an unshrunk best of 0.20 to
0.30 (0.5 for months 3-6 on v1, with 16 questions). The canonical database
holds no `anchored_pool_weights` table yet: the calibration chain that fits it
had not run since the code landed. It is written by the Compute Calibration
dispatch after this merge, and again by the 11 December chain.

## Part C: what the report says

Every ACE/FATALITIES entry carries the member weight and the reference's name.
Below 0.15 the entry reads, for Yemen on the 13 November pack with the fitted
weights:

> *How this figure is made:* The published figure follows the historical
> pattern of this country's monthly conflict deaths. The forecasting models'
> own reading was given little weight (5 per cent), because it has not beaten
> that pattern on past questions, so no movement in the figure comes from what
> the models argued.

and what the models reacted to is labelled "What the models argued (given
little weight in the published figure)". At 0.15 or more, for Sudan (Track 2):

> *How this figure is made:* The published figure blends the historical pattern
> of this country's monthly conflict deaths with the forecasting models' view;
> the models carry about a fifth of it (20 per cent).

The appendix explains the method once. Template v5 tells the model not to
attribute movement to the models' arguments below 0.15.

Gates on the 13 November pack, override off against on: the five report
entries are the same (Pakistan, Sudan and Syria drought, Afghanistan drought,
Yemen conflict). Ethiopia conflict moves from "larger than usual" to "heavy
burden" (worsening 10 to 9). The watchlist and heavy-burden tags change for ten
questions, four of them flood or flood events: the "unusual" cut is a
percentile over the whole run (0.1045 to 0.0871), so changing the conflict
figures moves it for every hazard. No flood forecast changed.

## Part D: no counter-evidence step for conflict

For ACE there is no adversarial search, no synthesis call and no prompt block
from the 13 December run; a check stored by an earlier run is not loaded. The
per-country cap is applied before ACE is dropped, so every other hazard is
selected exactly as before.

## Part E: ref_pool_v2 out of sample

`pythia/tools/ref_pool_v2_oos.py`. Settings chosen by batch 2's procedure on
outcomes to December 2023 (forecasts 2019-01 to 2023-11, 68,450 country-month
horizons), frozen, and scored on outcomes January 2024 to October 2026.

**Verdict: v2 passes.** Chosen: weight 0.75 on the 12-month record, three size
bands (zero, 1 to 99, 100 and above), not the four bands production used.
`ref_pool_v2` uses the three bands from now on (`REFERENCE_POOL_V2_SIZE_BANDS`);
the other banded references and the hit-rate tables keep theirs.

| Test set (frozen minus reference pool) | RPS | 90% interval | pairs | countries |
|---|---|---|---|---|
| all | −0.0003 | [−0.0005, −0.0001] | 42,906 | 228 |
| active conflict | −0.0010 | [−0.0016, −0.0004] | 13,743 | 87 |
| break months | +0.0002 | [−0.0006, +0.0009] | 9,047 | 160 |
| stay months | −0.0004 | [−0.0006, −0.0002] | 33,859 | 228 |
| resolved production questions | −0.0033 | [−0.0049, −0.0018] | 214 pairs | 111 questions |
| of which break months | −0.0059 | [−0.0108, −0.0014] | 53 | 38 |

On the same test the four-band pool did slightly better (all −0.0002; break
months −0.0004 [−0.0012, +0.0002]). The procedure, not the test, chose the
bands, and the gap between them is within noise.

## Part F: Sibyl on conflict

`pythia/tools/sibyl_conflict_check.py`. 15 resolved Sibyl ACE/FATALITIES
questions, 21 pairs; Sibyl costs about USD 1.29 a question.

| Comparison | months | difference | 90% interval | pairs |
|---|---|---|---|---|
| Sibyl minus reference pool | all | −0.0025 | [−0.0324, +0.0223] | 21 |
| Sibyl minus reference pool | breaks | −0.0587 | [−0.1104, −0.0214] | 8 (too few) |
| Sibyl minus ref_pool_v2 | all | −0.0021 | [−0.0289, +0.0213] | 21 |
| Sibyl minus anchored primary | all | +0.0014 | [−0.0248, +0.0225] | 20 |
| 50/50 Sibyl and pool, minus pool | all | −0.0082 | [−0.0241, +0.0043] | 21 |

Sibyl is level with the reference pool on conflict so far, on too few
questions to decide. Registered as a proposal (`sibyl_conflict_vs_reference`):
keep the present mix; at 20 questions choose between blending Sibyl into the
published figure and moving its conflict slots to drought.

## Part G: CrisisWatch over five years

The sandbox cannot reach the Wayback Machine, so the backfill runs in CI. A
one-off deep mode was added: Resolver Update dispatched with
`only_connector=crisiswatch_deep` walks the five years with 300 downloads and
100 minutes. The answer to Part G and the text-coder entry follow once that
run and the calibration chain that rebuilds `signal_hit_rates` have finished.

## Part H: uncertainty routing (Track 1 where the baseline is least sure)

`pythia/tools/ace_routing.py`, off in production (`PYTHIA_ACE_ROUTING=rc`).

| Rule (chosen on outcomes to 2023-12) | break months on Track 1 at a 55.9% share |
|---|---|
| mass + edge + vol | 73.4% (training) |

| Out of sample (2024-01 on) | caught | minus chance | 90% interval | n |
|---|---|---|---|---|
| break forecasts | 77.0% | +21.2 points | [+17.1, +24.7] | 2,408 |
| worst-scored quarter | 83.2% | +27.3 points | [+22.8, +31.2] | 1,125 |

| Resolved production questions, same Track 1 count per run | rule | RC flag | difference | 90% interval | n |
|---|---|---|---|---|---|
| break questions | 84.2% | 57.9% | +26.3 points | [+10.4, +42.1] | 38 |
| worst-scored quarter | 82.1% | 57.1% | +25.0 points | [+3.6, +46.4] | 28 |

Uncertainty routing sends the ensemble where the baseline is least sure; it is not
escalation detection (`docs/escalation_signals.md`, 4 December 2026, which also
rechecks this rule and sets the switch for windows from February 2027).

Registered (`ace_baseline_routing`) with a proposed switch on the 13 January
2027 run. The nowcast signal has no history and is not in the backtest.
