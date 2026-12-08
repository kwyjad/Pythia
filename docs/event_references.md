# Drought and cyclone events and drought Phase 3+ on a statistical base (prompt 11, Dec 2026)

Release DB of 4 December 2026. Brier for yes/no questions, RPS for distributions; differences are first
minus second, negative means the first is better; 90% intervals resample countries (backtests) or
questions (production). Code: `pythia/tools/event_reference.py`, `phase3_reference.py`,
`anchored_events.py`, `scorecard.py`. Every figure below is rebuilt each calibration round into
`diagnostics/anchored_events/` of the calibration chain's diagnostics.

## The finding that decides most of this: when a GDACS drought alert reaches the database

A GDACS drought alert for month M often arrives in Fred's database weeks after M. Of the drought
country-months alerted in July 2026, 36 of 72 were first written after 13 August, the date a forecast
could have read them; for August 26 of 72, for September 14 of 70, for October 8 of 69. The drought
reference leans on the level month's alert state, so read with today's database it looks far better
than any forecast made on the 13th could have been. Every production comparison below therefore reads
the database as it stood on each forecast date (`created_at`), and the backtests, which cannot (the
history was loaded in July 2026), are optimistic for drought.

## Part C: `__ext_dr_event_ref`

Logistic regression (ridge, numpy) on the level month's alert state, months since the last alert (and
since-buckets for an ended episode), alert months in the last 12, the run length, the country's
calendar-month rate smoothed toward its region's, its overall rate, the ONI and its change, and the
horizon. Train to 2021, validate 2022-2023 (ridge strength and a training half-life chosen there, Platt
calibration where validation has five events or more), test from 2024; 965 alert months at horizon 1.

| test from 2024 | Brier | skill vs climatology | minus climatology | alert months given under 10% |
|---|---|---|---|---|
| reference, fixed split | 0.0594 | +0.570 [+0.465, +0.686] | -0.0788 [-0.0948, -0.0643] | 0.30 |
| reference, refitted each month (what runs live) | 0.0595 | +0.600 [+0.491, +0.716] | -0.0893 | 0.31 |
| persistence (this month as the level month) | 0.0525 | +0.620 | -0.0857 | 0.30 |
| climatology | 0.1383 | | | 0.59 |

GDACS's drought alerts changed behaviour around 2023: an alert month was followed by another 84% of the
time at one month and 56% at six in 2019, and 96 to 100% at every horizon from 2023, with many new onsets
in 2026. Persistence therefore beats the reference slightly. Version 2 (NMME's chance of a dry month,
the Phase 3+ change) adds nothing (0.0588); NMME history starts in September 2025.

Read as of each forecast date on the questions Fred asked (July-November 2026), the reference scores
0.256 against climatology's 0.245: it does not beat climatology live.

## Part D: `__ext_tc_event_ref`

The country's calendar-month frequency smoothed toward its basin's curve, an ONI term per basin and the
horizon; version 2 adds Orange/Red alerts in the same basin over the last two months. The test period
from 2024 held 77 alert months, so the split moved back a year (train to 2020, validate 2021-2022, test
from 2023, 102 alert months).

| test from 2023 | Brier | skill vs climatology |
|---|---|---|
| reference (v1, refitted each month) | 0.0165 | +0.009 [-0.054, +0.065] |
| reference (v2) | 0.0164 | +0.012 [-0.048, +0.067] |
| climatology | 0.0166 | |
| persistence | 0.0356 | -1.142 |

It does not beat climatology. Above 50% it is better calibrated than Fred's forecasts were (it gave
50-80% to 39 country-months, 38% of which alerted, where Fred said 67% and saw 11%).

## Part E: `__ext_phase3_proj`

The latest FEWS NET or IPC projection for the target month (assumed known three months ahead: the
table holds no publication date for projections), else the latest figure, spread by the historical
error of each kind by gap. Error tables fitted to 2023, test from 2024 (4,054 forecasts, 570 that
changed bucket).

| | RPS all | RPS breaks |
|---|---|---|
| phase3_proj | 0.0248 | 0.1394 |
| persistence | 0.0276 | 0.1882 |
| climatology (36-month history) | 0.0321 | 0.1080 |
| Sibyl's DR reference (half each) | 0.0254 | 0.1393 |

Minus climatology: -0.0073 [-0.0131, -0.0018] on all months, +0.0313 on breaks. Minus persistence:
-0.0028 [-0.0061, +0.0002] and -0.0488 on breaks.

## Part F: anchored aggregates and the rule

`w x members + (1 - w) x reference` (a beta-recalibrated blend tried beside it for events and chosen by
leave-one-month-out Brier), weights per hazard, metric, track and horizon group, shrunk toward 0 with a
20-question prior, fitted only on outcomes known before each run; references as of each forecast date.

| group | pairs (questions) | anchored | published | reference | anchored minus published | switch |
|---|---|---|---|---|---|---|
| DR events, Track 1 | 207 (103) | 0.2941 | 0.3074 | 0.2809 | -0.0133 [-0.0552, +0.0272] | no |
| DR events, Track 2 | 113 (40) | 0.2290 | 0.2019 | 0.2111 | +0.0271 [-0.0065, +0.0659] | no |
| TC events, Track 1 | 94 (41) | 0.0559 | 0.1016 | 0.0559 | -0.0457 [-0.0760, -0.0173] | no (reference failed its own test) |
| TC events, Track 2 | 26 (9) | 0.0506 | 0.0445 | 0.0506 | +0.0061 [-0.0007, +0.0140] | no |
| Phase 3+, Track 1 | 41 (28) | 0.0178 | 0.0249 | 0.0178 | -0.0071 [-0.0131, -0.0004] | **yes, from the 13 January 2027 run** |
| Phase 3+, Track 2 | 53 (23) | 0.0242 | 0.0259 | 0.0242 | -0.0017 [-0.0048, +0.0013] | no |

The switch is the dated override `DR/PHASE3PLUS_IN_NEED/1: {model: ensemble_anchored_p3_v1, from:
"2027-02"}` in `pythia/config.yaml`; the register's `phase3_anchored_primary_live_t1` watches it and
proposes a revert if, after 40 live pairs, it is worse with the interval clear of zero. All six anchored
aggregates are written from the 13 December 2026 run (`PYTHIA_EVENT_ANCHORED`) and scored.

Read with today's database instead, the drought event rows would have switched (-0.259 on Track 1);
that reading includes alerts the forecasts could not have seen.

## Part G: drought alerts nobody asked about

Each month 16 to 41 country-months on the scanner's list carried a GDACS drought alert with no drought
event question. As of each forecast date (August-November 2026, the months the database can be read
that way): 93 such alert months, 32 given 30% or more by the reference, with 5 false alarms among 218
quiet ones. With today's database over twelve months: 257 of 320, 2 false alarms. Registered as a
proposal (`unasked_drought_statistical_only`), not built.

## Part H

`pythia/tools/scorecard.py` puts every member, the published primary, every anchored aggregate and every
reference on one table per (hazard, metric): `scorecard_all.csv` / `.md` in the scored bundle and
`scorecard` in `monthly_report_inputs.json`, with fields `hazard_code, metric, score, candidate, kind,
class, n_pairs, n_questions, mean_score, diff_vs_reference, ref_lo90, ref_hi90, ref_verdict,
diff_vs_primary, prim_lo90, prim_hi90, prim_verdict, mdd_vs_primary, pairs_needed_vs_primary, reference`.
