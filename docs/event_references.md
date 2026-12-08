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

# Late data, drought on what is known, and the switch rule (prompt 12, Dec 2026)

Canonical DB of 8 December 2026 unless stated. Code: `pythia/tools/gdacs_arrival.py` (Part A, B),
`drought_known.py` (C), `anchored_events.py` (D), `phase3_reference.py` (E). The calibration chain
writes `gdacs_arrival.md` and `drought_known.md` beside the anchored-events report every round.

## Part A: where the drought delay comes from

The GDACS connector writes a row per (country, month) an episode overlaps, keyed on the episode's end
date, and keeps each row's `created_at`. So for each alert month three dates exist: when Fred first
stored it, the episode end it first arrived in, and the previous GDACS fetch (36 fetches since the bulk
load, median gap 4.9 days, largest 8.0). GDACS published the alert between the previous fetch and the
first store.

| hazard | alert months (Jul-Dec 2026) | stored after the 13th of the next month | late ones: ingestion delay at most | late ones: source delay at least (median) | late ones placed backward |
|---|---|---|---|---|---|
| drought | 355 | 84 | 6.0 days median, 7.1 p90 | 42 days | 67% |
| flood | 8 | 0 | | | |
| cyclone | 19 | 0 | | | |

By month, drought alert months stored after the 13th: July 36 of 72, August 26 of 72, September 14 of
70, October 8 of 69 (the later months are not yet fully observed). Over July and August, 57% were
stored by the 13th of the next month, 90% by day 76 and 95% by day 107; July was still gaining alerts
at day 130 (64 of 72 by day 105). "Placed backward": first seen in an episode that ended more than a
month after the alert month, i.e. GDACS added the episode or the country later (in mid-November it
added a South American episode reaching back to July: ABW, BRA, COL, GUF, GUY, PAN, SUR, VEN).

- Drought: the delay is GDACS's own. Every late alert month reached Fred within one fetch of GDACS
  publishing it; an alert month is complete in practice about 107 days after it ends, so on the 13th
  the level month and the three before it are still filling.
- Flood: every alert month was stored by the 13th of the next month (8 alert months; the machine's raw
  cache shows GDACS last modifying a flood event a median 2 days after it ended).
- Cyclone: likewise (19 alert months, 95% by day 9).

Documentation (search snippets only; gdacs.org, the GDO and data.jrc hosts were unreachable from the
sandbox): GDACS drought events are extracted from the GDO's Risk of Drought Impact for Agriculture
(RDrI-Agri) "at each ten days update", then reviewed (gdacs.org/Knowledge/models_dr.aspx); events carry
`fromdate`, `todate` and `datemodified` and are published as numbered episodes. No document found says
whether an episode's start or country list can change backward; the data above show it does. No
documented method change around 2022-2023 was found (the drought alert method was "finalized in
October 2018", GDACS Advisory Board document id 166).

## Part B: what changed

1. A fetch on the 12th: not added. Ingestion delay is at most one weekly fetch, and the Resolver
   Update on the 11th already fetches GDACS, so a forecast on the 13th sees what GDACS published by
   the 11th.
2. `gdacs_alert_history` records, after every GDACS write, each alert state a (country, hazard, month)
   has held and when Fred first stored it (seeded from `facts_resolved.created_at`: 21,730 states).
3. Every GDACS history block (SPD and binary, both tracks, Sibyl's pack) marks the drought months that
   ended fewer than 107 days before the forecast date "(provisional)", states that alerts for them may
   still be published and that a provisional month with no alert is not quiet, and leaves them out of
   every rate. Flood and cyclone blocks are unchanged. The prompt-block check reads the new form.
4. A drought event month resolves only 120 days after it ends (95% complete by day 107; July still
   filling at 130); flood and cyclone stay final on the first run after the month (11 days). Earlier
   drought resolutions are withdrawn until then, and their scores with them. No resolved event outcome
   (drought 320, flood 244, cyclone 120 horizon-months) changed between the November scoring round
   (23 November) and 8 December; none of the drought months is final yet (August becomes final on
   29 December), so the next run withdraws all 320 until each reaches 120 days.
5. The November drought miss, rescored: the outcomes are the same as when it was scored, so the
   figures stand (all tracks: 279 pairs, primary Brier 0.3185 against climatology 0.2545, skill -0.25;
   89 forecasts under 5%, 56% of which alerted; Track 1 skill -0.37, 46 under 5% alerting 70%).
   What changes is the reading: of the 48 forecasts under 5% that alerted, 45 had the level month
   already in alert in today's data, stored after the forecast date. The forecasters could not see
   those alerts. Completion can only add alerts, which would make the miss larger, not smaller.

## Part C: the drought reference on what is known on the 13th (version 3)

Features: the alert state of the last complete month (ended 107+ days before), alerts already
published for the level month and the provisional months, months since a visible alert, visible
alert months in the 12 months to the last complete month, the season and overall rate to the last
complete month, the ONI. For alert months stored after the July 2026 bulk load, visibility is the
month's own first `created_at`; before it, the arrival is approximated by drawing the delay from the
July-August 2026 distribution (fixed per country-month by a hash), which assumes GDACS's 2026 backward
placement also held earlier.

History, test from 2025 (validation 2024; 18,648 forecasts, 4,550 alert months):

| forecast | Brier | minus climatology [90%] | alert months under 10% |
|---|---|---|---|
| climatology | 0.2099 | | 0.69 |
| same as the last complete month | 0.2390 | +0.0291 [+0.0131, +0.0466] | 0.97 |
| version 3, all history | 0.2113 | +0.0014 [-0.0091, +0.0116] | 0.76 |
| version 3, two-year half-life | 0.1962 | -0.0137 [-0.0275, -0.0006] | 0.65 |
| version 3, trained from 2023 | 0.2044 | -0.0055 [-0.0225, +0.0114] | 0.67 |

Live, as of each forecast date (forecast months August-October 2026, 1,008 forecasts, 397 alert
months; outcomes for months under 120 days old are not final):

| forecast | Brier | minus climatology [90%] | alert months under 10% |
|---|---|---|---|
| climatology | 0.3388 | | 0.73 |
| same as the last complete month | 0.2212 | -0.1176 [-0.1717, -0.0646] | 0.47 |
| version 3, two-year half-life | 0.1666 | -0.1722 [-0.2305, -0.1180] | 0.18 |
| version 3, all history | 0.1385 | -0.2004 [-0.2521, -0.1513] | 0.16 |

Reliability of the production variant (two-year half-life), live: 0-5% 0.01 forecast / 0.15 observed
(457), 5-20% 0.09/0.19 (42), 20-50% 0.38/0.24 (68), 50-80% 0.70/0.41 (163), 80-100% 0.92/0.86 (278).
Alerts rarely end since 2022: an alert month was followed by another 72% of the time in 2021 and 98 to
100% from 2022. The two-year half-life is the only variant that beats climatology on the history test,
so it is production (`event_reference.DEFAULT_VERSION["DR"] = 3`, `PYTHIA_EVENT_REF_VERSION=1` restores
version 1). The GDO's own indicator could not be fetched (host unreachable); its data are free under the
Copernicus Emergency Management Service terms with attribution, and it is not added.

Drought anchored aggregates on version 3, as of each forecast date: Track 1 207 pairs, anchored 0.2825,
published 0.3074, reference 0.2659, anchored minus published -0.0249 [-0.0658, +0.0143]; Track 2 113
pairs, +0.0043 [-0.0153, +0.0240]. Neither switches. On Track 1 the reference alone scores better than
the blend (anchored minus reference +0.0166 [+0.0010, +0.0320]).

## Part D: the switch rule

From prompt 12, for every hazard and metric: the reference is not worse than climatology on its own
test period (the interval of reference minus climatology includes zero or lies below it), and the
anchored aggregate beats the published primary on resolved questions read as of each forecast date,
with the interval clear of zero.

| group | reference vs climatology | anchored minus published | switch |
|---|---|---|---|
| drought events, Track 1 | not worse (version 3) | -0.0249 [-0.0658, +0.0143] | no |
| drought events, Track 2 | not worse | +0.0043 [-0.0153, +0.0240] | no |
| cyclone events, Track 1 | not worse (+0.009 skill [-0.054, +0.065]) | -0.0457 [-0.0760, -0.0173] (94 pairs) | **yes, from the 13 January 2027 run** |
| cyclone events, Track 2 | not worse | +0.0061 [-0.0007, +0.0140] | no |
| Phase 3+, Track 1 | not worse (beats) | -0.0071 [-0.0131, -0.0004] | yes (unchanged) |
| Phase 3+, Track 2 | not worse | -0.0017 [-0.0048, +0.0013] | no |

The cyclone switch is `TC/EVENT_OCCURRENCE/1: {model: ensemble_anchored_bin_v1, from: "2027-02"}`; its
member weight is 0, so the published figure is the reference. `tc_anchored_primary_live_t1` watches it.

## Part E: when food-crisis projections were known

The database holds no FEWS NET publication date: `publication_date` on a projection is the period end
(clamped to the ingest day), and the July 2026 bulk load stamped every earlier row's `created_at`. IPC
rows carry the analysis date. Neither API could be reached from the sandbox. From the next ingest both
connectors store the source's own date verbatim as `published_at` (FEWS NET `reporting_date`, IPC
`analysis_date`). The reference now takes a projection as known from that date, else from the day Fred
stored it after the bulk load, else (history only) the old three-month assumption, and counts which
rule decided each use.

Re-read this way, the Track 1 backfill is unchanged: -0.0071 [-0.0131, -0.0004] on 41 pairs. Every
resolved pair is at horizons 1-3, where the assumption admits the same projections as their real dates.
The switch is kept. The backtest is unchanged as well (phase3_proj minus climatology -0.0073
[-0.0130, -0.0017], 4,054 forecasts), but it still rests on the assumption for history.

## Part H: drought alerts nobody asked about, again

With version 3 read as of each forecast date (August-November 2026): 93 unasked alert months, 30
given 30% or more (32%), 2 false alarms among 218 quiet ones. Not most of them, so the statistical-only
forecast is not built; `unasked_drought_statistical_only` stays a proposal.
