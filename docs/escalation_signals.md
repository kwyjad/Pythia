# Escalation targets, and every signal scored against them (4 December 2026)

The regime-change flag and the routing of conflict-death questions were meant to
catch conflict onset and major escalation. Nothing had been scored against those
events. This note defines them, counts them, scores every signal Fred holds as an
alert for them, and rechecks the routing rule before its switch on 13 January
2027. Stored data only, no model call. Measured on the published release database
of 4 December 2026 (ACLED monthly deaths 2018-01 to 2026-10, 233 countries).

Code: `pythia/tools/escalation_events.py` (the definitions, Part A and B),
`pythia/tools/escalation_signals.py` (Part C), `ace_routing.recheck` (Part D).
Re-run: `python -m pythia.tools.escalation_signals --db <duckdb> --out-dir <dir>`,
or dispatch `escalation_signals.yml`. Output: `escalation_event_counts.csv/.json`,
`escalation_signal_scores.csv/.json`, `ace_routing_recheck.json`,
`escalation_signals.md`.

## Part A: the events

A forecast on the 13th of month M sees the last complete month, M-1 (the level
month), and looks at M+1 to M+3. FATALITIES buckets: 0, 1-4, 5-24, 25-99, 100-499,
500-999, 1000+.

* **Onset**: each of the 12 months up to the level month is below 5 deaths, and at
  least one target month reaches 25.
* **Major escalation**: the bucket of the 6-month median count is b, at 5-24 or
  above, and two consecutive target months sit at b+2 or higher. Where b+2 does
  not exist (500-999, 1000+) a month qualifies at three times the median.
* **Spike**: a qualifying target month with no escalation and no second qualifying
  month after it. Counted apart.

Every threshold is a named constant. A month before ACLED covered the country's
region is unknown, never quiet. One escalation is seen from up to three forecast
months, so first event months of one country no more than three months apart form
one episode. Recall counts episodes; precision counts forecast rows.

## Part B: how many there are

Forecast months 2019-01 to 2026-07 (targets through October 2026), 20,101
country-months.

| | at risk (country-months) | episodes | of which from 2024-01 |
|---|---|---|---|
| Onset | 11,856 | 16 | 4 |
| Major escalation | 4,695 | 21 | 9 |
| Spike | (escalation at-risk) | 33 | 15 |

| Year | onset at risk | onsets | escalation at risk | escalations | spikes |
|---|---|---|---|---|---|
| 2019 | 1,079 | 2 | 590 | 2 | 3 |
| 2020 | 1,063 | 1 | 618 | 4 | 1 |
| 2021 | 1,505 | 2 | 606 | 1 | 5 |
| 2022 | 1,779 | 6 | 628 | 3 | 6 |
| 2023 | 1,719 | 1 | 637 | 2 | 3 |
| 2024 | 1,799 | 1 | 626 | 5 | 7 |
| 2025 | 1,836 | 1 | 626 | 1 | 5 |
| 2026 (to Jul) | 1,076 | 2 | 364 | 3 | 3 |

By region (all years): escalations Middle East 8, Eastern Africa 4, Middle Africa 2,
Eastern Europe and the Balkans 2, Southeast Asia 2, Northern, Western Africa and
South Asia 1 each. Onsets Caucasus and Central Asia 5, South America 3, Middle East
2, South Asia 2, one each in Eastern Europe, East Asia, Middle and Western Africa.

The episodes: onsets CHL 2019-10, BOL 2019-11, AZE 2020-09, GNQ 2021-03, KGZ 2021-04,
KAZ 2022-01, ECU 2022-02, TGO and UZB 2022-07, KGZ 2022-09, GRC 2022-10, ISR 2023-10,
PRK 2024-07, NPL 2025-09, LKA 2026-07, SAU 2026-10. Escalations MMR 2019-03 and
2021-05, TUR 2019-06, TCD 2020-03, NGA 2020-05, ETH 2020-11 and 2022-06, CAF 2020-12,
UKR 2022-02, IRN 2022-09 and 2026-02, SDN 2023-04, PSE 2023-10, BGD 2024-07, RUS
2024-08, LBN 2024-09 and 2026-03, MOZ 2024-11, SYR 2024-12, SOM 2025-02, YEM 2026-09.

**Coverage.** Fred's ACLED table starts in January 2018 for every region it held
then; that is where Fred's backfill starts, not where ACLED does. Western and
Central Europe and North America start in January 2020, Oceania in January 2021,
as ACLED's own coverage did. So no forecast month before 2019-01 can be classified.

**Fewer than 60 in the test period.** Strict onsets number 4 and major escalations
9 from 2024. The prompt's example of a looser onset (below 25 for a year, then 100
or more) is in fact stricter on the jump and finds 11 episodes, none from 2024.
Two looser variants that do find more: below 10 then 25 or more (22, 6 from 2024);
below 5 then 10 or more (49, 16 from 2024). Counting one qualifying month as an
escalation (escalations plus spikes) gives 54, 24 from 2024. None reaches 60. The
strict definitions stay; at Fred's data depth no definition worth the name yields
60 test-period events, and every comparison below carries that.

**Fred's era** (windows from 2026-08, outcomes to 2026-10): one onset, Saudi Arabia
in 2026-10, in a country with no ACE/FATALITIES question; one major escalation,
Yemen in 2026-09, in a country that had one.

## Part C: the signals

15 alerts a month go to the at-risk countries with the highest signal (about 130
onset-at-risk and 50 escalation-at-risk countries a month). The pool's probability
combines months 1-3 as independent, which overstates it; the Brier comparison
calibrates every signal and the pool the same way (logistic, fitted on forecasts
whose targets end by 2021, transform chosen on 2022-2023, tested from 2024).
Intervals are 90%, resampling countries.

| Event | Signal | episodes | recall@15 | pool's recall@15 | difference [90%] | precision@15 | Brier skill vs pool | lead (months) |
|---|---|---|---|---|---|---|---|---|
| Onset | pool (ref_pool_v2) | 16 | 64% | | | 1.3% | (baseline) | 2.4 |
| Onset | routing score | 16 | 69% | 64% | +5% [-13, +23] | 1.4% | +0.00 | 2.5 |
| Onset | mass | 16 | 69% | 64% | +5% [-18, +29] | 1.7% | +0.01 | 2.6 |
| Onset | edge | 16 | 60% | 64% | -4% [-22, +14] | 1.0% | -0.00 | 2.2 |
| Onset | vol | 16 | 57% | 64% | -6% [-28, +15] | 1.6% | +0.01 | 2.8 |
| Escalation | pool (ref_pool_v2) | 21 | 76% | | | 2.3% | (baseline) | 1.1 |
| Escalation | routing score | 21 | 71% | 76% | -5% [-17, +10] | 2.2% | -0.00 | 1.7 |
| Escalation | mass | 21 | 76% | 76% | +0% [-10, +11] | 2.1% | +0.00 | 1.1 |
| Escalation | edge | 21 | 62% | 76% | -14% [-33, +5] | 1.4% | +0.00 | 1.4 |
| Escalation | vol | 21 | 71% | 76% | -5% [-23, +13] | 2.3% | +0.01 | 1.2 |
| Combined | pool (ref_pool_v2) | 37 | 48% | | | 2.3% | (baseline) | 1.2 |
| Combined | routing score | 37 | 46% | 48% | -2% [-12, +8] | 2.3% | +0.01 | 1.7 |

The Brier tests rest on 8 onset and 22 escalation event rows from 2024. The pool
calibrated beats its raw probability by far (raw Brier 0.0048 against 0.0017 for
onset, 0.072 against 0.013 for escalation); that is the independence assumption,
not skill.

One sentence per signal:

* **Reference pool's probability** (ref_pool_v2): the baseline. At 15 alerts a
  month it catches about two thirds of onsets and three quarters of major
  escalations, with precision near 2%.
* **Routing score**: catches the same as the pool on every event, within the
  interval.
* **Mass**: the same as the pool.
* **Edge**: the same as the pool within the interval, and the weakest of the three
  on escalation (14 points fewer, interval reaching +5).
* **Volatility**: the same as the pool on recall; as a calibrated probability a
  hair better (Brier skill +0.01), on few events.
* **Regime-change flag**: cannot be judged. It exists from the July 2026 run, and
  only one forecast month (2026-07) has three resolved targets: one onset, one
  escalation.
* **conflictforecast.org risk and intensity**: cannot be judged. Issues held from
  2026-07; one scorable month, two episodes.
* **conflictforecast.org change from the previous issue**: untested; no scorable
  month has two issues behind it.
* **VIEWS against its own recent level**: untested; the stored vintages (2026-06 on)
  give no ratio in a month with three resolved targets.
* **CrisisWatch arrows and alerts**: cannot be judged. The table holds 17 editions
  (2021-12 to 2022-02, 2025-09 to 2026-11, May 2026 missing); 12 scorable months
  with 3 onsets and 4 escalations.
* **Month-in-progress nowcast**: untested; no snapshot exists before December 2026.

**No existing signal beats the reference pool's own probability on either event.**
The four that were built to detect change (the flag, conflictforecast.org, VIEWS,
CrisisWatch) have too little stored history to be judged at all. Among countries
that had a question, one month is scorable and it holds no event.

## Part D: the routing rechecked

The routing sends the ensemble where the baseline is least sure. It is
**uncertainty routing, not escalation detection**, and is now described that way.

At the Track 1 share (55.9%), on 11,744 country-forecasts a run could ask:

| Target | event rows | full rule caught | over chance | full minus no-edge [90%] |
|---|---|---|---|---|
| Break (leaves level bucket) | 6,930 | 74.7% | +18.8 | +3.0 [+1.2, +4.9] |
| Onset | 37 | 54.1% | -1.8 | -10.8 [-20.0, 0.0] |
| Major escalation | 56 | 87.5% | +31.6 | +7.1 [+1.6, +14.9] |

Test period (targets from 2024): breaks 76.8%, onset 87.5% of 8 rows, escalation
86.4% of 22 rows; full minus no-edge on escalation +13.6 [0.0, +31.6]. Dropping mass
costs breaks 1.6 points [+0.2, +2.9]; dropping volatility changes nothing beyond
the interval.

**The edge measure stays.** Removing it reduces the catch on major escalation
beyond the interval (and would help onset, by about the same amount the other way,
on 37 rows). `CHOSEN_RULE` is unchanged: mass, edge, volatility.

Resolved production questions (111), the rule against the flag at the same Track 1
count per run: breaks 84.2% against 57.9%, +26.3 points [+10.4, +42.1], on 38 break
questions. No production question saw a major escalation, so the flag and the rule
cannot be compared on it.

**The switch is set.** Under the rule given for this change (breaks clear of zero,
no worse on major escalation), `PYTHIA_ACE_ROUTING_FROM` is `2027-02` in both
production workflows and in `pythia/config.yaml` (`forecaster.ace_routing.from`).
Runs whose window opens in February 2027 or later route by uncertainty, so the 13
January 2027 run is the first; the 13 December run keeps the flag. The escalation
half of the condition is met only in the sense that there is no event on which the
rule did worse; across the whole history the rule puts 87.5% of escalation rows on
Track 1. `PYTHIA_ACE_ROUTING_FROM=off` reverts without a code change.

**The anchored weight fit.** Before this change the fit read every resolved
question of a track, so after the switch it would have mixed flag-routed and
uncertainty-routed questions. It now reads one population
(`anchored_pool.routing_population`): the flag-routed questions until a track has
20 resolved routed questions, then the routed ones alone. The first routed runs
therefore use weights fitted on the flag-routed population (0.05 / 0.10 / 0.10 on
Track 1, 0.20 on Track 2 today); routed questions first resolve in March 2027.
