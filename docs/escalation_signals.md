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

# Prompt 8: new signals, stored as monthly country features (5 December 2026)

Prompt 7 scored what Fred already held. These are the signals the research and
Fred's own cases point to and that Fred did not store. Each is a monthly country
feature, read only as of the forecast date (a stored row is used when its
`known_at` is on or before the 13th of the forecast month), and scored with the
machinery above. Code: `resolver/ingestion/acled_features.py` (Part A ingest),
`pythia/tools/country_adjacency.py` (Part B borders),
`pythia/tools/escalation_features.py` (every group's reader). The scorer picks
up any group present in the database, so a re-run of `escalation_signals.yml`
after a backfill scores the new rows with no code change.

**A second comparison.** Most of these signals describe a country's context, not
its own risk, so ranking countries by them alone is a weak test: ranked alone,
every one catches fewer episodes than the pool. Each is therefore also scored
BESIDE the pool: a logistic on the pool's logit and the signal together, against
the pool's logit alone, both fitted on the same training rows (targets to 2021),
the transform chosen on 2022-2023, Brier on the test period (targets from 2024),
with a country-resampling interval. "Adds to the pool" means the interval of the
Brier difference is entirely below zero. `top_signals` ranks by this.

## Part A: ACLED events by country and month

Fred's ACLED access returns event level data through the same client that builds
the monthly death totals. The new ingest asks for event date, country, event type
and sub-type, both actors, admin1, fatalities, civilian targeting and the
coordinates, summarises them in memory, and stores derived monthly features
only; no event row is written. Fields the API did not return are named in
`acled_features_runs.fields_missing` and in the run summary.

**Terms.** ACLED's terms of use let a registered user analyse the data and share
derived, aggregated products with attribution; they bar redistributing the event
data. Fred already stores and publishes `acled_monthly_fatalities` on that basis.
The new published tables (`acled_country_month_features`, `acled_border_month`)
are monthly counts of the same kind. The actor table holds a 16-hex SHA-1 of
each actor name, not the name, and stays out of the release with the weekly
counts and the working tables. The terms page could not be read from the build
environment (the proxy denies acleddata.com), so this reading should be
confirmed by the owner.

`acled_country_month_features`, one row per country and complete month inside
ACLED's coverage (a month with no event carries zeros): events and deaths by
type (battles; explosions and remote violence; violence against civilians;
riots; protests; strategic developments); share of violent events that target
civilians; distinct admin1 regions with violence and with battles; distinct
armed actors (crowds and "unidentified" are not actors) and those unseen in the
country in the previous 24 months (null until 24 months of history exist);
strategic developments of the mobilisation sub-types (change to group/activity,
headquarters or base established) and territorial change (non-violent transfer
of territory, government regains territory, non-state actor overtakes
territory); the one- and three-month change of each; `known_at`, the 11th of the
following month. ACLED revises and keeps no vintages, so the backtest reads
today's version of every month: it is optimistic.

The month in progress is stored as weekly counts (`acled_week_features`, one row
per ISO week and ingest date), never as a month, as an input to the nowcast; the
nowcast does not read it yet.

Monthly refresh: Resolver Update, step "Phase 1: ACLED event features", the
trailing three complete months (refetched, since ACLED revises), non-fatal.
History: `escalation_features_backfill.yml` (`parts=acled`, from 2018-01, one API
year at a time, resumable). The first backfill (run 47464827813, 5 Dec 2026) read
2.93 million events, 2018-01 to 2026-11, 148 countries in 2018 rising to 223 in
2022; every requested field came back. `acled_country_month_features` holds
23,035 rows over 233 countries (2.2 MB), `acled_border_month` 13,658 (0.2 MB):
2.4 MB added to the release.

## Part B: neighbours

Land borders from Natural Earth 1:50m (public domain): two countries border
where their polygons touch along at least 0.02 degree of boundary; 322 pairs
over 162 countries (`resolver/data/country_adjacency.csv`, rebuilt by `python -m
pythia.tools.country_adjacency --write`). Natural Earth gives no maritime
neighbours, so none are listed; overseas territories count with their country.

Features for the level month: deaths in neighbours summed and largest (from the
monthly death totals, so available now); battles and new actors summed and
largest (from Part A); the number of neighbours with an onset or major escalation
whose first event month falls in the six months up to the level month.

**Within 250 km of the border: built**, but from event coordinates rather than
admin1, which cannot place an event against a border. Each country's polygon is
widened by 250 km in degrees (latitude-corrected, approximate at high latitude)
and a neighbour's violent event inside it counts (`acled_border_month`). It is
filled by the Part A ingest.

## Part E: stress from other hazards

From data Fred already holds: the change in IPC Phase 3+ population between the
last two figures known by the forecast date (FEWS NET first, then IPC; known from
the stored publication date); a GDACS Orange or Red drought alert in the last three
months; FEWS NET's projection for the target months against the latest current
figure (the projection's issue date is not stored, so a projection about month T
is assumed known from the 1st of T-3, and this signal's backtest is optimistic);
a WFP market-monitor alert from HDX Signals in the last three months. Fred holds
no food price index; the market alert is the nearest it holds. Fred holds no
source on pastoral populations, so no pastoral cut is made.

## Results (canonical database of 5 December 2026, after the backfills)

Population: all at-risk countries; recall at 15 alerts a month, episodes; "beside
pool" is the Brier skill a signal adds to the pool on the test period (targets
from 2024), and it "clears zero" only when the 90% interval of the Brier
difference does. There are 8 onset and 22 escalation event rows in the test
period. Full tables: `escalation_signal_scores.csv` from `escalation_signals.yml`.

**The overall picture.** About 140 signal-and-event tests were run. Not one
catches more episodes than the pool with an interval clear of zero. Beside the
pool, 9 clear zero in Fred's favour and 23 against, every one by a hair (Brier
differences of a few millionths). With that many tests, a handful clearing zero
either way is what chance gives. **No new signal helps enough to act on.**

The strongest, for the record (recall minus pool at 15 alerts; skill beside pool):

| Event | Signal | episodes | recall@15 | pool | minus pool [90%] | precision@15 | beside pool | clears zero | lead |
|---|---|---|---|---|---|---|---|---|---|
| Onset | armed actors in violent events (level month) | 16 | 67% | 64% | +3% [-19, +24] | 1.8% | +0.012 | yes | 2.7 |
| Onset | violent events, three-month change | 16 | 38% | 64% | -25% [-47, -1] | 0.9% | +0.004 | yes | 2.2 |
| Onset | battles, three-month change | 16 | 23% | 64% | -41% [-60, -22] | 0.3% | +0.003 | yes | 1.0 |
| Onset | armed actors new to the country | 14 | 53% | 59% | -6% [-32, +19] | 1.0% | +0.002 | yes | 2.5 |
| Onset | violence against civilians | 16 | 66% | 64% | +2% [-22, +24] | 1.6% | +0.002 | yes | 2.4 |
| Escalation | GDACS drought alert, 3 months | 21 | 47% | 76% | -29% [-43, -15] | 1.0% | +0.001 | yes | 2.0 |
| Escalation | deaths in neighbours within 250 km | 21 | 48% | 76% | -29% [-52, 0] | 1.3% | +0.013 | no | 1.7 |
| Escalation | conflictforecast.org intensity, change | 21 | 76% | 76% | +0% [-14, +16] | 1.7% | +0.012 | no | 1.2 |
| Escalation | explosions and remote violence, three-month change | 21 | 68% | 76% | -8% [-33, +20] | 2.3% | +0.011 | no | 1.6 |
| Escalation | new armed actors, one-month change | 18 | 77% | 72% | +5% [-12, +21] | 1.7% | -0.000 | no | 1.2 |

One sentence per group:

* **ACLED event features (Part A)**: none helps. On onset the number of armed
  actors and civilian targeting catch about as many episodes as the pool and add
  about one per cent in Brier beside it on 8 test rows; strategic developments and
  battle spread make it worse. On escalation nothing adds anything.
* **Neighbours (Part B)**: do not help. Deaths and battles in neighbours, near the
  border or anywhere, and neighbours with a recent event, catch fewer episodes
  than the pool; the border-death measure's added skill on escalation does not
  clear zero.
* **conflictforecast.org history (Part C)**: does not help. On onset, which is
  the quiet-country case it was built for, its risk catches 44% of episodes
  against the pool's 64%; the change in intensity matches the pool on escalation
  and adds nothing that clears zero. The history it rests on is restated, so even
  this is optimistic.
* **Calendar triggers (Part D)**: cannot be judged. The triggers start in 2022, so
  no training row exists for the Brier test, and 10 onset and 14 escalation
  episodes fall in the months they cover; at 15 alerts they catch fewer than the
  pool.
* **Stress (Part E)**: does not help, except that a recent GDACS drought alert
  adds about one part in a thousand on escalation, too little to act on.
* **CrisisWatch history (Part F)**: not yet rescored; it waits on the run on the Mac.

**The five strongest new signals overall**, by what they add beside the pool with
an interval clear of zero: armed actors in violent events (onset), the
three-month change in violent events (onset), the three-month change in battles
(onset), armed actors new to the country (onset), and a GDACS drought alert
(escalation). All five are within noise of the pool.

**Since the release database.** Neighbour deaths and stress were first scored on
the release of 4 December 2026, before the backfills; the canonical numbers above
agree with those to within a few points.

## Part C: conflictforecast.org history

conflictforecast.org publishes no archive of past issues. Each monthly file it
publishes is a panel from 2010-01 to the newest period, one row per country and
period, the forecast made with information up to that period; the connector kept
only the newest period. `pythia/tools/cf_history.py` keeps every period of the
three files (risk at 3 and 12 months, intensity at 3 months; the combined `_all`
column, never `_target` or `_naive`) in `cf_forecast_history`. A stored period
keeps the value from the first file Fred saw it in, never a later restatement, and
every period of the first import except the newest is marked `backfilled`:
whether those older values are what was published at the time or a later
re-estimate cannot be checked from the file, so a backtest on them is optimistic.
A period is read as known from the 1st of the following month
(`PERIOD_KNOWN_LAG`); each import records its newest period beside its issue date
(`cf_history_imports`) so the lag can be checked on the data. Monthly: Resolver
Update, step "Phase 3: conflictforecast.org history". History:
`escalation_features_backfill.yml`, `parts=cf`. Not in the release.

Onset at risk already means a country below 5 deaths a month for 12 months, so the
onset rows ARE the quiet-country cut the authors built the measure for; it is
reported as onset, apart from major escalation, under signal names `cfh:*`.

First import (run 47467582374, 5 Dec 2026): 36,746 rows per measure, 2010-01 to
2026-10, from the file issued 2026-12-01. Its newest period was two months behind
its issue date, so `PERIOD_KNOWN_LAG` is 2, not the 1 first assumed; the reader
recomputes the date from the period and each import restamps the table.

## Part D: calendar triggers

`conflict_triggers`: country, event type (election, referendum, constitutional
deadline, ceasefire or peace-agreement expiry, mission mandate end, transition of
power), scheduled date and its precision, source URL, the quoted line, whether the
quote is in the document AND holds the date (`quote_verified`), and
`date_first_known` with its basis. Sources: Fred's CrisisWatch text (known from the
10th of the month after the edition), Security Council Report's Monthly Forecast
(known from the 1st of its month; it names the mandates expiring), and Wikipedia's
national electoral calendars, which give only the event date, so a row from them
is marked known three months before (`assumed_3_months`). The model (the
Haiku-class transcriber the PA machine uses) transcribes only; a row failing either
check is stored unverified and never read. A document is read once per prompt
version; spend is capped (USD 3 a month, USD 15 for the backfill) and logged to
`llm_calls` as `conflict_trigger_extraction`. Not in the release (quotes from
third-party text).

Features: a verified trigger within the next 1, 2 or 3 months, the inverse of the
months to the next, and per type within 3 months (`trig:*`).

First backfill (run 47467582374): 1,647 documents, 1,647 calls, USD 0.97. Every
row came from CrisisWatch text: 173 triggers, 103 with a verified quote, known
from 2022-01 on (Fred holds CrisisWatch from 2021-12). **Security Council Report
answered 403 to every page from GitHub's runners**, so no mandate schedule was
read; the source is kept for a run from elsewhere. Wikipedia's calendar had no
page under that title for 2021, 2023, 2025-2027, and the five years it read gave
no event (likely redirect stubs; the request now follows redirects). The spend cap
read a cost the call does not return, so it could not bind; it now prices the
tokens. The UN mandate schedule publishes no machine-readable history and no
election calendar with an open API was found.

## Part F: CrisisWatch history through the local scraper

`scripts/refresh_crisiswatch.py --history FROM:TO` reads past editions from
CrisisWatch's own database pages, one month and page at a time, through the
system Chrome the monthly local refresh already uses: a page every 6 seconds,
months already written skipped, stopping cleanly at a challenge page, an error
or an empty month, and saying where. Each month becomes
`horizon_scanner/data/crisiswatch_history/crisiswatch_YYYY-MM.json` in the live
format. That folder is tracked; every store of backfilled editions reads it and
never replaces an edition the table already holds from a page as published.
`signal_hit_rates` is rebuilt every calibration round and `escalation_signals.yml`
rescores the arrows and alerts on dispatch, so once five years are stored both
follow with no code change.

For Kevin, on the Mac:

1. `cd ~/Documents/Github/Pythia && git pull`
2. `bash scripts/refresh_crisiswatch_local.sh history 2021-12:2026-10`
3. If it reports `stopped`, wait an hour and run the same line again.
4. It commits and pushes the new files itself.
5. The next Resolver Update stores them; then dispatch `escalation_signals.yml`.

The database page's markup could not be checked from the build environment (the
proxy denies crisisgroup.org); the parser is the live page's, and an empty month
stops the run rather than writing nothing.

# Prompt 9: an escalation layer (5 December 2026)

Prompts 7 and 8 scored signals one at a time. This one combines them: a
statistical screen over every country every month, a precursor checklist coded
from text by a model, a narrow question to two models for the screen's top 12,
and four uses for the result. Everything starts in shadow; each use has a
promotion rule in `docs/experiments_register.yml` that the follow-up evaluates
every scoring round.

Code: `pythia/tools/escalation_screen.py` (Part A),
`pythia/tools/escalation_precursors.py` (Part B), `pythia/tools/escalation_judge.py`
(Part C), `pythia/escalation_flags.py` and the hooks in
`scripts/create_questions_from_triage.py` and the Interpreter (Part D),
`pythia/tools/escalation_followup.py` (Part E).

## Part A: the screen

One model per event (onset; major escalation), predicting the event in M+1 to
M+3 from what was known on the 13th of M. Inputs: the logit of the reference
pool's own probability, always in; the three routing measures; every prompt-8
feature present (ACLED event features, neighbours, stress, conflictforecast.org
history, calendar triggers), standardised on the training rows. Features beyond
the pool enter by forward selection on validation log loss (a 0.5% relative gain
to enter, eight at most); the ridge strength is chosen on validation too.
Regularised logistic regression first; depth-two boosted trees were tried and
lost on validation for both events, so the logistic stands. Calibration is
Platt on validation: isotonic needs more events than the validation period
holds (18 event rows for each event). The baseline is the pool alone through
the same pipeline, so the comparison is what the features add.

Train on targets to 2021, choose on 2022 to 2023, test from 2024, as in prompt 7.
Canonical DB of 5 December 2026 (after the prompt 8 backfills):

| Event | event rows train / valid / test | features chosen | Brier screen | Brier pool | skill vs pool | screen minus pool [90%] |
|---|---|---|---|---|---|---|
| Onset | 14 / 18 / 8 | armed actors in violent events, conflictforecast.org intensity, volatility, deaths in neighbours, new armed actors and their one-month change | 0.00175 | 0.00200 | +0.12 | -0.00024 [-0.00071, +0.00013] |
| Major escalation | 14 / 18 / 22 | strategic developments (1-month change), admin1 regions with violence (3-month change), conflictforecast.org risk 12m and 3m, admin1 regions with battles, battles (3-month change), neighbour events in 6 months, armed actors | 0.01485 | 0.01316 | -0.13 | +0.00169 [+0.00065, +0.00293] |

| Event | episodes (test) | recall@10 screen / pool | recall@15 | recall@20 | precision@15 | recall@15 minus pool [90%] | lead (months) |
|---|---|---|---|---|---|---|---|
| Onset | 4 | 75% / 17% | 75% / 29% | 75% / 52% | 1.5% / 0.2% | +46% [-4%, +100%] | 3.0 / 3.0 |
| Major escalation | 10 | 40% / 40% | 50% / 50% | 50% / 60% | 2.1% / 2.3% | +0% [-33%, +30%] | 1.6 / 0.6 |

Quiet-country cut: onset rows are quiet by definition, so the onset figures are
the cut. For major escalation the quiet cut is the lowest base the event admits
(a six-month median of 5-24 deaths): 2 test episodes, both caught by screen and
pool alike.

**The screen does not beat the pool's own probability on either event.** On
onset it is better on every measure, but on 4 test episodes and 8 event rows the
interval crosses zero. On major escalation it is worse, with the interval
entirely above zero: the eight features chosen on validation do not carry over,
and the test reliability shows it (rows scored 0.3 or more: mean 0.51, observed
0.08). So, as the prompt directs, **Parts D2 (routing) and D3 (the upper tail)
were not built.** Parts B, C, D1, D4 and E were.

Production: Resolver Update ("Phase 4: Escalation screen") refits the backtest
every month on the growing history, refits the production model on every month
with resolved targets except the last 24 (Platt on those 24), scores the current
forecast month for every at-risk country and stores `escalation_screen` (with
the pool through the same pipeline, `pool_calibrated`, beside it) and
`escalation_screen_models` (with `passes`). On 2026-11 it scores 201 countries;
it took about four minutes.

## Part B: precursors coded by a model

Eight items per country and month: a new armed actor; mobilisation or troop
movement; a ceasefire or peace deal broken; an election or transition disputed;
a mission or external force leaving; an attack on a capital or major city; an
armed group seizing territory; leaders calling for violence. Answered yes, no or
not stated, each yes with a quote and the date it is about. A code check keeps a
yes only when the quote is in the source and the date is inside the month (a
quote that names a day must name one inside the month; an undated quote stands
only in a source dated to the month, as a CrisisWatch entry is). A failed check
is stored as not stated with its reason, never as a no.

Sources: CrisisWatch entries and the horizon scanner's grounded ACE evidence.
Coder: Claude Haiku 4.5 (role `escalation_precursors`); the agreement check codes
a seeded sample with Gemini 3.8 Flash (role `escalation_precursors_check`).
Monthly: Resolver Update, after the CrisisWatch store, capped at USD 3. History:
`escalation_features_backfill.yml`, `parts=precursors`; agreement:
`parts=agreement`. Haiku 4.5's training data runs to July 2025 (reliable
knowledge to February 2025, per platform.claude.com, read 5 December 2026, now
in `llm.knowledge_cutoffs`).

The contamination test compares, on editions before and after July 2025, the
event rate where a precursor was coded against where none was. Fred holds 21
CrisisWatch editions (3 from 2021-12 to 2022-02, 18 from 2025-04 to 2026-11, May
2026 missing), so at most 7 lie before the cutoff and the episodes in those months
are a handful: the test will most likely read "cannot be judged" until the
five-year history from the Mac (prompt 8 Part F) is stored. The screen's second
version adds the coded features and is reported on test months after the cutoff
only; production stays on the first version.

**First coding (run 47478292177, 5 December 2026).** 1,642 of the 1,672 CrisisWatch
entries and 1,050 ACE grounding packs were coded, USD 7.98 in `llm_calls`. In the
CrisisWatch entries the model answered yes 562 times and 547 passed the check. In the
grounding packs only 7 of 149 passed: a pack is not dated to one month and its quotes
rarely name a date, so the check rejects its yes answers by design. The yes
answers that passed, by item: mobilisation 253, disputed election or transition 88,
ceasefire broken 58, capital or city attacked 56, territory seized 48, incitement 20,
mission leaving 19, new armed actor 7.

**Version 2 equals version 1.** No coded feature reaches the 50% training-coverage
rule: the coded editions start in 2021-12, and training ends in 2021. Until the
five-year CrisisWatch history is stored, the precursors cannot enter the screen.

**Contamination: cannot be judged.** In months with coded editions, 0 onset
episodes and 1 major escalation fall before Haiku 4.5's July 2025 cutoff (2 and 3
after). After the cutoff, major-escalation rows with a precursor saw the event 2.0% of
the time against 1.5% without (150 and 269 rows); no onset row with a precursor saw one.

**Agreement (run 47500774499).** On 116 documents in which Haiku answered yes at
least once (928 item answers, stopped at 100 items with a yes from either model, USD
0.50), Haiku and Gemini 3.8 Flash agree on 92% of answers. That figure is mostly
shared "no" answers. On the yes answers they overlap little: Haiku said yes 99 times
and Gemini 27, and 26 of Gemini's 27 were also Haiku yes answers. So Haiku codes
more liberally, with Gemini almost a subset. By item (agreement; Haiku / Gemini yes
answers): mobilisation 67% (46 / 10), disputed transition 90% (18 / 6), ceasefire
broken 94% (9 / 2), capital attack 94% (11 / 4), incitement 95% (6 / 0), territory
seized 97% (6 / 3), mission leaving 99% (2 / 1), new armed actor 100% (1 / 1).
Mobilisation is the item least to be trusted, and it carries the most coded yes
answers. Before any precursor feature is used, the two models' disagreements
should be read by a person to see which reading the text supports.

## Part C: the judge (shadow)

Each forecast run, the screen's 12 highest countries are put to two models with
the prompt's own question; the answer is a number and at most three dated
reasons. The prompt named the strongest ensemble member and Sibyl's model; both
are Claude Opus 5.5, so the second reader is Sibyl's shadow model, GPT-6.1 Sol.
Run in the Sibyl job (step "Escalation judge (shadow)"), capped at USD 5, stored
in `escalation_judgements`, scored against the screen in `escalation_outcomes`.
Promotion: after 60 scored country-months, a judge whose Brier beats the
screen's with the interval clear of zero reads `decide_now` with the proposal to
blend.

## Part D: the uses

| Use | Flag | Production | Built | Promotion rule |
|---|---|---|---|---|
| D1 questions for the screen's top 8 per event (at most 8 added, Track 2) | `PYTHIA_ESCALATION_QUESTIONS` | off | yes | on once the screen passes (its backtest, or the live `escalation_screen` row reading `decide_now`), with the owner's approval; the code also refuses to act while the newest model has not passed |
| D2 Track 1 places and Sibyl's conflict slots | none | | no | build when the screen passes |
| D3 the upper tail of the published SPD | none (`PYTHIA_ESCALATION_TAIL` when built) | | no | build when the screen passes; then 60 live paired questions, all months and escalation months |
| D4 escalation watch in the Interpreter | `PYTHIA_ESCALATION_WATCH` | off | yes | as D1 |
| C the judge | `PYTHIA_ESCALATION_JUDGE` | shadow | yes | 60 scored country-months, interval clear of zero |

Flags are set in `pythia/config.yaml` (`forecaster.escalation`) and in both
production workflows, held equal by a test.

## Part E: follow-up

Every calibration round rebuilds `escalation_outcomes` (step "Escalation
outcomes"), and the scored bundle carries `escalation/round.json`,
`escalation/events.csv` and `escalation/misses.csv`, also under `escalation` in
`monthly_report_inputs.json`: the onsets and major escalations of the last
twelve months, those new this round, the screen's rank and probability for the
country in the forecast month before, whether it was on the watch list, and
every episode the screen ranked outside its top 20 in the three forecast months
before (or never scored). The screen scores from 2026-12, so the first rounds
list every recent episode as a miss with the reason "no screen row".

## Cost

No model call in the screen. Precursor coding: about 80 CrisisWatch entries and
about 175 ACE grounding packs a month on Haiku 4.5, measured at about USD 0.002 a
CrisisWatch entry and 0.003 a pack, so about USD 0.7 a month, capped at 3.
The judge: 24 calls a run, estimated USD 1.4 (Opus 5.5 about 0.08 a call, GPT-6.1
Sol about 0.04), capped at 5. Added cost per forecast run: about USD 1.5, plus
about USD 0.7 in Resolver Update. D1, if switched on: up to 8 Track 2 calls,
about USD 0.15.

# The conflict switch read on counts as they stood (prompt 12 Part F, Dec 2026)

The published ACE/FATALITIES forecast switched to the anchored pool (13 December 2026) on a backfill
that rebuilt every past run's reference pool from today's `acled_monthly_fatalities`. That table keeps
one row per country-month and overwrites it; `updated_at` is the last write, so it cannot say what a
month read earlier. Two records of past values survive: the level-month count each stored SPD prompt
showed (159 values, runs from 15 September 2026; the 1 August and 1 September runs read a month in
progress and are left out), and the canonical DB snapshots in Drive (16 September, 1 October,
13 October and 13 November 2026), which the sandbox this audit ran in could not read.
`conflict_asof_audit.yml` reruns the audit with them.

Of the 159 prompt values, 85 equal today's count, 67 are lower than today and 7 higher; 3 moved
bucket. Canonical DB of 8 December 2026, RPS, anchored v2 minus the old primary, 90% interval
resampling questions:

| | Track 1 (117 pairs, 62 questions) | breaks (30) | Track 2 (97 pairs) | breaks (23) |
|---|---|---|---|---|
| today's counts | -0.0330 [-0.0400, -0.0265] | -0.0226 [-0.0397, -0.0048] | -0.0206 [-0.0284, -0.0129] | -0.0096 [-0.0297, +0.0097] |
| counts as seen | -0.0327 [-0.0398, -0.0260] | -0.0215 [-0.0391, -0.0029] | -0.0205 [-0.0283, -0.0127] | -0.0096 [-0.0297, +0.0097] |

The gain stays clear of zero read as of each date (`docs/experiments_register.yml`,
`anchored_primary_live_t1`). The as-seen values cover the level month of the runs since September
only; the earlier runs' pools still read today's counts, so the audit is complete only once the
snapshots are read. From the next ingest `acled_monthly_history` keeps every value a month has held
and when, so later audits are exact.

## The reference scorer's forecast time (Part G)

`score_baselines._forecast_time` took `MAX(created_at)` over a question's `forecasts_ensemble` rows,
and backfills write rows under past run ids with today's date, so once a backfill had run every
conflict reference would have been built as of the scoring day. The stored scores (written
4 December, before the backfill rows) and every figure quoted from them are unaffected. Run with the
faulty rule on the 8 December canonical DB, the next round would have read a level month one later
than the forecasts could and made every pool look better (`__ext_ref_pool_v2` 0.0329 against 0.0357,
primary minus `ref_pool_v2` +0.0303 against +0.0276). It now takes the earliest row of the newest
production run that is not a backfill; `conflict_scorecard` uses the same rule.
# Prompt 10 and 10b: a scorecard, a longer history, early sources, the nowcast, and two weight tests (8 December 2026)
Prompt 10 added the material; prompt 10b checked it and fixed what did not
hold. Stored data only apart from the hindcast rescores, which read stored rows.
Measured on the canonical database of 7 December 2026 unless a part says
otherwise.
## The conflict scorecard
Every ACE/FATALITIES candidate on one yardstick (`pythia/tools/conflict_scorecard.py`):
214 resolved question-horizons, 111 questions, 44 countries. Pairs by class: all
months 214, stays 157, one-bucket breaks 51, up two buckets or more 1, onsets 0.
| candidate | pairs | RPS | P(realised) | minus ref_pool_v2, all months [90%] |
| published primary | 214 | 0.0627 | 0.378 | +0.0270 [+0.0196, +0.0341] worse |
| `__ext_ref_pool_v2` | 214 | 0.0357 | 0.631 | - |
| `ensemble_anchored_v2_backfill` (Track 1) | 117 | 0.0446 | 0.526 | +0.0032 [+0.0018, +0.0045] worse |
| `track2_anchored_v2_backfill` | 97 | 0.0280 | 0.625 | -0.0008 [-0.0047, +0.0023] cannot yet judge |
| `ensemble_bayesmc_v2` | 121 | 0.0744 | 0.324 | +0.0330 [+0.0257, +0.0405] worse |
| `track2_flash` | 100 | 0.0488 | 0.439 | +0.0192 [+0.0083, +0.0296] worse |
| sibyl | 39 | 0.0575 | 0.475 | +0.0190 [-0.0013, +0.0343] cannot yet judge |
On one-bucket breaks (51 pairs) the published primary is still worse than the
pool, +0.0147 [+0.0042, +0.0259]; `track2_anchored_v2_backfill` is better,
-0.0053 [-0.0103, -0.0007]. 36 rows of the scorecard read "cannot yet judge":
the interval spans zero and the sample could not detect a difference of 0.005.
The two-bucket and onset classes hold 1 and 0 pairs, so no candidate can be
judged on the events the escalation work is about. The case review holds one
escalation, Yemen 2026-09: the pool put 0.005 on the realised bucket and the
published primary 0.033.
The published primary in these rows is BayesMC for the months before the
13 December switch. The scorecard says nothing yet about the anchored figure as
published.
## The longer history
`pythia/tools/acled_extended.py` builds `acled_monthly_fatalities_extended` from
the ACLED event features (`deaths_total`, zeros inside each region's coverage),
stored apart and marked with its source. Production references never read it;
backtests opt in with `extended=True`.
**The check against `acled_monthly_fatalities` from 2018.** 17,454 country-months
are in both; 17,020 (97.5%) are exactly equal. Absolute differences total 3,521
deaths of 1,698,824 (0.21%). Every differing row of the production table was
last written in October 2026 and the features were read in December, and ACLED
revises events after first publication: the differences are revisions between
the two reads, not a different quantity. The largest is the DRC in 2024-12 (390
against 614). The extended series also holds 5,348 country-months the production
table leaves out; all but one are quiet months the production table reads as
zero anyway. Coverage starts in 1997 for the African regions, 2010 for Asia and
2015 for the Middle East.
**Event counts on the long split** (train to 2015-09, validate 2015-10 to
2019-09, test from 2019-12): 65 onsets and 59 major escalations from 1998. In
the test period, from 2020: **14 onsets and 19 major escalations. Neither
reaches 60**, and the counts are the same with or without the extended pool,
because the events are read from the same months either way. A longer history
gives the screen and the calibration more training years; it does not give the
test period more events.
**What changed.** With the pool built on 2018-on data only, no calibrated Brier
comparison could be fitted on the long split (no training event rows before
2018). With the extended pool every row is fitted. Recall at 15 alerts a month:
no signal catches more than the pool, either way. On the population of all
countries, 29 verdicts moved from "catches less" to "the same" and 18 from "the
same" to "less". As calibrated probabilities, 62 of 64 fitted escalation signals
score a better Brier than the pool and 26 add to it (routing: Brier skill +0.22,
difference [-0.0062, -0.0012]); for onset 57 are worse and 3 add. The escalation
result is more likely the pool recalibrating poorly on the long split than skill
in the signals: the same signals add nothing on the present split, and they are
weak alerts by recall.
**The screen (prompt 9) on the long split.** With the 2018-on pool it cannot be
fitted (0 training event rows). With the extended pool it fits (onset 105/34/34
and escalation 80/12/53 event rows in training, validation and test) and does not
pass: onset is worse, +0.00032 [+0.00015, +0.00048]; escalation +0.00043
[-0.00003, +0.00092]. The screen stays off.
## The early sources
`pythia/tools/early_signals.py` counts, per conflict country and day, ReliefWeb
reports that may run ahead of ACLED's count, and NASA FIRMS fire detections in the
places ACLED recorded fighting.
| source | depth in the canonical DB | lag | terms |
|---|---|---|---|
| OCHA reports naming fighting (`rw_ocha_conflict`) | 2015-01 to 2026-12, 4,818 country-days with a report, 61 countries | the day ReliefWeb publishes | ReliefWeb API; counts and dates only are stored |
| OCHA flash updates (`rw_ocha_flash`) | same span, 1,114 country-days, 44 countries | same | same |
| IOM emergency tracking (`rw_iom_ett`) | same span, 1,809 country-days, 24 countries | same | same; people displaced inside the reports are not read |
| FIRMS fire detections | no history (`firms_cell_month` empty) | about 3 hours (near real time) | NASA open data, needs `FIRMS_MAP_KEY` |
| local-language news | none yet; the run of 13 December 2026 read nothing (every search was refused), so the record starts on 13 January 2027 | the run day | Brave results; only quotes found in a result count; a refused search is stored as unread; left out of the release |
**A fault found on the way, and fixed.** The fetch log stores one span per
calendar year, and the coverage test asked a single span to hold the whole window.
A window that crosses 1 January needs two, so only forecasts whose level month
was January got a value: prompt 10 scored the ReliefWeb signals on 11 months of
a 12-year record. The test now joins spans that meet (`early_signals._covered`).
**After the fix, on the long split with the extended pool** (126 forecast months
from 2016, the signal's own countries only):
| event | best early signal | episodes | recall@15 | pool recall@15 on the same rows | difference [90%] |
|---|---|---|---|---|---|
| onset | `rw_ocha_flash_14d`, `rw_iom_ett_level`, `rw_iom_ett_14d` | 20 | 97% | 61% | +36% [+19%, +54%] |
| onset | `rw_ocha_conflict_level` | 20 | 92% | 61% | +31% [+15%, +50%] |
| major escalation | `rw_ocha_conflict_14d` | 26 | 64% | 77% | -13% [-32%, +8%] |
| months leaving the band | all six | 5,543 | 13-14% | 26% | -12% |
| rises of two bands | all six | 543 | 20-23% | 62% | -39% to -43% |
The onset result is the first signal in this series to catch more than the pool,
and it should not yet be believed. Three reasons. The countries are chosen by
having had 25 ACLED deaths in some year of the record, so every onset country is
in the set by construction and countries that never had fighting are not: the
selection uses the outcome. At 15 alerts a month among about 60 countries a
quarter of the set is flagged, so recall is easy to come by. And no calibrated
comparison could be fitted, because the series starts in 2016, after the long
split's training years. It catches less than the pool on escalation, on months
that leave the band and on two-band rises. Before any use the test must be rerun
with the country set fixed from data known at each forecast date; that is
registered as a watch item, not a use.
## The nowcast backtest
`pythia/tools/nowcast_backtest.py` estimates each month on its 13th from the
events dated by the 12th. Fitted on months to 2022-12 (28,327 country-months),
tested on 2023-01 to 2026-11 (10,951).
| method | all months RPS | stays | breaks (2,103) |
|---|---|---|---|
| persistence (the level month) | 0.0348 | 0.0027 | 0.1700 |
| v1 (the live method) | 0.0165 | 0.0037 | 0.0704 |
| v2 (regression) | 0.0237 | 0.0174 | 0.0504 |
| v2 without early signals | 0.0237 | 0.0174 | 0.0504 |
Both methods beat persistence by far on break months and on all months. v2 is
chosen, because the rule registered in prompt 10 chooses on break months, and on
those it is better. That rule has a cost the table shows: v2 is four times worse
than v1 on the stays, which are four fifths of months, and worse on all months.
The nowcast feeds only `__ext_nowcast_pool`, a reference, so nothing published
moves; whether the rule should choose on all months instead is left to the owner.
**How optimistic it is cannot yet be measured.** The backtest counts events
dated by the 12th as ACLED holds them today; on the 13th itself fewer had been
reported. Measuring the gap needs stored partial-month snapshots, and there are
none before December 2026 (0 snapshot country-months).
**A second fault found and fixed.** Run as `python -m`, the backtest is
`__main__`, and the early signals registered their predictors into a second copy
of the module, so prompt 10's report said "Early signals in v2: none present" and
the monthly Resolver Update step that writes the fit had none either. The
backtest now registers them into itself. With them in, v2 does not change to four
decimals: the ReliefWeb counts of days 1 to 12 add nothing to the day-12 ACLED
count.
## The lane gate (prompt 10b Part A)
The live lanes had been ranked against `ace_v2b`, and the fixed lanes ran
unconditionally, while every Track 1 lane in the 7 December hindcast lost to
`ref_pool_v2`. Lane selection now runs a lane on a track only if its hindcast
there is not worse than `ref_pool_v2` on break months (the 90% interval's low end
at or below zero, at least 10 break pairs); the comparison with `ace_v2b` only
ranks the lanes that pass. A lane with no evidence of its own on a (model, track)
runs only inside USD 1.5 a run, cheapest model first.
Rescored from stored rows, the gate fails four (lane, track) cells:
`ace_blind_numbers` on Track 1 (+0.0087 [+0.0024, +0.0154], 30 break pairs),
`ace_short` and `ace_short_low` on Track 2 (+0.0080 and +0.0083, 23 each) and
`ace_v3` on Track 2 (+0.0064 [+0.0023, +0.0113], 17). Every other interval reaches
zero, because 17 to 30 break pairs give wide intervals: the gate is the right
yardstick and does not bind much yet. Simulated for 13 December (November's
question counts, release prices): Opus runs eight lanes on Track 1 inside the
USD 8 cap, flash runs four on both tracks inside the USD 1.5 exploration budget,
USD 9.09 projected in all against USD 7.85 before the gate.
The 7 December hindcast had 84 and 76 pairs against 30 November's 117 and 97
because its USD cap admitted 255 of 444 jobs (64 of 111 sources), not because of
the rescore.
## The departure-weight test (prompt 10b Part D)
`pythia/tools/departure_weight.py` tests three rules for the member weight in
`w x member + (1 - w) x ref_pool_v2`, each fitted leave one target month out:
`fixed`, `departure` (w logistic in the total variation distance from
`ref_pool_v2`) and `backed` (the departure counts only where the update cited an
item dated after the last complete ACLED month; only the dated lane records
this). On stored hindcast rows and the live forecasts of record, three target
months only.
- The departure rule never beats the fixed blend on a population with 30 or more
  break pairs, with one exception: `ace_dated` on Track 1, -0.0033 [-0.0078,
  -0.0003] on 30 break pairs, -0.0008 [-0.0019, +0.0000] on all months. One cell
  of many, at the floor: not a result.
- Live Track 1 member mean: the fitted fixed weight is zero, so every rule equals
  `ref_pool_v2`.
- Live `track2_flash`: the fixed blend minus `ref_pool_v2` on breaks is -0.0067
  [-0.0136, -0.0001], on 23 break pairs, 7 short of the 30 needed to call it;
  the departure rule adds nothing to it.
- Hindcast control on Track 2: fixed blend minus `ref_pool_v2` on breaks -0.0123
  [-0.0238, -0.0002], 23 pairs, 7 short.
- The backed rule could be tested only on `ace_dated` (32 backed pairs on Track 1,
  none on Track 2) and gains nothing.
The rule is registered in shadow (`departure_weight_shadow`), live forecasts only,
judged at 60 live break pairs. The planned rerun of the 7 December hindcast was
not made: `ace_v3_plus` is live-only by design and cannot be hindcast, and Gemini
3.8 Flash has no knowledge cutoff from Google's own documentation in
`pythia/config.yaml` (a search snippet gives March 2026, but the model card could
not be read from the build sandbox), so no flash control is eligible. No money was
spent.

## Prompt 13 (8 Dec 2026)

### Fewer prompt lanes, and a gate on all months (Part A, merged in #1077)

The break-month gate of prompt 10b bound on four cells, and its explore budget
added USD 1.5: on November's counts (18 Track 1 and 21 Track 2 conflict-death
questions) and November's call prices it projected USD 9.09 for 13 December. A lane
now also has to be not worse than `ref_pool_v2` on all months. While every fitted
Track 1 member weight is below 0.15 (0.05, 0.10, 0.10 in the 4 Dec fit), Track 1
runs only `ace_dated` and `ace_v2b`, on Opus. The cap is USD 3, and lanes with no
evidence of their own run only on flash on Track 2, inside USD 0.5. Projected for
13 December: USD 2.30, made up of Track 1 `ace_dated` and `ace_v2b` on Opus
(USD 1.93) and Track 2 `ace_movecall` and `ace_hitrates` on flash (USD 0.37).

On all months, Track 2 now excludes `ace_dated` (+0.0036 [+0.0012, +0.0064], 97
pairs), `ace_short`, `ace_short_low`, `ace_v3` and `ace_blind_text`.

The prompt assumed every Track 1 lane was clearly worse than `ref_pool_v2` on all
months. That is true of the 7 December run alone. On the pinned merge only
`ace_v3`, `ace_blind_numbers`, `ace_blind_text` and `ace_v2a` are, while `ace_v2b`
(+0.0013 [-0.0017, +0.0041], 117 pairs) and `ace_dated` (+0.0006 [-0.0018,
+0.0029]) reach zero.

### The nowcast chosen on all months (Part B)

The nowcast backtest now chooses the method with the lower RPS on all months.
It switches to the other method only if the winner is worse on break months,
with the paired interval clear of zero, by more than it gains on all months.
The two are compared on one scale: the break loss is weighted by the share of
months that break. Rerun on the canonical DB of 8 December 2026: fitted to
2022-12 on 28,327 country-months, tested on 2023-01 to 2026-11 on 10,951
country-months in 233 countries.

| method | all months RPS | stays (8,848) | breaks (2,103) |
|---|---|---|---|
| persistence | 0.0348 | 0.0027 | 0.1700 |
| v1 | 0.0165 | 0.0037 | 0.0704 |
| v2 (with early signals) | 0.0237 | 0.0174 | 0.0504 |

**v1 is chosen.** It is worse on break months by +0.0199 [+0.0185, +0.0214] (2,103
country-months, 165 countries). Breaks are 19% of months, so that loss is 0.0038
on the all-months scale, smaller than the 0.0072 v1 gains over all months.

Per break month the loss (0.0199) is larger than the per-month gain (0.0072). A
rule that compared those two numbers directly would have chosen v2 again, so the
rule says which scale it uses, and the record keeps both readings.

`__ext_nowcast_pool` is rebuilt with v1 at the next Resolver Update, whose
backtest step writes the fit. The register entry `nowcast_pool_vs_ref_pool_v2` is
now judged on all months, with break months as a check.

### The early sources on a clean country set (Part C)

Prompt 10b read ReliefWeb only for the 94 countries with 25 or more ACLED deaths
in some year. Every onset country was therefore in the set by construction. Now
every country ACLED can cover is read: 248 countries, chosen without outcomes. A
row counts only where its region's coverage had started. A report counts on its
ReliefWeb publication day, and only windows ending before the 13th are read.
Each source is scored as a change from the country's own rate and as a presence
flag, against onsets, major escalations, breaks and two-band rises.

**On 8 December the clean test could not be judged.** The canonical DB holds
readings for 55 of the 194 at-risk countries, 15% of at-risk onset rows from
2015-02. The test is judged from 95%. The ReliefWeb API cannot be reached from
the build sandbox, so the backfill runs in CI. The monthly Resolver Update reads
the countries never read first, each in one paged query, at most 800 calls a run.
The 248-country set needs about 390 calls, so one run should cover it.
`escalation_signals.yml` rescores it on the 16th of each month.

The biased figure is reproduced exactly from the same data:

| event | best signal (biased set) | episodes | recall@15 | pool | difference [90%] |
|---|---|---|---|---|---|
| onset | OCHA flash updates, 14 days before the 13th | 20 | 97% | 61% | +36% [+19%, +54%] |
| onset | any OCHA conflict report in the level month (presence) | 29 | 94% | 56% | +37% [+23%, +52%] |
| major escalation | OCHA conflict reports, 14 days | 26 | 64% | 77% | -13% [-32%, +8%] |
| breaks | IOM emergency tracking, level month | 5,543 | 14% | 26% | -12% [-14%, -9%] |
| two-band rises | any OCHA flash update, 14 days | 605 | 24% | 61% | -38% [-43%, -32%] |

The presence flags reach 29 onsets, against 20 for the rate signals. A rate needs
the country's previous year to have been read, so it starts in 2016.

As calibrated probabilities beside the pool, the presence flags add nothing on
onsets (Brier skill -0.002). Among the countries read, 37% never had an OCHA
conflict report in a covered month, 57% never a flash update and 74% never an
IOM tracking report.

**Verdict: not yet.** Whether these sources catch onsets the pool misses, on a
set chosen without hindsight, is decided by the first rescore after the backfill.
If an onset gain survives with its interval clear of zero, the register entry
`early_signal_onset_watch` proposes adding the sources to the escalation screen's
inputs and showing them in the Track 2 conflict prompt. If not, the item is
closed.

### FIRMS history (Part D)

**Blocked.** The repository has no `FIRMS_MAP_KEY` secret: the 5 and 7 December
backfills warned and fetched nothing, so `firms_cell_month` is empty and there
are no scores. Once the key is set, `escalation_features_backfill.yml`
(`parts=early`) reads MODIS from 2000-11 and VIIRS from 2012-01, newest months
first, resumable, under FIRMS's rate limit. No list of countries with heavy
seasonal farm burning is held, so that split is not reported. Register entry:
`early_signal_firms_watch` (planned).

### The hindcast cap (Part E)

The cap walked the plan source by source, oldest run first. It skipped any job
that would overshoot, then carried on. On 7 December it admitted the 64 oldest
of 111 sources, all from the 15 July and 1 August runs; the 47 from September
and October were never asked. `ace_v3` was compared on 63 sources, the other
lanes on 64.

Restated on the 63 shared sources, from stored rows, no verdict moves. Only
`ace_count_history` and `ace_v2b` on Track 1 lose two pairs: `ace_v2b` minus
`ref_pool_v2` on all months goes from +0.0026 [+0.0002, +0.0051] to +0.0027
[+0.0003, +0.0053]. The cap now admits whole sources in a seeded random order
(`hindcast.cap_by_source`).

Gemini 3.8 Flash's knowledge cutoff is still unrecorded, because Google's pages
could not be read from the session (ai.google.dev does not resolve). A search
summary attributes March 2026 to the DeepMind model card, adding that some
knowledge stops at January 2025. Google's Gemini 3 guide gives January 2025 for
the family. Two unverified dates are not a documented cutoff, so
`llm.knowledge_cutoffs` is unchanged.

## The results-note check
`scripts/ci/check_results_note.py` (ci-lint, every pull request) fails a pull
request that changes the experiments register or a module that scores an
experiment unless it also changes this note or a `docs/*_results.md`. The label
`no-results-note` skips it for a pure refactor.


## The first FIRMS backfill (15 December 2026)

With `FIRMS_MAP_KEY` set, `escalation_features_backfill.yml` (`parts=early`, run 49504489167) asked
FIRMS for 36,085 country-months (MODIS from 2000-11, VIIRS from 2012-01, newest first) and read
none: every request asked for a 10-day range and FIRMS accepts 1 to 5 (`HTTP 400: Invalid day
range. Expects [1..5]`). The fire signal therefore still has no history and no result. The same
run read ReliefWeb for 154 countries never read before (496 calls). Requests now cover at most
5 days; the backfill is rerun until the history is complete.

## How many episodes each signal can be judged on (15 Dec 2026)

The experiments follow-up counted each escalation signal's own rows, so five of the six
signal entries read "decide now" on 2,600 to 110,238 rows. They are now counted in what the
stopping rule means: distinct onset and major-escalation episodes (`escalation_events`) whose
first month is in the test period (from 2024-01) and which a forecast row sees with its level
month covered by the signal. On the canonical DB of 15 Dec 2026:

| signal | onsets | major escalations |
|---|---|---|
| ACLED event features | 4 | 9 |
| neighbour violence | 2 | 9 |
| drought and food stress | 4 | 9 |
| conflictforecast.org history | 4 | 9 |
| calendar triggers | 4 | 9 |
| CrisisWatch history | 2 | 6 |

Every stopping rule asks for 10 episodes of each event, so none of these signals can be judged
yet, which is what the results above already said in words. The neighbour and CrisisWatch counts
are lower because their coverage misses some of the countries where the episodes fell.

## Register decisions (14 Dec 2026)

The owner approved the stopping rules of the five escalation-signal entries above (ACLED event
features, neighbour violence, drought and food stress, conflictforecast.org history, CrisisWatch
history), counted in episodes. Each reads "wait": no signal has 10 episodes of each event in the
months it covers. The expected decision is no production use unless that count is reached; the
long-history split (#1075) may reopen it.

The clean retest of the ReliefWeb early sources ran on 15 Dec 2026 (backfill run 49504489167):
fetch coverage reached 100% of at-risk onset rows, and no source caught more onsets than the
pool (best: OCHA conflict reports in the level month, -9% recall, 90% interval -27% to +9%, 29
episodes). Every source was below the pool on escalation. `early_signal_onset_watch` reads
"decide now"; its rule says close the item.

Beside these, `rc_conditional_reference` was closed without promotion: -0.0007 RPS against
`ref_pool` on 151 pairs, no gain on break months (-0.0005, -0.0025 to +0.0018), and the RC flag
does not separate outcomes (14.4% upward moves after an upward flag against 13.0% expected).

The second run (49530173104, same day) read 838 country-months of MODIS,
about 5,000 requests, newest first, and then lost 15,836 more: FIRMS refused
the key 9,467 times for its transaction limit and 6,369 times with "Invalid
MAP_KEY.", which it also answers while a key is over its limit. The fetcher
kept asking, every refused request counted against the limit, and the
10-minute window never reset. It now keeps under 4,000 requests in any ten
minutes, waits out a refusal and asks the same month again, and stops the
run after three refusals in a row. No figure in this document changes: the
FIRMS history is not yet long enough to score.

The third run (49555989977) read 771 country-months and lost none, but FIRMS
refused the key seven times and the run spent 66 of its 120 minutes waiting.
The refusals came after about 740 five-day requests each, so FIRMS counts a
request as more than one transaction. The pacer now reads FIRMS's own
transaction count every 20 requests and waits while the key is within 600 of
its limit.
