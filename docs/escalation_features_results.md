# Escalation feature groups: one verdict each (15 December 2026)

Six groups of stored escalation signals were scored once more on the canonical database.
Each was scored as an alert for conflict onset and major escalation (definitions in
`docs/escalation_signals.md`, Part A) and beside the reference pool's own probability. The
evidence is two fresh runs of `escalation_signals.yml` on 15 Dec 2026, at commit `bc77c94`,
both on the canonical DB:

* **present**: run [49544798037](https://github.com/kwyjad/pythia/actions/runs/49544798037),
  ACLED deaths from 2018, train to 2021-09, validate to 2023-09, test from 2023-12 (events from
  2024-01).
* **long**: run [49544802950](https://github.com/kwyjad/pythia/actions/runs/49544802950),
  `history=extended split=long`, the event features' months before 2018 added, train to 2015-09,
  validate 2015-10 to 2019-09, test from 2019-12 (events from 2020-01).

Episodes over all forecast months: present 16 onsets and 21 major escalations (2019-2026), of
which 4 and 9 fall in the test period; long 65 and 59 (1998-2026), of which 14 and 19 fall in the
test period. The reference pool catches 64% of onsets and 76% of escalations at 15 alerts a month
on the present split, and 72% and 90% on the long split. Its mean lead is 2.2 and 1.1 months
(present) and 2.6 and 1.6 months (long).

## How to read the columns

* **episodes**: the scorer's count of episodes in the months the signal covers. Recall is
  measured on these.
* **recall**: the signal's recall at 15 alerts a month minus the pool's, for the signal in the
  group with the largest gain. The bracket is the 90% interval from resampling countries. "down
  k of n" is how many of the group's signals catch fewer episodes than the pool with the interval
  below zero, and "up" is how many catch more.
* **added**: the Brier skill the signal adds beside the pool. The pool and the signal together
  are fitted against the pool alone on the same training rows, then scored on the test period.
  The bracket is the 90% interval of the Brier difference, so an interval entirely below zero
  favours the signal. The figure shown is the group's largest. "favour" and "against" count the
  group's signals whose interval lies wholly below or wholly above zero.
* **lead**: the range across the group's signals of the mean months from the first alert to the
  event's first month, for caught episodes.

## Results

| group | event | split | signals | episodes | months | recall vs pool (best) | added beside pool (largest) | lead |
|---|---|---|---|---|---|---|---|---|
| ACLED event features | onset | present | 45 | 16 | 92 | events_violent_d1 +11% [-9%, +30%]; up 0, down 18 | events_sd_d3 +0.055 [-0.00049, +0.00016]; favour 8, against 10 | 1.0-3.0 |
| | | long | 45 | 62-65 | 322-344 | events_violent_d1 +9% [-0%, +18%]; up 0, down 4 | actors_violent +0.005 [-0.00004, -0.00000]; favour 2, against 13 | 2.2-2.9 |
| | escalation | present | 45 | 21 | 92 | actors_violent_d1 +3% [-20%, +27%]; up 0, down 14 | events_erv_d3 +0.010 [-0.00056, +0.00027]; favour 0, against 5 | 0.4-2.0 |
| | | long | 45 | 55-59 | 328-344 | events_erv_d1 -2% [-10%, +9%]; up 0, down 19 | events_erv +0.204 [-0.00607, -0.00116]; favour 16, against 10 | 1.4-1.8 |
| Neighbours | onset | present | 9 | 16 | 92 | border_events -14% [-37%, +12%]; up 0, down 5 | actors_new_max +0.002 [-0.00001, +0.00000]; favour 2, against 0 | 2.0-3.0 |
| | | long | 9 | 63-65 | 331-344 | border_deaths +2% [-9%, +14%]; up 0, down 0 | border_events +0.003 [-0.00003, -0.00000]; favour 1, against 2 | 2.7-2.8 |
| | escalation | present | 9 | 21 | 92 | events_6m -17% [-34%, +2%]; up 0, down 5 | border_deaths +0.012 [-0.00052, +0.00001]; favour 0, against 0 | 0.5-1.9 |
| | | long | 9 | 56-59 | 331-344 | events_6m -10% [-17%, -2%]; up 0, down 9 | deaths_sum +0.107 [-0.00336, -0.00067]; favour 6, against 1 | 1.6-1.8 |
| Stress (drought, food) | onset | present | 5 | 13-16 | 71-92 | wfp_market_alert_3m -32% [-53%, -11%]; up 0, down 5 | wfp_market_alert_3m -0.000 [-0.00000, +0.00000]; favour 0, against 1 | 3.0 |
| | | long | 5 | 13-17 | 71-102 | the same signals, no earlier history; up 0, down 5 | not fitted (no training rows before 2015) | 3.0 |
| | escalation | present | 5 | 17-21 | 71-92 | wfp_market_alert_3m -4% [-18%, +11%]; up 0, down 2 | fews_projected_deterioration +0.002 [-0.00008, +0.00001]; favour 1, against 2 | 0.3-2.0 |
| | | long | 5 | 17-22 | 71-102 | as present; up 0, down 2 | not fitted | 0.3-2.0 |
| conflictforecast.org history | onset | present | 6 | 16 | 92 | risk_12m_change +5% [-26%, +35%]; up 0, down 0 | risk_12m +0.000 [-0.00002, +0.00001]; favour 0, against 3 | 1.8-2.6 |
| | | long | 6 | 39 | 197-198 | risk_12m_change +4% [-16%, +26%]; up 0, down 0 | intensity_3m +0.006 [-0.00007, +0.00000]; favour 0, against 1 | 1.9-2.5 |
| | escalation | present | 6 | 21 | 92 | intensity_3m_change +0% [-14%, +16%]; up 0, down 4 | intensity_3m_change +0.011 [-0.00054, +0.00010]; favour 0, against 1 | 0.7-2.0 |
| | | long | 6 | 39 | 197-198 | intensity_3m_change -3% [-11%, +10%]; up 0, down 4 | intensity_3m_change +0.026 [-0.00122, +0.00042]; favour 2, against 3 | 1.3-1.8 |
| CrisisWatch history | onset | both | 10 | 4-5 | 24-26 | not judged (under 10 episodes) | not fitted | 2.0-3.0 |
| | escalation | both | 10 | 7-8 | 24-26 | not judged (under 10 episodes) | not fitted | -1.0-2.0 |
| ReliefWeb early signals | onset | present | 6 | 16 | 92 | rw_ocha_conflict_level -34% [-52%, -17%]; up 0, down 6 | rw_ocha_conflict_14d +0.002 [-0.00001, +0.00000]; favour 0, against 4 | 2.0 |
| | | long | 6 | 20-26 | 127-128 | rw_ocha_conflict_level -20% [-39%, +1%]; up 0, down 5 | not fitted (no training rows before 2015) | 2.0-2.7 |
| | escalation | present | 6 | 21 | 92 | rw_ocha_conflict_14d -12% [-32%, +8%]; up 0, down 2 | rw_ocha_conflict_14d +0.003 [-0.00009, +0.00000]; favour 1, against 1 | 0.5-1.7 |
| | | long | 6 | 26 | 127-128 | rw_ocha_conflict_14d -13% [-32%, +8%]; up 0, down 4 | not fitted | 0.7-1.7 |

The clean ReliefWeb test, run in the same workflow (`early_signals_clean.md`), gives the same
answer on every country ACLED can cover. Fetch coverage is 100% of at-risk onset rows, and the
best onset source is OCHA conflict reports in the level month, any report: -9% recall [-27%,
+9%] on 29 episodes. Every escalation source is below the pool.

## Number of tests, and why most "favour" results are noise

The six groups hold 81 signals (CrisisWatch counts its arrow and alert signal, the eight coded precursors and their
count). Each was scored on two events and two splits, which gives **324 signal-event tests**
on the six groups. Each run also scored the reference-pool measures, the regime-change flag,
VIEWS, the calendar triggers and a combined event, so the scorer wrote 618 rows a run. The added
skill could be fitted in 142 of the 162 tests on the present split and in 120 on the long split.
On the present split 12 intervals favour the signal and 27 are against it. On the long split the
counts are 27 and 30. A 90% interval leaves about one test in twenty wholly on the favourable side
by chance alone, so about 7 on the present split and 6 on the long split. The present split
holds no more favourable results than that. On the long split the excess sits in two cells:
ACLED features and neighbour violence, on escalation. In both cells no signal catches more
escalations than the pool.

**The ACLED backtest is optimistic.** ACLED revises its events and keeps no vintages, so every
month is read as ACLED states it today, not as it stood on the forecast date. The same holds for
the neighbour features (built from ACLED events), for conflictforecast.org's history (the first
import's older periods are the file's own statement of its past), and for the FEWS NET
projection in the stress group, whose issue date is assumed.

## The candidate rule, and the reading used

A group is a **candidate** only if some signal in it has 10 or more episodes of an event and an
added-skill interval entirely in its favour on both splits. The added skill is measured on the
test period. The approved stopping rule (14 Dec 2026, `measure.kind: episodes`) counts episodes
in the test period, so the rule is read the same way here. On the present split the test period
holds 4 onsets and 9 major escalations, so **no signal reaches 10 on both splits and no group is a
candidate.**

The looser reading counts the scorer's episodes over all the months a signal covers (16 onsets
on the present split, 65 on the long). Under it one signal passes: ACLED's count of armed actors
in violent events (`acled:actors_violent`) on onset. Its added skill is +0.015 on the present
split (Brier difference [-0.00006, -0.000004], 9 test event rows) and +0.005 on the long split
([-0.00004, -0.000001], 35 test event rows). Its recall is no better than the pool's: +3%
[-19%, +24%] and +5% [-4%, +15%]. Both intervals end a hair below zero. That is one cell out of
324, and the escalation pattern for the same signal reverses between splits. On the long split
it adds +0.162 with the interval clear of zero; on the present split its recall is 38 points
below the pool's. This note does not call it a candidate.

## Verdicts

| group | verdict | why |
|---|---|---|
| ACLED event features | **keep as watch, no use** | No feature catches more episodes than the pool on either split (19 of 45 catch fewer escalations on the long split). On the long split 16 of 45 add skill beside the pool on escalation, and 10 make it worse. On the present split none adds on escalation and 5 make it worse. The present test period has too few episodes to settle it. |
| Neighbour violence | **keep as watch, no use** | All 9 catch fewer escalations than the pool on the long split. Beside the pool, 6 add skill on escalation on the long split (neighbours' deaths summed +0.107), and none does on the present split. |
| Stress (drought and food) | **drop** | Every signal catches fewer onsets than the pool on both splits (the WFP market alert -32%). The group has no history before 2018, so the long split adds no test. One tiny favourable result in 10 is what chance gives. |
| conflictforecast.org history | **drop** | No change in recall on either event or split. Beside the pool: 0 favourable on the present split, 2 favourable and 3 against on escalation on the long split. The history is also optimistic (backfilled). |
| CrisisWatch history | **keep as watch, no use** | Not testable: only 24 to 26 editions are held (2022-01 onwards, 4 to 5 onsets and 7 to 8 escalations in those months). The five-year history needs the owner's local run (`bash scripts/refresh_crisiswatch_local.sh history 2021-12:2026-10`). |
| ReliefWeb early signals | **drop** | Every source catches fewer onsets than the pool on the present split (all 6 below with the interval below zero), and the clean test agrees. Nothing is added beside the pool on the long split. The history is complete (100% fetch coverage). |
| FIRMS fire anomaly | not judged | The fire history is not complete: the backfill after the 5-day fix (run 49530173104) was still running when these runs read the DB, and no `early:firms_*` signal is in either run. |

None of these verdicts changes production. Nothing in this list reached a prompt, a route or a
published forecast before, and nothing does now. A "drop" closes the register entry. A "keep as
watch, no use" keeps the entry running under its approved stopping rule, and only the owner can
reopen a use. No group is a candidate, so no shadow entry is proposed.

## Re-running

Dispatch `escalation_signals.yml` twice, once with defaults and once with `history=extended
split=long`, never on the 10th to the 14th. Read `escalation_signal_scores.csv` from each
`escalation-signals` artifact. The grouping used here reads signal prefixes: `acled:`, `nbr:`,
`stress:`, `cfh:`, `crisiswatch` and `cw:`, `early:rw_*`, and `early:firms*`.
