# Conflict forecasting batch 2: results (30 November 2026)

Statistics on stored data. Nothing here changes a published forecast or a
production prompt. Everything was measured on the published database of
27 November 2026 (`pythia-data-latest`, 294 MB). RPS is the score stored as
`crps`; negative differences favour the new reference. Intervals are 90%.

Reference scores for ACE/FATALITIES before this batch (November round, Track 1):
reference pool 0.0441, persistence 0.0477, level-volatility 0.0519,
climatology 0.0558, Fred 0.0744.

## Summary table

| Part | New reference or shadow | Backtest RPS (all horizons) | Paired against the reference pool | Verdict |
|---|---|---|---|---|
| A | `__ext_count_bootstrap` | 0.0328 | +0.0065 [+0.0054, +0.0074] | worse |
| A | `__ext_count_bootstrap_banded` | 0.0289 | +0.0026 [+0.0021, +0.0031] | worse alone |
| A | `__ext_ref_pool_v2` (0.75 x 12-month shares + 0.25 x banded bootstrap) | 0.0261 (pool 0.0264) | −0.0003 [−0.0005, −0.0002] | helps |
| A | the same, countries with conflict now | 0.0523 (pool 0.0534) | −0.0011 [−0.0014, −0.0008] | helps |
| B | `__ext_nowcast_pool` | no backtest possible | none yet | the data cannot yet say |
| C | `__ext_rc_conditional` | 111 production questions | −0.0003 [−0.0006, +0.0001] (h1) | no difference |
| D | `<model>__recal_rel` (relative classes) | leave-one-month-out 0.0630 | uncorrected 0.0764 | helps (shadow) |
| D | sharpening exponent | 0.0759 | uncorrected 0.0764 | no real gain |
| D | existing per-bucket fit | 0.0721 | uncorrected 0.0764 | helps less |
| E | `signal_hit_rates` | 13 editions | see below | too few editions |
| F | `outside_forecast_hit_rates` | 4 to 5 vintages | see below | no signal separates |

## Part A: count-based references

Backtest at production timing: forecasts on the 13th of each month from
2021-03 to 2026-04 for the six months after, 14,141 country-forecasts over
233 countries, intervals from 2,000 country resamples
(`python -m pythia.tools.conflict_backtest`; workflow
`backtest_conflict_references.yml`).

Per horizon, all countries (RPS; difference from the reference pool):

| candidate | h1 | h2 | h3 | h4 | h5 | h6 |
|---|---|---|---|---|---|---|
| reference pool | 0.0249 | 0.0256 | 0.0262 | 0.0267 | 0.0272 | 0.0278 |
| ref_pool_v2 | −0.0003 | −0.0003 | −0.0004 | −0.0003 | −0.0004 | −0.0004 |
| count bootstrap | +0.0060 | | | | | +0.0067 |
| banded bootstrap | +0.0020 | | | | | +0.0032 |

Every ref_pool_v2 interval is clear of zero. On countries the pool puts under
half its month-1 mass on zero deaths (27,780 forecast-horizons), the gain is
−0.0009 to −0.0014 per horizon, about 2%.

On the 111 resolved production ACE/FATALITIES questions (scored
retroactively at each question's forecast date): ref_pool_v2 minus the pool
−0.0031 [−0.0045, −0.0018] over all horizons; Track 1 0.0407 against 0.0441,
Track 2 0.0299 against 0.0329. The backtest window overlaps those outcomes, so
the live count in the register starts with windows from 2027-01.

The count bootstraps alone are worse than the pool: moving the count is
right, but on its own it is too sharp. Pooled with the 12-month shares it is
better than the pool with level-transition. `ensemble_anchored_v1` is not
changed; the register proposes `ensemble_anchored_v2` on ref_pool_v2.

## Part B: nowcast of the month in progress

The database holds ACLED as monthly totals only. It holds no event dates and
no ACLED `timestamp`, so what was known on a past date cannot be rebuilt and
no backtest is possible. ACLED's `timestamp` is the time an event was last
edited, not first uploaded, so pulling it would rebuild past knowledge only
approximately. From the Resolver Update of 11 December 2026 every run stores
the partial month as a dated snapshot (`acled_partial_month_snapshots`) and
deaths per event day (`acled_daily_fatalities`). The completeness of the
covered days is assumed at 0.85 until 30 country-months have a measured
ratio. The first scored pairs are the January 2027 windows. The register
asks for the months whose count later rose a bucket to be reported apart.

## Part C: the regime-change flag as a number

214 samples, 111 questions (production flags). The RC shadow table
(`hs_rc_shadow`) is not in the release copy, so the shadow side starts with
the canonical database.

| flag | samples | moved up | expected without the flag | difference (90%) |
|---|---|---|---|---|
| up, level 1 or above, months 1 to 3 | 97 (53 questions) | 14.4% | 13.0% | +1.5 points [−3.4, +8.3] |
| no flag, months 1 to 3 | 97 | 8.2% | 10.1% | −1.9 points [−5.4, +3.9] |
| up, level 1, month 2 | 22 | 27.3% | 13.8% | +13.5 [+1.0, +30.9] |
| up, level 2, month 1 | 13 | 0% | 12.8% | −12.8 [−12.8, +4.5] |

The flag does not separate outcomes. One cell (level 1, month 2, 22
questions) clears zero, and with eighteen cells tested that is what chance
gives. The shrunk tilt is close to one everywhere, so `__ext_rc_conditional`
scores almost exactly as the pool.

## Part D: recalibration around the anchor

Leave-one-target-month-out RPS on the member forecasts of resolved questions
(all from before the prior-anchor prompt; the versioned groups have no
resolved months yet):

| family | questions | uncorrected | per-bucket | relative | sharpen |
|---|---|---|---|---|---|
| claude | 62 | 0.0678 | 0.0635 | 0.0590 | 0.0667 |
| gemini_flash | 58 | 0.0755 | 0.0711 | 0.0614 | 0.0751 |
| gemini_pro | 62 | 0.0739 | 0.0714 | 0.0618 | 0.0740 |
| gpt | 62 | 0.0616 | 0.0596 | 0.0541 | 0.0609 |
| gpt_mini | 62 | 0.1030 | 0.0862 | 0.0748 | 0.1028 |
| pooled | | 0.0764 | 0.0721 | 0.0630 | 0.0759 |

Every family's relative factors read the same way: more mass on the anchor's
modal bucket (factor 1.37 to 1.82), less two or more buckets either side
(0.50 to 0.74). Members spread their mass too far from the anchor. The
shadow rows use these factors on the prior-anchor forecasts until those
forecasts have resolved months of their own; the row says so.

## Part E: CrisisWatch tags

The database holds 13 editions (2025-09 to 2026-10, May 2026 missing), 2,821
country-months. Selected rows (share moving up a bucket, tagged against
untagged in the same band):

| tag | band | months ahead | n | up | untagged | difference (90%) |
|---|---|---|---|---|---|---|
| deteriorated | 1 to 24 deaths | 1 | 34 | 32% | 15% | +17 [+5, +31] |
| deteriorated | 500 or more | 3 | 20 | 20% | 1% | +19 [+7, +36] |
| conflict risk | zero | 2 | 13 | 38% | 8% | +30 [+12, +53] |
| deteriorated | 25 to 499 | 2 | 42 | 14% | 10% | +5 [−3, +16] |

Month 1 is the month in progress when an edition is published. A few low-band
cells separate; most do not. The Wayback backfill now reaches five years
back (`PYTHIA_CRISISWATCH_BACKFILL_MONTHS` 60), within the walk's existing
budgets.

## Part F: outside forecasts in their own terms

Four VIEWS vintages (2026-06 to 2026-09) and five conflictforecast.org issues
(2026-07 to 2026-11). ACLED CAST is left out (one vintage, December 2025).

| source | signal | n | hit | unconditional | difference (90%) |
|---|---|---|---|---|---|
| VIEWS ratio | up | 38 | 13% | 10% | +3 [−4, +15] |
| VIEWS ratio | down | 32 | 13% | 11% | +2 [−5, +15] |
| CF risk change | up | 266 | 9% | 11% | −2 [−6, +2] |
| CF intensity change | up | 222 | 13% | 11% | +2 [−2, +7] |

No source's direction separates outcomes yet. `KEEP_VINTAGES_PER_SOURCE`
keeps nine vintages, so the backtest will never reach far back.
