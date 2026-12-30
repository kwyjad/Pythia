# The minimum model share, and the panel without GPT Luna

Owner decisions of 29 December 2026 (prompt 14, Stage A). Data: the release database published on
17 December 2026. RPS, lower is better. Each question counts once, from its forecast of record; member
means are rebuilt from the stored member rows without the GPT Luna family; every reference is read as of
the forecast's own date. Differences are first minus second, with a 90% interval from resampling whole
questions 2,000 times. A break month is one whose count left the band of the last month known at forecast
time; the rest are quiet.

## What a 25% share costs

The weights are the ones the January fit would give on these outcomes, so "earned" is read with hindsight
and flatters itself slightly.

| published group | question-months (questions) | reference alone | earned weight | at least 25% | 25% minus earned |
|---|---|---|---|---|---|
| Conflict deaths, Track 1 | 197 (80) | 0.0441 | 0.0441 (weights 0, 0, 0) | 0.0462 | +0.0021 [+0.0008, +0.0033], 4.8% |
| Conflict deaths, Track 2 | 168 (71) | 0.0308 | 0.0298 (0.15, 0.20, 0.25) | 0.0300 | +0.0002 [-0.0003, +0.0006], 0.6% |
| Phase 3+, Track 1 | 41 (28) | 0.0178 | 0.0164 (0.35 throughout) | 0.0164 | 0: the minimum does not bind |

Weights are for month 1, month 2 and months 3 to 6. On Phase 3+ a flat 25%
would score 0.0166, against the reference -0.0011 [-0.0027, +0.0003].

By kind of month:

| group | months | reference alone | at least 25% | 25% minus reference |
|---|---|---|---|---|
| Conflict, Track 1 | 55 break | 0.1085 | 0.1103 | +0.0017 [-0.0021, +0.0053] |
| Conflict, Track 1 | 142 quiet | 0.0191 | 0.0214 | +0.0023 [+0.0010, +0.0035] |
| Conflict, Track 2 | 40 break | 0.0812 | 0.0748 | -0.0064 [-0.0133, +0.0005] |
| Conflict, Track 2 | 128 quiet | 0.0150 | 0.0160 | +0.0010 [-0.0007, +0.0027] |

Track 1 again, split by whether the outcome fell in the band the reference thought most likely:

| Conflict, Track 1 | question-months | reference alone | 25% minus reference |
|---|---|---|---|
| outcome outside the reference's most likely band | 49 | 0.1295 | -0.0044 [-0.0087, -0.0002] |
| outcome in it | 148 | 0.0158 | +0.0043 [+0.0034, +0.0052] |

What this says. On Track 1 conflict the share costs about 5% of the reference's error, clear of zero. The
owner accepted about 7%, measured on slightly different data (every run of a question, and a mean over
all stored members). Counting every run without Luna gives 240 question-months and +0.0012
[-0.0004, +0.0026], 2.6%.

Whether the models help "when things change" depends on what change means. Where the reference was
wrong about the band, the share helps. That split is chosen by the reference's own misses, so almost any
second opinion looks good on it. Split by the last known month, which a forecaster could have known, the
share neither helps nor hurts on break months beyond its interval. On Track 2 the share is nearly free. No
group loses 15% of its reference's RPS.

The share was chosen knowing this. `min_member_share_25_ace_t1`, `_ace_t2` and `_p3_t1` in the experiments
register report the live price from the 13 January 2027 run and propose no revert. The minimum never
touches the fit, the stored weights or a backfill (`pythia/member_share.py`).

## The fit without GPT Luna

Rebuilding the member mean over the present families, past runs included, leaves every conflict weight as
it was (Track 1: 0). On Phase 3+ the first group's fitted weight goes from 0.25 to 0.35. Event forecasts
made before 29 September 2026 stored only the pooled answer, so their fit still reads that answer, Luna
included, until enough newer months resolve.

## The cyclone switch, cancelled

`ensemble_anchored_bin_v1` passed the monthly rule on Track 1 cyclone events with a member weight of 0: it
would have published the reference alone. The owner cancelled the switch before its first run. The
published figure stays `ensemble_mean_v2`, watched against `__ext_tc_event_ref`
(`tc_event_mean_vs_reference_t1`: 40 pairs with at least 5 alert months; it informs, it triggers nothing).
