# Before the 13 December 2026 run: results (4 December 2026)

Measured on the canonical database of 4 December 2026 (artifact of Compute
Calibration run 47351757158, which ran on the merge of #1057). RPS is the score
stored as `crps`; negative differences favour the first-named forecast.
Intervals are 90% and resample questions.

## Part A: the v2 that will be published, scored

The backfill that justified publishing `ensemble_anchored_v2` /
`track2_anchored_v2` used four size bands; production now uses three
(`REFERENCE_POOL_V2_SIZE_BANDS`). Both rebuilt on the same database
(`python -m pythia.tools.anchored_pool report`), same pairs: the forecast of
record of each resolved ACE/FATALITIES question.

| Track | pairs (questions, breaks) | bands | v2 | old primary | v2 minus old primary, all | breaks only | v2 minus its own pool |
|---|---|---|---|---|---|---|---|
| 1 | 117 (62, 30) | three | 0.0446 | 0.0744 | −0.0298 [−0.0357, −0.0244] | −0.0206 [−0.0342, −0.0068] | +0.0032 [+0.0020, +0.0044] |
| 1 | 117 (62, 30) | four | 0.0437 | 0.0744 | −0.0307 [−0.0365, −0.0253] | −0.0248 [−0.0387, −0.0094] | +0.0030 [+0.0017, +0.0044] |
| 2 | 97 (49, 23) | three | 0.0280 | 0.0486 | −0.0206 [−0.0284, −0.0129] | −0.0096 [−0.0297, +0.0097] | −0.0008 [−0.0033, +0.0014] |
| 2 | 97 (49, 23) | four | 0.0286 | 0.0486 | −0.0200 [−0.0280, −0.0121] | −0.0112 [−0.0327, +0.0092] | −0.0013 [−0.0040, +0.0010] |

The old primary is `ensemble_bayesmc_v2` on Track 1 and `track2_flash` on
Track 2. The pool alone (`ref_pool_v2` three bands) scores 0.0414 and 0.0288.

**Rule outcome.** The three-band v2 beats the old primary on both tracks with
the interval clear of zero (all months), so the switch stays. Recorded under
`anchored_pool_v2_t1` and `_t2` in the register.

**Every scored pair carries the default weight 0.25.** The runs whose weights
were fitted from earlier outcomes (13 November) have no resolved months yet.
The backfill's training now admits partial-input forecasts as the live fit
does; before, it left them out and could never have fitted a weight. As a
hindsight check only (weights fitted on these same outcomes), the pairs scored
at the weights the 13 December run will use:

| Track | weights (months 1 / 2 / 3-6) | minus old primary, all | breaks | minus own pool, all |
|---|---|---|---|---|
| 1 | 0.05 / 0.10 / 0.10 | −0.0323 [−0.0389, −0.0260] | −0.0222 [−0.0383, −0.0051] | +0.0007 [+0.0003, +0.0010] |
| 2 | 0.20 / 0.20 / 0.20 | −0.0207 [−0.0290, −0.0126] | −0.0084 [−0.0297, +0.0115] | −0.0010 [−0.0031, +0.0009] |

### Refitted weights on the three-band pool

| Track | group | stored w (three bands) | best w | questions | four bands, stored |
|---|---|---|---|---|---|
| 1 | 1 | 0.05 | 0.00 | 62 | 0.05 |
| 1 | 2 | 0.10 | 0.00 | 39 | 0.10 |
| 1 | 3-6 | 0.10 (inherited) | 0.00 | 16 | 0.10 |
| 2 | 1 | 0.20 | 0.20 | 49 | 0.25 |
| 2 | 2 | 0.20 | 0.15 | 32 | 0.20 |
| 2 | 3-6 | 0.20 (inherited) | 0.25 | 16 | 0.20 |

The canonical database already holds the three-band weights: the calibration
run after #1057 fitted them.

## Part B: "unusual" within each hazard

The Interpreter had two run-wide cuts that could move one hazard's tags or
lines when another hazard's forecasts changed:

| Cut | Before | Now |
|---|---|---|
| "Unusual" (`gating.gate_rows`) | 80th percentile of every forecast in the run | 80th percentile within each (hazard, metric); a group under 5 uses its hazard's forecasts of every metric |
| Watchlist cap (`packs._watchlist`) | 10 lines over the run, largest movement first | 4 lines per hazard, largest movement first within each |

Found and left alone: the report's five-entry cap and the worsening list's
order by movement still compare hazards, and compare a movement in deaths with
one in people; the attention-index ranks (`rank_deviation` and the others)
order records for the token budget and gate nothing.

Rebuilt the 13 November pack (run `fc_1794543371`, the anchored rows standing
in for live ones, as #1057 did) under the old and the new rule. Cuts under the
new rule: ACE/FATALITIES 0.0637, ACE/PA 0.0795, DR/EVENT_OCCURRENCE 0.0362,
DR/PHASE3PLUS_IN_NEED 0.0575, FL/EVENT_OCCURRENCE 0.1239, FL/PA 0.1537,
TC/EVENT_OCCURRENCE 0.0076, TC/PA 0.0720; the run-wide cut was 0.0871.

21 tags move. Gates: worsening 9 to 13, watchlist 17 to 11, heavy burden 71 to 67.

| Question | before | after |
|---|---|---|
| AFG, BDI, IRN, UGA flood PA; ETH, IRN, ISR, RWA, SOM, SYR flood events | unusual, small scale | none |
| KEN flood PA | larger than usual | none |
| CMR, PHL drought events | heavy burden | larger than usual |
| TCD drought Phase 3+ | heavy burden | larger than usual (enters the report, third worsening entry) |
| COL drought events | none | unusual, small scale |
| IRN conflict deaths | heavy burden | larger than usual |
| MLI, PSE conflict displacement | none | unusual, small scale |
| YEM conflict deaths | larger than usual, in the report | larger than usual, not in the report |
| SLB cyclone PA | none | larger than usual |
| THA cyclone events | none | unusual, small scale |

The report's five entries become Pakistan, Sudan and Chad drought (worsening)
and Afghanistan and Syria drought (heavy burden). Yemen keeps its "larger than
usual" tag and leaves the report because Chad's movement, in people,
outranks Yemen's, in deaths, under the shared five-entry cap.

Under the new rule, building the same pack with the conflict override off and
on changes seven conflict tags and no other hazard's.

## Part C

Routing: under `baseline_uncertainty` the run now logs and writes the Track 1
target, the actual count and the countries that kept their flag track
(`diagnostics/ace_routing__<hs_run>.json`). Production routing is still `rc`.

CrisisWatch: the 4 December deep walk recovered 2021-12, 2022-01 and 2022-02,
was refused at 2022-03 after 11 downloads, and then counted an attempt for all
43 editions it never reached. The database held 17 of the 60 editions in the
window (2021-12 to 2026-11). Walks are now polite and resumable, attempts count
only for editions walked to the end, and `crisiswatch_history_backfill.yml`
runs weekly (Wednesdays 09:23 UTC, never on the 10th to the 14th) until nothing
in the window is still askable, then disables itself.
