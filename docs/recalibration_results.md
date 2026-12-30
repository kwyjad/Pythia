# Family recalibration, tested out of sample

Owner decision of 30 December 2026: recalibration runs in shadow, for every group, from the 13 January 2027
run. Data: the release database published on 17 December 2026. The factors were refitted with
`pythia.tools.family_recalibration` and match the stored December factors exactly on the full sample.

Each question counts once, from its forecast of record. The forecast tested is the equal average of the four
families on the January panel, corrected against uncorrected, so it is close to the published average and not
identical to it. RPS for the bucketed metrics, Brier for alerts; negative means the correction helped. Intervals
are 90%, from resampling countries. "Unseen countries" leaves out each country in turn; "later months" fits on
the months before the one scored.

| group (prompt versions none/none) | questions | question-months | unseen countries | 90% interval | later months |
|---|---|---|---|---|---|
| Flood, people affected | 16 | 26 | +0.0039 (+2.8%) | +0.0008 to +0.0076 | +0.0036 (+2.3%), 14 pairs |
| Food crisis, Phase 3+ | 28 | 41 | +0.0019 (+10.5%) | +0.0007 to +0.0030 | +0.0005 (+3.6%), 28 pairs |
| Drought alerts | 38 | 38 | +0.0054 (+2.5%) | -0.0115 to +0.0222 | one month only |
| Cyclone, people affected | 28 | 50 | -0.0052 (-7.8%) | -0.0097 to -0.0024 | +0.0004 (+0.6%), 36 pairs |
| Conflict displacement | 14 | 19 | -0.0052 (-6.9%) | -0.0112 to +0.0017 | cannot be tested |
| Flood alerts | 21 | 21 | -0.0071 (-34%) | -0.0124 to -0.0026 | one month only |
| Cyclone alerts | 12 | 12 | -0.0076 (-28%) | -0.0132 to -0.0031 | one month only |

What this says. Two groups got worse. The cyclone gain does not hold on later months. The gains on flood and
cyclone alerts come from November 2026 alone, a month with no alert in any of the 33 questions, where any rule
that lowers the odds looks good. The drought factors were fitted on November outcomes that were not final; since
December a drought month is graded 120 days after it ends.

Conflict deaths are left out of the table: the January prompt is new, so no factor fitted on the old one may be
applied to it.

The samples are small. They are enough to withhold the correction and too thin to say it can never work. The
shadow copies (`<model>__recal`) go on being scored under `family_recalibration` in the register.
