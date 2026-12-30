# Triage: what was measured

Counted on the public database of 17 December 2026 (eight full production
scans, windows August 2026 to January 2027). Descriptive counts, not a test.

## The placeholder shown as a score (30 December 2026)

A hazard with a regime-change flag skips triage, and its row stores a
placeholder of 0.0. The forecast prompts printed that placeholder as the
triage score.

| Answers read | Cite the zero as a low score |
|---|---|
| 1,720 yes/no answers over eight runs | 94 |
| 2,523 distribution answers | 0 |

The 94 answers sit unevenly: in the December run they touch 13 of the 41
questions concerned. Whether citing it made a forecast worse has not been
measured, and the answers that cite it are too few to say. The change
(`PYTHIA_TRIAGE_PLACEHOLDER_LABEL`) stands as a correction of a false
statement, not as a gain in score. It has no held-out group.

## What the scans left out (30 December 2026)

`pythia/tools/triage_scorecard.py` on the same database: large outcomes in the
settled months after the scans for the windows August to November 2026. A
lasting crisis counts once in every scan, so read the countries column first.

| Measure | Large outcomes | Countries | Asked | Missed | Named by the rules alone |
|---|---|---|---|---|---|
| 100+ conflict deaths in a month | 91 | 24 | 84 | 7 | 91 |
| 50,000+ newly displaced by conflict | 9 | 3 | 9 | 0 | 8 |
| Orange or red flood alert | 7 | 3 | 6 | 1 | 5 |
| Orange or red cyclone alert | 9 | 3 | 6 | 3 | 9 |
| 1,000,000+ in Phase 3+ | 87 | 30 | 41 | 46 | 85 |

**These figures flatter the rules.** Their limits were chosen after looking at
these scans, and the last column uses today's revised figures. Three of the
five measures rest on three countries. What they do show is where the gap was:
46 of the 53 questions about food and conflict deaths that were missed are
about food. People affected by floods and cyclones are not in the table,
because the public database does not carry the outcomes machine's figures; the
monthly bundle reads them.

In the December 2026 scan the rules would have added 17 food questions, 2 for
conflict, 12 for floods and 9 for cyclones.

## The flood and cyclone wording

Not run yet. It runs in shadow in the February 2027 scan
(`triage_window_wording` in `docs/experiments_register.yml`).
