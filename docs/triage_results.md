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
