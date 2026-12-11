# Paste-ready addition to the monthly performance report template

The template lives in Google Drive at
`Fred_archive/Performance_Reports/template/monthly_performance_report_template.md`
(version 1.5 on 2026-12-11). Claude Code cannot edit it. Paste the four blocks
below into it by hand, where each heading says, then change the version line
at the top of the template to:

    Template version: 1.6 (2026-12-11). See the change log at the end.

The blocks read `worst_miss_checks` in `monthly_report_inputs.json`, written
by `scripts/ai_bundle/worst_miss_checks.py` from the 11 January 2027 scoring
round onward. Before that round the section is absent; write "not in the
bundle".

---

## Block 1. Part A, after rule A4.12 (new rule A4.13)

13\. **Every worst miss gets a suggested cause, confirmed by you.** `monthly_report_inputs.json` → `worst_miss_checks` runs mechanical checks on each worst candidate in `case_candidates` and gives `flags` (code, evidence, class) and a `suggested_class`: `pipeline`, `data_input`, `resolution`, `judgement`, or `reasoning_unflagged` when nothing fired. The suggestion is not a finding.
 - Open the case study (`case_studies_new/<question_id>.json`) before confirming a class. Record your own reading as the confirmed class, and say why in one line when it differs from the suggestion.
 - Confirm `reasoning_unflagged` only after reading the members' reasoning traces.
 - A `scale_jump` flag is a possible unit, scale or source mismatch, not proof of one.
 - Every confirmed `pipeline` or `resolution` cause becomes a numbered row in Section 11.2. A confirmed `resolution` cause also goes to Section 9.
 - Quote the flags' evidence strings; do not recompute their figures (rule A4.1).
 - Map the confirmed class to rule A4.8 in the case study: `pipeline` and `data_input` are input errors, `resolution` is a resolution error, `judgement` and `reasoning_unflagged` are forecast, start or signal errors.

## Block 2. Part B, Section 1 (Summary), add to the guidance in italics

*If `worst_miss_checks.missed.n_questions_missed` is above zero, say how many questions the scored runs asked without a primary forecast on every horizon, by hazard and track. Say how many worst misses were confirmed as pipeline or resolution causes.*

## Block 3. Part B, new subsection at the start of Section 8 (before the case study blocks)

### 8.0 Worst misses: cause

*Source: `monthly_report_inputs.json` → `worst_miss_checks` (rule A4.13). One table per score family, every worst candidate, in the order the file gives. Confirm each class against the case study before filling the confirmed column.*

**SPD questions (RPS)**

| Question | Horizon | Score minus climatology | Suggested class | Confirmed class | Evidence (one line) |
|---|---|---|---|---|---|
| {{...}} | | | | | |

**Binary questions (Brier)**

| Question | Horizon | Score minus climatology | Suggested class | Confirmed class | Evidence (one line) |
|---|---|---|---|---|---|
| {{...}} | | | | | |

**Questions asked without a full forecast**

*Source: `worst_miss_checks.missed`. Write "None" when `n_questions_missed` is zero.*

| Hazard | Metric | Track | Questions asked | Questions missed | Horizon-months missed |
|---|---|---|---|---|---|
| {{...}} | | | | | |

{{WORST_MISS_NOTES}}
*Two or three sentences: how many worst misses trace to the pipeline or the resolution rather than to judgement, and which single fault, if fixed, would have removed the most of them.*

## Block 4. Change log, add above 1.5

1.6 (2026-12-11):
- New rule A4.13 and Section 8.0: each worst miss carries a suggested cause from `worst_miss_checks` (pipeline, data input, resolution, judgement, or unflagged), which the analyst confirms against the case study; confirmed pipeline and resolution causes become actions in Section 11.2.
- Section 1 quotes the `missed` counts (questions asked without a primary forecast on every horizon) when they are not zero.
