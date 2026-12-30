---
paths:
  - "resolver/ingestion/idmc*.py"
  - "resolver/ingestion/idmc/**"
  - "resolver/connectors/idmc.py"
  - "resolver/transform/adapters/idmc.py"
  - "resolver/ingestion/conflict_displacement_extract.py"
  - "resolver/ingestion/dtm_conflict.py"
  - "resolver/tools/load_and_derive.py"
  - "pythia/tools/ace_pa_eligibility.py"
  - "pythia/tools/scoring_class.py"
  - "pythia/tools/base_rate_spd.py"
  - "pythia/tools/compute_resolutions.py"
  - "scripts/create_questions_from_triage.py"
  - "forecaster/history_loaders.py"
  - "tools/probe_idmc_conflict.py"
  - "tools/probe_dtm_conflict.py"
---

# ACE/PA: conflict displacement

Governs the displacement ladder, who is asked, and how a silent month reads. The stories behind these rules are in `docs/failure_modes/`.

- ACE/PA is asked only where the conflict displacement LADDER reports regularly, by the resolver's own `conflict_regular_reporter` over `conflict_ladder_months`, never a second rule; a missing, stale or empty ladder falls back to the previous production run's list and says so, and no reader may read a missing ACE/PA question as no displacement risk. Question creation never reconstructs the run it is creating from its triage (`backfill_run_questions(exclude=...)`): the run has no links yet, and the reconstruction links the questions the run decided not to ask.
- A DTM lower bound resolves a month and never makes a country regular: the regular-reporter rule counts IDMC and extracted months only (`base_rate_spd.conflict_regular_months`, `CONFLICT_REGULAR_RUNGS`). A country regular only once the extracted figures are counted is scored as `ace_pa_ladder`, left out of every learning and skill reader until `PYTHIA_ACE_PA_LADDER_MIN_RESOLVED` (6) such horizon-months have resolved (`scoring_class.scored_only_sql`, `excluded_classes`), and the rung that admitted each country is stored on `ace_pa_eligibility.admission_rung_json`.
- ACE/PA resolves on ONE ladder (`base_rate_spd.resolve_conflict_month_detail`): IDMC settled, then an extracted OCHA/UN new-displacement figure, then the DTM stock increase as a LOWER BOUND; the first populated rung wins and a lower rung an order of magnitude away flags, never substitutes; a zero comes only from the IDMC regular-reporter bracket rule; and the anchor, the references, the prompt block, the scoring class and eligibility read the same ladder as the resolver.
- A figure about another month is routed to that month, never rejected: 279 extracted conflict displacement figures were thrown away for describing the month beside the cell that read them. Routing runs over a country's cells at once, a figure read twice counts once, and it is never read before its document existed.
- A source that decides eligibility must be read for every candidate, or it can only confirm what was already chosen: conflict extraction read only countries with an ACE question while ACE/PA eligibility rests on what it finds, and 71 of 120 listed countries were never assessed.
- A source that reports several causes is split by cause BEFORE anything sums it, and the series a question resolves on carries only the cause the question names: IDMC summed every Internal Displacement Update per country-month and stamped the sum `IDU`, so China's 7.3 million typhoon evacuees were the conflict displacement history in every ACE/PA prompt, and no ACE/PA question resolved because the resolver looked for `ACE`. A staging file that states no cause is refused, never read as the cause asked for.
- A monthly FLOW is never differenced: `_derive_deltas` treated every `facts_resolved` series as a stock, so IDMC's new displacements became "this month minus last month" and the 1 Oct 2026 Afghanistan prompt read -1,791 new displacements. A `series_semantics = 'new'` row keeps its own value, a negative flow is dropped and counted rather than printed, and a percentage is never taken off a base of zero or less.
- A history block counts the window it shows and names its newest observation with its age: "36 of 36 (100% coverage) ... Data quality: high" was the 36 newest rows wherever they fell, above six empty months. A full record that stopped months ago is not high quality, and a forecast (Most Likely projection) is shown apart from the observations the question resolves on.
- A missing month is a zero only where the source's silence can mean zero: settled (IDMC conflict displacement: 90 days after month end, measured from the feed's own `created_at`), for a country the source reports regularly (8 of the 12 months before), and bracketed by a LATER report from that country. A trailing month is unknown and is looked at again every run; "some country was reported that month" says nothing about another country for a source that reports late and irregularly. On the 5 October 2026 release 60 of 64 ACE/PA zero-defaults were trailing.
- A source's figures enter a sum only where the source recommends them for totals: IDMC files triangulation records beside its recommended figure, and summing both gave PSE 2023-10 54,037,759 people. A record spanning more than a month is held out (never apportioned, never put whole in its start month), a country-month above the population is held out and named, and a held-out month is unknown, never quiet.
- A resolution a later rule cannot support is DELETED on the next run, with every score built on it; and a correction that would push half or more of a factor set to its clip limit is never applied (it runs in shadow), because a learned table fitted on false outcomes outlives the outcomes unless something removes it.
- A question whose resolved months are a selected sample is forecast and resolved but never marked: an ACE/PA resolution row carries `scoring_class`, decided at resolution time (`scored` for a regular IDMC reporter, `ace_pa_ladder` for a country regular only once extracted figures count, `indicative` otherwise), and every reader that learns from or reports skill filters through `pythia.tools.scoring_class.scored_only_clause`, which joins `resolutions` rather than copying the class onto score rows, so no table keyed by (question, horizon) can drift from its resolution.

## See also

- A lower bound is scored as a lower bound: `scoring.md`.
