---
paths:
  - "resolver/hazard_resolution/drought*.py"
  - "resolver/hazard_resolution/ipc.py"
  - "resolver/hazard_resolution/rulebook.yaml"
  - "resolver/ingestion/nmme.py"
  - "resolver/tools/ingest_nmme.py"
  - "scripts/ci/nmme_prob_crossing.py"
---

# The people-affected machine: drought

Governs IPC differences, drought indicators and zeros on absence. The stories behind these rules are in `docs/failure_modes/`.

- A delimited feed's delimiter is SNIFFED, never assumed. JRC's `hotspots_ts` is semicolon-delimited; read as comma-delimited it yields ONE column whose name is the whole header, every record fails to resolve to a country, and the indicator reports a changed upstream shape for a feed that had not changed.
- A threshold on a physical quantity is checked against how often each country CROSSES it over a year of real data before it ships, and a gate meant to read every climate the same way reads a RELATIVE measure: -1.0 mm/day of NMME precipitation was never crossed by 124 of 234 countries in twelve months while Guatemala read -4 mm/day, so the gate now reads CPC's own probability of a bottom-tercile month (1/3 everywhere in climatology). A gridded product's mask is NO reading, never a zero: CPC writes zero in all three categories where it does not forecast, and read as a probability that zero says "not dry".
- IPC states how many people are in Phase 3+, never WHY — so a deterioration is only drought impact where an independent indicator says the country was in drought. Without that gate the machine files conflict-driven food insecurity as drought.
- A covering IPC analysis with no baseline resolves NO_DATA, never its own Phase 3+ population: that figure is a STOCK, and publishing it as people-affected-this-month overstates by the entire pre-existing caseload.
- A drought-indicator feed is cached as VALUES, never verdicts — thresholds are applied at evaluation time, so retuning the rulebook changes behaviour with no re-fetch. A feed where 0 of N records resolve to a country has changed shape; refuse it, never cache "no drought anywhere".
- Under `month_attribution: analysis_window` the same delta repeats in every month the IPC window covers. These are stocks and must NEVER be summed across months; the row says so in its own provenance.
- The attribution gate needs SOME independent physical evidence, never one nominated feed: nominating a required indicator makes that feed a single point of failure for every cell, which is how one dead ASAP URL left 756 drought cells inconclusive. `min_available` asks for evidence without naming which feed supplies it.
- An indicator may never be the quantity the rule differences — admitting IPC Phase 3+ as the drought attribution gate reduces it to "IPC rose, therefore drought, because IPC rose", and files conflict-driven food insecurity as drought.
- An indicator threshold set at a climatological split is not a signal: NMME's -0.43 sigma tercile boundary covers a third of countries in any month by construction.
- An answer inferred from ABSENCE is not coverage: an alerting feed answers for every country it does not list, so a country no feed has a reading for is "not looked at", never "quiet" (`drought.indicators.min_present_readings`; reason code `indicator_no_coverage`). And an indicator may never be the quantity the rule differences — the validator refuses a `where` clause that admits `ipc_food_insecurity`.
- When several rows answer for one country-month, the pick is deterministic and the warning wins — an `ORDER BY` on the month alone left the choice to the table's physical order.
- A zero on evidence of absence needs `drought.indicators.min_answered_for_zero` (2) feeds to have ANSWERED — one surviving feed of three is not evidence of quiet; below the floor the cell is INCONCLUSIVE. A measured zero (both IPC analyses read, no increase) rests on IPC and is exempt.
- An INCONCLUSIVE cell carries `assessed: false` and is OUTSIDE the occurrence base-rate denominator — counting an undecided drought cell as a quiet year manufactured a near-zero drought rate out of nine years no indicator covered.
- A feed whose records carry dates is a TIME SERIES and is parsed into one snapshot per month, never collapsed onto its newest date — the JRC hotspot archive is the only drought indicator that reaches 2016, and the backcast can only read it month by month.
- A pythia_table lookup with a date offset never pins one lead: every vintage that speaks for the month is a candidate and the shortest lead wins, and a miss describes the table (`describe_pythia_table`) rather than saying "no usable rows".

## See also

- A month in progress, and retracting a row a verdict contradicts: `pa-machine.md`. The committed SPEI-3 feed: `spei3.md`.
