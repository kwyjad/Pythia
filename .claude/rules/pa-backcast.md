---
paths:
  - "resolver/hazard_resolution/backcast.py"
  - "resolver/hazard_resolution/base_rates.py"
  - "resolver/hazard_resolution/acceptance.py"
  - "resolver/hazard_resolution/dfo.py"
  - "resolver/hazard_resolution/prompt_block.py"
  - "resolver/hazard_resolution/extract.py"
  - "resolver/hazard_resolution/cli.py"
  - "resolver/hazard_resolution/rulebook.py"
  - "resolver/hazard_resolution/rulebook.yaml"
  - ".github/workflows/haz_backcast.yml"
  - ".github/workflows/resolver_update.yml"
---

# The people-affected machine: backcast, budgets, base rates

Governs the backcast, its budget and ledger, base rates and the acceptance report. The stories behind these rules are in `docs/failure_modes/`.

- A hazard's rulebook fingerprint covers every section that decides it, INCLUDING one filed under another hazard's name: the GDACS block lives under `flood` and configures the fetch for every hazard, so cyclone borrows it. An empty borrowed key is omitted rather than written, because adding one would move the digest of every hazard that borrows nothing. It covers only keys that can move an ANSWER: a request rate, a timeout, a wall clock and a budget decide how the machine asks and how much it does in one run, so a pacing edit that re-derives ten years of history is a cost with nothing on the other side of it. The exclusion list (`Rulebook._NON_DECIDING_KEYS`) is short, audited against the shipped rulebook by a test, and never a prefix or a section — a key added beside a pacing knob is deciding until somebody says otherwise. And narrowing the digest must not itself cost a re-walk: a ledger row carrying the pre-narrowing digest of the CURRENT rulebook was decided under today's deciding values and is re-stamped, never re-walked.
- Budget caps are sized from the price the LEDGER shows, and the bundle reprices them every run: a cap sized from a guessed price four times the real one starved the backcast while three-quarters of the live reserve went unused.
- A monthly budget alone lets one night take the whole month: the backcast's extraction share is bounded per DAY as well, derived (never configured) from the share it has LEFT over the days left in the calendar month, so a quiet night raises tomorrow's ceiling and an exhausted share gives zero. The monthly cap stays the hard bound, the live reserve still outranks both, and the one-dispatch share override bypasses the daily ceiling — the ceiling exists to stop the standing nightly job racing, not to stop an operator clearing a named backlog.
- A rule that moves a hazard fingerprint while changing no ANSWER belongs in code, not the rulebook: a re-walk of frozen months produces revision rows the freeze guard will not let change anything, so a rulebook value there is cost with nothing on the other side of it. A statement about what a feed CARRIES is that kind of rule.
- The backcast runs the SAME functions a live run uses; only `run_type` differs. A backcast-specific detection or ladder path would let a rulebook change move the live answers without moving the base rates they are compared against, and nothing would fail.
- An occurrence base rate counts years OBSERVED — triggered, or zeroed — never years merely assessed: a `triggered = false` row with no resolution beside it is a cell the machine looked at and declined to decide (the coverage gate withheld the zero, the sweep was unread, the drought gate was inconclusive), and counting it as quiet publishes confident rates from a hazard path that resolved nothing.
- A base-rate denominator counts cells ASSESSED, not cells in the calendar — a country-month with no trigger row was never looked at, and counting it as quiet manufactures a low base rate out of an ingestion gap.
- The acceptance rate divides by cells assessed, never by rows written; a hazard with zero assessed cells is "not assessed", never 0%. An absence of evidence is not a failure to resolve.
- The DFO archive is calibration only: it writes to `haz_raw_dfo` and the report, never to `haz_triggers`/`haz_impact_candidates`/`haz_resolutions`, and its comparison window must not overlap `backcast.flood`.
- A resolution-machine sampling report must be seeded, never `ORDER BY random()` — a page that changes on every run cannot be cited in a review.
- Every rule the base-rate prompt block states is GENERATED from `rulebook.yaml` at prompt-build time, never written into the prompt text. A prompt describing last quarter's thresholds is confidently wrong, which is worse than one describing none.
- The machine's base rates may anchor `PA` questions on its three hazards and nothing else — `PHASE3PLUS_IN_NEED` is a stock where the machine's drought value is the monthly increase in it, and `EVENT_OCCURRENCE` resolves from GDACS alert levels, not from this machine's detection.
- "Assessed and quiet" and "never assessed" get different renderings: occurrence rows with no severity row say "no historical events in record"; no rows at all get NO block. Claiming an empty record for a cell nothing ever looked at states a fact about the world out of an ingestion gap.
- A prompt block over its declared `max_chars` budget is logged and fails a test, never truncated — a base rate cut off mid-table still reads as a complete one.
- One bad cell must not end the month, and one bad month must not end the run — failures are recorded per cell, surfaced in the exit code, and retried by the next run.
- Severity base rates admit FROZEN values only — a provisional row is still revisable, and a quantile that moves when a live month is revised is not a base rate. The label must move with the calendar: `finalize_frozen_provisionals` (run at the start of every base-rate rebuild) flips `provisional` off rows past their stored deadline, values untouched — without it the oldest month of every live trailing window stayed provisional forever.
- The nightly backcast's extraction spend is a CARVE-OUT of the monthly cap, never an addition (`extraction.backcast_max_calls_per_month` ≤ `max_calls_per_month`; live runs check only the total) — an unsplit cap let the backcast starve every live run's rung 2. Ledger rows with NULL `run_type` count as backcast (all pre-split rows were backcast-created).
- A canonical-DB producer that resumes its own work must include itself in its discovery candidates — otherwise every run silently starts from an older producer's artifact and discards its own progress.
- The resume ledger is checked against the DATABASE and the database wins: a month recorded complete with cells assessed whose `haz_triggers` holds nothing for it is re-walked, because skipping it forever on the ledger's word is how a hole becomes permanent. A month recorded complete with zero cells assessed had nothing to do and stays complete.
- A time-budgeted backcast walks NEWEST FIRST: the acceptance window, the severity quantiles and the SPD prompt block all read the recent end, and an oldest-first walk reaches it last — cyclone starts in 2000, so by September 2026 its acceptance window held a single month of TC and the report printed a rate computed on it.
- A report states the months it actually HAS per hazard, and never adjusts a rate to cover a window it does not cover: the number stays what it is and the shortfall is named.
- A month still in progress is never a failure: every cell in it is legitimately PENDING and no re-run can change that until the calendar does, so an unreadable source in an unfinished month is INFO and exit 0, and only a finished one is ERROR and exit 1.
- A month that assessed cells and wrote nothing is INCOMPLETE, whatever the exit code — recording it complete means the resume ledger never retries it, so a source outage becomes permanently missing history.
- A budget reserve must be stated outright, never left implicit as "the total minus someone else's share" — raising that share would remove the reserve with nothing to notice.
- An acceptance headline names the hazards it covers: a rate over one hazard's cells, printed without scope, reads as a score for the whole machine.
- A table the machine reads must be LOADED by the workflow that runs the machine — `haz_raw_population` was created by every entry point and populated by none, so the population cap never fired and a cell with no GDACS exposure had no upper bound at all. The acceptance report now counts resolved values by ceiling basis, and `none` is a number a reviewer must see.
- An input the machine reads from the travelling DB must be refreshed BEFORE the machine runs in the same job, never after — the drought gate read last cycle's `hdx_signals` and `seasonal_forecasts` for a month because the steps that refresh them sat below Phase 2.5.
- A committed feed extending changes no rulebook key, so the hazard fingerprint does not move, so `completed_months` returns every month already marked `ok` and the backcast skips them: the file lands and nothing re-walks. The producer names the months that gained coverage and the backcast frees exactly those ledger rows, ONCE, by the request's own token — without the token the nightly run frees the same months, re-walks them and frees them again forever. Never a content hash of the committed feeds folded into the hazard fingerprint, which is fewer lines and re-walks ten years every month for one appended row.
- A budget message names the limit that BOUND (`ExtractionBudget.binding_limit`): "monthly cap of 3000 reached" when the 2,000 backcast share was what bound sends the reader to the wrong knob.
- A budget message that reports a backlog also PRICES it, at rates the run itself observed: dollars per call and calls per cell, both measured (`BackcastRun.cost_per_call_usd`, `.calls_per_cell`), never the rulebook's per-cell document cap, which is an upper bound rather than a rate. A run that billed nothing says so instead of printing a zero, because a zero there reads as "clearing the backlog is free".
- A budget knob raised to clear one named backlog is raised for ONE DISPATCH, never in the rulebook: the standing share governs every night after, and the backcast spends whatever it is given. The override (`PYTHIA_HAZ_BACKCAST_EXTRACTION_SHARE`) is clamped to the monthly total less the live reserve — a share large enough to swallow the reserve removes it by the back door, which is the implicit-reserve fault that stating it explicitly was meant to end.

## See also

- The ladder, freezing and extraction itself: `pa-machine.md`. Raw-cache compaction: `pa-machine.md`, `duckdb.md`.
