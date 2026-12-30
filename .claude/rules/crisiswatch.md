---
paths:
  - "horizon_scanner/crisiswatch*.py"
  - "horizon_scanner/data/crisiswatch*"
  - "scripts/refresh_crisiswatch*"
  - "scripts/ci/crisiswatch_*.py"
  - ".github/workflows/*crisiswatch*.yml"
---

# CrisisWatch

Governs the CrisisWatch scrape, archive walks, editions and wording. The stories behind these rules are in `docs/failure_modes/`.

- An unrecoverable gap is REGISTERED with a review date (`horizon_scanner/crisiswatch_known_gaps.py`), never absorbed by loosening the check: the twelve-edition CrisisWatch check passes on May 2026 alone, still fails on any other missing month, and fails on May again once its date passes.
- An archive walk that finds nothing three runs running stops asking (`crisiswatch_backfill_attempts.walked`), and asks again after 90 days: 35 downloads a run for an edition the archive does not hold is a cost with nothing on the other side of it.
- A walk that stops early counts a fruitless attempt only for the editions it walked to the end: the 4 December 2026 deep run was refused after 11 downloads and counted one for 43 editions it never reached, and three such runs would have shelved them all for 90 days. The next run walks first what no run reached, and a walk stops at the first refusal its back-off cannot ride out rather than keep asking.
- A publication that only ever serves its newest edition needs a way BACK: a month whose refresh never ran is a permanent hole no amount of waiting fills, so the recovery walks the archive for the editions the table lacks, parses them with the SAME parser the live path uses, and writes them anywhere except the latest-edition file.
- An archive walk is TARGETED by what the archive's own calendar implies, and it is budgeted: CrisisWatch publishes edition M in the first days of month M+1, so only captures from M+1 and M+2 can carry it, and downloading every capture oldest-first to find out spends the whole step on pages carrying editions already held. Probes per edition, total downloads and a wall clock under the step's own timeout each stop the walk cleanly and name what is still missing, because a walk killed by the step timeout writes nothing and reports nothing; and a source that refuses several requests in a row is telling you to stop, not to retry harder.
- On a monthly publication, staleness must be measured in EDITIONS, not days.
- When a fallback silently changes WHICH edition of a monthly publication you get, it is not a retry — treat it as data loss and be patient first.
- A heading that names several countries resolves to ALL of them, from one map (`crisiswatch.MULTI_COUNTRY_HEADINGS`) the scraper, the JSON loader and a repair of stored rows share, and nothing ever resolves a name by substring: "Israel/Palestine" resolved to ISR alone, so Palestine's conflict questions ran with no entry, and a substring test can put Niger inside Nigeria. An unknown heading is logged by name and becomes a named run issue.
- A context inject states what the system holds even when it holds nothing for this country: the CrisisWatch block names the newest edition held, says "not listed in the <newest> edition; last entry <month>" for an older entry, and says in one line when ICG does not cover the country. Silence read as "no signal" in 33 of 120 conflict RC prompts on 1 October 2026.
- A check that expects an edition expects the one the source has had time to publish on the run's own date (`crisiswatch.expected_edition`: the previous month from the 10th, the month before earlier), never the calendar month just ended: a forecast on the 1st demanding last month's CrisisWatch would fail every cycle for nothing.
- A schedule is moved on measured publication days, never on a source's stated cadence, and a first capture is an upper bound: `scripts/ci/crisiswatch_publication_days.py` brackets each edition from the Wayback Machine and ReliefWeb. `refresh-crisiswatch.yml` asks Save Page Now every day from the 1st to the 12th, so the next decision rests on a dated capture for every early-month day. The 11th/13th cycle was the owner's decision (2026-10-05) with June 2026 first seen on 10 July: the 10th still falls before the resolver's refresh on the 11th and the edition gate on the 13th.
- Where several upstream rows collapse onto one key, MERGE them — a plain assignment is last-write-wins and silently drops whatever the earlier rows knew. CrisisWatch publishes regional, bilateral and territory headings that resolve to a country already present.
- A table has ONE writer and that writer is the guard: `store_crisiswatch_entries` inserts a new key, rewrites a row (and moves `fetched_at`) only when its `content_hash` changed, and leaves an identical row alone — a guard honoured by the JSON file and not by the DB writer is no guard. A same-month republication whose content hash differs is a revision and is written; every parsed entry carries a reason code (`stored`, `merged_into_<ISO3>`, `unresolved_iso3`, `no_edition_month`) so parsed minus stored is always accounted for.
- A source refreshed from a flaky archive needs more than one attempt per cycle — every workflow that holds the canonical DB before the forecast is a chance to land the edition.

## See also

- Rules for any connector: `connectors.md`. A stale edition states its age in the prompt: `prompts.md`.
