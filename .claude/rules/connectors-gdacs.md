---
paths:
  - "resolver/connectors/gdacs.py"
  - "resolver/ingestion/gdacs*.py"
  - "resolver/hazard_resolution/gdacs.py"
  - "resolver/hazard_resolution/rules.py"
---

# GDACS

Governs GDACS requests, exposure figures and event placement. The stories behind these rules are in `docs/failure_modes/`.

- A figure no rule will read is not fetched: flood takes no GDACS ceiling, so a flood event discovery has already placed is not enriched at all — all 131 refused per-event requests of run 36401252026, and all 131 `geteventdata` follow-ups, were flood. And a body that cannot change within a run is downloaded once per process (`idmc_idu._IDU_MEMO`, 240 MB fetched six times a run before), with a reset for tests.
- An ABSENT unit is not a unit of people: a value a source did not label means UNKNOWN exactly as an unrecognised label does, and a zero with no unit is not a measurement of zero. GDACS's `_POPULATION_PEOPLE_UNITS` carried the empty string, so an unlabelled figure became a count of people and then became a ceiling; `no_unit` and `unrecognised_unit` are recorded apart, because the first says the feed publishes no label and the second says it publishes one we have not read.
- A bound two orders of magnitude below the values it bounds is a different quantity being read as one, and a floor under it is the wrong repair: GDACS flood exposure maxes at 5,300 people where cyclone, on the same connector, parser and table, reports 92,308,060. So flood takes no GDACS ceiling at any size (`rules.NO_POPULATION_EXPOSURE_HAZARDS`), as a code constant that moves no hazard digest. An honest absence beats a bound of 68.
- A refusal is rate limiting until proved otherwise, and TWO measurements disprove it: cutting GDACS volume by 73% moved the refusal rate 79.6% to 76%, and 153 of 291 events were served on the FIRST request while 138 were refused on all four attempts. A rate limit eases when the rate falls. So 403 is recorded and asked ONCE (429 and 5xx are still retried), the cache is read BEFORE the network rather than after it, and the pace is a process-wide bucket rather than a per-worker sleep that multiplies by the worker count.
- A source's own bulk route is checked before its per-item one, and the check is recorded: the GDACS search response's property keys were discarded by the code that assumed no exposure was there, so the assumption could never be tested. A population-shaped field is used where present and the keys seen are logged where it is not.
- A route's refusal is a statement about THAT route, not about the thing it describes: GDACS's per-event `datareport` tree answers 403 for an event nobody wrote a report for, while `geteventdata` describes it regardless. So a refusal is asked once on the refusing route and once on the other, and the refusing route is never re-asked. Cheaper still is the source's own bulk feed: a window the 3-month static feeds cover is seeded from them, and the per-event route covers the remainder.
- A rulebook value that is validated and read by nothing is worse than absent: `flood.gdacs.enrich_workers` was held to [1, 32] on every load and consulted by no code, so an operator lowering it changed nothing at all.
- A pace polite enough to keep is slow enough to outrun a step budget, and the answer is to stop asking and say how many were left, never to speed up — the events not reached keep whatever the cache holds and the next run asks for them.
- An event feed's position is read from every spelling the feed uses (`geo:lat`/`geo:long` AND `georss:point`), because a country-less event is placed from its own position and an unparsed position is indistinguishable from no position.
- A fact that cannot change within a run is asked for ONCE per run: the PA machine walks the same GDACS events once per hazard-month pass, and 294 events cost 2,678 per-event requests (up to 24 for one) of which 2,132 were refused. The memo is process-scoped with an explicit reset, because a module-level store that outlives a test serves the first test's data to every later one.
- An event GDACS names no country for is resolved from its own position against the vendored boundaries, never dropped; a stated country is never overridden, and an unplaceable event keeps none.
- A GDACS event that names no country is placed from its own position in EVERY path that reads the feed — the connector writing `facts_resolved` and the machine writing `haz_raw_gdacs` share one rule (`_iso3s_near_event`, 500 km), because a rule that exists in one path and not the other is a country-month that resolves in one table and vanishes from the other.

## See also

- Rules for any connector: `connectors.md`. What a ceiling may do: `pa-machine.md`. When a drought alert month is complete: `references.md`.
