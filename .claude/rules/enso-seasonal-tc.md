---
paths:
  - "horizon_scanner/enso/**"
  - "horizon_scanner/seasonal_tc/**"
---

# ENSO and seasonal cyclone outlooks

Governs index ladders, scraped outlooks, their dates and their repair. The stories behind these rules are in `docs/failure_modes/`.

- When copying a fix for a parse-then-format crash, sweep ALL sibling scrapers for the same pattern.
- A classification a connector could COMPUTE from a published index must never be scraped from a rendered page — guarding a scrape yields an empty row instead of a wrong one, which is not the same as being right.
- A record must be assembled field by field, each with its own source and outcome; a missing decoration field must never cost the load-bearing one.
- A phase, class or verdict may never be written beside a null measurement, and the absence of a measurement is never a default value — carry the last good record forward under its ORIGINAL observation date with its age stated, and say it is stale.
- Staleness is measured against the OBSERVATION, never the fetch: a record re-written every run keeps its fetch date current while the reading it carries ages.
- A table that holds both a run's readings and a published history must say which is which on every row (`enso_state.row_kind`), and "the state as of today" must never be answered by a historical row.
- A seasonal index is never printed under a weekly label; when only the seasonal table answered, the weekly reading is stored as absent so a run one source short is visibly one source short.
- An age bound on a monthly three-month-mean index must exceed its publication lag (`DB_MAX_OBSERVATION_AGE_DAYS` = 100): a 30-day bound discards every correct reading the index can produce.
- A staleness label must state the actual age — ">45 days old" is true of a 46-day-old forecast and of a nine-month one, and they are not the same claim.
- A hand-maintained per-year URL list is a silent expiry date; generate the candidates and make a year that finds nothing say which URLs it tried.
- Never let a first-match regex decide an identity a page also quotes for other reasons: anchor it to a phrase naming the thing, then to a plausibility window. BoM pages quote their climatology baseline in the same shape a season is written.
- A document that quotes the version it supersedes must be dated from its own header, and typed from what the SOURCE calls it (its filename) rather than from its prose.
- Two records of the same thing for the same period cannot share an issue date; when they do, one has been misread.
- Two outlooks sharing basin, source, season and issue date under different categories are one of two things, and the FIGURES say which: the same figures mean one document classified twice by two versions of the classifier, and the newer parse supersedes the older; different figures mean two documents, one wearing a misread date, and both stand with the contradiction logged — collapsing them deletes a correct row. A row carrying no figure supersedes nothing, and every supersede is scoped to the season being written.
- A source that names throttling as its refusal is asked ONCE per run: the ladder is read by several processes, so a fetched body is cached between them and a failed fetch serves the cached body as a STALE reading rather than leaving the rank unread. A blacklist notice is the source telling you the cause.
- A ladder needs more ranks than its corroboration floor, on more hosts: two live ranks is the minimum the check demands and no margin at all.
- A package whose `__init__` imports a module must not be entered through that module: `python -m pkg.mod` loads it twice under a runpy warning, and the package's own `__main__.py` loads it once.
- A table keyed on the CLOCK is not keyed: `(basin, source, fetched_at)` appended a copy of every seasonal TC outlook on every run, and the duplicates masked the one real misread. Key on the thing (`basin, source, forecast_season, issue_date_key, category`) and upsert; a re-parse with a corrected date supersedes the misread row and says so.
- A date column holds a date or NULL with a reason, never free text: "October 2025" cannot be compared, aged or ordered, and a blank cannot say whether the source stated nothing or the parser missed it (`seasonal_tc.dates.parse_issue_date`; `issue_date_reason`).
- A document's category comes from its own TITLE, never from the month in its URL: the same calendar month names different products in different basins.
- When a document quotes the thing it supersedes, the date that matches the document's own filename month wins, and the file's metadata date is the second witness; a contradiction nothing can settle is stored WITH its flag, never silently.

## See also

- Rules for any connector: `connectors.md`. How a rainfall outlook is worded: `prompts.md`.
