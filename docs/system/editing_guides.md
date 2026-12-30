# Editing prompts, the overview and the decks

How this part of Fred works. Moved word for word from `CLAUDE.md` at commit `9f03b7e47f4c`.

## Prompt editing

Before editing any prompt source files, always run `bash scripts/snapshot_prompts.sh` first. This archives the current prompts before changes so the About page can show historical versions. Commit the snapshot alongside the prompt edits. Like the overview script, it writes `DATE-2` rather than overwrite a same-day snapshot whose files differ.

Key prompt files:
- `forecaster/prompts.py` — Forecaster SPD prompt builder
- `horizon_scanner/rc_prompts.py` — Per-hazard RC prompt builders (ACE, DR, FL, TC; the HW builder is retained as dead code — HW is in `BLOCKED_HAZARDS`)
- `horizon_scanner/hs_triage_prompts.py` — Per-hazard triage prompt builders
- `horizon_scanner/rc_grounding_prompts.py` — RC-specific grounding queries (per-hazard)
- `horizon_scanner/hs_triage_grounding_prompts.py` — Triage-specific grounding queries (per-hazard)
- `pythia/web_research/backends/brave_search.py` — Brave Search API grounding backend (primary, deterministic, $5/1K queries). Wired to Brave circuit breaker: checks `is_tripped()` at entry, records success/failure per query.
- `pythia/web_research/brave_circuit_breaker.py` — Thread-safe circuit breaker for Brave Search API. Trips after 3 consecutive failures; short-circuits all subsequent Brave calls when tripped. Module-level singleton, reset per HS run.
- `pythia/web_research/backends/gemini_grounding.py` — Gemini grounding backend (second fallback)

## Overview editing

Before editing `docs/fred_overview.md`, always run `bash scripts/snapshot_overview.sh "" "<what is about to change>"` first. This archives the current overview so the About page can show historical versions. **The label is required** (the script refuses an empty label or the bare word "Snapshot"): it is what the version dropdown shows, and 77 of the first 87 snapshots said only "Snapshot". Commit the snapshot alongside the overview edits. A snapshot for today's date that already holds a DIFFERENT overview is never overwritten: the script writes `DATE-2` (then `-3`, ...).

**Shape of the document (Nov 2026).** In order: `## Fred in brief` (at most 1,200 words: what Fred is, the monthly cycle, what is forecast and how it is graded, how a forecast is made, the experiments running now, what Fred cannot see, where to look on the dashboard); the numbered detail sections `## 1.` to `## 13.` (about 12,000 to 15,000 words, in the order a forecast moves through the system: purpose and terms, data, horizon scan, questions, forecasting, Sibyl, grading, scoring, the monthly report, dashboard, operations, switched off or retired, guidance); and `## Changes in this Version` LAST (at most about 3,500 words). Top-level sections are `##` and must stay so: `docs/decks/manifest.json` and `scripts/decks/check_deck_sync.py` key on `##` heading prefixes, and the About page builds its contents list from them and splits off the change log at that heading (`web/src/lib/overview_split.ts`).

**Rules.**
- The body describes what the system does NOW, in present tense. No "until/since/no longer" history in the body; dates and history belong in the change log.
- When a change alters a fact stated in "Fred in brief" (the schedule, hazards and questions, models, experiments, limits), update the brief in the same PR. Every fact in the brief also appears, with its detail, in the body, and the two agree.
- A new feature gets body text first, in the section it belongs to, then a change-log entry of at most about 60 words at the end of the change log, under the current month's `###` heading (newest month first): a bold one-line headline and at most two further sentences saying what changed for the reader and why.
- When a later change supersedes an entry, edit or remove the older entry rather than adding a contradicting one.
- A feature that is switched off moves to "Switched off or retired", with one line on why.
- No function, file, table or column names and no environment variables in the prose (the only exception is the measure glossary table in Section 1). No em dashes. One fact, one place: refer to another section by name rather than repeat it. The master feed table in Section 2 is the one place that says which stage reads which feed.

**How it works pages (was the About page).** `web/src/app/how-it-works/technical/page.tsx` and `prompts/page.tsx` ship only the current overview and prompts and the version lists. An archived overview or prompt set is fetched when a reader picks it, from `web/src/app/how-it-works/technical/[version]/route.ts` and `web/src/app/how-it-works/prompts/[version]/route.ts`, which serve only versions listed in the matching `versions.json` (a version string is shape-checked before any file is read; anything else is 404). Shipping every version with the page made it 23 MB. `/how-it-works` itself renders the cycle, forecast table and limits from this document's "Fred in brief" (see "Dashboard redesign"), so renaming those subsections changes the page. Tests: `web/src/app/how-it-works/__tests__/OverviewSection.test.tsx`, `version_routes.test.ts`, `HowItWorksView.test.tsx`.

## Deck editing

The eight Fred slide decks live in `docs/decks/` under stable names (`0_overview.pptx` ... `7_interpreter.pptx`). They were built with PptxGenJS and the generator scripts are not in the repo, so **a deck is never rebuilt: its text is edited in place** (`ppt/slides/slideN.xml` and the matching notes slide), and its layout is left alone. `docs/decks/manifest.json` records, per deck, its title, file, the date and commit it was last checked against the code, and the `docs/fred_overview.md` sections (heading prefixes) and code paths it describes.

**The rule.** Any change significant enough to earn a "Changes in this Version" entry in `docs/fred_overview.md` also requires checking the decks the manifest maps to the touched sections or code paths:
- Where a slide is now wrong (a number, a model name, a schedule, a threshold, a source, a description of how a component works), fix it with `python -m scripts.decks.edit_deck <deck> --edits edits.json` (`--dump` lists every paragraph; `--render DIR` writes PNGs of the changed slides through LibreOffice when it is installed: look at them for text overflowing its box).
- Update that deck's `last_checked` and `last_checked_commit` in `manifest.json`, and put the deck changes in the same PR as the code change.
- Figures marked "invented for illustration" stay as they are.
- A change that needs a new slide is not built: list it in the PR description under "Deck changes needing a new slide".
- Keep replacement text about as long as the original, so it fits its box. Use no em dashes in new slide text.

`edit_deck.py` edits `<a:t>` runs in place, keeping run formatting: the changed part of an edit (old and new with their shared prefix and suffix removed) is replaced inside its run, or across runs only when those runs share formatting; crossing a bold label into plain text is refused, so split such an edit at the boundary. An edit that matches nothing, or matches a different number of times than its `count` (default 1), is reported and nothing is written; the result must reopen with python-pptx before it replaces the deck. ci-lint runs `scripts/decks/check_deck_sync.py` on every PR: a WARNING (never a failure) when "Changes in this Version" changed and nothing under `docs/decks/` did, naming the mapped decks. Tests: `scripts/decks/tests/` (ci-lint).

**Publishing.** `.github/workflows/publish_decks.yml` (push to `main` touching `docs/decks/**`, or dispatch; group `drive-archive`) runs `scripts/decks/publish_decks.py`: each deck is copied with rclone to `Fred_archive/decks/<file>` (drive.file scope, the archive's `RCLONE_CONF_B64` remote; rclone updates an existing file in place, so its Drive id and link stay; the id is read before and after and a change is warned about and the new id used), shared with `rclone link` (anyone with the link, reader; Drive's own answer is read from `--dump bodies` and a role other than reader falls back), and fetched with no credentials to confirm a signed-out reader gets the file. It writes `decks.json` (title, view and download links, file id, last-checked date and commit, size, sha256) and uploads it to the `pythia-data-latest` release. When Drive cannot be used (no secret, a refused copy or link) the decks are offered as direct downloads from this public repository at the published commit, and the run warns. The How it works page (`web/src/app/how-it-works/_components/DecksPanel.tsx`, `web/src/lib/decks.ts`) reads decks.json from the release (`PYTHIA_DECKS_JSON_URL` overrides the URL), shows a row per deck with its number, plain title (`DECK_PLAIN_TITLES`), View and Download, and says the decks are not available yet when the file is missing or empty.
