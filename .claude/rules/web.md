---
paths:
  - "web/**"
  - "resolver/query/costs.py"
  - "interpreter/persistence.py"
  - "pythia/api/routes/**"
---

# The dashboard

Governs the Next.js dashboard and the figures it shares with the API. The stories behind these rules are in `docs/failure_modes/`.

- A link written by a model is rendered through `web/src/lib/safe_href.ts` (http/https or plain text): a `javascript:` href in a Sibyl source or a report would run in the dashboard's origin. The dashboard sends a CSP naming itself and the API origin only, and keeps the debug token in `sessionStorage`.
- The dashboard runs a Next.js major that still gets security releases (16 since Dec 2026; Next 14 reached end of life on 26 Oct 2025 and 15 gets fixes only to 31 Jan 2027), on Node 22 (`web/package.json` `engines`, web-ci, and Render). `npm audit --omit=dev` must report nothing and plain `npm audit` nothing high or critical; web-ci prints a `::warning` (never a failure) when the production audit finds a high advisory, and Dependabot proposes the update. Pages read `params`/`searchParams` as Promises, and `npm run lint` is ESLint 9 with `web/eslint.config.mjs`.
- Never map `sibyl` to `other`; any new phase must be added to both `phase_group`/`CANONICAL_PHASES` and the frontend `PHASE_ORDER`/`PHASE_LABELS`/`PHASE_COLORS`.
- On the dashboard, a soft-fail must never look identical to "no data" — degrade visibly.
- One verdict engine: the home page's track-record card shows the Track record report card's rows (`lib/track_record.homeCardRows` over `/v1/performance/track_record`), never verdicts from a second rule. Every map legend ends with the grey "Not forecast this month" entry (`RiskIndexMap.withNotForecastEntry`) and states the ranges its colours use ("About usual (0.8–1.25×)"), so a reader never takes grey for normal or a table's 1.2× for a contradiction. No internal code is shown to a reader: aggregate names, window and direction codes and tier names go through `public_names.ts`/`question_view.ts` helpers, with the raw value only in a tooltip's technical half; and every tooltip has a plain and a technical half (a dynamic one-line reason excepted).
- A figure two dashboard pages both print comes from one API definition, never two queries that happen to agree. A gap from the usual level is never worded as a change over time ("has risen"), since All forecasts beside it shows the change since the last run. A flag count is consecutive calendar months from `interpreter/persistence.flag_streak`, read by the report and the country page alike.

## See also

- A page view sends no transcript text, and the API's limits: `security.md`. Test rows hidden by default: `test-mode.md`. A new model with no scores yet: `models-providers.md`.
