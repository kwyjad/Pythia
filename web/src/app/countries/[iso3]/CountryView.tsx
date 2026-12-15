// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The country page, rendered from the newest report's entries for this
// country, the country outlook (multiples of the usual level, direction,
// peak, figures) and the question list. Pure: the page fetches.

import Link from "next/link";

import DecisionBox from "../../../components/DecisionBox";
import { Term } from "../../../components/InfoTooltip";
import { GLOSSARY } from "../../../lib/public_names";
import { plainTitle } from "../../../lib/plain_titles";
import type {
  CountryOutlookResponse,
  InterpreterAttentionEntry,
  InterpreterReport,
} from "../../../lib/types";
import { DIRECTION_WORDS, figureLabel, ratioLabel, windowLabel, withTest } from "../../_home/format";
import { DegradedBanner } from "../../_home/HomeView";
import {
  firstSentences,
  forecastRunDate,
  longDate,
  monthLabel,
  againstUsualLevel,
} from "../../interpreter/lib";
import CountryQuestionsTable, { type CountryQuestionRow } from "./CountryQuestionsTable";

export type CountryViewProps = {
  iso3: string;
  countryName: string;
  report: InterpreterReport | null;
  outlook: CountryOutlookResponse | null;
  questions: CountryQuestionRow[];
  degraded: string[];
  displacementNote?: string | null;
  includeTest?: boolean;
};

/** "hs_20261013T041422" -> "13 Oct 2026": a month can hold two runs. */
const runDayLabel = (hsRunId?: string | null): string => {
  const long = longDate(forecastRunDate(null, hsRunId));
  if (!long) return "Earlier run";
  const [day, month, year] = long.split(" ");
  return `${day} ${month.slice(0, 3)} ${year}`;
};

/** "Flagged in 6 reports since September 2026, across 5 months": the
 *  reports (a month can hold two runs) and the calendar months they span, so
 *  the strip and the report's "flagged for 5 consecutive months" agree. The
 *  report counts consecutive calendar months from one report per month
 *  (interpreter/persistence.py); this counts what the strip shows. */
export function flagSummary(
  history: Array<{ hs_run_id?: string | null; flagged: string[] }>,
  key: string
): string | null {
  const months = new Set<string>();
  let reports = 0;
  let first: string | null = null;
  for (const h of history) {
    if (!h.flagged.includes(key)) continue;
    const m = /^hs_(\d{4})(\d{2})/.exec(String(h.hs_run_id ?? ""));
    reports += 1;
    if (!m) continue;
    const ym = `${m[1]}-${m[2]}`;
    months.add(ym);
    if (!first || ym < first) first = ym;
  }
  if (!reports) return null;
  const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? "" : "s"}`;
  if (!first) return `Flagged in ${plural(reports, "report")} shown.`;
  return `Flagged in ${plural(reports, "report")} since ${monthLabel(first)}, across ${plural(months.size, "month")}.`;
}

const keyOf = (hazard?: string | null, metric?: string | null) =>
  `${String(hazard ?? "").toUpperCase()}/${String(metric ?? "").toUpperCase()}`;

export default function CountryView({
  iso3,
  countryName,
  report,
  outlook,
  questions,
  degraded,
  displacementNote = null,
  includeTest = false,
}: CountryViewProps) {
  const content = report ? report.content_resolved ?? report.content : null;
  const entries: InterpreterAttentionEntry[] = (content?.attention ?? [])
    .filter((e) => String(e.iso3 || "").toUpperCase() === iso3)
    .sort((a, b) => (a.rank ?? 99) - (b.rank ?? 99));
  const flaggedKeys = new Set(entries.map((e) => keyOf(e.hazard_code, e.metric)));
  const issuedMonth = report ? forecastRunDate(report.run_id, report.hs_run_id)?.slice(0, 7) ?? null : null;
  const rows = outlook?.rows ?? [];
  const runDate = forecastRunDate(outlook?.run_id ?? null, null);
  const first = rows.find((r) => r.window_start)?.window_start ?? null;
  const last = rows.find((r) => r.window_end)?.window_end ?? null;
  const windowText = windowLabel(first, last);
  const hazardCount = new Set(rows.map((r) => r.hazard_code)).size;

  let summary: string | null = null;
  if (entries.length) {
    summary = firstSentences(againstUsualLevel(entries[0].why_it_stands_out) || entries[0].planning_sentence, 1) || null;
  } else if (hazardCount > 0) {
    summary = `Fred forecasts ${hazardCount} hazard${hazardCount === 1 ? "" : "s"} for ${countryName} this month; none is flagged for attention.`;
  }
  const history = outlook?.flag_history ?? [];

  return (
    <div className="mx-auto max-w-[1240px] space-y-8">
      <DegradedBanner items={degraded} />

      <section className="space-y-3">
        <nav aria-label="Breadcrumb" className="text-sm text-fred-muted">
          <Link className="text-fred-primary hover:underline" href={withTest("/countries", includeTest)}>
            Countries
          </Link>{" "}
          / <span>{countryName}</span>
        </nav>
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-3xl font-semibold text-fred-primary">{countryName}</h1>
          {entries.length ? (
            <span
              className="rounded-full bg-[#FBEFE8] px-3 py-1 text-xs font-semibold text-fred-secondary"
              data-testid="flagged-chip"
            >
              Forecast flagged for attention
            </span>
          ) : null}
        </div>
        {summary ? <p className="max-w-3xl text-base text-fred-text">{summary}</p> : null}
      </section>

      {rows.length ? (
        <section className="space-y-3" aria-labelledby="outlook-heading">
          <h2 id="outlook-heading" className="sr-only">
            Outlook
          </h2>
          <p className="flex flex-wrap items-center gap-2 text-sm text-fred-muted" data-testid="forecast-stamp">
            <span className="rounded bg-fred-primary px-2 py-0.5 text-xs font-semibold uppercase tracking-wide text-white">
              Forecast
            </span>
            {[windowText, runDate ? `Made ${longDate(runDate)}` : null].filter(Boolean).join(" · ")}
          </p>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {rows.map((row) => {
              const key = keyOf(row.hazard_code, row.metric);
              const chip = ratioLabel(row.usual_level_ratio);
              // Equal figures mean both land in the open top band, where the
              // pair says nothing a reader could plan against: leave them out.
              const distinct =
                row.p50_peak != null && row.p90_peak != null && row.p90_peak > row.p50_peak;
              const p50 = distinct ? figureLabel(row.p50_peak, row.metric) : null;
              const p90 = distinct ? figureLabel(row.p90_peak, row.metric) : null;
              const usual = figureLabel(row.baserate_p50_peak, row.metric);
              const flagged = flaggedKeys.has(key);
              return (
                <article
                  key={row.question_id}
                  className={`space-y-2 rounded-lg border bg-fred-surface p-4 ${
                    flagged ? "border-fred-secondary" : "border-fred-border"
                  }`}
                  data-testid="outlook-card"
                >
                  <h3 className="font-semibold text-fred-text">
                    {plainTitle(row.hazard_code, row.metric)}
                  </h3>
                  {chip ? (
                    <p className="text-sm text-fred-secondary">
                      Forecast: {chip} <Term term="usual_level">usual level</Term>
                    </p>
                  ) : null}
                  {row.direction ? (
                    <p className="text-sm text-fred-text">
                      Fred&apos;s outlook: {DIRECTION_WORDS[row.direction]}
                    </p>
                  ) : null}
                  {/* A yes-or-no alert question has a chance each month, not a
                      size, so it has no peak to name (Dec 2026 review). */}
                  {row.peak_month && String(row.metric).toUpperCase() !== "EVENT_OCCURRENCE" ? (
                    <p className="text-sm text-fred-muted">Expected peak: {monthLabel(row.peak_month)}</p>
                  ) : null}
                  {p50 || p90 ? (
                    <p className="text-sm text-fred-muted">
                      {p50 ? `Most likely ${p50}` : null}
                      {p50 && p90 ? " · " : null}
                      {p90 ? `bad case ${p90}` : null}
                      {usual ? ` (usual ${usual})` : null}
                    </p>
                  ) : null}
                  {flagged && history.length ? (
                    <div className="space-y-1" data-testid="flag-strip">
                      <p className="text-xs text-fred-muted" data-testid="flag-summary">
                        {flagSummary(history, key) ?? "Not flagged in recent reports."}
                      </p>
                      <ol className="flex flex-wrap gap-1">
                        {history.map((h) => {
                          const on = h.flagged.includes(key);
                          return (
                            <li
                              key={h.run_id ?? h.hs_run_id ?? ""}
                              className={`rounded-sm px-1.5 py-0.5 text-[10px] ${
                                on ? "bg-fred-secondary text-white" : "border border-fred-border text-fred-muted"
                              }`}
                              title={on ? "Flagged" : "Not flagged"}
                            >
                              {runDayLabel(h.hs_run_id)}
                            </li>
                          );
                        })}
                      </ol>
                    </div>
                  ) : null}
                </article>
              );
            })}
          </div>
          <p className="text-xs text-fred-muted" data-testid="reading-figures">
            Reading the figures: <Term term="planning_figure" /> is {GLOSSARY.planning_figure.plain.toLowerCase()}{" "}
            <Term term="bad_case_figure" /> is {GLOSSARY.bad_case_figure.plain.charAt(0).toLowerCase() + GLOSSARY.bad_case_figure.plain.slice(1)}{" "}
            <Term term="usual_level" /> is {GLOSSARY.usual_level.plain.charAt(0).toLowerCase() + GLOSSARY.usual_level.plain.slice(1)}
          </p>
        </section>
      ) : null}

      {entries.map((entry) => (
        <section
          key={`${entry.rank}-${entry.hazard_code}-${entry.metric}`}
          className="space-y-4 rounded-lg border border-fred-secondary/40 bg-fred-surface p-5"
          data-testid="flagged-entry"
        >
          <h2 className="text-xl font-semibold text-fred-primary">
            {plainTitle(entry.hazard_code, entry.metric)}
          </h2>
          {entry.planning_sentence ? (
            <div className="text-sm text-fred-text">
              <p className="text-xs font-semibold uppercase tracking-wide text-fred-secondary">Fred forecasts</p>
              <p>{entry.planning_sentence}</p>
            </div>
          ) : null}
          {entry.what_the_model_was_reacting_to ? (
            <div>
              <h3 className="font-semibold text-fred-text">What the forecast is based on</h3>
              {issuedMonth ? (
                <p className="text-xs text-fred-muted">
                  Conditions reported up to {monthLabel(issuedMonth)}
                </p>
              ) : null}
              <p className="mt-1 text-sm text-fred-text">{entry.what_the_model_was_reacting_to}</p>
            </div>
          ) : null}
          <div className="grid gap-4 md:grid-cols-2">
            {entry.impacts?.length ? (
              <div>
                <h3 className="font-semibold text-fred-text">Likely impact if the forecast holds</h3>
                <ul className="mt-1 list-disc space-y-1 pl-5 text-sm text-fred-text">
                  {entry.impacts.map((t, i) => (
                    <li key={i}>{t}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            {entry.operational_challenges?.length ? (
              <div>
                <h3 className="font-semibold text-fred-text">What makes response hard</h3>
                <ul className="mt-1 list-disc space-y-1 pl-5 text-sm text-fred-text">
                  {entry.operational_challenges.map((t, i) => (
                    <li key={i}>{t}</li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
          <DecisionBox
            action={entry.decision_point?.action}
            deadlineMonth={entry.decision_point?.deadline_month}
            leadTimeMonths={entry.lead_time_months}
            issuedMonth={issuedMonth}
            hazardCode={entry.hazard_code}
          />
        </section>
      ))}

      <section className="space-y-3">
        <h2 className="text-xl font-semibold text-fred-primary">Every question for {countryName}</h2>
        {questions.length ? (
          <div className="overflow-x-auto">
            <CountryQuestionsTable rows={questions} />
          </div>
        ) : (
          <p className="text-sm text-fred-muted">No questions available for {countryName} in this database.</p>
        )}
        {displacementNote ? (
          <p className="text-xs text-fred-muted" data-testid="displacement-not-forecast">
            {displacementNote}
          </p>
        ) : null}
      </section>
    </div>
  );
}
