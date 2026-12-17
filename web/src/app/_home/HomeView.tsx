// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The home page ("This month's forecast"), rendered from the newest combined
// Interpreter report. Pure: the page fetches, this renders, so the tests can
// render it from fixtures. Everything reads as a forecast: who forecasts, for
// when, and the current evidence kept apart.

import Link from "next/link";

import DecisionBox from "../../components/DecisionBox";
import InfoTooltip, { Term } from "../../components/InfoTooltip";
import MiniTimeline, { TimelineLegend } from "../../components/MiniTimeline";
import { GLOSSARY } from "../../lib/public_names";
import { plainTitle } from "../../lib/plain_titles";
import { safeHref } from "../../lib/safe_href";
import type {
  ActionSize,
  CountryOutlookRow,
  EntryChanges,
  HazardHighlight,
  InterpreterAttentionEntry,
  InterpreterAttentionMapResponse,
  InterpreterReport,
} from "../../lib/types";
import {
  addMonths,
  decisionTiming,
  firstSentences,
  forecastRunDate,
  forecastWindow,
  longDate,
  monthLabel,
  againstUsualLevel,
} from "../interpreter/lib";
import { homeCardRows, type TrackRecordResponse } from "../../lib/track_record";
import HomeMap from "./HomeMap";
import {
  actionSizeLines,
  entryChangeLines,
  HIGHLIGHT_SLOT_LABELS,
  highlightGateLabel,
  homeIntroSentence,
  homeTitle,
  ratioLabel,
  windowLabel,
  withTest,
} from "./format";

export type HomeViewProps = {
  report: InterpreterReport | null;
  /** The list's own changes since the previous report (API, generated). */
  entryChanges?: EntryChanges | null;
  /** Fred's top forecast per kind of hazard (API, generated). Absent for a
   * report stored before Dec 2026: the section is then hidden. */
  hazardHighlights?: HazardHighlight[] | null;
  /** The sizes the list is ranked against, for the ranking note's tooltip. */
  actionSizes?: ActionSize[] | null;
  /** "multiple" when the list is ranked against the action size. */
  rankMode?: string | null;
  attentionMap: InterpreterAttentionMapResponse | null;
  outlookRows: CountryOutlookRow[];
  /** /v1/performance/track_record: the Track record page's own response. */
  trackRecord: TrackRecordResponse | null;
  reportPdfUrl: string | null;
  degraded: string[];
  reportPublishedButMissing?: boolean;
  includeTest?: boolean;
  todayMonth?: string | null;
};

const entryRatio = (
  entry: InterpreterAttentionEntry,
  ratios: Map<string, number>
): number | null => {
  for (const qid of entry.question_ids ?? []) {
    const r = ratios.get(qid);
    if (r != null) return r;
  }
  return null;
};

const isHunger = (entry: InterpreterAttentionEntry) =>
  String(entry.hazard_code).toUpperCase() === "DR" &&
  String(entry.metric).toUpperCase() === "PHASE3PLUS_IN_NEED";

function EntryTitle({
  entry,
  includeTest,
  hungerTerm = false,
}: {
  entry: InterpreterAttentionEntry;
  includeTest: boolean;
  /** The page's first mention of crisis-level hunger: add its tooltip. */
  hungerTerm?: boolean;
}) {
  const country = entry.country_name || entry.iso3;
  return (
    <span className="inline-flex items-center gap-1">
      <Link
        href={withTest(`/countries/${encodeURIComponent(entry.iso3)}`, includeTest)}
        className="text-lg font-semibold text-fred-primary hover:underline"
      >
        {country} · {plainTitle(entry.hazard_code, entry.metric)}
      </Link>
      {hungerTerm ? <InfoTooltip term="ipc" label="crisis-level hunger" /> : null}
    </span>
  );
}

function WorseningCard({
  entry,
  ratio,
  issuedMonth,
  windowLast,
  todayMonth,
  includeTest,
  hungerTerm = false,
}: {
  entry: InterpreterAttentionEntry;
  hungerTerm?: boolean;
  ratio: number | null;
  issuedMonth: string | null;
  windowLast: string | null;
  todayMonth: string | null;
  includeTest: boolean;
}) {
  const timing = decisionTiming(
    entry.decision_point?.deadline_month,
    entry.lead_time_months,
    issuedMonth
  );
  const forecastText = entry.planning_sentence || againstUsualLevel(entry.why_it_stands_out) || "";
  const evidence = firstSentences(entry.what_the_model_was_reacting_to, 2);
  const chip = ratioLabel(ratio);
  return (
    <article
      className="space-y-3 rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard"
      data-testid="worsening-card"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <EntryTitle entry={entry} includeTest={includeTest} hungerTerm={hungerTerm} />
        {chip ? (
          <span className="rounded-full bg-[#FBEFE8] px-2.5 py-0.5 text-xs font-semibold text-fred-secondary">
            Forecast: {chip} <Term term="usual_level">usual level</Term>
          </span>
        ) : null}
      </div>
      {forecastText ? (
        <div className="text-sm text-fred-text">
          <p className="text-xs font-semibold uppercase tracking-wide text-fred-secondary">Fred forecasts</p>
          <p>{forecastText}</p>
        </div>
      ) : null}
      {evidence ? (
        <div className="border-l-2 border-fred-border pl-3 text-sm text-fred-muted">
          <p className="text-xs font-semibold uppercase tracking-wide text-fred-text">Based on conditions now</p>
          <p>{evidence}</p>
        </div>
      ) : null}
      {issuedMonth && windowLast ? (
        <MiniTimeline
          runMonth={issuedMonth}
          windowLast={windowLast}
          todayMonth={todayMonth}
          peakMonth={timing.peakMonth}
          decisionMonth={timing.deadlineMonth}
          decisionPassed={timing.overdue}
        />
      ) : null}
      <DecisionBox
        action={entry.decision_point?.action}
        deadlineMonth={entry.decision_point?.deadline_month}
        leadTimeMonths={entry.lead_time_months}
        issuedMonth={issuedMonth}
        hazardCode={entry.hazard_code}
      />
    </article>
  );
}

function StableCard({
  entry,
  issuedMonth,
  includeTest,
  hungerTerm = false,
}: {
  entry: InterpreterAttentionEntry;
  issuedMonth: string | null;
  includeTest: boolean;
  hungerTerm?: boolean;
}) {
  const sentence = firstSentences(entry.planning_sentence || againstUsualLevel(entry.why_it_stands_out), 1);
  return (
    <article
      className="space-y-1 rounded-lg border border-fred-border bg-fred-surface p-3"
      data-testid="stable-card"
    >
      <EntryTitle entry={entry} includeTest={includeTest} hungerTerm={hungerTerm} />
      {sentence ? (
        <p className="text-sm text-fred-text">{sentence}</p>
      ) : null}
      <DecisionBox
        compact
        action={entry.decision_point?.action}
        deadlineMonth={entry.decision_point?.deadline_month}
        leadTimeMonths={entry.lead_time_months}
        issuedMonth={issuedMonth}
        hazardCode={entry.hazard_code}
      />
    </article>
  );
}

function HighlightCard({
  highlight,
  ratio,
  includeTest,
}: {
  highlight: HazardHighlight;
  ratio: number | null;
  includeTest: boolean;
}) {
  const slot = HIGHLIGHT_SLOT_LABELS[highlight.slot] ?? highlight.slot;
  const label = highlightGateLabel(highlight);
  if (highlight.status === "no_forecast" || !highlight.iso3) {
    return (
      <article
        className="space-y-1 rounded-lg border border-fred-border bg-fred-surface p-3"
        data-testid="highlight-card"
      >
        <p className="text-xs font-semibold uppercase tracking-wide text-fred-muted">{slot}</p>
        <p className="text-sm text-fred-muted">{label}.</p>
      </article>
    );
  }
  const country = highlight.country_name || highlight.iso3;
  const chip = ratioLabel(ratio);
  const sentence = firstSentences(highlight.planning_sentence ?? "", 1);
  return (
    <article
      className="space-y-1 rounded-lg border border-fred-border bg-fred-surface p-3"
      data-testid="highlight-card"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs font-semibold uppercase tracking-wide text-fred-muted">{slot}</p>
        {chip ? (
          <span className="rounded-full bg-[#FBEFE8] px-2.5 py-0.5 text-xs font-semibold text-fred-secondary">
            {chip} <Term term="usual_level">usual level</Term>
          </span>
        ) : null}
      </div>
      <Link
        href={withTest(`/countries/${encodeURIComponent(highlight.iso3)}`, includeTest)}
        className="font-semibold text-fred-primary hover:underline"
      >
        {country} · {plainTitle(highlight.hazard_code ?? "", highlight.metric ?? "")}
      </Link>
      {sentence ? <p className="text-sm text-fred-text">{sentence}</p> : null}
      <p className="text-sm text-fred-muted">
        {label}
        {highlight.in_main_list ? <span className="font-medium"> · also listed above</span> : null}
      </p>
    </article>
  );
}

/** The ranking note under the main list's heading (Dec 2026). */
export const RANKING_NOTE =
  "Ranked against the size that would call for action for each kind of hazard, so people and deaths can be compared.";

/** The first-visit line above everything else on the home page. */
export const HOME_INTRO_TEXT =
  "Fred is an experimental system: AI models forecast floods, storms, conflict and hunger for about 120 countries each month, then check themselves against what happened.";

export function HomeIntro() {
  return (
    <p
      className="rounded-lg border border-fred-primary/30 bg-[#EEF5F8] px-4 py-3 text-sm text-fred-text sm:text-base"
      data-testid="home-intro"
    >
      {HOME_INTRO_TEXT}{" "}
      <Link href="/how-it-works" className="whitespace-nowrap font-medium text-fred-primary underline">
        How it works →
      </Link>
    </p>
  );
}

export function DegradedBanner({ items }: { items: string[] }) {
  if (!items.length) return null;
  return (
    <div
      role="status"
      className="rounded-lg border border-fred-secondary/40 bg-[#FBF3EE] px-4 py-3 text-sm text-fred-secondary"
    >
      <span className="font-semibold">Live data unavailable.</span> The API did not answer
      for: {items.join(", ")}. What you see may be incomplete; it usually means the API is
      still loading a newly published database.
    </div>
  );
}

export default function HomeView({
  report,
  entryChanges = null,
  hazardHighlights = null,
  actionSizes = null,
  rankMode = null,
  attentionMap,
  outlookRows,
  trackRecord,
  reportPdfUrl,
  degraded,
  reportPublishedButMissing = false,
  includeTest = false,
  todayMonth = null,
}: HomeViewProps) {
  const content = report ? report.content_resolved ?? report.content : null;
  const cardRows = trackRecord ? homeCardRows(trackRecord.by_month ?? []) : [];
  // Generated from the list beside it when the API supplies the changes; the
  // model's prose only for an older API that does not.
  const generatedChanges = entryChangeLines(entryChanges);
  const previousHs = entryChanges?.previous_hs_run_id ?? "";
  const prevMatch = /^hs_(\d{4})(\d{2})/.exec(previousHs);
  const previousReportMonth = prevMatch ? monthLabel(`${prevMatch[1]}-${prevMatch[2]}`) : null;
  const changeLines = entryChanges
    ? generatedChanges
    : content?.changes_since_last_run ?? [];
  const attention = content?.attention ?? [];
  const runDate = report ? forecastRunDate(report.run_id, report.hs_run_id) : null;
  const issuedMonth = runDate ? runDate.slice(0, 7) : null;
  const win = forecastWindow(
    attention.flatMap((e) => e.question_ids ?? []),
    runDate
  );
  const windowText = windowLabel(win?.first, win?.last);
  const ratios = new Map<string, number>();
  outlookRows.forEach((r) => {
    if (r.usual_level_ratio != null) ratios.set(r.question_id, r.usual_level_ratio);
  });
  const highlights = Array.isArray(hazardHighlights) ? hazardHighlights : [];
  const sizeLines = actionSizeLines(actionSizes);
  const worsening = attention.filter((e) => e.category === "worsening");
  const stable = attention.filter((e) => e.category === "stable_major");
  const mapRows = attentionMap?.has_data ? attentionMap.rows : [];
  // Every question the run forecast: the count All forecasts and Latest run
  // show. Summing the map rows counts only questions with a usual-level
  // anchor (126 against 132 on 13 Dec 2026), so it is the fallback only.
  const totalForecasts =
    attentionMap?.n_forecasts ?? mapRows.reduce((n, r) => n + (r.n_questions || 0), 0);
  const totalCountries = attentionMap?.n_countries_forecast ?? mapRows.length;
  const pdfHref = safeHref(reportPdfUrl);
  const byRank = (a: InterpreterAttentionEntry, b: InterpreterAttentionEntry) =>
    (a.rank ?? 99) - (b.rank ?? 99);
  const worseningSorted = worsening.slice().sort(byRank);
  const stableSorted = stable.slice().sort(byRank);
  // The tooltip goes on the first hunger entry the page shows, and only there.
  const firstHunger = [...worseningSorted, ...stableSorted].find(isHunger) ?? null;
  const introSentence = homeIntroSentence({
    scanned: attentionMap?.n_countries_scanned ?? null,
    forecasts: totalForecasts > 0 ? totalForecasts : null,
    countries: totalCountries > 0 ? totalCountries : null,
    needAttention: attention.length,
  });

  return (
    <div className="mx-auto max-w-[1240px] space-y-8">
      <HomeIntro />
      <DegradedBanner items={degraded} />

      {!content ? (
        <section className="space-y-3">
          <h1 className="text-3xl font-semibold text-fred-primary">This month&apos;s forecast</h1>
          <div className="rounded-lg border border-fred-border bg-fred-surface px-4 py-6 text-sm text-fred-muted">
            {reportPublishedButMissing
              ? "A forecast report has been published, but the API is still loading it. Reload in a minute or two; the PDF is available now."
              : "No forecast report is available yet. The report is written at the end of each monthly forecast run."}
            {pdfHref ? (
              <>
                {" "}
                <a className="text-fred-primary underline" href={pdfHref} target="_blank" rel="noopener noreferrer">
                  Download PDF
                </a>
              </>
            ) : null}
          </div>
        </section>
      ) : (
        <>
          <section className="space-y-4">
            <p className="flex flex-wrap items-center gap-2 text-sm text-fred-muted" data-testid="forecast-stamp">
              <span className="rounded bg-fred-primary px-2 py-0.5 text-xs font-semibold uppercase tracking-wide text-white">
                Forecast
              </span>
              {[
                runDate ? `Made ${longDate(runDate)}` : null,
                windowText ? `looks ahead to ${windowText}` : null,
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
            <h1 className="max-w-4xl text-2xl font-semibold leading-tight sm:text-3xl text-fred-primary">
              {homeTitle(win?.first, win?.last)}
            </h1>
            {content.headline ? (
              <p className="max-w-4xl text-[19px] leading-snug text-fred-text sm:text-xl" data-testid="home-lead">
                {content.headline}
              </p>
            ) : null}
            {introSentence ? (
              <p className="max-w-3xl text-base text-fred-muted" data-testid="home-summary">
                {introSentence}
              </p>
            ) : null}
            <div className="flex flex-wrap gap-3">
              <Link
                href={withTest("/interpreter", includeTest)}
                className="rounded-md bg-fred-primary px-4 py-2 text-sm font-medium text-white hover:opacity-90"
              >
                Read the full forecast report
              </Link>
              {pdfHref ? (
                <a
                  href={pdfHref}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="rounded-md border border-fred-primary px-4 py-2 text-sm font-medium text-fred-primary hover:bg-[#F2F7F9]"
                >
                  Download PDF
                </a>
              ) : null}
            </div>
          </section>

          <section
            className="rounded-lg border border-fred-border bg-[#FAFAF8] p-4"
            aria-labelledby="how-to-read"
          >
            <h2 id="how-to-read" className="text-sm font-semibold uppercase tracking-wide text-fred-muted">
              How to read this page
            </h2>
            <dl className="mt-3 grid gap-4 md:grid-cols-3">
              {[
                { term: "Forecast", text: GLOSSARY.fred_forecast.plain },
                { term: "Usual level", text: GLOSSARY.usual_level.plain },
                { term: "Decision point", text: GLOSSARY.decision_point.plain },
              ].map((d) => (
                <div key={d.term}>
                  <dt className="font-semibold text-fred-text">{d.term}</dt>
                  <dd className="text-sm text-fred-muted">{d.text}</dd>
                </div>
              ))}
            </dl>
          </section>

          <div className="grid gap-8 lg:grid-cols-[minmax(0,65fr)_minmax(0,35fr)]">
            <section className="space-y-4" aria-labelledby="attention-heading">
              <div>
                <h2 id="attention-heading" className="text-2xl font-semibold text-fred-primary">
                  Forecasts that need attention
                </h2>
                {totalForecasts > 0 ? (
                  <p className="text-sm text-fred-muted" data-testid="attention-subline">
                    {attention.length} of {totalForecasts} forecasts, from {totalCountries} countries
                  </p>
                ) : null}
                {rankMode === "multiple" && attention.length ? (
                  <p className="flex items-center gap-1 text-sm text-fred-muted" data-testid="ranking-note">
                    {RANKING_NOTE}
                    {sizeLines.length ? (
                      <InfoTooltip
                        label="the size that would call for action"
                        plain={`The size that would call for action: ${sizeLines.join("; ")}.`}
                        technical="Each entry's movement above its usual level (or, for heavy burdens, its expected impact) is divided by this size, the same size the attention tests use, and the list is ranked by the result."
                      />
                    ) : null}
                  </p>
                ) : null}
              </div>
              {attention.length === 0 ? (
                <p className="text-sm text-fred-muted">No forecast was flagged for attention this month.</p>
              ) : null}
              {worsening.length ? (
                <div className="space-y-3">
                  <h3 className="text-lg font-semibold text-fred-text">Forecast to get worse</h3>
                  <TimelineLegend />
                  {worseningSorted.map((entry) => (
                    <WorseningCard
                      key={`${entry.rank}-${entry.iso3}-${entry.hazard_code}-${entry.metric}`}
                      entry={entry}
                      hungerTerm={entry === firstHunger}
                      ratio={entryRatio(entry, ratios)}
                      issuedMonth={issuedMonth}
                      windowLast={win?.last ?? null}
                      todayMonth={todayMonth}
                      includeTest={includeTest}
                    />
                  ))}
                </div>
              ) : null}
              {stable.length ? (
                <div className="space-y-3">
                  <h3 className="text-lg font-semibold text-fred-text">Forecast to stay high</h3>
                  {stableSorted.map((entry) => (
                    <StableCard
                      key={`${entry.rank}-${entry.iso3}-${entry.hazard_code}-${entry.metric}`}
                      entry={entry}
                      hungerTerm={entry === firstHunger}
                      issuedMonth={issuedMonth}
                      includeTest={includeTest}
                    />
                  ))}
                </div>
              ) : null}
              {highlights.length ? (
                <div className="space-y-3" data-testid="hazard-highlights">
                  <h3 className="text-lg font-semibold text-fred-text">Top forecast for each hazard</h3>
                  <div className="grid gap-3 sm:grid-cols-2">
                    {highlights.map((h) => (
                      <HighlightCard
                        key={h.slot}
                        highlight={h}
                        ratio={
                          (h.question_id ? ratios.get(h.question_id) : null) ??
                          h.usual_level_ratio ??
                          null
                        }
                        includeTest={includeTest}
                      />
                    ))}
                  </div>
                </div>
              ) : null}
            </section>

            <aside className="space-y-6">
              {mapRows.length ? (
                <section className="space-y-2">
                  <h2 className="text-base font-semibold text-fred-primary">
                    Forecast for {windowText ?? "the coming six months"}, compared with each
                    country&apos;s usual level
                  </h2>
                  <HomeMap rows={mapRows} includeTest={includeTest} />
                  <p className="text-xs text-fred-muted">
                    Warm colours: Fred forecasts more than usual. Cool colours: less than usual.
                    Select a country to open its page.
                  </p>
                </section>
              ) : null}

              <section className="space-y-2 rounded-lg border border-fred-border bg-fred-surface p-4" data-testid="track-record-card">
                <h2 className="text-base font-semibold text-fred-primary">
                  How good have past forecasts been?
                </h2>
                {trackRecord && (trackRecord.n_checked ?? 0) > 0 ? (
                  <>
                    <p className="text-sm text-fred-text">
                      <span className="text-2xl font-semibold text-fred-primary">
                        {(trackRecord.n_checked ?? 0).toLocaleString("en-GB")}
                      </span>{" "}
                      {trackRecord.n_checkable
                        ? `of ${trackRecord.n_checkable.toLocaleString("en-GB")} forecasts whose first month has ended have been checked against what happened.`
                        : "forecasts checked against what happened."}{" "}
                      Compared with each country&apos;s{" "}
                      <Term term="usual_level">usual level</Term>:
                    </p>
                    {cardRows.length ? (
                      <ul className="space-y-1 text-sm">
                        {cardRows.map((r) => (
                          <li key={r.type.key} className="flex justify-between gap-3">
                            <span className="text-fred-text">
                              {r.type.label} <span className="text-fred-muted">({r.nQuestions})</span>
                            </span>
                            <span className="font-medium text-fred-text">{r.verdict}</span>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="text-sm text-fred-muted">Too early to judge any kind of forecast.</p>
                    )}
                  </>
                ) : content.performance?.plain_summary ? (
                  <p className="text-sm text-fred-text">{content.performance.plain_summary}</p>
                ) : (
                  <p className="text-sm text-fred-muted">Too few forecasts checked yet.</p>
                )}
                <Link href={withTest("/track-record", includeTest)} className="text-sm text-fred-primary underline">
                  Track record
                </Link>
              </section>

              {changeLines.length ? (
                <section className="space-y-2" data-testid="changes">
                  <h2 className="text-base font-semibold text-fred-primary">
                    {entryChanges
                      ? `How this list changed since the ${previousReportMonth ? `${previousReportMonth} ` : "last "}report`
                      : `How the forecast changed since ${issuedMonth ? monthLabel(addMonths(issuedMonth, -1)) : "last month"}`}
                  </h2>
                  <ul className="list-disc space-y-1 pl-5 text-sm text-fred-text">
                    {changeLines.map((c, i) => (
                      <li key={i}>{c}</li>
                    ))}
                  </ul>
                </section>
              ) : null}
            </aside>
          </div>
        </>
      )}
    </div>
  );
}
