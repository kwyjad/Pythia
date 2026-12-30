// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The How it works page (Dec 2026 redesign, prompt 5). Pure: page.tsx loads
// the overview, decks, register and run summary and hands them in, so every
// section can be tested from fixtures and a failed call only removes the
// figure it would have supplied.

import Link from "next/link";
import type { ReactNode } from "react";

import { Term } from "../../../components/InfoTooltip";
import type { Deck } from "../../../lib/decks";
import type { RunSummaryResponse } from "../../../lib/types";
import type { CycleItem, ForecastRow } from "../../../lib/overview_sections";
import { PANEL_SIZE_WORD } from "../../../lib/public_names";
import { experimentsFigure } from "../../../lib/overview_sections";
import { renderSimpleMarkdown } from "../../../lib/simple_markdown";
import DecksPanel from "./DecksPanel";

export const GITHUB_URL = "https://github.com/kwyjad/Pythia";
export const LINKEDIN_URL = "https://www.linkedin.com/in/kevinwyjad/";

export const SYSTEM_PAGES = {
  latestRun: "/how-it-works/latest-run",
  scan: "/how-it-works/scan",
  dataSources: "/how-it-works/data-sources",
  deepResearch: "/how-it-works/deep-research",
  costs: "/how-it-works/costs",
  downloads: "/how-it-works/downloads",
  experiments: "/how-it-works/experiments",
  technical: "/how-it-works/technical",
  prompts: "/how-it-works/prompts",
} as const;

/** The live figures the "Look inside" cards show; any may be missing. */
export interface LiveFigures {
  countriesScanned: number | null;
  questionsForecast: number | null;
  modelErrorRate: number | null;
  lastRunCostUsd: number | null;
  /** Registered comparisons running (docs/experiments_register.yml). */
  testsRunning: number | null;
  /** Experiments "Fred in brief" lists as running (docs/fred_overview.md). */
  experimentsRunning: number | null;
}

export const EMPTY_FIGURES: LiveFigures = {
  countriesScanned: null,
  questionsForecast: null,
  modelErrorRate: null,
  lastRunCostUsd: null,
  testsRunning: null,
  experimentsRunning: null,
};

/** The Look inside figures from the run summary; a missing run gives none. */
export function figuresFrom(
  summary: RunSummaryResponse | null,
  testsRunning: number | null,
  experimentsRunning: number | null = null
): LiveFigures {
  const figures: LiveFigures = { ...EMPTY_FIGURES, testsRunning, experimentsRunning };
  if (!summary || summary.has_run === false) return figures;
  const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
  figures.countriesScanned = num(summary.coverage?.countries_scanned);
  figures.questionsForecast = num(summary.coverage?.total_questions);
  const calls = num(summary.llm_health?.total_calls);
  const errors = num(summary.llm_health?.errors);
  figures.modelErrorRate =
    calls && errors != null ? errors / calls : num(summary.llm_health?.error_rate);
  figures.lastRunCostUsd = num(summary.cost?.total_usd);
  return figures;
}

const capitalise = (t: string | undefined) =>
  t ? `${t.charAt(0).toUpperCase()}${t.slice(1)}` : "";

const CYCLE_COLUMNS = [
  { when: "11th of the month", title: "Check past forecasts", color: "#156082" },
  { when: "13th", title: "Make new forecasts", color: "#80350E" },
  { when: "After that", title: "Second opinion and report", color: "#5B7F3A" },
  { when: "Every week", title: "Keep data fresh", color: "#6B7280" },
];

/** Used only when the overview's monthly cycle cannot be read. */
const CYCLE_FALLBACK = [
  "Fred refreshes the data it grades against, settles past forecasts, scores them and adjusts how it forecasts.",
  "Fred scans every country and hazard, chooses its questions and sends them to its AI models; forecasts usually finish by the 17th.",
  "A research agent re-forecasts some questions from the open web, Fred writes a plain-language report, and everything is published.",
  "Fast-moving feeds are refreshed: conflict forecasts, disaster alerts, humanitarian reports and news indicators.",
];

const STEPS: { title: string; text: ReactNode; href: string; linkText: string }[] = [
  {
    title: "Gather evidence",
    text: "Fred searches the web and its data feeds for each country and hazard: what is happening now, and what could change it.",
    href: SYSTEM_PAGES.scan,
    linkText: "Scan and break check",
  },
  {
    title: "Check for a break",
    text: (
      <>
        An AI model judges whether the coming months may break from the
        country&apos;s usual pattern, and how likely and how large a{" "}
        <Term term="regime_change">break</Term> would be.
      </>
    ),
    href: SYSTEM_PAGES.scan,
    linkText: "Scan and break check",
  },
  {
    title: "Triage",
    text: (
      <>
        Another model gives each hazard a{" "}
        <Term term="triage">triage</Term> score for how serious it is now.
        Flagged or serious hazards become forecast questions; the rest are not
        forecast.
      </>
    ),
    href: SYSTEM_PAGES.scan,
    linkText: "Scan and break check",
  },
  {
    title: "Forecast",
    text: (
      <>
        A <Term term="track1">full panel</Term> of {PANEL_SIZE_WORD} AI models forecasts the
        flagged questions; a single model forecasts the others. Each gives the
        chance of each range of impact, month by month, for six months.
      </>
    ),
    href: SYSTEM_PAGES.latestRun,
    linkText: "Latest run",
  },
  {
    title: "Combine",
    text: (
      <>
        The panel&apos;s answers are averaged into one forecast. For conflict
        deaths that average is <Term term="blended">blended</Term> with the
        country&apos;s own history of monthly deaths.
      </>
    ),
    href: "/track-record",
    linkText: "Track record",
  },
  {
    title: "Check later",
    text: "When the months have passed, Fred scores each forecast against what happened and uses the scores to adjust how it forecasts next time.",
    href: "/track-record",
    linkText: "Track record",
  },
];

const fmtInt = (n: number | null) => (n == null ? null : n.toLocaleString("en-US"));
const fmtPct = (r: number | null) => (r == null ? null : `${(r * 100).toFixed(1)}%`);
const fmtUsd = (n: number | null) =>
  n == null ? null : `$${n.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;

interface LookInsideCard {
  title: string;
  href: string;
  text: string;
  figures: string[];
}

export function lookInsideCards(f: LiveFigures): LookInsideCard[] {
  const latest: string[] = [];
  if (f.countriesScanned != null) latest.push(`${fmtInt(f.countriesScanned)} countries scanned`);
  if (f.questionsForecast != null) latest.push(`${fmtInt(f.questionsForecast)} questions forecast`);
  if (f.modelErrorRate != null) latest.push(`${fmtPct(f.modelErrorRate)} of model calls failed`);
  return [
    {
      title: "Latest run",
      href: SYSTEM_PAGES.latestRun,
      text: "What the most recent monthly run produced, on a map and in a table.",
      figures: latest,
    },
    {
      title: "Scan and break check",
      href: SYSTEM_PAGES.scan,
      text: "The scan scores and break-check results for every country and hazard.",
      figures: [],
    },
    {
      title: "Data sources",
      href: SYSTEM_PAGES.dataSources,
      text: "Every source Fred reads, with its latest rows.",
      figures: [],
    },
    {
      title: "Deep research (Sibyl)",
      href: SYSTEM_PAGES.deepResearch,
      text: "The research agent's second opinions, beside the main forecasts.",
      figures: [],
    },
    {
      title: "Experiments",
      href: SYSTEM_PAGES.experiments,
      text: "What Fred is testing about itself, and when each test is judged.",
      figures: (() => {
        const text = experimentsFigure(f.experimentsRunning, f.testsRunning);
        return text ? [`${text} running now`] : [];
      })(),
    },
    {
      title: "Costs",
      href: SYSTEM_PAGES.costs,
      text: "What Fred spends on AI models and web search.",
      figures: f.lastRunCostUsd != null ? [`Last run: ${fmtUsd(f.lastRunCostUsd)}`] : [],
    },
  ];
}

const CARD = "rounded-lg border border-fred-border bg-fred-surface p-5 shadow-fredCard";
const LINK = "font-medium text-fred-primary underline underline-offset-2 hover:text-fred-secondary";

export interface HowItWorksViewProps {
  cycle: CycleItem[];
  forecastRows: ForecastRow[];
  limitsMd: string | null;
  decks: Deck[];
  figures: LiveFigures;
}

export default function HowItWorksView({
  cycle,
  forecastRows,
  limitsMd,
  decks,
  figures,
}: HowItWorksViewProps) {
  const overviewDeck = decks.find((d) => d.number === 0);
  const overviewDeckHref = overviewDeck?.viewUrl ?? overviewDeck?.downloadUrl ?? "#slides";
  const overviewDeckExternal = Boolean(overviewDeck?.viewUrl ?? overviewDeck?.downloadUrl);

  return (
    <div className="mx-auto max-w-[1240px] space-y-12">
      {/* 1. Intro */}
      <section className="grid gap-6 md:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <div className="space-y-4">
          <h1 className="text-3xl font-semibold text-fred-text">How Fred works</h1>
          <p className="text-base text-fred-text">
            Fred is an automated, experimental system that forecasts
            humanitarian impact. Each month it looks at about 120 countries and
            asks how many people floods, storms, conflict and food crises will
            affect over the next six months. AI models make the forecasts. Fred
            then checks each one against what happened and uses the results to
            adjust how it forecasts.
          </p>
          <p className="text-base text-fred-text">
            No person reviews the forecasts before they are published. Fred
            exists to test whether AI can do this work well. Until the track
            record says it can, treat its forecasts as unproven.
          </p>
        </div>
        <aside className={`${CARD} self-start`} aria-labelledby="start-here">
          <h2 id="start-here" className="text-lg font-semibold text-fred-text">
            Start here
          </h2>
          <ul className="mt-3 space-y-2 text-[15px]">
            <li>
              <a
                href={overviewDeckHref}
                className={LINK}
                {...(overviewDeckExternal
                  ? { target: "_blank", rel: "noopener noreferrer" }
                  : {})}
              >
                Overview slides (10 min)
              </a>
            </li>
            <li>
              <Link href={SYSTEM_PAGES.technical} className={LINK}>
                Full technical description
              </Link>
            </li>
          </ul>
        </aside>
      </section>

      {/* 2. The monthly cycle */}
      <section aria-labelledby="monthly-cycle" className="space-y-4">
        <h2 id="monthly-cycle" className="text-2xl font-semibold text-fred-text">
          The monthly cycle
        </h2>
        <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {CYCLE_COLUMNS.map((col, i) => (
            <li
              key={col.title}
              className="rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard"
              style={{ borderTop: `4px solid ${col.color}` }}
            >
              <p className="text-xs font-semibold uppercase tracking-wide text-fred-muted">
                {col.when}
              </p>
              <h3 className="mt-1 text-lg font-semibold text-fred-text">{col.title}</h3>
              <p className="mt-2 text-sm text-fred-text">{capitalise(cycle[i]?.text) || CYCLE_FALLBACK[i]}</p>
            </li>
          ))}
        </ol>
      </section>

      {/* 3. How one forecast is made */}
      <section aria-labelledby="one-forecast" className="space-y-4">
        <h2 id="one-forecast" className="text-2xl font-semibold text-fred-text">
          How one forecast is made
        </h2>
        <ol className="grid gap-4 md:grid-cols-3 xl:grid-cols-6">
          {STEPS.map((step, i) => (
            <li key={step.title} className={`${CARD} flex flex-col gap-2 p-4`}>
              <span
                aria-hidden="true"
                className="flex h-7 w-7 items-center justify-center rounded-full bg-fred-primary text-sm font-semibold text-white"
              >
                {i + 1}
              </span>
              <h3 className="text-base font-semibold text-fred-text">{step.title}</h3>
              <p className="flex-1 text-sm text-fred-text">{step.text}</p>
              <Link href={step.href} className={`${LINK} text-sm`}>
                {step.linkText}
              </Link>
            </li>
          ))}
        </ol>
      </section>

      {/* 4. What Fred forecasts, and how it is checked */}
      <section aria-labelledby="what-forecast" className="space-y-4">
        <h2 id="what-forecast" className="text-2xl font-semibold text-fred-text">
          What Fred forecasts, and how it is checked
        </h2>
        {forecastRows.length > 0 ? (
          <div className="overflow-x-auto rounded-lg border border-fred-border bg-fred-surface shadow-fredCard">
            <table className="min-w-[640px] text-left text-sm">
              <thead>
                <tr>
                  <th scope="col" className="px-4 py-2 font-semibold text-fred-text">Forecast</th>
                  <th scope="col" className="px-4 py-2 font-semibold text-fred-text">The question</th>
                  <th scope="col" className="px-4 py-2 font-semibold text-fred-text">Checked against</th>
                </tr>
              </thead>
              <tbody>
                {forecastRows.map((r) => (
                  <tr key={r.forecast} className="border-t border-fred-border align-top">
                    <th scope="row" className="px-4 py-2 font-medium text-fred-text">{r.forecast}</th>
                    <td className="px-4 py-2 text-fred-text">{r.question}</td>
                    <td className="px-4 py-2 text-fred-text">{r.checkedAgainst}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="text-sm text-fred-text">
            The table could not be loaded. See the{" "}
            <Link href={SYSTEM_PAGES.technical} className={LINK}>
              technical description
            </Link>
            .
          </p>
        )}
      </section>

      {/* 5. Look inside the system */}
      <section aria-labelledby="look-inside" className="space-y-4">
        <h2 id="look-inside" className="text-2xl font-semibold text-fred-text">
          Look inside the system
        </h2>
        <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {lookInsideCards(figures).map((card) => (
            <li key={card.title}>
              <Link
                href={card.href}
                className="block h-full rounded-lg border border-fred-border bg-fred-surface p-5 text-fred-text no-underline shadow-fredCard hover:border-fred-primary"
              >
                <h3 className="text-lg font-semibold text-fred-primary">{card.title}</h3>
                <p className="mt-1 text-sm text-fred-text">{card.text}</p>
                {card.figures.length > 0 ? (
                  <p className="mt-3 text-sm font-semibold text-fred-text" data-testid="live-figure">
                    {card.figures.join(" · ")}
                  </p>
                ) : null}
              </Link>
            </li>
          ))}
        </ul>
      </section>

      {/* 6. Slides, researchers, limits */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <DecksPanel decks={decks} />
        <div className="space-y-6">
          <section aria-labelledby="for-researchers" className={CARD}>
            <h2 id="for-researchers" className="text-xl font-semibold text-fred-text">
              For researchers
            </h2>
            <ul className="mt-3 space-y-2 text-[15px]">
              <li>
                <Link href={SYSTEM_PAGES.technical} className={LINK}>
                  Technical description
                </Link>{" "}
                <span className="text-sm text-fred-muted">with past versions</span>
              </li>
              <li>
                <Link href={SYSTEM_PAGES.prompts} className={LINK}>
                  Every AI prompt
                </Link>{" "}
                <span className="text-sm text-fred-muted">with past versions</span>
              </li>
              <li>
                <Link href="/interpreter" className={LINK}>
                  Full forecast report
                </Link>
              </li>
              <li>
                <Link href={SYSTEM_PAGES.downloads} className={LINK}>
                  Downloads
                </Link>
              </li>
              <li>
                <a href={GITHUB_URL} target="_blank" rel="noopener noreferrer" className={LINK}>
                  Source code on GitHub
                </a>{" "}
                <span className="text-sm text-fred-muted">(non-commercial licence)</span>
              </li>
            </ul>
          </section>
          <section
            id="limits"
            aria-labelledby="limits-heading"
            className={`${CARD} scroll-mt-20`}
          >
            <h2 id="limits-heading" className="text-xl font-semibold text-fred-text">
              What Fred cannot see yet
            </h2>
            <div className="mt-2 text-sm text-fred-text">
              {limitsMd ? (
                renderSimpleMarkdown(limitsMd)
              ) : (
                <p>
                  This list could not be loaded. See the{" "}
                  <Link href={SYSTEM_PAGES.technical} className={LINK}>
                    technical description
                  </Link>
                  .
                </p>
              )}
            </div>
          </section>
        </div>
      </section>

      {/* 7. Closing */}
      <section className={`${CARD} flex flex-wrap items-center justify-between gap-4`}>
        <p className="max-w-2xl text-[15px] text-fred-text">
          Fred is built and run by Kevin Wyjad as a personal research project.
          If you want to talk or collaborate, get in touch.
        </p>
        <div className="flex gap-3">
          <a
            href={LINKEDIN_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-h-[44px] items-center rounded-md bg-fred-primary px-4 text-sm font-semibold text-white no-underline hover:opacity-90 hover:text-white"
          >
            LinkedIn
          </a>
          <a
            href={GITHUB_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-h-[44px] items-center rounded-md border border-fred-primary px-4 text-sm font-semibold text-fred-primary no-underline hover:bg-fred-bg"
          >
            GitHub
          </a>
        </div>
      </section>
    </div>
  );
}
