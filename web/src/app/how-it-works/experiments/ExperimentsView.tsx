// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The experiments register as a readable page. Pure, so it can be tested
// from a fixture register.

import Link from "next/link";

import {
  ACTIVE_STATUSES,
  FINISHED_STATUSES,
  STATUS_LABELS,
  scopeInWords,
  type Experiment,
} from "../../../lib/experiments_register";
import SystemPageHeader from "../_components/SystemPageHeader";

/** "advice minus no_advice" -> "advice against no advice". */
export function comparisonInWords(comparison: string | null): string | null {
  if (!comparison) return null;
  return comparison
    .replace(/\bminus\b/g, "against")
    .replace(/__/g, " ")
    .replace(/_/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/** "Judged at 40 resolved questions in each arm; review by 15 April 2027." */
export function judgedInWords(e: Experiment): string {
  const parts: string[] = [];
  if (e.minPerArm != null) {
    parts.push(
      e.watch
        ? `Watched from ${e.minPerArm} paired questions`
        : `Judged at ${e.minPerArm} resolved questions in each arm`
    );
  }
  if (e.reviewBy) parts.push(`review by ${formatDate(e.reviewBy)}`);
  if (!parts.length) return "No stopping rule written yet.";
  const text = parts.join("; ");
  return `${text.charAt(0).toUpperCase()}${text.slice(1)}${e.proposed ? " (proposed)" : ""}.`;
}

const MONTHS = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

export function formatDate(iso: string): string {
  const m = /^(\d{4})-(\d{2})(?:-(\d{2}))?$/.exec(iso.trim());
  if (!m) return iso;
  const month = MONTHS[Number(m[2]) - 1];
  if (!month) return iso;
  return m[3] ? `${Number(m[3])} ${month} ${m[1]}` : `${month} ${m[1]}`;
}

const STATUS_CLASS: Record<string, string> = {
  running: "border-fred-primary bg-[#EEF4F7] text-fred-primary",
  decide: "border-amber-400 bg-amber-50 text-amber-900",
  planned: "border-fred-border bg-fred-bg text-fred-text",
  decided: "border-fred-border bg-fred-bg text-fred-muted",
  abandoned: "border-fred-border bg-fred-bg text-fred-muted",
};

function ExperimentCard({ e }: { e: Experiment }) {
  const scope = scopeInWords(e.scope);
  const compared = comparisonInWords(e.comparison);
  return (
    <li
      className="space-y-2 rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard"
      data-testid="experiment"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <h3 className="text-base font-semibold text-fred-text">{e.title}</h3>
        <span
          className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
            STATUS_CLASS[e.status] ?? "border-fred-border bg-fred-bg text-fred-text"
          }`}
        >
          {STATUS_LABELS[e.status] ?? e.status}
        </span>
      </div>
      {e.hypothesis ? <p className="text-sm text-fred-text">{e.hypothesis}</p> : null}
      <dl className="grid gap-x-4 gap-y-1 text-sm sm:grid-cols-[10rem_1fr]">
        {compared ? (
          <>
            <dt className="font-medium text-fred-muted">What is compared</dt>
            <dd className="text-fred-text">{compared}</dd>
          </>
        ) : null}
        {scope ? (
          <>
            <dt className="font-medium text-fred-muted">Which forecasts</dt>
            <dd className="text-fred-text">{scope}</dd>
          </>
        ) : null}
        <dt className="font-medium text-fred-muted">When it is judged</dt>
        <dd className="text-fred-text">{judgedInWords(e)}</dd>
        {e.decisionOutcome ? (
          <>
            <dt className="font-medium text-fred-muted">Decision</dt>
            <dd className="text-fred-text">
              {e.decisionDate ? `${formatDate(e.decisionDate)}: ` : ""}
              {e.decisionOutcome}
            </dd>
          </>
        ) : null}
      </dl>
    </li>
  );
}

export default function ExperimentsView({
  experiments,
  registerRead,
  overviewExperiments = null,
}: {
  experiments: Experiment[];
  registerRead: boolean;
  /** Experiments the technical description lists (one per row of its table). */
  overviewExperiments?: number | null;
}) {
  const active = experiments.filter((e) => ACTIVE_STATUSES.has(e.status));
  const finished = experiments.filter((e) => FINISHED_STATUSES.has(e.status));
  const order = ["decide", "running", "planned"];
  active.sort((a, b) => order.indexOf(a.status) - order.indexOf(b.status));
  const running = experiments.filter((e) => e.status === "running" || e.status === "decide").length;

  return (
    <div className="mx-auto max-w-[1240px] space-y-6">
      <SystemPageHeader
        title="Experiments"
        intro={
          <>
            Fred tests changes to itself before adopting them: a share of
            questions gets the change, the rest do not, and the two are
            compared once enough of them have been checked against what
            happened. Each test is written down in advance, with when and how
            it will be judged. This page lists them from the register. Current
            results are in the monthly analysis reports on the{" "}
            <Link href="/track-record?tab=reports" className="font-medium text-fred-primary underline">
              Track record
            </Link>{" "}
            page.
          </>
        }
      />
      {!registerRead ? (
        <p role="status" className="rounded-md border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          The experiments register could not be read.
        </p>
      ) : (
        <>
          <p className="text-sm font-medium text-fred-text" data-testid="running-count">
            {overviewExperiments != null
              ? `${overviewExperiments} experiment${overviewExperiments === 1 ? "" : "s"} running now, judged through ${running} registered comparison${running === 1 ? "" : "s"}`
              : `${running} registered comparison${running === 1 ? "" : "s"} running now`}
            {active.length > running ? `, ${active.length - running} starting soon` : ""}.
          </p>
          <ul className="grid gap-4 lg:grid-cols-2">
            {active.map((e) => (
              <ExperimentCard key={e.id} e={e} />
            ))}
          </ul>
          {finished.length > 0 ? (
            <details className="rounded-lg border border-fred-border bg-fred-surface p-4">
              <summary className="cursor-pointer text-[15px] font-medium text-fred-primary">
                Show finished experiments ({finished.length})
              </summary>
              <ul className="mt-4 grid gap-4 lg:grid-cols-2">
                {finished.map((e) => (
                  <ExperimentCard key={e.id} e={e} />
                ))}
              </ul>
            </details>
          ) : null}
        </>
      )}
    </div>
  );
}
