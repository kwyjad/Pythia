// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The top half of the Track record page (Dec 2026 prompt 4): "How good are
// Fred's forecasts?" in plain words. Pure: the page fetches, this renders,
// so the tests can render it from fixtures. Every sentence is generated from
// the numbers in lib/track_record.ts; nothing is hard-coded.

import Link from "next/link";

import InfoTooltip, { Term } from "../../../components/InfoTooltip";
import {
  VERDICT_BAND,
  VERDICT_MIN_QUESTIONS,
  LINE_COLORS,
  callLabel,
  reportCard,
  summarySentence,
  totals,
  type ReportCardRow,
  type TrackRecordResponse,
  type Verdict,
} from "../../../lib/track_record";
import type { InterpreterCallEntry, InterpreterPerformance } from "../../../lib/types";
import ProgressCharts from "./ProgressCharts";

const VERDICT_CHIP: Record<Verdict, string> = {
  Better: "border-emerald-300 bg-emerald-50 text-emerald-900",
  "About the same": "border-fred-border bg-fred-bg text-fred-text",
  Worse: "border-red-300 bg-red-50 text-red-900",
  "Worse, improving": "border-amber-300 bg-amber-50 text-amber-900",
  "Too early": "border-fred-border bg-fred-surface text-fred-muted",
};

const VERDICT_TECHNICAL =
  `Paired Brier skill against the country's usual level (__ext_climatology) on the (question, month) cells both scored: ` +
  `Better at +${VERDICT_BAND * 100}% or more, Worse below −${VERDICT_BAND * 100}%, About the same between; ` +
  `Too early under ${VERDICT_MIN_QUESTIONS} questions; Worse, improving when skill rose in each of the last three scored months.`;

const withTest = (href: string, includeTest?: boolean) =>
  includeTest ? `${href}${href.includes("?") ? "&" : "?"}include_test=true` : href;

const longDay = (iso: string | null | undefined): string | null => {
  if (!iso) return null;
  const d = new Date(`${iso.slice(0, 10)}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return null;
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
};

export type TrackRecordTopProps = {
  data: TrackRecordResponse | null;
  performance: InterpreterPerformance | null;
  resolved: number | null;
  eligible: number | null;
  degraded: string[];
  includeTest?: boolean;
};

function ReportCard({ rows }: { rows: ReportCardRow[] }) {
  return (
    <section
      className="rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard"
      aria-labelledby="report-card"
    >
      <h2 id="report-card" className="mb-3 text-xl font-semibold text-fred-text">
        Report card
      </h2>
      <div className="overflow-x-auto">
        <table className="w-full text-sm" data-testid="report-card">
          <thead className="text-left text-xs uppercase tracking-wide text-fred-muted">
            <tr className="border-b border-fred-border">
              <th className="py-2 pr-3">Forecast</th>
              <th className="py-2 pr-3">
                <span className="inline-flex items-center gap-1">
                  Against history
                  <InfoTooltip
                    label="Against history"
                    plain="Whether Fred made less error than the country's usual level would have, on the same questions."
                    technical={VERDICT_TECHNICAL}
                  />
                </span>
              </th>
              <th className="hidden py-2 pr-3 sm:table-cell">What it means</th>
              <th className="py-2 text-right">Checked (n)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.type.key} className="border-b border-fred-border last:border-0">
                <td className="py-2 pr-3 font-medium text-fred-text">
                  {r.type.label}
                  <span className="mt-0.5 block text-xs font-normal text-fred-muted sm:hidden">{r.meaning}</span>
                </td>
                <td className="py-2 pr-3">
                  <span
                    className={`inline-block whitespace-nowrap rounded-full border px-2 py-0.5 text-xs font-semibold ${VERDICT_CHIP[r.verdict]}`}
                  >
                    {r.verdict}
                  </span>
                </td>
                <td className="hidden py-2 pr-3 text-fred-text sm:table-cell">{r.meaning}</td>
                <td className="py-2 text-right tabular-nums">{r.nQuestions}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-fred-muted">
        Checked counts questions compared with the usual level on the same months. Error is the{" "}
        <Term term="brier">Brier score</Term>; <Term term="skill">skill</Term> is how much less error Fred made.
      </p>
    </section>
  );
}

function Bar({ label, value, n, max, color }: { label: string; value: number | null; n: number; max: number; color: string }) {
  const width = value != null && max > 0 ? Math.max(2, (value / max) * 100) : 0;
  return (
    <div className="grid grid-cols-[minmax(0,14rem)_1fr_auto] items-center gap-2 text-sm">
      <span className="truncate text-fred-text">
        {label} <span className="text-fred-muted">({n})</span>
      </span>
      <span className="h-3 rounded-sm bg-fred-bg" aria-hidden="true">
        {value != null ? (
          <span className="block h-3 rounded-sm" style={{ width: `${width}%`, backgroundColor: color }} />
        ) : null}
      </span>
      <span className="w-12 text-right tabular-nums">{value != null ? value.toFixed(3) : "—"}</span>
    </div>
  );
}

function AverageError({ data }: { data: TrackRecordResponse | null }) {
  const by = data?.by_month ?? [];
  const counts = [
    { label: "Fred's forecast", line: "fred" as const },
    { label: "History-based reference", line: "history" as const },
    { label: "Country's usual level", line: "usual" as const },
  ].map((x) => ({ ...x, ...totals(by, "spd", x.line) }));
  const alerts = [
    { label: "Fred's forecast", line: "fred" as const },
    { label: "Country's usual level", line: "usual" as const },
  ].map((x) => ({ ...x, ...totals(by, "binary", x.line) }));
  const maxOf = (xs: Array<{ value: number | null }>) => Math.max(0, ...xs.map((x) => x.value ?? 0));
  return (
    <section className="space-y-3 rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
      <h2 className="text-lg font-semibold text-fred-text">Average error, all checks so far</h2>
      <div className="space-y-1.5">
        <h3 className="text-sm font-medium text-fred-muted">
          <Term term="counts_forecast">How many people (counts)</Term>
        </h3>
        {counts.map((c) => (
          <Bar key={c.line} label={c.label} value={c.value} n={c.n} max={maxOf(counts)} color={LINE_COLORS[c.line]} />
        ))}
      </div>
      <div className="space-y-1.5">
        <h3 className="text-sm font-medium text-fred-muted">
          <Term term="alert_forecast">Yes-or-no alerts</Term>
        </h3>
        {alerts.map((c) => (
          <Bar key={c.line} label={c.label} value={c.value} n={c.n} max={maxOf(alerts)} color={LINE_COLORS[c.line]} />
        ))}
      </div>
      <p className="text-xs text-fred-muted">
        Lower is better. The number in brackets is how many questions each was checked on; the question
        sets differ (the history-based reference covers conflict deaths only), so for comparisons on
        identical questions see Benchmarks below.
      </p>
    </section>
  );
}

function Calls({
  performance,
  names,
  includeTest,
}: {
  performance: InterpreterPerformance | null;
  names: Record<string, string>;
  includeTest?: boolean;
}) {
  const best = (performance?.best_calls ?? []).slice(0, 2);
  const worst = (performance?.worst_calls ?? []).slice(0, 2);
  const item = (side: "best" | "worst", call: InterpreterCallEntry, i: number) => {
    const qid = call.question_ids?.[0];
    const text = side === "best" ? call.what_was_right : call.what_went_wrong;
    return (
      <li key={`${side}-${i}`} className="space-y-1">
        <div
          className={`text-xs font-semibold tracking-wide ${side === "best" ? "text-emerald-800" : "text-red-800"}`}
        >
          {qid ? callLabel(side, qid, names) : side === "best" ? "BEST" : "WORST"}
        </div>
        {text ? <p className="text-sm text-fred-text">{text}</p> : null}
        {qid ? (
          <Link
            href={withTest(`/questions/${encodeURIComponent(qid)}`, includeTest)}
            className="text-sm text-fred-primary underline underline-offset-2"
          >
            See the forecast
          </Link>
        ) : null}
      </li>
    );
  };
  return (
    <section className="space-y-3 rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
      <h2 className="text-lg font-semibold text-fred-text">Best and worst calls this round</h2>
      {best.length || worst.length ? (
        <ul className="space-y-4">
          {best.map((c, i) => item("best", c, i))}
          {worst.map((c, i) => item("worst", c, i))}
        </ul>
      ) : (
        <p className="text-sm text-fred-muted">
          The latest report names no best or worst calls yet; they appear once a scoring round has checked
          enough forecasts.
        </p>
      )}
      <Link
        href={withTest("/track-record?tab=by-run&sort=error#for-researchers", includeTest)}
        className="inline-block text-sm text-fred-primary underline underline-offset-2"
      >
        All calls, best to worst
      </Link>
    </section>
  );
}

export default function TrackRecordTop({
  data,
  performance,
  resolved,
  eligible,
  degraded,
  includeTest,
}: TrackRecordTopProps) {
  const card = reportCard(data?.by_month ?? []);
  const verdictLine = data ? summarySentence(card) : null;
  const lastRound = longDay(data?.last_scored_at);
  return (
    <div className="space-y-6">
      <section className="space-y-3">
        <h1 className="text-3xl font-semibold text-fred-text">How good are Fred&apos;s forecasts?</h1>
        <p className="max-w-3xl text-base leading-relaxed text-fred-text">
          Every forecast is checked once the real figures arrive. Fred is judged against the{" "}
          <Term term="usual_level">country&apos;s usual level</Term>: what the country&apos;s own history
          would have predicted for the same months.
          {verdictLine ? ` ${verdictLine}` : ""}
        </p>
        <p className="text-sm text-fred-muted">
          {resolved != null && eligible != null
            ? `${resolved.toLocaleString("en-GB")} of ${eligible.toLocaleString("en-GB")} forecasts whose first month has ended have been checked against what happened.`
            : "The count of checked forecasts could not be loaded."}
          {lastRound ? ` Last scoring round: ${lastRound}.` : ""}
        </p>
        <p className="text-sm text-fred-muted">
          Scores are early: some outcome data is thin, and the sources used to check floods and cyclones
          changed during 2026.
        </p>
        {degraded.length ? (
          <p role="alert" className="rounded-md border border-amber-400 bg-amber-50 px-3 py-2 text-sm text-amber-900">
            Could not load {degraded.join(", ")} from the API; those parts of the page are empty, not zero.
          </p>
        ) : null}
      </section>

      <ReportCard rows={card} />

      <ProgressCharts initial={data} includeTest={includeTest} />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <AverageError data={data} />
        <Calls performance={performance} names={data?.country_names ?? {}} includeTest={includeTest} />
      </div>
    </div>
  );
}
