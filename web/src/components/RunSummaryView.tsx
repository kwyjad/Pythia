"use client";

import type { RunSummaryResponse, RunSummaryRcByHazard } from "../lib/types";
import InfoTooltip from "./InfoTooltip";
import KpiCard from "./KpiCard";

const HAZARD_LABELS: Record<string, string> = {
  ACE: "Armed Conflict",
  FL: "Flood",
  DR: "Drought",
  TC: "Tropical Cyclone",
  DI: "Displacement Inflow",
};

const RC_COLORS: Record<string, { bg: string; text: string; light: string }> = {
  L0: { bg: "bg-teal-600", text: "text-white", light: "bg-teal-50" },
  L1: { bg: "bg-amber-500", text: "text-white", light: "bg-amber-50" },
  L2: { bg: "bg-orange-500", text: "text-white", light: "bg-orange-50" },
  L3: { bg: "bg-red-600", text: "text-white", light: "bg-red-50" },
};

const RC_LEVEL_LABELS: Record<string, string> = {
  L0: "baseline",
  L1: "watch",
  L2: "elevated",
  L3: "critical",
};

type Props = {
  data: RunSummaryResponse;
};

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded-lg border border-fred-secondary bg-fred-surface p-5 shadow-fredCard">
      <h3 className="mb-4 text-sm font-semibold uppercase tracking-wide text-fred-muted">
        {title}
      </h3>
      {children}
    </div>
  );
}

// ---- 1. Run summary KPI row ----
function KpiRow({ data }: Props) {
  const errPct =
    data.llm_health.total_calls > 0
      ? ((data.llm_health.errors / data.llm_health.total_calls) * 100).toFixed(1)
      : "0.0";

  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
      <KpiCard
        label="Total forecasts"
        value={data.coverage.total_questions.toLocaleString()}
      />
      <KpiCard
        label="Countries forecasted"
        value={
          <span>
            {data.coverage.countries_with_forecasts}
            <span className="ml-1 text-sm font-normal text-fred-muted">
              of {data.coverage.countries_scanned} scanned
            </span>
          </span>
        }
      />
      <KpiCard
        label={
          <span className="inline-flex items-center gap-1">
            Full panel models
            <InfoTooltip
              label="full panel models"
              plain="How many of the panel's AI models produced forecasts, out of how many should have."
              technical="Distinct LLM models that produced forecasts for Track 1 (full ensemble) questions. Expected count is from the ensemble configuration."
            />
          </span>
        }
        value={`${data.ensemble.ok} / ${data.ensemble.expected}`}
      />
      <KpiCard
        label="Run cost"
        value={
          <span>
            ${data.cost.total_usd.toFixed(2)}
            <span className="ml-1 text-sm font-normal text-fred-muted">
              {data.cost.total_tokens.toLocaleString()} tokens
            </span>
          </span>
        }
      />
      <KpiCard
        label="Model errors"
        value={
          <span>
            {data.llm_health.errors}
            <span className="ml-1 text-sm font-normal text-fred-muted">
              {errPct}% of {data.llm_health.total_calls.toLocaleString()} calls
            </span>
          </span>
        }
      />
    </div>
  );
}

// ---- 2. Coverage funnel ----
function CoverageFunnel({ data }: Props) {
  const c = data.coverage;
  const steps = [
    { label: "countries scanned", value: c.countries_scanned, color: "bg-fred-primary" },
    { label: "country/hazard pairs assessed", value: c.hazard_pairs_assessed, color: "bg-fred-primary/80" },
    { label: "country/hazard pairs with questions", value: c.pairs_with_questions, color: "bg-fred-primary/60" },
    { label: "forecast questions", value: c.total_questions, color: "bg-fred-primary/40" },
  ];
  const maxVal = Math.max(...steps.map((s) => s.value), 1);

  return (
    <Section title="Coverage funnel">
      <div className="space-y-2">
        {steps.map((step, i) => (
          <div key={i} className="flex items-center gap-3">
            <div
              className={`${step.color} flex items-center rounded px-3 py-1.5 text-sm font-semibold text-white`}
              style={{ width: `${Math.max((step.value / maxVal) * 100, 20)}%` }}
            >
              {step.value.toLocaleString()} {step.label}
            </div>
            {i < steps.length - 1 && (
              <span className="text-fred-muted">&rarr;</span>
            )}
          </div>
        ))}
      </div>
      <div className="mt-3 space-y-1.5 text-xs text-fred-muted">
        <p>
          {c.seasonal_screenouts.toLocaleString()} country/hazard pairs seasonally screened out
          {" · "}
          {c.acled_low_activity.toLocaleString()} country/hazard pairs with quiet conflict (ACLED low activity)
          {" · "}
          {c.triaged_quiet.toLocaleString()} country/hazard pairs triaged quiet
          {" · "}
          {c.countries_no_questions.toLocaleString()} countries with no questions generated
        </p>
        <p>
          Each country/hazard pair can produce multiple forecast questions because
          different metrics apply to each hazard type. For example, an Armed
          Conflict (ACE) pair generates a Fatalities question, and a People
          Affected (conflict displacement) question only where IDMC reports the
          country regularly. Flood and Tropical Cyclone pairs each produce a People
          Affected question and an Event Occurrence question. Drought pairs
          produce a Phase 3+ Population question (for FEWS NET countries) or an
          Event Occurrence question.
        </p>
      </div>
    </Section>
  );
}

// ---- 3. Forecasts by metric grid ----
function MetricGrid({ data }: Props) {
  const METRIC_INFO: Record<string, { plain: string; technical: string } | undefined> = {
    PA: {
      plain: "Drought is forecast as people in crisis-level hunger, not people affected.",
      technical: "Drought forecasts use the Phase 3+ population metric (PHASE3PLUS_IN_NEED) instead of people affected (PA).",
    },
  };

  return (
    <Section title="Forecasts by metric">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {data.metrics.map((m) => (
          <div
            key={m.metric}
            className="rounded-lg border border-fred-secondary/70 bg-fred-bg p-4"
          >
            <div className="flex items-center gap-1 text-xs uppercase tracking-wide text-fred-muted">
              {m.label}
              {METRIC_INFO[m.metric] && (
                <InfoTooltip
                  label={m.label}
                  plain={METRIC_INFO[m.metric]!.plain}
                  technical={METRIC_INFO[m.metric]!.technical}
                />
              )}
            </div>
            <div className="mt-1 text-3xl font-bold text-fred-primary">
              {m.questions}
            </div>
            <div className="mt-0.5 text-xs text-fred-muted">
              {m.countries} {m.countries === 1 ? "country" : "countries"}
            </div>
            <div className="mt-2 flex flex-wrap gap-1">
              {m.hazards.map((h) => (
                <span
                  key={h.hazard_code}
                  className="inline-block rounded-full bg-fred-primary/10 px-2 py-0.5 text-xs font-medium text-fred-primary"
                >
                  {HAZARD_LABELS[h.hazard_code] ?? h.hazard_code} ({h.count})
                </span>
              ))}
            </div>
          </div>
        ))}
      </div>
    </Section>
  );
}

// ---- 4. RC assessment ----
function RcBar({ levels }: { levels: Record<string, number> }) {
  const total = Object.values(levels).reduce((a, b) => a + b, 0);
  if (total === 0) return null;

  return (
    <div className="flex h-8 w-full overflow-hidden rounded">
      {(["L0", "L1", "L2", "L3"] as const).map((key) => {
        const val = levels[key] ?? 0;
        if (val === 0) return null;
        const pct = (val / total) * 100;
        return (
          <div
            key={key}
            className={`${RC_COLORS[key].bg} ${RC_COLORS[key].text} flex items-center justify-center text-xs font-semibold`}
            style={{ width: `${pct}%`, minWidth: val > 0 ? "28px" : 0 }}
            title={`${key} ${RC_LEVEL_LABELS[key]}: ${val}`}
          >
            {pct > 5 ? val : ""}
          </div>
        );
      })}
    </div>
  );
}

function RcHazardTable({ rows }: { rows: RunSummaryRcByHazard[] }) {
  if (rows.length === 0) return null;

  return (
    <table className="mt-4 w-full text-sm">
      <thead>
        <tr className="border-b border-fred-border text-left text-xs uppercase tracking-wide text-fred-muted">
          <th className="pb-2 pr-4">Hazard</th>
          <th className="pb-2 px-2 text-right">L0</th>
          <th className="pb-2 px-2 text-right">L1</th>
          <th className="pb-2 px-2 text-right">L2</th>
          <th className="pb-2 px-2 text-right">L3</th>
          <th className="pb-2 pl-4 text-right">L1+ rate</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => {
          const rowTotal = row.L0 + row.L1 + row.L2 + row.L3;
          const l1PlusRate =
            rowTotal > 0
              ? (((row.L1 + row.L2 + row.L3) / rowTotal) * 100).toFixed(1)
              : "0.0";
          return (
            <tr key={row.hazard_code} className="border-b border-fred-border/50">
              <td className="py-1.5 pr-4 font-medium text-fred-text">
                {HAZARD_LABELS[row.hazard_code] ?? row.hazard_code} ({row.hazard_code})
              </td>
              {(["L0", "L1", "L2", "L3"] as const).map((key) => (
                <td
                  key={key}
                  className={`py-1.5 px-2 text-right ${row[key] > 0 ? RC_COLORS[key].light : ""}`}
                >
                  {row[key]}
                </td>
              ))}
              <td className="py-1.5 pl-4 text-right font-medium">{l1PlusRate}%</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function RcAssessment({ data }: Props) {
  const rc = data.rc_assessment;
  const l1Plus = rc.levels.L1 + rc.levels.L2 + rc.levels.L3;

  return (
    <Section title="Break check">
      <p className="mb-3 text-xs text-fred-muted">
        The break check asks, for each country and hazard, whether the coming
        months may break from the usual pattern, and gives a level from 0 (no
        break expected) to 3. Flagged pairs (level 1 or higher) go to the full
        panel of models (Track 1); the rest can go to a single model (Track 2).
        Technically this is the regime-change (RC) assessment: likelihood
        times magnitude.
      </p>
      <RcBar levels={rc.levels} />
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-fred-muted">
        {(["L0", "L1", "L2", "L3"] as const).map((key) => (
          <span key={key} className="inline-flex items-center gap-1">
            <span className={`inline-block h-2.5 w-2.5 rounded-sm ${RC_COLORS[key].bg}`} />
            {key} {RC_LEVEL_LABELS[key]} ({rc.levels[key]} pairs)
            {key !== "L0" && rc.countries_by_level[key] > 0 && (
              <span className="text-fred-muted">
                · {rc.countries_by_level[key]}{" "}
                <span className="inline-flex items-center gap-0.5">
                  countries
                  <InfoTooltip
                    label="countries at this level"
                    plain={`Countries whose strongest break-check level across all hazards is ${key}.`}
                    technical={`Countries whose highest RC level across all hazards is ${key}.`}
                  />
                </span>
              </span>
            )}
          </span>
        ))}
      </div>
      <p className="mt-2 text-xs text-fred-muted">
        {rc.total_assessed.toLocaleString()} country/hazard pairs assessed
        {" · "}
        {l1Plus} flagged and sent to the full panel
        {" · "}
        Flagged: {(rc.l1_plus_rate * 100).toFixed(1)}%
      </p>
      <RcHazardTable rows={rc.by_hazard} />
    </Section>
  );
}

// ---- 5. Triage ----
function TriageSection({ data }: Props) {
  const c = data.coverage;
  const totalPairs = c.hazard_pairs_assessed + c.seasonal_screenouts + c.acled_low_activity;
  const forecasted = c.pairs_with_questions;
  const quiet = c.triaged_quiet;

  const segments = [
    { label: "forecasted", count: forecasted, color: "bg-fred-primary" },
    { label: "quiet (no forecast)", count: quiet, color: "bg-slate-400" },
    { label: "seasonal screen-out", count: c.seasonal_screenouts, color: "bg-sky-300" },
    { label: "quiet conflict", count: c.acled_low_activity, color: "bg-amber-300" },
  ];
  const total = segments.reduce((a, s) => a + s.count, 0) || 1;

  return (
    <Section title="Triage">
      <p className="mb-3 text-xs text-fred-muted">
        Each country/hazard pair is triaged based on RC level, data availability,
        seasonality, and conflict activity. Pairs that pass triage generate
        forecast questions; others are screened out.
      </p>
      <div className="flex h-7 w-full overflow-hidden rounded">
        {segments.map((seg) => {
          if (seg.count === 0) return null;
          const pct = (seg.count / total) * 100;
          return (
            <div
              key={seg.label}
              className={`${seg.color} flex items-center justify-center text-[10px] font-semibold text-white`}
              style={{ width: `${pct}%`, minWidth: seg.count > 0 ? "24px" : 0 }}
              title={`${seg.label}: ${seg.count}`}
            >
              {pct > 6 ? seg.count : ""}
            </div>
          );
        })}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-fred-muted">
        {segments.map((seg) => (
          <span key={seg.label} className="inline-flex items-center gap-1">
            <span className={`inline-block h-2.5 w-2.5 rounded-sm ${seg.color}`} />
            {seg.label} ({seg.count})
          </span>
        ))}
      </div>
      <p className="mt-2 text-xs text-fred-muted">
        {totalPairs.toLocaleString()} total country/hazard pairs
        {" · "}
        {c.seasonal_screenouts} seasonal screen-outs
        {" · "}
        {c.acled_low_activity} quiet conflict (ACLED low activity)
        {" · "}
        {c.countries_no_questions} countries with no questions generated
      </p>
    </Section>
  );
}

// ---- 6. Track split ----
function TrackSplit({ data }: Props) {
  const t = data.tracks;

  return (
    <Section title="Full panel and single model">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="rounded-lg border border-fred-primary/30 bg-fred-primary/5 p-4">
          <div className="text-xs font-semibold uppercase tracking-wide text-fred-primary">
            Full panel (Track 1)
          </div>
          <div className="mt-1 text-2xl font-bold text-fred-primary">
            {t.track1.questions} questions
          </div>
          <div className="mt-0.5 text-xs text-fred-muted">
            {t.track1.models} models · {t.track1.countries} countries · scenarios generated
          </div>
        </div>
        <div className="rounded-lg border border-fred-secondary/30 bg-fred-secondary/5 p-4">
          <div className="text-xs font-semibold uppercase tracking-wide text-fred-secondary">
            Single model (Track 2)
          </div>
          <div className="mt-1 text-2xl font-bold text-fred-secondary">
            {t.track2.questions} questions
          </div>
          <div className="mt-0.5 text-xs text-fred-muted">
            {t.track2.model ?? "Single model"} · {t.track2.countries} countries
          </div>
        </div>
      </div>
    </Section>
  );
}

// ---- 6b. Sibyl parallel track ----
function SibylSection({ data }: Props) {
  const s = data.sibyl;
  if (!s) {
    return null;
  }

  return (
    <Section title="Deep research (Sibyl)">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-lg border border-indigo-500/30 bg-indigo-500/5 p-4">
          <div className="text-xs font-semibold uppercase tracking-wide text-indigo-600">
            Coverage
          </div>
          <div className="mt-1 text-2xl font-bold text-indigo-600">
            {s.n_forecast} / {s.n_selected}
          </div>
          <div className="mt-0.5 text-xs text-fred-muted">
            top-volatility questions forecast · {s.n_skipped} skipped
          </div>
        </div>
        <div className="rounded-lg border border-fred-secondary/30 bg-fred-secondary/5 p-4">
          <div className="text-xs font-semibold uppercase tracking-wide text-fred-secondary">
            Run cost
          </div>
          <div className="mt-1 text-2xl font-bold text-fred-secondary">
            ${s.run_cost_usd.toFixed(2)}
          </div>
          <div className="mt-0.5 text-xs text-fred-muted">
            Opus ${s.opus_cost_usd.toFixed(2)} · Brave ${s.brave_cost_usd.toFixed(2)}
            {s.extraction_cost_usd ? ` · extraction $${s.extraction_cost_usd.toFixed(2)}` : ""}
            {s.shadow_cost_usd ? ` · shadow arm $${s.shadow_cost_usd.toFixed(2)}` : ""}
            {` · K=${s.k} · ${s.aggregation ?? "?"}`}
          </div>
        </div>
        <div className="rounded-lg border border-fred-secondary/30 bg-fred-bg p-4">
          <div className="text-xs font-semibold uppercase tracking-wide text-fred-muted">
            Budget status
          </div>
          {s.budget_capped ? (
            <>
              <div className="mt-1 text-xl font-bold text-red-600">CAPPED</div>
              <div className="mt-0.5 text-xs text-fred-muted">
                {s.n_skipped_budget_cap} question
                {s.n_skipped_budget_cap === 1 ? "" : "s"} skipped by the run
                budget cap
              </div>
            </>
          ) : (
            <div className="mt-1 text-xl font-bold text-green-600">Within budget</div>
          )}
          {s.time_capped ? (
            <div className="mt-1 text-xs font-semibold text-red-600">
              TIME CAPPED — {s.n_skipped_time_cap ?? 0} question
              {(s.n_skipped_time_cap ?? 0) === 1 ? "" : "s"} skipped by the run
              time limit
            </div>
          ) : null}
        </div>
      </div>
    </Section>
  );
}

// ---- 6. Performance ----
function PerformanceSection({ data }: Props) {
  const p = data.performance;
  const fmtScore = (v: number | null) => (v != null ? v.toFixed(3) : "—");

  return (
    <Section title="Track record so far">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="rounded-lg border border-fred-secondary/70 bg-fred-bg p-3">
          <div className="text-xs uppercase tracking-wide text-fred-muted">
            Forecasts resolved
          </div>
          <div className="mt-1 text-xl font-bold text-fred-primary">
            {p.resolved_questions}
            <span className="ml-1 text-sm font-normal text-fred-muted">
              / {p.total_questions}
            </span>
          </div>
        </div>
        {(["brier", "log", "crps"] as const).map((key) => {
          const label =
            key === "brier" ? "Brier" : key === "log" ? "Log Loss" : "CRPS";
          const score = p[key];
          return (
            <div
              key={key}
              className="rounded-lg border border-fred-secondary/70 bg-fred-bg p-3"
            >
              <div className="text-xs uppercase tracking-wide text-fred-muted">
                {label}
              </div>
              <div className="mt-1 text-xl font-bold text-fred-primary">
                {fmtScore(score.avg)}
              </div>
              <div className="text-[11px] text-fred-muted">
                median {fmtScore(score.median)}
              </div>
            </div>
          );
        })}
      </div>
    </Section>
  );
}

// ---- 7. Cost breakdown ----
// The rows come from the same calls as the "Run cost" headline and add up to
// it to the cent; each row says how much of it was web search (Brave).
function CostBreakdown({ data }: Props) {
  const search = data.cost.search_usd;
  return (
    <Section title="Cost breakdown">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {data.cost.by_phase.map((p) => (
          <div
            key={p.phase}
            className="rounded-lg border border-fred-secondary/70 bg-fred-bg p-3"
          >
            <div className="text-xs uppercase tracking-wide text-fred-muted">
              {p.label}
            </div>
            <div className="mt-1 text-xl font-bold text-fred-primary">
              ${p.cost_usd.toFixed(2)}
            </div>
            {p.search_usd ? (
              <div className="text-[11px] text-fred-muted">
                models ${(p.llm_usd ?? p.cost_usd - p.search_usd).toFixed(2)} · web
                search ${p.search_usd.toFixed(2)}
              </div>
            ) : null}
          </div>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap items-baseline justify-between gap-2 border-t border-fred-secondary/40 pt-2 text-sm">
        <span className="font-semibold text-fred-primary">
          Total ${data.cost.total_usd.toFixed(2)}
        </span>
        {search != null ? (
          <span className="text-xs text-fred-muted">
            of which web search (Brave) ${search.toFixed(2)}
          </span>
        ) : null}
      </div>
    </Section>
  );
}

// ---- Main component ----
export default function RunSummaryView({ data }: Props) {
  // No run matched the current Test filter (e.g. Test OFF but only test runs
  // exist in the DB). Render an explicit empty state rather than a misleading
  // all-zero KPI row with leaked costs.
  if (data.has_run === false) {
    return (
      <div className="rounded-lg border border-fred-border bg-fred-surface px-4 py-6 text-sm text-fred-muted">
        <p className="font-medium text-fred-text">No production runs to show.</p>
        <p className="mt-1">
          The latest pipeline run(s) were produced in test mode. Toggle{" "}
          <span className="font-medium">Test ON</span> in the navigation bar to
          view test-mode runs, or run a production (non-test) pipeline.
        </p>
      </div>
    );
  }
  return (
    <div className="space-y-4">
      <KpiRow data={data} />
      <CoverageFunnel data={data} />
      <RcAssessment data={data} />
      <TriageSection data={data} />
      <MetricGrid data={data} />
      <TrackSplit data={data} />
      <SibylSection data={data} />
      <PerformanceSection data={data} />
      <CostBreakdown data={data} />
    </div>
  );
}
