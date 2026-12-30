"use client";

import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";

import InfoTooltip from "../../../components/InfoTooltip";
import KpiCard from "../../../components/KpiCard";
import SortableTable, { SortableColumn } from "../../../components/SortableTable";
import { apiGet } from "../../../lib/api";
import { formatModelName } from "../../../lib/model_names";
import { forecasterName } from "../../../lib/public_names";
import {
  RESEARCH_TABS,
  pickDashboardEnsemble,
  type ResearchTab,
} from "../../../lib/track_record";
import type { GlossaryKey } from "../../../lib/public_names";
import {
  TOOLTIP_BRIER_BINARY,
  TOOLTIP_BRIER_SPD,
  TOOLTIP_EXTERNAL_BENCHMARK,
  TOOLTIP_SAMPLES,
  TOOLTIP_ACTIVE_MODEL,
  TOOLTIP_LOWER_IS_BETTER,
  TOOLTIP_MODELS_KPI,
  TOOLTIP_PAIRED_REFERENCE,
  TOOLTIP_SKILL_BAR,
  TOOLTIP_TRACK2_NAME,
  TOOLTIP_TRACK_SPLIT,
  TOOLTIP_RESOLVED_QUESTIONS,
  TOOLTIP_SCORED_QUESTIONS,
  PLAIN_EXTERNAL_BENCHMARK,
  PLAIN_MODELS_KPI,
  PLAIN_RESOLVED_QUESTIONS,
  PLAIN_SAMPLES,
  PLAIN_SCORED_QUESTIONS,
  PLAIN_TRACK2_NAME,
  PLAIN_TRACK_SPLIT,
  ACE_PA_INDICATIVE_NOTE,
  isAcePa,
} from "../../../lib/score_glossary";
import {
  CENSORED_SCORE_LABELS,
  censoredCells,
  SCORE_TYPES,
  SCORE_TYPE_LABELS,
  headlineCell,
  isIndividualForecaster,
  modelSkill,
  pairedValue,
  pickBestReference,
  referenceLabel,
  skillBarGeometry,
  skillScale,
  type HeadlineCell,
  type ScoreType,
  type SkillInfo,
  type Stat,
} from "../../../lib/performance_data";
import {
  buildStatusContext,
  missingActiveModels,
  placeholderScoreRow,
  statusOf as modelStatusOf,
  statusRank,
  type RowStatus,
} from "../../../lib/model_status";
import type {
  PairedScoreRow,
  PerformanceRunRow,
  PerformanceScoresResponse,
  PerformanceSummaryRow,
  ResolutionRateRow,
  ResolutionRatesResponse,
  ScoreFamily,
  SibylComparisonResponse,
} from "../../../lib/types";
import AboutScores from "./AboutScores";
import ScoresOverTime from "./ScoresOverTime";
import SibylComparison from "./SibylComparison";
import {
  CHART_COLORS,
  CardHeader,
  HeaderSelect,
  SegmentedToggle,
  Skeleton,
} from "./chart_kit";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

// The "For researchers" tabs of the Track record page (Dec 2026 redesign,
// prompt 4). Each is addressable as ?tab=<key>. Everything the old
// Performance and Performance Analysis pages showed is reachable here.
type ResearchPanelProps = {
  initialData: PerformanceScoresResponse;
  initialSibyl?: SibylComparisonResponse;
  includeTest?: boolean;
  initialTab?: ResearchTab;
  /** The By run tab, built by the page from /performance/track_record. */
  byRun: React.ReactNode;
  /** The Analysis reports tab (the report list). */
  reports: React.ReactNode;
};

// Aggregated row used by Total, By Hazard, and By Model views after pivoting.
// `avg_brier`/`n_questions`/`n_samples` are the SPD family (multiclass, 0-2);
// the `*_binary` fields are the EVENT_OCCURRENCE family (0-1). The two families
// are never blended into a single average.
type PivotedRow = {
  key: string;
  label: string;
  avg_brier: number | null;
  median_brier: number | null;
  avg_brier_binary: number | null;
  median_brier_binary: number | null;
  avg_log: number | null;
  median_log: number | null;
  avg_crps: number | null;
  median_crps: number | null;
  n_questions: number;
  n_samples: number;
  n_questions_binary: number;
  n_samples_binary: number;
  /** Detailed Scores only: what the row is (drives the badge and muting). */
  status?: RowStatus;
  /** Paired skill vs climatology; null where none is drawn. */
  skill?: SkillInfo | null;
  /** Superseded rows: the active successor's stored model_name. */
  supersededBy?: string;
  /** An active model with nothing scored under its name yet. */
  placeholder?: boolean;
};

// Aggregated row used by the By Run view after pivoting.
type RunPivotedRow = {
  key: string;
  forecaster_run_id: string | null;
  hs_run_id: string;
  run_date: string | null;
  avg_brier: number | null;
  median_brier: number | null;
  avg_brier_binary: number | null;
  median_brier_binary: number | null;
  avg_log: number | null;
  median_log: number | null;
  avg_crps: number | null;
  median_crps: number | null;
  n_questions: number;
  n_samples: number;
  n_questions_binary: number;
  n_samples_binary: number;
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------


// Shared tooltip texts are single-sourced from web/src/lib/score_glossary.ts
// (the Interpreter page glossary reads the same copy, so the two never drift).

/** Check if a model_name represents an ensemble method. */
const isEnsembleModel = (name: string | null): boolean => {
  if (name == null) return true;
  const lower = name.toLowerCase();
  // A relative-recalibration shadow copy is not an ensemble anyone selects.
  return lower.startsWith("ensemble") && !lower.endsWith("__recal_rel");
};

/** Check if a model_name represents an external benchmark (not a Pythia model). */
const isExternalBenchmark = (name: string | null): boolean => {
  if (name == null) return false;
  return name.startsWith("__ext_");
};

/** Sibyl's rearranged variants (sibyl/score_variants.py, Oct 2026): scored
 * measurements of trials already run, shown in the Sibyl section's "What the
 * research added" table and kept out of Detailed Scores. */
export const SIBYL_REARRANGED_MODELS = new Set([
  "__ext_sibyl_abc",
  "__ext_sibyl_w25",
  "__ext_sibyl_w50",
  "__ext_sibyl_w75",
  "__ext_sibyl_dw",
  "__ext_sibyl_noguard",
]);

/** Hazards in public words (By hazard tab). */
const HAZARD_PUBLIC_LABELS: Record<string, string> = {
  ACE: "Conflict",
  DR: "Drought and hunger",
  FL: "Floods",
  TC: "Cyclones",
};

/** The ensemble a selector starts on: the simple average (Dec 2026 owner
 *  decision; lib/track_record.pickDashboardEnsemble). */
const pickDefaultEnsemble = (models: string[]): string | null => pickDashboardEnsemble(models);

/** Public name for a stored model name (lib/public_names.forecasterName),
 *  else the model's own name. */
const displayModelName = (name: string | null): string => {
  if (name == null) return "Fred's forecast";
  if (name === "__ext_views") return "ViEWS (external benchmark)";
  const pub = forecasterName(name);
  if (pub.isPublic) return pub.label;
  if (name.startsWith("__ext_")) return `${pub.label} (external)`;
  return formatModelName(name);
};

/** A stored name that is a shadow, a copy or a backfill: not a live
 *  forecaster. Shown behind "Show retired and shadow models". */
export const isShadowModel = (name: string): boolean => {
  const n = name.toLowerCase();
  return (
    n.endsWith("__raw") ||
    n.endsWith("__recal") ||
    n.endsWith("__recal_rel") ||
    n.includes("__lane_") ||
    n.endsWith("_backfill") ||
    n.endsWith("_earned") ||
    SIBYL_REARRANGED_MODELS.has(name)
  );
};

const formatScore = (value: number | null | undefined) => {
  if (value == null) return "\u2014";
  return value.toLocaleString(undefined, {
    minimumFractionDigits: 4,
    maximumFractionDigits: 4,
  });
};

const formatInt = (value: number | null | undefined) => {
  if (value == null) return "\u2014";
  return value.toLocaleString();
};

/**
 * Resolve a row's Brier family. Prefers the API-provided `score_family`, but
 * falls back to deriving it from the metric so the UI stays correct even if the
 * frontend is deployed ahead of the API that adds the field.
 */
const familyOf = (row: {
  score_family?: ScoreFamily;
  metric?: string;
}): ScoreFamily =>
  row.score_family ??
  ((row.metric ?? "").toUpperCase() === "EVENT_OCCURRENCE" ? "binary" : "spd");

/**
 * Compute weighted average + weighted median of `scoreType` across rows.
 * When `family` is provided, only rows of that Brier family are included, so a
 * single call never blends binary (0-1) and multiclass SPD (0-2) Brier scales.
 */
function aggregateScore<
  T extends {
    score_type: string;
    score_family?: ScoreFamily;
    metric?: string;
    avg_value: number | null;
    median_value: number | null;
    n_samples: number;
    n_questions: number;
  },
>(
  rows: T[],
  scoreType: string,
  family?: ScoreFamily,
): {
  avg: number | null;
  median: number | null;
  nQuestions: number;
  nSamples: number;
} {
  const matching = rows.filter(
    (r) =>
      r.score_type === scoreType &&
      (family === undefined || familyOf(r) === family),
  );
  let totalWeight = 0;
  let weightedSumAvg = 0;
  let weightedSumMedian = 0;
  let medianWeight = 0;
  let nQuestions = 0;
  let nSamples = 0;
  for (const r of matching) {
    if (r.avg_value != null && r.n_samples > 0) {
      weightedSumAvg += r.avg_value * r.n_samples;
      totalWeight += r.n_samples;
    }
    if (r.median_value != null && r.n_samples > 0) {
      weightedSumMedian += r.median_value * r.n_samples;
      medianWeight += r.n_samples;
    }
    nQuestions += r.n_questions;
    nSamples += r.n_samples;
  }
  return {
    avg: totalWeight > 0 ? weightedSumAvg / totalWeight : null,
    median: medianWeight > 0 ? weightedSumMedian / medianWeight : null,
    nQuestions,
    nSamples,
  };
}

// ---------------------------------------------------------------------------
// Column definitions
// ---------------------------------------------------------------------------

const PIVOTED_COLUMNS: Array<SortableColumn<PivotedRow>> = [
  {
    key: "label",
    label: "Forecaster",
    sortValue: (row) => row.label,
    defaultSortDirection: "asc",
    render: (row) => {
      const isExternal = row.key.startsWith("__ext_");
      const isSibyl = row.key === "sibyl";
      const retired = row.status === "retired";
      const superseded = row.status === "superseded";
      return (
        <span
          className={`font-medium ${
            isExternal ? "text-amber-800" : retired || superseded ? "text-fred-muted" : "text-fred-text"
          }`}
        >
          {row.status === "active" ? <ActiveBadge /> : null}
          {row.label}
          {row.key === "track2_flash" ? <InfoTooltip label="Single model (Track 2)" plain={PLAIN_TRACK2_NAME} technical={TOOLTIP_TRACK2_NAME} /> : null}
          {retired ? <span className="ml-1.5 text-[10px] uppercase tracking-wide">retired</span> : null}
          {superseded && row.supersededBy ? (
            <span className="ml-1.5 text-[10px] tracking-wide" title={TOOLTIP_ACTIVE_MODEL}>
              superseded by {formatModelName(row.supersededBy)}
            </span>
          ) : null}
          {isExternal ? (
            <InfoTooltip label="external benchmark" plain={PLAIN_EXTERNAL_BENCHMARK} technical={TOOLTIP_EXTERNAL_BENCHMARK} />
          ) : null}
          {isSibyl ? (
            <span
              className="ml-2 rounded-sm px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-white"
              style={{ backgroundColor: "#4a3aa7" }}
            >
              deep research
            </span>
          ) : null}
        </span>
      );
    },
  },
  {
    key: "avg_brier",
    label: (
      <span className="inline-flex items-center gap-1">
        Error, counts <InfoTooltip term="brier" technical={TOOLTIP_BRIER_SPD} />
      </span>
    ),
    sortValue: (row) => row.avg_brier,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.avg_brier),
  },
  {
    key: "median_brier",
    label: "Median error, counts",
    sortValue: (row) => row.median_brier,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.median_brier),
  },
  {
    key: "avg_brier_binary",
    label: (
      <span className="inline-flex items-center gap-1">
        Error, alerts <InfoTooltip term="brier" technical={TOOLTIP_BRIER_BINARY} />
      </span>
    ),
    sortValue: (row) => row.avg_brier_binary,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.avg_brier_binary),
  },
  {
    key: "avg_log",
    label: (
      <span className="inline-flex items-center gap-1">
        Log score <InfoTooltip term="log_score" />
      </span>
    ),
    sortValue: (row) => row.avg_log,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.avg_log),
  },
  {
    key: "median_log",
    label: "Median log score",
    sortValue: (row) => row.median_log,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.median_log),
  },
  {
    key: "avg_crps",
    label: (
      <span className="inline-flex items-center gap-1">
        CRPS <InfoTooltip term="crps" />
      </span>
    ),
    sortValue: (row) => row.avg_crps,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.avg_crps),
  },
  {
    key: "median_crps",
    label: "Median CRPS",
    sortValue: (row) => row.median_crps,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.median_crps),
  },
  {
    key: "n_questions",
    label: "Count questions",
    sortValue: (row) => row.n_questions,
    defaultSortDirection: "desc",
    render: (row) => formatInt(row.n_questions),
  },
  {
    key: "n_questions_binary",
    label: "Alert questions",
    sortValue: (row) => row.n_questions_binary,
    defaultSortDirection: "desc",
    render: (row) => formatInt(row.n_questions_binary),
  },
  {
    key: "n_samples",
    label: (
      <span className="inline-flex items-center gap-1">
        Samples <InfoTooltip label="Samples" plain={PLAIN_SAMPLES} technical={TOOLTIP_SAMPLES} />
      </span>
    ),
    sortValue: (row) => row.n_samples,
    defaultSortDirection: "desc",
    render: (row) => formatInt(row.n_samples),
  },
];

/** "Active" badge: a filled dot plus the word, so the meaning never rests on colour. */
function ActiveBadge() {
  return (
    <span
      title={TOOLTIP_ACTIVE_MODEL}
      className="mr-1.5 inline-flex items-center gap-1 rounded-sm border border-fred-primary/40 bg-fred-primary/10 px-1.5 py-0.5 align-middle text-[10px] font-semibold uppercase tracking-wide text-fred-primary"
    >
      <span aria-hidden="true" className="inline-block h-1.5 w-1.5 rounded-full bg-fred-primary" />
      Active
    </span>
  );
}

/** Inline skill bar centred on zero: right and green beats climatology, left
 *  and red loses to it, hatched below SKILL_LOW_N paired questions. */
function SkillBar({ info, scale }: { info: SkillInfo; scale: number }) {
  const g = skillBarGeometry(info.skill, scale);
  const color = g.side === "neg" ? CHART_COLORS.worse : CHART_COLORS.better;
  const pct = `${info.skill >= 0 ? "+" : "−"}${Math.abs(info.skill * 100).toFixed(0)}%`;
  const fill = info.lowN
    ? `repeating-linear-gradient(45deg, ${color} 0 3px, rgba(255,255,255,0.9) 3px 6px)`
    : color;
  return (
    <span
      role="img"
      aria-label={`Skill vs climatology ${pct} on ${info.n} paired questions${info.lowN ? ", low n" : ""}`}
      className="inline-flex items-center gap-2"
    >
      <span className="relative inline-block h-3 w-32 rounded-sm bg-fred-bg">
        <span className="absolute inset-y-0 left-1/2 w-px bg-fred-muted" aria-hidden="true" />
        {g.side !== "zero" ? (
          <span
            aria-hidden="true"
            className="absolute inset-y-0 rounded-sm"
            style={{
              width: `${g.widthPct}%`,
              left: g.side === "pos" ? "50%" : `${50 - g.widthPct}%`,
              background: fill,
              border: info.lowN ? `1px solid ${color}` : undefined,
            }}
          />
        ) : null}
      </span>
      <span className="w-10 text-right text-xs tabular-nums text-fred-text">
        {pct}
        {g.clipped ? "+" : ""}
      </span>
      <span className="text-[10px] text-fred-muted">
        n={info.n}
        {info.lowN ? " · low n" : ""}
      </span>
    </span>
  );
}

function skillColumn(scale: number): SortableColumn<PivotedRow> {
  const pct = `${Math.round(scale * 100)}%`;
  return {
    key: "skill",
    label: (
      <span className="inline-flex items-center gap-1">
        Skill vs usual level
        <span className="text-[10px] font-normal text-fred-muted">(−{pct} … +{pct})</span>
        <InfoTooltip term="skill" technical={TOOLTIP_SKILL_BAR} />
      </span>
    ),
    sortValue: (row) => row.skill?.skill ?? null,
    defaultSortDirection: "desc",
    render: (row) =>
      row.skill ? (
        <SkillBar info={row.skill} scale={scale} />
      ) : (
        <span className="text-xs text-fred-muted">
          {row.placeholder
            ? "awaiting first scores"
            : row.status === "retired"
              ? "retired"
              : "\u2014"}
        </span>
      ),
  };
}

const RUN_COLUMNS: Array<SortableColumn<RunPivotedRow>> = [
  {
    key: "run_date",
    label: "Forecast run",
    sortValue: (row) => row.run_date ?? "",
    defaultSortDirection: "desc",
    render: (row) => (
      <span className="font-medium text-fred-text">
        {row.run_date ?? row.hs_run_id}
      </span>
    ),
  },
  {
    key: "avg_brier",
    label: (
      <span className="inline-flex items-center gap-1">
        Error, counts <InfoTooltip term="brier" technical={TOOLTIP_BRIER_SPD} />
      </span>
    ),
    sortValue: (row) => row.avg_brier,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.avg_brier),
  },
  {
    key: "median_brier",
    label: "Median error, counts",
    sortValue: (row) => row.median_brier,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.median_brier),
  },
  {
    key: "avg_brier_binary",
    label: (
      <span className="inline-flex items-center gap-1">
        Error, alerts <InfoTooltip term="brier" technical={TOOLTIP_BRIER_BINARY} />
      </span>
    ),
    sortValue: (row) => row.avg_brier_binary,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.avg_brier_binary),
  },
  {
    key: "avg_log",
    label: (
      <span className="inline-flex items-center gap-1">
        Log score <InfoTooltip term="log_score" />
      </span>
    ),
    sortValue: (row) => row.avg_log,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.avg_log),
  },
  {
    key: "median_log",
    label: "Median log score",
    sortValue: (row) => row.median_log,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.median_log),
  },
  {
    key: "avg_crps",
    label: (
      <span className="inline-flex items-center gap-1">
        CRPS <InfoTooltip term="crps" />
      </span>
    ),
    sortValue: (row) => row.avg_crps,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.avg_crps),
  },
  {
    key: "median_crps",
    label: "Median CRPS",
    sortValue: (row) => row.median_crps,
    defaultSortDirection: "asc",
    render: (row) => formatScore(row.median_crps),
  },
  {
    key: "n_questions",
    label: "Count questions",
    sortValue: (row) => row.n_questions,
    defaultSortDirection: "desc",
    render: (row) => formatInt(row.n_questions),
  },
  {
    key: "n_questions_binary",
    label: "Alert questions",
    sortValue: (row) => row.n_questions_binary,
    defaultSortDirection: "desc",
    render: (row) => formatInt(row.n_questions_binary),
  },
  {
    key: "n_samples",
    label: (
      <span className="inline-flex items-center gap-1">
        Samples <InfoTooltip label="Samples" plain={PLAIN_SAMPLES} technical={TOOLTIP_SAMPLES} />
      </span>
    ),
    sortValue: (row) => row.n_samples,
    defaultSortDirection: "desc",
    render: (row) => formatInt(row.n_samples),
  },
];

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

/** A headline value with its paired reference line, or "n/a" with the reason. */
function HeadlineValue({
  cell,
  family,
  best,
  stat,
  large,
}: {
  cell: HeadlineCell;
  family: ScoreFamily;
  best: PairedScoreRow | null;
  stat: Stat;
  large: boolean;
}) {
  const famLabel = family === "spd" ? "SPD" : "Binary";
  const valueCls = large ? "text-2xl font-semibold text-fred-primary" : "text-base font-semibold text-fred-text";
  const value =
    cell.kind === "value" ? (
      <span className={valueCls}>{formatScore(cell.value)}</span>
    ) : (
      <span className={`${valueCls} inline-flex items-center gap-1 text-fred-muted`}>
        n/a <InfoTooltip text={cell.reason} />
      </span>
    );
  let refLine: React.ReactNode = null;
  if (cell.kind === "value" && best) {
    const m = pairedValue(best, "model", stat);
    const r = pairedValue(best, "reference", stat);
    if (m != null && r != null) {
      const better = m < r;
      const tie = Math.abs(m - r) < 1e-12;
      refLine = (
        <div
          className={`text-xs ${tie ? "text-fred-muted" : better ? "text-emerald-800" : "text-red-800"}`}
          title={TOOLTIP_PAIRED_REFERENCE}
        >
          {tie ? "=" : better ? "▼ beats" : "▲ trails"} {referenceLabel(best.reference)}{" "}
          {formatScore3(r)}{" "}
          <span className="text-fred-muted">
            (ens {formatScore3(m)}, {best.n_questions} q paired)
          </span>
        </div>
      );
    }
  }
  return (
    <div className="leading-tight">
      <div className="flex items-baseline gap-2">
        <span className="text-[11px] font-medium uppercase tracking-wide text-fred-muted">{famLabel}</span>
        {value}
      </div>
      {refLine}
    </div>
  );
}

const formatScore3 = (v: number | null | undefined) =>
  v == null || !Number.isFinite(v) ? "—" : v.toFixed(3);

/** The glossary term behind each score column's tooltip (plain + technical). */
const SCORE_TERMS: Record<ScoreType, GlossaryKey> = { brier: "brier", log: "log_score", crps: "crps" };

/** Pivot rows for the overall (cross-hazard) block, keyed by model. */
function overallAsSummary(
  overall: PerformanceSummaryRow[] | undefined,
  summary: PerformanceSummaryRow[],
): PerformanceSummaryRow[] {
  if (overall && overall.length) return overall;
  // An older API: rebuild sample-weighted means from the per-hazard rows.
  // Medians cannot be rebuilt without a median of medians, so they stay null.
  const groups = new Map<string, PerformanceSummaryRow[]>();
  for (const r of summary) {
    const k = `${familyOf(r)}|${r.score_type}|${r.model_name ?? ""}`;
    groups.set(k, [...(groups.get(k) ?? []), r]);
  }
  const out: PerformanceSummaryRow[] = [];
  for (const [k, rows] of groups) {
    const [fam, st, model] = k.split("|");
    const a = aggregateScore(rows, st, fam as ScoreFamily);
    out.push({
      hazard_code: "*",
      metric: "*",
      score_family: fam as ScoreFamily,
      score_type: st,
      model_name: model || null,
      n_samples: a.nSamples,
      n_questions: a.nQuestions,
      avg_value: a.avg,
      median_value: null,
    });
  }
  return out;
}

export default function ResearchPanel({
  initialData,
  initialSibyl,
  includeTest,
  initialTab = "by-run",
  byRun,
  reports,
}: ResearchPanelProps) {
  const searchParams = useSearchParams();
  const [tab, setTab] = useState<ResearchTab>(initialTab);
  const [showRetired, setShowRetired] = useState(false);
  const [metric, setMetric] = useState<string | null>(null);
  const [track, setTrack] = useState<number | null>(null);
  const [data, setData] = useState<PerformanceScoresResponse>(initialData);
  const [loading, setLoading] = useState(false);
  const [resolutionRates, setResolutionRates] = useState<ResolutionRateRow[] | null>(null);
  const [headlineStat, setHeadlineStat] = useState<Stat>(
    searchParams?.get("stat") === "median" ? "median" : "avg",
  );
  const [skillMetric, setSkillMetric] = useState<ScoreType>("brier");

  // Fetch resolution rates on mount
  useEffect(() => {
    apiGet<ResolutionRatesResponse>("/diagnostics/resolution_rates", {
      include_test: includeTest || undefined,
    })
      .then((res) => setResolutionRates(res.rows ?? []))
      .catch(() => setResolutionRates([]));
  }, [includeTest]);

  // ---- Detect available ensemble models ------------------------------------

  const ensembleModels = useMemo(() => {
    const names = new Set<string>();
    for (const row of data.summary_rows) {
      if (row.model_name && isEnsembleModel(row.model_name)) {
        names.add(row.model_name);
      }
    }
    return Array.from(names).sort();
  }, [data]);

  // The one ensemble selector the page has: the headline cards, the time
  // series and the By Hazard / By Run tables all read it. Kept in the URL.
  const [selectedEnsemble, setSelectedEnsemble] = useState<string | null>(
    searchParams?.get("ensemble") ?? null,
  );

  const activeEnsemble = useMemo(() => {
    if (selectedEnsemble && ensembleModels.includes(selectedEnsemble)) {
      return selectedEnsemble;
    }
    return pickDefaultEnsemble(ensembleModels);
  }, [selectedEnsemble, ensembleModels]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const url = new URL(window.location.href);
    if (selectedEnsemble) url.searchParams.set("ensemble", selectedEnsemble);
    else url.searchParams.delete("ensemble");
    if (headlineStat === "median") url.searchParams.set("stat", "median");
    else url.searchParams.delete("stat");
    window.history.replaceState(window.history.state, "", url.toString());
  }, [selectedEnsemble, headlineStat]);

  // ---- Fetch when metric changes -------------------------------------------

  const refetchScores = async (
    newMetric: string | null,
    newTrack: number | null,
  ) => {
    setLoading(true);
    try {
      const params: Record<string, string | boolean | undefined> = {};
      if (newMetric) params.metric = newMetric;
      if (newTrack != null) params.track = String(newTrack);
      params.include_test = includeTest || undefined;
      const response = await apiGet<PerformanceScoresResponse>(
        "/performance/scores",
        params,
      );
      setData(response);
    } catch (error) {
      console.warn("Failed to fetch performance scores:", error);
    } finally {
      setLoading(false);
    }
  };

  const handleMetricChange = async (newMetric: string | null) => {
    setMetric(newMetric);
    await refetchScores(newMetric, track);
  };

  const handleTrackChange = async (newTrack: number | null) => {
    setTrack(newTrack);
    await refetchScores(metric, newTrack);
  };

  // ---- Coverage KPIs -------------------------------------------------------

  const kpiStats = useMemo(() => {
    const allHazards = new Set(data.summary_rows.map((r) => r.hazard_code));
    const forecasters = new Set(
      data.summary_rows
        .map((r) => r.model_name)
        .filter((m): m is string => isIndividualForecaster(m)),
    );
    return { hazards: allHazards.size, models: forecasters.size };
  }, [data]);

  // ---- Headline skill cards -----------------------------------------------

  const overall = useMemo(
    () => overallAsSummary(data.overall_rows, data.summary_rows),
    [data],
  );
  const referenceRows = useMemo(() => data.reference_rows ?? [], [data]);
  const censored = useMemo(
    () => censoredCells(data.overall_rows, activeEnsemble, headlineStat),
    [data, activeEnsemble, headlineStat],
  );

  const headline = useMemo(
    () =>
      SCORE_TYPES.map((st) => ({
        st,
        spd: headlineCell(overall, "spd", activeEnsemble, st, headlineStat),
        binary: headlineCell(overall, "binary", activeEnsemble, st, headlineStat),
        bestSpd: pickBestReference(referenceRows, "spd", activeEnsemble, st, headlineStat),
        bestBinary: pickBestReference(referenceRows, "binary", activeEnsemble, st, headlineStat),
      })),
    [overall, referenceRows, activeEnsemble, headlineStat],
  );

  // ---- Model status and skill for the Detailed Scores rows -----------------

  const statusCtx = useMemo(() => buildStatusContext(data.active_models), [data]);
  const knowsActive = statusCtx.knowsActive;

  /** Status for each row (lib/model_status), skill where it is drawn, and a
   *  placeholder row for every active model nothing has been scored under
   *  yet. Placeholders go in the model-keyed views only (Total, By Model):
   *  the By Hazard and By Run rows are hazards and runs, not models. */
  const decorate = (rows: PivotedRow[]): PivotedRow[] => {
    const out: PivotedRow[] = rows.map((r) => {
      const info = modelStatusOf(r.key, statusCtx);
      const status: RowStatus = info.status;
      // Superseded rows keep their bar: that record seeds the successor's
      // calibration prior. Retired rows do not.
      const showSkill =
        status === "active" ||
        status === "superseded" ||
        (status === "aggregate" && isEnsembleModel(r.key));
      return {
        ...r,
        status,
        supersededBy: info.supersededBy,
        skill: showSkill ? modelSkill(data.skill_rows ?? [], r.key, skillMetric) : null,
      };
    });
    for (const m of missingActiveModels(data.active_models, rows.map((r) => r.key), track)) {
      out.push(placeholderScoreRow(m, displayModelName(m.model_name)));
    }
    return out;
  };

  /** Replace the cross-hazard medians (a median of medians when built from
   *  per-hazard rows) with the API's true per-model medians. */
  const withTrueMedians = (rows: PivotedRow[]): PivotedRow[] => {
    if (!data.overall_rows?.length) return rows;
    const find = (model: string, fam: ScoreFamily, st: string) =>
      data.overall_rows?.find(
        (o) => o.model_name === model && (o.score_family ?? "spd") === fam && o.score_type === st,
      );
    return rows.map((r) => ({
      ...r,
      median_brier: find(r.key, "spd", "brier")?.median_value ?? r.median_brier,
      median_brier_binary: find(r.key, "binary", "brier")?.median_value ?? r.median_brier_binary,
      median_log: find(r.key, "spd", "log")?.median_value ?? r.median_log,
      median_crps: find(r.key, "spd", "crps")?.median_value ?? r.median_crps,
    }));
  };

  const pinActiveFirst = (row: PivotedRow): number => statusRank(row.status);

  // ---- Helper to build pivoted rows from summary data ----------------------

  function buildPivoted(
    rows: PerformanceSummaryRow[],
    groupBy: (r: PerformanceSummaryRow) => string,
    labelFor: (key: string) => string,
  ): PivotedRow[] {
    const groups = new Map<string, PerformanceSummaryRow[]>();
    for (const row of rows) {
      const gk = groupBy(row);
      const existing = groups.get(gk) ?? [];
      existing.push(row);
      groups.set(gk, existing);
    }
    const result: PivotedRow[] = [];
    for (const [gk, gRows] of groups) {
      const brierSpd = aggregateScore(gRows, "brier", "spd");
      const brierBinary = aggregateScore(gRows, "brier", "binary");
      const log = aggregateScore(gRows, "log", "spd");
      const crps = aggregateScore(gRows, "crps", "spd");
      result.push({
        key: gk,
        label: labelFor(gk),
        avg_brier: brierSpd.avg,
        median_brier: brierSpd.median,
        avg_brier_binary: brierBinary.avg,
        median_brier_binary: brierBinary.median,
        avg_log: log.avg,
        median_log: log.median,
        avg_crps: crps.avg,
        median_crps: crps.median,
        n_questions: brierSpd.nQuestions,
        n_samples: brierSpd.nSamples,
        n_questions_binary: brierBinary.nQuestions,
        n_samples_binary: brierBinary.nSamples,
      });
    }
    return result;
  }

  // ---- Total view ----------------------------------------------------------

  const totalRows = useMemo(
    (): PivotedRow[] =>
      decorate(
        withTrueMedians(
          buildPivoted(
            data.summary_rows,
            (r) => r.model_name ?? "__null__",
            (k) => displayModelName(k === "__null__" ? null : k),
          ),
        ),
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [data, skillMetric, track],
  );

  // ---- By Hazard view ------------------------------------------------------

  const hazardRows = useMemo((): PivotedRow[] => {
    const filtered = activeEnsemble
      ? data.summary_rows.filter((r) => r.model_name === activeEnsemble)
      : data.summary_rows;
    return buildPivoted(
      filtered,
      (r) => r.hazard_code,
      (k) => k,
    );
  }, [data, activeEnsemble]);

  // ---- By Run view ---------------------------------------------------------

  const runRows = useMemo((): RunPivotedRow[] => {
    const filtered = activeEnsemble
      ? data.run_rows.filter((r) => r.model_name === activeEnsemble)
      : data.run_rows;
    const groups = new Map<string, PerformanceRunRow[]>();
    for (const row of filtered) {
      // Group by forecaster_run_id (the run that produced forecasts), falling
      // back to hs_run_id for backward compat / external benchmark scores.
      const groupKey = row.forecaster_run_id ?? row.hs_run_id;
      const existing = groups.get(groupKey) ?? [];
      existing.push(row);
      groups.set(groupKey, existing);
    }
    const result: RunPivotedRow[] = [];
    for (const [runId, gRows] of groups) {
      const brierSpd = aggregateScore(gRows, "brier", "spd");
      const brierBinary = aggregateScore(gRows, "brier", "binary");
      const log = aggregateScore(gRows, "log", "spd");
      const crps = aggregateScore(gRows, "crps", "spd");
      const runDate = gRows[0]?.run_date ?? null;
      const forecasterRunId = gRows[0]?.forecaster_run_id ?? null;
      const hsRunId = gRows[0]?.hs_run_id ?? runId;
      result.push({
        key: runId,
        forecaster_run_id: forecasterRunId,
        hs_run_id: hsRunId,
        run_date: runDate,
        avg_brier: brierSpd.avg,
        median_brier: brierSpd.median,
        avg_brier_binary: brierBinary.avg,
        median_brier_binary: brierBinary.median,
        avg_log: log.avg,
        median_log: log.median,
        avg_crps: crps.avg,
        median_crps: crps.median,
        n_questions: brierSpd.nQuestions,
        n_samples: brierSpd.nSamples,
        n_questions_binary: brierBinary.nQuestions,
        n_samples_binary: brierBinary.nSamples,
      });
    }
    return result;
  }, [data, activeEnsemble]);

  // ---- By Model view -------------------------------------------------------

  const modelRows = useMemo((): PivotedRow[] => {
    const pivoted = buildPivoted(
      data.summary_rows.filter((r) => !SIBYL_REARRANGED_MODELS.has(r.model_name ?? "")),
      (r) => r.model_name ?? "__null__",
      (k) => displayModelName(k === "__null__" ? null : k),
    );
    // The table pins active models first (pinActiveFirst) and then sorts by
    // the selected column; this order only breaks ties.
    return decorate(withTrueMedians(pivoted)).sort((a, b) => a.label.localeCompare(b.label));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, skillMetric, track]);

  // One scale for every bar in the table, so lengths compare across rows.
  const skillTrackScale = useMemo(
    () => skillScale([...totalRows, ...modelRows].map((r) => r.skill?.skill)),
    [totalRows, modelRows],
  );
  const modelColumns = useMemo(
    () => [PIVOTED_COLUMNS[0], skillColumn(skillTrackScale), ...PIVOTED_COLUMNS.slice(1)],
    [skillTrackScale],
  );

  // ---- Render --------------------------------------------------------------

  const isEmpty =
    data.summary_rows.length === 0 && data.run_rows.length === 0;

  // Defensive filter: drop blocked hazards (DI, HW, CU, ACO) from the
  // coverage panel even if the API hasn't been updated yet. We don't forecast
  // these anymore, so their tiles would always sit at 0% and create the
  // impression of broken calibration.
  const BLOCKED_HAZARDS = new Set(["DI", "HW", "CU", "ACO"]);
  const ratesLoading = resolutionRates === null;
  const visibleResolutionRates = (resolutionRates ?? []).filter(
    (row) => !BLOCKED_HAZARDS.has(row.hazard_code.toUpperCase()),
  );

  // Summary across all coverage rows: how many questions are eligible
  // for resolution (cutoff has passed), how many of those are scored, how
  // many are pending (too new). Pre-Track questions are included here via
  // the questions table — this is the count the user is looking for.
  const coverageTotals = useMemo(() => {
    let total = 0;
    let resolved = 0;
    let pending = 0;
    for (const row of visibleResolutionRates) {
      total += row.total_questions;
      resolved += row.resolved_questions;
      pending += row.pending_too_new ?? 0;
    }
    const eligible = Math.max(0, total - pending);
    return { total, resolved, pending, eligible };
  }, [visibleResolutionRates]);

  const totalScored =
    data.track_counts?.total ??
    (data.track_counts
      ? (data.track_counts.track1 ?? 0) + (data.track_counts.track2 ?? 0)
      : 0);

  // Two stored names can share a public name (the anchored v1 and v2 backfills);
  // the stored name follows where they would read alike.
  const ensembleOptions = ensembleModels.map((m) => {
    const label = displayModelName(m);
    const clash = ensembleModels.filter((o) => displayModelName(o) === label).length > 1;
    return { value: m, label: clash ? `${label} · ${m}` : label };
  });
  const ensembleSelector =
    ensembleOptions.length > 0 ? (
      <HeaderSelect
        id="perf-ensemble"
        label="Ensemble"
        value={activeEnsemble ?? ""}
        onChange={(v) => setSelectedEnsemble(v || null)}
        options={ensembleOptions}
      />
    ) : null;

  const coverageColor = (rate: number | null, allPending: boolean) =>
    allPending || rate == null
      ? "text-fred-muted"
      : rate >= 0.9
        ? "text-emerald-800"
        : rate >= 0.5
          ? "text-amber-800"
          : "text-red-800";

  // Keep the tab in the URL (?tab=), without re-rendering the server page.
  useEffect(() => {
    if (typeof window === "undefined") return;
    const url = new URL(window.location.href);
    if (tab === "by-run") url.searchParams.delete("tab");
    else url.searchParams.set("tab", tab);
    window.history.replaceState(window.history.state, "", url.toString());
  }, [tab]);

  // By model: the current ensemble members and the forecasts the dashboard
  // shows first; retired, superseded and shadow models behind a toggle;
  // references live in Benchmarks.
  const forecasterRows = useMemo(() => {
    const rows = modelRows.filter((r) => !r.key.startsWith("__ext_"));
    const hidden = (r: PivotedRow) =>
      r.status === "retired" || r.status === "superseded" || isShadowModel(r.key);
    return { shown: rows.filter((r) => !hidden(r)), hidden: rows.filter(hidden) };
  }, [modelRows]);

  const simpleModelColumns = useMemo((): Array<SortableColumn<PivotedRow>> => [
    {
      key: "label",
      label: "Forecaster",
      sortValue: (row) => row.label,
      defaultSortDirection: "asc",
      render: (row) => {
        const pub = forecasterName(row.key);
        const muted = row.status === "retired" || row.status === "superseded";
        return (
          <span className={`font-medium ${muted ? "text-fred-muted" : "text-fred-text"}`}>
            {row.status === "active" ? <ActiveBadge /> : null}
            {row.label}
            {pub.plain ? (
              <InfoTooltip label={row.label} plain={pub.plain} technical={pub.technical} />
            ) : null}
            {row.status === "retired" ? (
              <span className="ml-1.5 text-[10px] uppercase tracking-wide">retired</span>
            ) : null}
            {row.status === "superseded" && row.supersededBy ? (
              <span className="ml-1.5 text-[10px] tracking-wide">
                superseded by {formatModelName(row.supersededBy)}
              </span>
            ) : null}
            {isShadowModel(row.key) ? (
              <span className="ml-1.5 text-[10px] uppercase tracking-wide">shadow</span>
            ) : null}
          </span>
        );
      },
    },
    skillColumn(skillTrackScale),
    {
      key: "avg_brier",
      label: (
        <span className="inline-flex items-center gap-1">
          Error, counts
          <InfoTooltip term="brier" technical={TOOLTIP_BRIER_SPD} />
        </span>
      ),
      sortValue: (row) => row.avg_brier,
      defaultSortDirection: "asc",
      render: (row) => formatScore(row.avg_brier),
    },
    {
      key: "avg_brier_binary",
      label: (
        <span className="inline-flex items-center gap-1">
          Error, alerts
          <InfoTooltip term="brier" technical={TOOLTIP_BRIER_BINARY} />
        </span>
      ),
      sortValue: (row) => row.avg_brier_binary,
      defaultSortDirection: "asc",
      render: (row) => formatScore(row.avg_brier_binary),
    },
    {
      key: "n_questions",
      label: "Questions",
      sortValue: (row) => row.n_questions + row.n_questions_binary,
      defaultSortDirection: "desc",
      render: (row) => formatInt(row.n_questions + row.n_questions_binary),
    },
  ], [skillTrackScale]);

  // Benchmarks: the chosen ensemble against each external reference, on
  // the questions both scored.
  const benchmarkRows = useMemo(
    () =>
      referenceRows
        .filter((r) => r.model_name === activeEnsemble && r.score_type === "brier")
        .map((r) => ({
          key: `${r.reference}|${r.score_family}`,
          reference: r.reference,
          family: r.score_family,
          model: pairedValue(r, "model", headlineStat),
          ref: pairedValue(r, "reference", headlineStat),
          n: r.n_questions,
        })),
    [referenceRows, activeEnsemble, headlineStat],
  );

  const benchmarkColumns: Array<SortableColumn<(typeof benchmarkRows)[number]>> = [
    {
      key: "reference",
      label: "Benchmark",
      sortValue: (r) => displayModelName(r.reference),
      defaultSortDirection: "asc",
      render: (r) => {
        const pub = forecasterName(r.reference);
        return (
          <span className="font-medium text-fred-text">
            {displayModelName(r.reference)}
            <InfoTooltip label={displayModelName(r.reference)} plain={pub.plain} technical={pub.technical} />
          </span>
        );
      },
    },
    {
      key: "family",
      label: "Kind",
      sortValue: (r) => r.family,
      defaultSortDirection: "asc",
      render: (r) => (r.family === "binary" ? "Alerts" : "Counts"),
    },
    {
      key: "model",
      label: (
        <span className="inline-flex items-center gap-1">
          {activeEnsemble ? displayModelName(activeEnsemble) : "Fred"}, error
          <InfoTooltip term="brier" />
        </span>
      ),
      sortValue: (r) => r.model,
      defaultSortDirection: "asc",
      render: (r) => (
        <span className={r.model != null && r.ref != null && r.model < r.ref ? "font-semibold text-[#156082]" : undefined}>
          {formatScore(r.model)}
        </span>
      ),
    },
    {
      key: "ref",
      label: "Benchmark, error",
      sortValue: (r) => r.ref,
      defaultSortDirection: "asc",
      render: (r) => formatScore(r.ref),
    },
    {
      key: "skill",
      label: (
        <span className="inline-flex items-center gap-1">
          Skill vs benchmark
          <InfoTooltip
            label="skill vs benchmark"
            plain="How much less error than the benchmark on the same questions. A minus sign means the benchmark did better."
            technical="1 − (ensemble Brier ÷ benchmark Brier) on the (question, horizon) cells both scored."
          />
        </span>
      ),
      sortValue: (r) => (r.model != null && r.ref ? 1 - r.model / r.ref : null),
      defaultSortDirection: "desc",
      render: (r) =>
        r.model != null && r.ref ? `${(1 - r.model / r.ref) >= 0 ? "+" : "−"}${Math.abs(Math.round((1 - r.model / r.ref) * 100))}%` : "\u2014",
    },
    {
      key: "n",
      label: "Questions",
      sortValue: (r) => r.n,
      defaultSortDirection: "desc",
      render: (r) => formatInt(r.n),
    },
  ];

  const hazardLabel = (code: string) => HAZARD_PUBLIC_LABELS[code.toUpperCase()] ?? code;
  const hazardRowsNamed = hazardRows.map((r) => ({ ...r, label: hazardLabel(r.key) }));

  const filterBar = (
    <div className="mb-3 flex flex-wrap items-center gap-3">
      <HeaderSelect
        id="perf-metric"
        label="Measure"
        value={metric ?? ""}
        onChange={(v) => handleMetricChange(v || null)}
        options={[
          { value: "", label: "All measures" },
          { value: "PA", label: "People affected or displaced" },
          { value: "FATALITIES", label: "Conflict deaths" },
          { value: "EVENT_OCCURRENCE", label: "Yes-or-no alerts" },
          { value: "PHASE3PLUS_IN_NEED", label: "Crisis-level hunger" },
        ]}
      />
      <HeaderSelect
        id="perf-track"
        label="Track"
        value={track != null ? String(track) : ""}
        onChange={(v) => handleTrackChange(v ? Number(v) : null)}
        options={[
          { value: "", label: "Both" },
          { value: "1", label: "Full panel (Track 1)" },
          { value: "2", label: "Single model (Track 2)" },
        ]}
      />
    </div>
  );

  const loadingRows = (
    <div className="space-y-2" aria-busy="true" aria-label="Loading scores">
      {[0, 1, 2, 3, 4, 5].map((i) => (
        <Skeleton key={i} className="h-7" />
      ))}
    </div>
  );

  const emptyScores = (
    <div className="rounded-lg border border-fred-border bg-fred-bg px-4 py-6 text-center text-sm text-fred-text">
      No scores yet{metric || track ? " for these filters" : ""}. A question is scored once one
      of its months resolves against the real figures, on the 11th of the month after it.
    </div>
  );

  const pivotRowClass = (row: PivotedRow) =>
    row.key.startsWith("__ext_")
      ? "bg-amber-500/5 border-l-2 border-l-amber-400/40"
      : row.status === "retired" || row.status === "superseded"
        ? "text-fred-muted"
        : undefined;

  return (
    <section className="space-y-4" aria-labelledby="for-researchers">
      <h2 id="for-researchers" className="text-xl font-semibold text-fred-text">
        For researchers
      </h2>
      <div
        role="tablist"
        aria-label="For researchers"
        className="flex flex-wrap gap-1 rounded-lg border border-fred-border bg-fred-bg p-1"
      >
        {RESEARCH_TABS.map(({ key, label }) => (
          <button
            key={key}
            type="button"
            role="tab"
            id={`tab-${key}`}
            aria-selected={tab === key}
            aria-controls={`panel-${key}`}
            className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-fred-primary ${
              tab === key ? "bg-fred-primary text-white" : "text-fred-text hover:bg-fred-surface"
            }`}
            onClick={() => setTab(key)}
          >
            {label}
          </button>
        ))}
      </div>

      <div
        role="tabpanel"
        id={`panel-${tab}`}
        aria-labelledby={`tab-${tab}`}
        className="space-y-4"
      >
        {tab === "by-run" ? (
          <>
            {byRun}
            <details className="rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
              <summary className="cursor-pointer text-sm font-medium text-fred-text">
                Every score column by run ({activeEnsemble ? displayModelName(activeEnsemble) : "Fred's forecast"})
              </summary>
              <div className="mt-3">
                {filterBar}
                {loading ? loadingRows : (
                  <div className="overflow-x-auto rounded-lg border border-fred-border">
                    <SortableTable
                      columns={RUN_COLUMNS}
                      rows={runRows}
                      rowKey={(row) => row.key}
                      initialSortKey="run_date"
                      initialSortDirection="desc"
                      tableLayout="auto"
                      emptyMessage="No per-run scores available."
                    />
                  </div>
                )}
              </div>
            </details>
          </>
        ) : null}

        {tab === "by-model" ? (
          <section className="rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
            <CardHeader title="By model">
              {filterBar}
              <HeaderSelect
                id="perf-skill-metric"
                label="Skill on"
                value={skillMetric}
                onChange={(v) => setSkillMetric(v as ScoreType)}
                options={SCORE_TYPES.map((t) => ({ value: t, label: SCORE_TYPE_LABELS[t] }))}
              />
            </CardHeader>
            {data?.summary_rows?.some((r) => isAcePa(r.hazard_code, r.metric)) ? (
              <p className="mb-3 text-xs text-fred-muted">{ACE_PA_INDICATIVE_NOTE}</p>
            ) : null}
            {loading ? loadingRows : isEmpty ? emptyScores : (
              <>
                <div className="overflow-x-auto rounded-lg border border-fred-border">
                  <SortableTable
                    columns={simpleModelColumns}
                    rows={showRetired ? [...forecasterRows.shown, ...forecasterRows.hidden] : forecasterRows.shown}
                    rowKey={(row) => row.key}
                    initialSortKey="avg_brier"
                    initialSortDirection="asc"
                    tableLayout="auto"
                    emptyMessage="No per-model scores available."
                    pinnedOrder={(row) =>
                      row.key === "ensemble_mean_v2" ? -1 : pinActiveFirst(row)
                    }
                    rowClassName={pivotRowClass}
                  />
                </div>
                {forecasterRows.hidden.length ? (
                  <button
                    type="button"
                    className="mt-2 text-sm text-fred-primary underline underline-offset-2"
                    aria-expanded={showRetired}
                    onClick={() => setShowRetired((v) => !v)}
                  >
                    {showRetired
                      ? "Hide retired and shadow models"
                      : `Show retired and shadow models (${forecasterRows.hidden.length})`}
                  </button>
                ) : null}
                <details className="mt-4">
                  <summary className="cursor-pointer text-sm font-medium text-fred-text">
                    Every score column, every model and benchmark
                  </summary>
                  <div className="mt-3 overflow-x-auto rounded-lg border border-fred-border">
                    <SortableTable
                      columns={modelColumns}
                      rows={totalRows}
                      rowKey={(row) => row.key}
                      initialSortKey="avg_brier"
                      initialSortDirection="asc"
                      tableLayout="auto"
                      emptyMessage="No scores available."
                      pinnedOrder={pinActiveFirst}
                      rowClassName={pivotRowClass}
                    />
                  </div>
                </details>
              </>
            )}
          </section>
        ) : null}

        {tab === "by-hazard" ? (
          <section className="rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
            <CardHeader title="By hazard">
              {filterBar}
              {ensembleSelector}
            </CardHeader>
            <p className="mb-3 text-xs text-fred-muted">
              Scores of <strong>{activeEnsemble ? displayModelName(activeEnsemble) : "Fred's forecast"}</strong>{" "}
              for each hazard. Choose another ensemble above.
            </p>
            {loading ? loadingRows : isEmpty ? emptyScores : (
              <div className="overflow-x-auto rounded-lg border border-fred-border">
                <SortableTable
                  columns={PIVOTED_COLUMNS}
                  rows={hazardRowsNamed}
                  rowKey={(row) => row.key}
                  initialSortKey="avg_brier"
                  initialSortDirection="asc"
                  tableLayout="auto"
                  emptyMessage="No hazard-level scores available."
                />
              </div>
            )}
          </section>
        ) : null}

        {tab === "benchmarks" ? (
          <>
            <section className="space-y-4 rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
              {filterBar}
        <div>
          <CardHeader
            as="h3"
            title={`Ensemble skill${activeEnsemble ? ` · ${displayModelName(activeEnsemble)}` : ""}`}
            tip={{
              plain: "How much less error Fred's forecast made than each benchmark; lower error is better.",
              technical: `${TOOLTIP_LOWER_IS_BETTER}\n\n${TOOLTIP_PAIRED_REFERENCE}`,
            }}
          >
            <span className="text-xs text-fred-muted">Lower is better for all three.</span>
            {ensembleSelector}
            <SegmentedToggle
              label="Statistic"
              value={headlineStat}
              onChange={setHeadlineStat}
              options={[
                { value: "avg", label: "Average" },
                { value: "median", label: "Median" },
              ]}
            />
          </CardHeader>
          {loading ? (
            <div className="grid gap-4 md:grid-cols-3">
              {SCORE_TYPES.map((st) => (
                <Skeleton key={st} className="h-28" />
              ))}
            </div>
          ) : (
            <div className="grid gap-4 md:grid-cols-3">
              {headline.map((h) => (
                <div key={h.st} className="rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
                  <div className="mb-2 flex items-center gap-1 text-xs uppercase tracking-wide text-fred-muted">
                    {SCORE_TYPE_LABELS[h.st]} <InfoTooltip term={SCORE_TERMS[h.st]} />
                  </div>
                  <div className="space-y-2">
                    <HeadlineValue cell={h.spd} family="spd" best={h.bestSpd} stat={headlineStat} large />
                    <HeadlineValue cell={h.binary} family="binary" best={h.bestBinary} stat={headlineStat} large={false} />
                  </div>
                </div>
              ))}
            </div>
          )}
          {!loading && censored.length ? (
            <p className="mt-3 text-xs text-fred-muted" data-testid="censored-scores-line">
              People-affected and conflict displacement months known only as a lower bound
              (an IOM DTM rise or an IDMC displacement count), scored on
              &ldquo;at least this many&rdquo;, apart from the cards above:{" "}
              {censored
                .map((c) => `${CENSORED_SCORE_LABELS[c.scoreType]} ${c.value.toFixed(3)}`)
                .join(" · ")}{" "}
              ({censored[0].nQuestions} question{censored[0].nQuestions === 1 ? "" : "s"}).
            </p>
          ) : null}
        </div>

              <div>
                <CardHeader as="h3" title="Against each benchmark, on the same questions" />
                {loading ? loadingRows : (
                  <div className="overflow-x-auto rounded-lg border border-fred-border">
                    <SortableTable
                      columns={benchmarkColumns}
                      rows={benchmarkRows}
                      rowKey={(r) => r.key}
                      initialSortKey="skill"
                      initialSortDirection="desc"
                      tableLayout="auto"
                      emptyMessage="No benchmark has scored the same questions yet."
                    />
                  </div>
                )}
                <p className="mt-2 text-xs text-fred-muted">
                  Error is the Brier score. Each benchmark is compared on the questions both it and
                  the chosen ensemble scored, so rows cover different question sets.{" "}
                  <strong className="text-[#156082]">Bold blue</strong> marks where the ensemble beat
                  the benchmark.
                </p>
              </div>
            </section>
            <ScoresOverTime
              includeTest={includeTest}
              metricFilter={metric}
              track={track}
              ensemble={activeEnsemble}
              referenceRows={referenceRows}
            />
          </>
        ) : null}

        {tab === "sibyl" ? (
          initialSibyl ? (
            <SibylComparison data={initialSibyl} includeTest={includeTest} />
          ) : (
            <p className="text-sm text-fred-muted">No deep research comparison is available.</p>
          )
        ) : null}

        {tab === "coverage" ? (
          <>
            <section className="space-y-4 rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
              <CardHeader title="What has been checked">
                <span className="text-xs text-fred-muted">
                  Counts cover every question in the database, including questions from before
                  the two tracks.
                </span>
              </CardHeader>
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
          <KpiCard
            label={
              <span className="inline-flex items-center gap-1">
                Resolved Questions{" "}
                <InfoTooltip
                  label="Resolved Questions"
                  plain={PLAIN_RESOLVED_QUESTIONS}
                  technical={TOOLTIP_RESOLVED_QUESTIONS}
                />
              </span>
            }
            value={
              ratesLoading ? (
                <Skeleton className="mt-1 h-7 w-24" />
              ) : (
                `${formatInt(coverageTotals.resolved)} / ${formatInt(coverageTotals.eligible)}`
              )
            }
          />
          <KpiCard
            label={
              <span className="inline-flex items-center gap-1">
                Scored Questions{" "}
                <InfoTooltip
                  label="Scored Questions"
                  plain={PLAIN_SCORED_QUESTIONS}
                  technical={TOOLTIP_SCORED_QUESTIONS}
                />
              </span>
            }
            value={formatInt(totalScored)}
          />
          <KpiCard
            label={
              <span className="inline-flex items-center gap-1">
                Track Split{" "}
                <InfoTooltip label="Track Split" plain={PLAIN_TRACK_SPLIT} technical={TOOLTIP_TRACK_SPLIT} />
              </span>
            }
            value={`T1 ${formatInt(data.track_counts?.track1 ?? 0)} / T2 ${formatInt(data.track_counts?.track2 ?? 0)}`}
          />
          <KpiCard label="Hazards" value={formatInt(kpiStats.hazards)} />
          <KpiCard
            label={
              <span className="inline-flex items-center gap-1">
                Models <InfoTooltip label="Models" plain={PLAIN_MODELS_KPI} technical={TOOLTIP_MODELS_KPI} />
              </span>
            }
            value={
              <span className="inline-flex items-baseline gap-2">
                {formatInt(kpiStats.models)}
                {knowsActive ? (
                  <span className="text-xs font-normal text-fred-muted">
                    {formatInt(data.active_models?.filter((m) => m.role === "ensemble").length ?? 0)} in the current ensemble
                  </span>
                ) : null}
              </span>
            }
          />
        </div>

            </section>
      {/* Resolution Coverage Summary */}
      {ratesLoading ? (
        <section className="rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
          <CardHeader title="Resolution Coverage" />
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} className="h-16" />
            ))}
          </div>
        </section>
      ) : visibleResolutionRates.length > 0 ? (
        <section className="rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
          <CardHeader title="Resolution Coverage">
            <span className="text-xs text-fred-muted">
              Eligible {formatInt(coverageTotals.eligible)} · Resolved{" "}
              {formatInt(coverageTotals.resolved)} · Pending (too new){" "}
              {formatInt(coverageTotals.pending)}
            </span>
          </CardHeader>
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {visibleResolutionRates.map((row) => {
              const pending = row.pending_too_new ?? 0;
              const eligible = Math.max(
                0,
                row.total_questions - pending,
              );
              // Eligible rate = resolved / (total - pending). This is the
              // honest accuracy number — denominator excludes questions that
              // can't possibly be resolved yet.
              const eligibleRate =
                eligible > 0 ? row.resolved_questions / eligible : null;
              const isAllPending =
                row.total_questions > 0 && eligible === 0 && pending > 0;
              const colorClass = coverageColor(eligibleRate, isAllPending);
              const metricLabel =
                row.metric === "EVENT_OCCURRENCE"
                  ? "Binary (event)"
                  : row.metric === "PHASE3PLUS_IN_NEED"
                    ? "Phase 3+"
                    : row.metric;
              const pctLabel =
                eligibleRate == null
                  ? "No eligible questions"
                  : `${(eligibleRate * 100).toFixed(1)}% scored`;
              return (
                <div
                  key={`${row.hazard_code}-${row.metric}`}
                  className="rounded border border-fred-border bg-fred-surface px-3 py-2"
                  title={
                    isAllPending
                      ? `${pending} questions in this group are from the latest forecast epoch — their earliest horizon hasn't reached the resolution calendar cutoff yet.`
                      : pending > 0
                        ? `${pending} additional question(s) too new to resolve yet.`
                        : undefined
                  }
                >
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-fred-muted">
                    {row.hazard_code} / {metricLabel}
                  </div>
                  <div className={`mt-1 text-sm font-medium ${colorClass}`}>
                    {isAllPending ? "Awaiting first horizon" : pctLabel}
                  </div>
                  <div className="text-xs text-fred-muted">
                    {isAllPending ? (
                      <>
                        0 of 0 eligible — {pending} too new, will resolve next
                        month
                      </>
                    ) : (
                      <>
                        {row.resolved_questions} of {eligible} eligible
                        {pending > 0 ? ` · ${pending} too new` : null}
                      </>
                    )}
                  </div>
                  {isAcePa(row.hazard_code, row.metric) ? (
                    <div className="mt-1 text-[11px] leading-snug text-fred-muted">
                      {ACE_PA_INDICATIVE_NOTE}
                    </div>
                  ) : null}
                </div>
              );
            })}
          </div>
        </section>
      ) : null}

          </>
        ) : null}

        {tab === "reports" ? reports : null}
      </div>

      <details className="rounded-lg border border-fred-border bg-fred-surface p-4 shadow-fredCard">
        <summary className="cursor-pointer text-sm font-medium text-fred-text">
          How the scores are calculated
        </summary>
        <div className="mt-3">
          <AboutScores />
        </div>
      </details>
    </section>
  );
}
