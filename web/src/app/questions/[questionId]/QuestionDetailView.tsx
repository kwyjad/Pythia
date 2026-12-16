"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import type { ReactNode } from "react";

import CollapsiblePanel from "../../../components/CollapsiblePanel";
import InfoTooltip, { Term } from "../../../components/InfoTooltip";
import { forecasterName } from "../../../lib/public_names";
import BinaryPanel from "./BinaryPanel";
import SpdPanel from "./SpdPanel";
import { asString } from "../../../lib/excerpts";
import {
  cleanRationale,
  extractForecastRationale,
  extractForecastSummary,
  extractModelRationales,
  plainJargon,
} from "../../../lib/forecast_rationale";
import {
  answerSummary,
  argMax,
  bandLabelShort,
  compactFigure,
  expectedValue,
  percentLabel,
} from "../../../lib/forecast_format";
import { formatModelList, formatModelName } from "../../../lib/model_names";
import { isIndividualForecaster } from "../../../lib/performance_data";
import { hazardLabel, plainQuestion, plainTitle, resolutionSource } from "../../../lib/plain_titles";
import { withGlossaryTerms } from "../../../components/GlossaryText";
import type { GlossaryKey } from "../../../lib/public_names";
import { formatScenario } from "../../../lib/scenario_format";
import { apiGet } from "../../../lib/api";
import { callIdsToFetch, createTranscriptLoader } from "../../../lib/transcripts";
import type { TranscriptText } from "../../../lib/transcripts";
import type { ForecastOverviewRow, QuestionBundleResponse } from "../../../lib/types";
import { ratioLabel, windowLabel, withTest } from "../../_home/format";
import { addMonths, forecastRunDate, longDate, monthLabel, shortMonth } from "../../interpreter/lib";
import { VERDICT_WORDS } from "../filters";
import {
  RC_LEVEL_WORDS,
  SCAN_SKIPPED_TEXT,
  directionWords,
  publishedLabel,
  tierWords,
  windowWords,
  firstScoredMonth,
  peakIndexFor,
  publishedForecast,
  statusText,
} from "./question_view";

type ModelRow = Record<string, unknown>;

const getTextList = (value: unknown): string[] => {
  if (Array.isArray(value)) {
    return value.map((item) => {
      if (item && typeof item === "object") {
        // Handle trigger_signals objects: { signal: string, timeframe_months: number }
        const obj = item as Record<string, unknown>;
        if (typeof obj.signal === "string") return obj.signal;
        // Fallback: try common text keys
        for (const key of ["text", "description", "name", "label", "value"]) {
          if (typeof obj[key] === "string") return obj[key] as string;
        }
        return JSON.stringify(item);
      }
      return String(item);
    });
  }
  if (value && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const values = Object.values(obj).flatMap((item) =>
      Array.isArray(item) ? item : []
    );
    if (values.length) {
      return values.map((item) => String(item));
    }
  }
  if (typeof value === "string" && value.trim().length > 0) {
    return [value];
  }
  return [];
};


const resolveLatestDate = (rows: ModelRow[]): string | null => {
  const dates = rows
    .map((row) => row.created_at)
    .filter((value): value is string => typeof value === "string")
    .map((value) => new Date(value))
    .filter((value) => !Number.isNaN(value.getTime()));
  if (!dates.length) return null;
  const latest = dates.reduce((max, current) => (current > max ? current : max));
  return latest.toISOString().slice(0, 10);
};

const getModelNamesForPhase = (
  byPhase: Record<string, ModelRow[]>,
  phase: string
): string => {
  const rows = byPhase?.[phase] ?? [];
  const names: string[] = [];
  rows.forEach((row) => {
    const name =
      (row.model_id as string | undefined) ??
      (row.model_name as string | undefined) ??
      (row.model as string | undefined);
    if (name) {
      names.push(name);
    }
  });
  return formatModelList(names);
};

const getModelNamesForPhases = (
  byPhase: Record<string, ModelRow[]>,
  phases: string[]
): string => {
  const names: string[] = [];
  phases.forEach((phase) => {
    const rows = byPhase?.[phase] ?? [];
    rows.forEach((row) => {
      const name =
        (row.model_id as string | undefined) ??
        (row.model_name as string | undefined) ??
        (row.model as string | undefined);
      if (name) {
        names.push(name);
      }
    });
  });
  return formatModelList(names);
};

const renderScenarioBlocks = (text?: string | null) => {
  if (!text) {
    return <p className="text-sm text-fred-text">No scenario narrative available.</p>;
  }
  const blocks = formatScenario(text);
  if (!blocks.length) {
    return <p className="text-sm text-fred-text">No scenario narrative available.</p>;
  }
  const elements: ReactNode[] = [];
  const bulletBuffer: string[] = [];
  let listIndex = 0;

  const flushBullets = () => {
    if (!bulletBuffer.length) return;
    elements.push(
      <ul
        key={`scenario-list-${listIndex}`}
        className="list-disc space-y-1 pl-5 text-sm text-fred-text"
      >
        {bulletBuffer.map((item, index) => (
          <li key={`scenario-li-${listIndex}-${index}`}>{item}</li>
        ))}
      </ul>
    );
    bulletBuffer.length = 0;
    listIndex += 1;
  };

  blocks.forEach((block, index) => {
    if (block.type === "li") {
      bulletBuffer.push(block.text);
      return;
    }
    flushBullets();
    if (block.type === "h2") {
      elements.push(
        <h3 key={`scenario-h2-${index}`} className="text-base font-semibold text-fred-primary">
          {block.text}
        </h3>
      );
      return;
    }
    if (block.type === "h3") {
      elements.push(
        <h4 key={`scenario-h3-${index}`} className="text-sm font-semibold text-fred-text">
          {block.text}
        </h4>
      );
      return;
    }
    elements.push(
      <p
        key={`scenario-p-${index}`}
        className="text-sm text-fred-text leading-relaxed"
      >
        {block.text}
      </p>
    );
  });

  flushBullets();

  return <div className="space-y-2">{elements}</div>;
};

const formatTimeframe = (value: unknown): string | null => {
  if (typeof value === "number" && Number.isFinite(value)) {
    return `${value} months`;
  }
  if (typeof value === "string" && value.trim().length > 0) {
    return value;
  }
  return null;
};

const renderParagraphs = (text: string) => {
  const blocks = text
    .split(/\n\s*\n/)
    .map((block) => block.trim())
    .filter(Boolean);
  return blocks.map((block, index) => (
    <p key={`paragraph-${index}`} className="text-sm text-fred-text leading-relaxed">
      {block.replace(/\s+/g, " ")}
    </p>
  ));
};

type PromptStage = {
  key: string;
  label: string;
  promptOnly?: boolean;
  dedup?: boolean;
};

// ---------------------------------------------------------------------------
// Reasoning Trace renderer
// ---------------------------------------------------------------------------
type ReasoningTrace = {
  prior?: {
    spd?: number[];
    rationale?: string;
  };
  updates?: {
    signal?: string;
    direction?: string;
    magnitude?: string;
    months_affected?: string;
    delta?: number[];
    post_update_spd?: number[];
  }[];
  point_estimate?: string;
  point_estimate_bucket?: number;
  rc_assessment?: string;
};

const fmtProbs = (arr: number[] | undefined): string => {
  if (!arr || !Array.isArray(arr)) return "—";
  return "[" + arr.map((v) => (typeof v === "number" ? v.toFixed(3) : String(v))).join(", ") + "]";
};

const ReasoningTraceBlock = ({ trace }: { trace: ReasoningTrace }) => {
  const prior = trace.prior;
  const updates = trace.updates ?? [];
  const pointEstimate = trace.point_estimate;
  const rcAssessment = trace.rc_assessment;

  return (
    <div className="space-y-3 text-sm text-fred-text">
      {/* Prior */}
      {prior ? (
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-wide text-fred-muted">Prior</div>
          <div className="mt-1 rounded border border-fred-secondary bg-fred-surface p-2 space-y-1">
            <div><span className="text-fred-muted">SPD:</span> {fmtProbs(prior.spd)}</div>
            {prior.rationale ? (
              <div><span className="text-fred-muted">Rationale:</span> {prior.rationale}</div>
            ) : null}
          </div>
        </div>
      ) : null}

      {/* Updates */}
      {updates.length > 0 ? (
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-wide text-fred-muted">
            Evidence Updates ({updates.length})
          </div>
          <div className="mt-1 space-y-2">
            {updates.map((update, i) => (
              <div key={`update-${i}`} className="rounded border border-fred-secondary bg-fred-surface p-2 space-y-1">
                <div className="flex flex-wrap gap-2">
                  <span className="font-semibold">{update.signal ?? `Signal ${i + 1}`}</span>
                  {update.direction ? (
                    <span className={`text-xs px-1.5 py-0.5 rounded ${
                      update.direction === "UP"
                        ? "bg-red-900/30 text-red-400"
                        : "bg-green-900/30 text-green-400"
                    }`}>
                      {update.direction}
                    </span>
                  ) : null}
                  {update.magnitude ? (
                    <span className="text-xs px-1.5 py-0.5 rounded bg-fred-secondary text-fred-muted">
                      {update.magnitude}
                    </span>
                  ) : null}
                  {update.months_affected ? (
                    <span className="text-xs text-fred-muted">months: {update.months_affected}</span>
                  ) : null}
                </div>
                {update.delta ? (
                  <div><span className="text-fred-muted">Delta:</span> {fmtProbs(update.delta)}</div>
                ) : null}
                {update.post_update_spd ? (
                  <div><span className="text-fred-muted">Post-update SPD:</span> {fmtProbs(update.post_update_spd)}</div>
                ) : null}
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {/* Point estimate & RC assessment */}
      {(pointEstimate || rcAssessment) ? (
        <div className="flex flex-wrap gap-4">
          {pointEstimate ? (
            <div>
              <span className="text-fred-muted">Point estimate:</span>{" "}
              <span className="font-semibold">{pointEstimate}</span>
            </div>
          ) : null}
          {rcAssessment ? (
            <div>
              <span className="text-fred-muted">RC assessment:</span>{" "}
              <span className={`font-semibold ${
                rcAssessment === "accepted"
                  ? "text-red-400"
                  : rcAssessment === "rebutted"
                  ? "text-green-400"
                  : "text-yellow-400"
              }`}>
                {rcAssessment}
              </span>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
};

const PROMPT_STAGES: PromptStage[] = [
  { key: "regime_change", label: "Regime Change", dedup: true },
  { key: "rc_grounding", label: "RC Grounding" },
  { key: "triage", label: "Triage", dedup: true },
  { key: "triage_grounding", label: "Triage Grounding" },
  { key: "adversarial_check", label: "Adversarial Check" },
  { key: "forecast", label: "Forecast (SPD)", promptOnly: true, dedup: true },
  { key: "scenario", label: "Scenario", promptOnly: true },
];

// Shared across panels and re-renders, so a stage opened twice costs one request.
const loadTranscripts = createTranscriptLoader(async (ids) => {
  const data = await apiGet<{ rows: Array<{ call_id: string } & TranscriptText> }>("/llm_call_text", {
    call_ids: ids.join(","),
  });
  return Object.fromEntries(data.rows.map((row) => [row.call_id, row]));
});

const renderPromptBlock = (label: string, text: string) => (
  <div>
    <div className="text-[11px] font-semibold uppercase tracking-wide text-fred-muted">{label}</div>
    <pre className="mt-1 max-h-96 overflow-auto whitespace-pre-wrap break-words rounded border border-fred-secondary bg-fred-surface p-2 text-xs text-fred-text">
      {text}
    </pre>
  </div>
);

const PromptViewerSection = ({
  groupedLlmCalls,
  tracesByModel,
  stageKeys,
  heading = "Model prompts and responses",
}: {
  groupedLlmCalls: Record<string, ModelRow[]>;
  tracesByModel: Map<string, ReasoningTrace>;
  /** Only these stages (a step of the trail); all when absent. */
  stageKeys?: string[];
  heading?: string | null;
}) => {
  const [texts, setTexts] = useState<Record<string, TranscriptText>>({});
  const [stageState, setStageState] = useState<Record<string, "loading" | "error" | "done">>({});

  const openStage = (stageKey: string, stage: PromptStage, rows: ModelRow[]) => {
    if (stageState[stageKey] === "loading" || stageState[stageKey] === "done") return;
    // Rows that already carry text (an older bundle) need no fetch.
    const ids = callIdsToFetch(stage, rows).filter((id) => {
      const row = rows.find((r) => r.call_id === id);
      return !(row && (asString(row.prompt_text) || asString(row.response_text)));
    });
    if (!ids.length) {
      setStageState((prev) => ({ ...prev, [stageKey]: "done" }));
      return;
    }
    setStageState((prev) => ({ ...prev, [stageKey]: "loading" }));
    loadTranscripts(ids)
      .then((got) => {
        setTexts((prev) => ({ ...prev, ...got }));
        setStageState((prev) => ({ ...prev, [stageKey]: "done" }));
      })
      .catch(() => setStageState((prev) => ({ ...prev, [stageKey]: "error" })));
  };

  const textFor = (row: ModelRow) => {
    const loaded = typeof row.call_id === "string" ? texts[row.call_id] : undefined;
    return {
      prompt: asString(row.prompt_text) ?? loaded?.prompt_text ?? "",
      response: asString(row.response_text) ?? loaded?.response_text ?? "",
    };
  };

  return (
  <section className="space-y-3">
    {heading ? <h3 className="text-base font-semibold text-fred-text">{heading}</h3> : null}
    {PROMPT_STAGES.filter((stage) => !stageKeys || stageKeys.includes(stage.key)).map((stage) => {
      const rows = groupedLlmCalls[stage.key] ?? [];
      const status = stageState[stage.key];
      if (!rows.length) {
        return (
          <CollapsiblePanel key={stage.key} title={stage.label}>
            <p className="text-sm text-fred-text">No data available for this stage.</p>
          </CollapsiblePanel>
        );
      }
      const firstPrompt = rows[0] ? textFor(rows[0]).prompt : "";
      const shouldDedup = stage.dedup && rows.length > 1;
      const isForecast = stage.key === "forecast";

      return (
        <CollapsiblePanel
          key={stage.key}
          title={stage.label}
          onToggle={(open) => {
            if (open) openStage(stage.key, stage, rows);
          }}
        >
          <div className="space-y-4">
            {status === "loading" ? (
              <p className="text-xs text-fred-muted">Loading prompts and responses…</p>
            ) : null}
            {status === "error" ? (
              <p className="text-xs text-red-600">
                Could not load the prompt text for this stage. The server may be busy; close and reopen
                the panel to try again.
              </p>
            ) : null}
            {/* Shared prompt (for deduplicated stages) */}
            {shouldDedup && firstPrompt ? (
              <div className="rounded border border-fred-secondary bg-fred-surface p-3">
                {renderPromptBlock("Prompt", firstPrompt)}
              </div>
            ) : null}
            {/* Per-row content */}
            {rows.map((row, index) => {
              const modelName = asString(row.model_name) ?? asString(row.model_id) ?? "Unknown model";
              const timestamp = asString(row.timestamp) ?? asString(row.created_at) ?? "";
              const { prompt: promptText, response: responseText } = textFor(row);

              // For forecast stage, look up the reasoning trace by model name
              const trace = isForecast ? tracesByModel.get(modelName) : undefined;

              return (
                <div key={`${stage.key}-${index}`} className="space-y-2 rounded border border-fred-secondary bg-fred-surface p-3">
                  <div className="flex flex-wrap items-center gap-2 text-xs text-fred-muted">
                    <span className="font-semibold">{modelName}</span>
                    {timestamp ? <span>{timestamp}</span> : null}
                  </div>
                  {/* Show prompt inline only if NOT deduplicated */}
                  {!shouldDedup && promptText ? renderPromptBlock("Prompt", promptText) : null}
                  {/* For forecast stage, show reasoning trace instead of raw response */}
                  {isForecast ? (
                    trace ? (
                      <div className="mt-2">
                        <div className="text-[11px] font-semibold uppercase tracking-wide text-fred-muted mb-2">Reasoning Trace</div>
                        <ReasoningTraceBlock trace={trace} />
                      </div>
                    ) : (
                      <p className="mt-2 text-xs text-fred-muted">No reasoning trace available.</p>
                    )
                  ) : (
                    <>
                      {/* Show response unless promptOnly */}
                      {!stage.promptOnly && responseText
                        ? renderPromptBlock(
                            shouldDedup ? `Response ${index + 1}` : "Response",
                            responseText
                          )
                        : null}
                      {status === "done" && !promptText && !responseText ? (
                        <p className="text-xs text-fred-muted">No transcript data available for this call.</p>
                      ) : null}
                    </>
                  )}
                </div>
              );
            })}
          </div>
        </CollapsiblePanel>
      );
    })}
  </section>
  );
};

// ---------------------------------------------------------------------------
// The page (Dec 2026 redesign): an answer first, then why, then how it was
// made, with every detail the old page showed one click away.
// ---------------------------------------------------------------------------

export type EarlierForecast = {
  question_id: string;
  window_start?: string | null;
  hs_run_id?: string | null;
};

type QuestionDetailViewProps = {
  bundle: QuestionBundleResponse;
  /** This forecast's row of /v1/forecasts/overview (ratio, peak, flag, verdict). */
  overview?: ForecastOverviewRow | null;
  earlier?: EarlierForecast[];
  countryName?: string | null;
  includeTest?: boolean;
};

const STEP_STAGES: Record<string, string[]> = {
  scan: ["triage", "triage_grounding"],
  break: ["regime_change", "rc_grounding", "adversarial_check"],
  forecast: ["forecast", "scenario"],
};

const cardClass = "rounded-lg border border-fred-border bg-fred-surface p-4 text-fred-text";

const fmt2 = (v: unknown): string | null => {
  const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : NaN;
  return Number.isFinite(n) ? n.toFixed(2) : null;
};

function OutcomeBars({
  labels,
  probs,
  isBinary,
  highlight,
}: {
  labels: string[];
  probs: number[];
  isBinary: boolean;
  highlight: number | null;
}) {
  const rows = isBinary
    ? [
        { label: "Alert raised", p: probs[0] ?? 0 },
        { label: "No alert", p: 1 - (probs[0] ?? 0) },
      ]
    : labels.map((label, i) => ({ label: bandLabelShort(label), p: probs[i] ?? 0 }));
  return (
    <ul className="space-y-1.5" data-testid="outcome-bars">
      {rows.map((row, i) => (
        <li key={row.label} className="grid grid-cols-[7.5rem_1fr_3rem] items-center gap-2 text-sm">
          <span className={`truncate ${i === highlight ? "font-semibold text-fred-text" : "text-fred-muted"}`}>{row.label}</span>
          <span className="h-3 rounded bg-[#EEF2F4]" aria-hidden="true">
            <span
              className={`block h-3 rounded ${i === highlight ? "bg-fred-primary" : "bg-[#9DB9C9]"}`}
              style={{ width: `${Math.max(0, Math.min(100, row.p * 100))}%` }}
            />
          </span>
          <span className="text-right tabular-nums">{percentLabel(row.p)}</span>
        </li>
      ))}
    </ul>
  );
}

const QuestionDetailView = ({
  bundle,
  overview = null,
  earlier = [],
  countryName = null,
  includeTest = false,
}: QuestionDetailViewProps) => {
  const question = (bundle.question ?? {}) as Record<string, unknown>;
  const hs = (bundle.hs ?? {}) as Record<string, unknown>;
  const forecast = (bundle.forecast ?? {}) as Record<string, unknown>;
  const context = (bundle.context ?? {}) as Record<string, unknown>;
  const llm = (bundle.llm_calls ?? {}) as Record<string, unknown>;

  const ensemble = (forecast.ensemble_spd ?? []) as ModelRow[];
  const rawSpd = useMemo(() => (forecast.raw_spd ?? []) as ModelRow[], [forecast.raw_spd]);
  const scenarioWriter = (forecast.scenario_writer ?? []) as ModelRow[];
  const triage = (hs.triage ?? {}) as Record<string, unknown>;
  const resolutions = useMemo(() => (context.resolutions ?? []) as ModelRow[], [context.resolutions]);
  const byPhase = (llm.by_phase ?? {}) as Record<string, ModelRow[]>;

  const questionId = asString(question.question_id) ?? "";
  const iso3 = (asString(question.iso3) ?? "").toUpperCase();
  const hazard = asString(question.hazard_code) ?? "";
  const metric = asString(question.metric) ?? "";
  const country = countryName ?? overview?.country_name ?? iso3;
  const targetMonth = asString(question.target_month) ?? null;
  const windowStart = question.window_start_date
    ? String(question.window_start_date).slice(0, 7)
    : addMonths(targetMonth, -5);
  const windowEnd = addMonths(windowStart, 5);
  const windowText = windowLabel(windowStart, windowEnd);
  const track = typeof question.track === "number" ? question.track : Number(question.track) || null;
  const forecasterRunId = asString(forecast.forecaster_run_id);
  const hsRunId = asString(question.hs_run_id);
  const madeOn = forecastRunDate(forecasterRunId, hsRunId) ?? resolveLatestDate(ensemble);

  const published = useMemo(() => publishedForecast(bundle), [bundle]);
  const memberCount = useMemo(
    () => new Set(rawSpd.map((r) => String(r.model_name ?? "")).filter((m) => isIndividualForecaster(m))).size,
    [rawSpd]
  );
  const peakIndex = useMemo(
    () => peakIndexFor(published, windowStart, overview?.peak_month),
    [published, windowStart, overview?.peak_month]
  );
  const peakMonth = addMonths(windowStart, peakIndex);
  const answer = useMemo(
    () =>
      published.months.length
        ? answerSummary({
            metric,
            labels: published.labels,
            months: published.months,
            peakIndex,
            peakMonthLabel: peakMonth ? monthLabel(peakMonth) : "the peak month",
          })
        : null,
    [published, metric, peakIndex, peakMonth]
  );
  const peakExpected =
    published.months.length && !published.isBinary
      ? expectedValue(published.months[peakIndex] ?? [], published.centroids)
      : null;
  const [tab, setTab] = useState<number | "peak">("peak");
  const tabIndex = tab === "peak" ? peakIndex : tab;
  const [showCalc, setShowCalc] = useState(false);
  const [openStep, setOpenStep] = useState<string | null>(null);
  const [showAllPrompts, setShowAllPrompts] = useState(false);
  const [scenarioIndex, setScenarioIndex] = useState(0);
  const selectedScenario = scenarioWriter[scenarioIndex] ?? scenarioWriter[0];
  const selectedScenarioText = asString(selectedScenario?.text);

  // One plain summary when the pipeline stored one; each model's own words
  // labelled with the model and folded away (Dec 2026 review: five
  // unlabelled first-person rationales full of pipeline jargon).
  const forecastSummary = useMemo(() => {
    const s = extractForecastSummary(bundle);
    return s ? plainJargon(cleanRationale(s).join(" ")) : null;
  }, [bundle]);
  const modelRationales = useMemo(
    () =>
      extractModelRationales(bundle).map((r) => ({
        model: r.model,
        paragraphs: cleanRationale(r.text).map(plainJargon),
      })),
    [bundle]
  );
  const rationale = modelRationales.length ? [] : cleanRationale(extractForecastRationale(bundle)).map(plainJargon);
  const drivers = getTextList(triage.drivers_json);
  const rcJson = (triage.regime_change_json ?? null) as Record<string, unknown> | null;
  const rcRationaleBullets = getTextList(rcJson?.rationale_bullets);
  const rcTriggerList = Array.isArray(rcJson?.trigger_signals) ? (rcJson?.trigger_signals as unknown[]) : [];
  const rcTriggerSignals = getTextList(rcJson?.trigger_signals);
  const rcConfidenceNote = asString(rcJson?.confidence_note);
  const triageConfidenceNote = asString(triage.confidence_note);
  const scenarioStubText = asString(triage.scenario_stub);
  const dataQuality = (triage.data_quality_json ?? null) as Record<string, unknown> | null;
  const dataQualityEntries = [
    { label: "Source", value: asString(dataQuality?.resolution_source) },
    { label: "Reliability", value: asString(dataQuality?.reliability) },
    { label: "Notes", value: asString(dataQuality?.notes) },
  ].filter((entry) => entry.value);

  // An RC-promoted hazard was never triaged: its 0.0 score is a placeholder,
  // and rows written before 2026-09-29 store the tier as "quiet" (the status
  // in data_quality_json says rc_promoted).
  const rcPromoted =
    asString(triage.tier) === "rc_promoted" || asString(dataQuality?.status) === "rc_promoted";
  const triageScore = rcPromoted ? null : fmt2(triage.triage_score);
  const tier = rcPromoted ? "rc_promoted" : asString(triage.tier);
  const rcLikelihood = fmt2(triage.regime_change_likelihood);
  const rcMagnitude = fmt2(triage.regime_change_magnitude);
  const rcScore = fmt2(triage.regime_change_score);
  const rcLevelRaw = Number(asString(triage.regime_change_level) ?? triage.regime_change_level);
  const rcLevel = Number.isFinite(rcLevelRaw) ? rcLevelRaw : null;
  const rcDirection = asString(triage.regime_change_direction);
  const rcWindow = asString(triage.regime_change_window);

  const spdModels = getModelNamesForPhases(byPhase, ["spd_v2", "binary_v2"]);
  const scenarioModels = getModelNamesForPhase(byPhase, "scenario_v2");
  const sibylRan = ensemble.some((r) => String(r.model_name ?? "").toLowerCase() === "sibyl");
  const score = overview?.score ?? null;
  const scoredMonths = score?.months ?? [];
  const flagged = Boolean(overview?.flagged);

  const requestedHsRunId = asString(question.requested_hs_run_id);
  const showRequestedRunBanner = Boolean(requestedHsRunId) && question.requested_hs_run_id_matched === false;

  const debugEnabled = useMemo(() => {
    if (typeof window === "undefined") return false;
    const params = new URLSearchParams(window.location.search);
    if (params.get("debug_question") === "1") return true;
    try {
      return window.localStorage.getItem("pythia_debug_question") === "1";
    } catch {
      return false;
    }
  }, []);

  const llmRows = useMemo(() => (llm.rows ?? []) as ModelRow[], [llm.rows]);
  const groupedLlmCalls = useMemo(() => {
    const groups: Record<string, ModelRow[]> = {};
    PROMPT_STAGES.forEach((stage) => {
      groups[stage.key] = [];
    });
    llmRows.forEach((row) => {
      const hz = ((row.hazard_code as string) ?? "").toLowerCase();
      const phase = ((row.phase as string) ?? "").toLowerCase();
      if (hz.startsWith("rc_") && hz.includes("_pass_")) {
        groups.regime_change.push(row);
      } else if (hz.startsWith("grounding_")) {
        groups.rc_grounding.push(row);
      } else if (hz.startsWith("triage_") && hz.includes("_pass_")) {
        groups.triage.push(row);
      } else if (hz.startsWith("triage_grounding_")) {
        groups.triage_grounding.push(row);
      } else if (hz.includes("adversarial") || phase.includes("adversarial")) {
        groups.adversarial_check.push(row);
      } else if (phase === "spd_v2" || phase === "binary_v2") {
        groups.forecast.push(row);
      } else if (phase === "scenario_v2") {
        groups.scenario.push(row);
      }
    });
    return groups;
  }, [llmRows]);

  // model_name -> reasoning trace (one per model; rows repeat per bucket).
  const tracesByModel = useMemo(() => {
    const map = new Map<string, ReasoningTrace>();
    rawSpd.forEach((row) => {
      const modelName = asString(row.model_name);
      if (!modelName || map.has(modelName)) return;
      const traceRaw = row.reasoning_trace_json;
      if (!traceRaw) return;
      try {
        const parsed = typeof traceRaw === "string" ? JSON.parse(traceRaw) : traceRaw;
        if (parsed && typeof parsed === "object") map.set(modelName, parsed as ReasoningTrace);
      } catch {
        // Ignore malformed JSON
      }
    });
    return map;
  }, [rawSpd]);

  const outcomeByHorizon = useMemo(() => {
    const map = new Map<number, ModelRow>();
    resolutions.forEach((row) => {
      const h = Number(row.horizon_m);
      if (Number.isFinite(h)) map.set(h, row);
    });
    return map;
  }, [resolutions]);

  const modelsOf = (rows: ModelRow[] = []) =>
    formatModelList(rows.map((r) => String(r.model_id ?? r.model_name ?? "")).filter(Boolean));

  const downloadJson = () => {
    const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${questionId || "forecast"}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const trackTerm =
    track === 1 ? (
      <Term term="track1" />
    ) : track === 2 ? (
      <Term term="track2" />
    ) : null;

  const steps: Array<{
    key: string;
    title: string;
    term?: GlossaryKey;
    body: ReactNode;
    dashed?: boolean;
  }> = [
    {
      key: "scan",
      title: "1. Scan",
      term: "triage",
      body: (
        <>
          <p>
            {triageScore
              ? `How serious now: ${triageScore} of 1.`
              : rcPromoted
                ? SCAN_SKIPPED_TEXT
                : "No triage score recorded."}
            {tier && !rcPromoted && tierWords(tier) ? ` ${tierWords(tier)}.` : ""}
          </p>
          {modelsOf(groupedLlmCalls.triage) !== "—" ? (
            <p className="text-xs text-fred-muted">
              Run by {modelsOf(groupedLlmCalls.triage)}
              {groupedLlmCalls.triage_grounding.length ? ", with a web search first" : ""}.
            </p>
          ) : null}
          {triageConfidenceNote || scenarioStubText || dataQualityEntries.length ? (
            <details className="mt-2 text-sm">
              <summary className="cursor-pointer text-fred-primary">More from the scan</summary>
              <div className="mt-2 space-y-2">
                {triageConfidenceNote ? <p>{triageConfidenceNote}</p> : null}
                {scenarioStubText ? (
                  <div>
                    <div className="text-xs font-semibold uppercase tracking-wide text-fred-muted">Scenario sketch</div>
                    {renderScenarioBlocks(scenarioStubText)}
                  </div>
                ) : null}
                {dataQualityEntries.length ? (
                  <div>
                    <div className="text-xs font-semibold uppercase tracking-wide text-fred-muted">Data quality</div>
                    {dataQualityEntries.map((entry) => (
                      <p key={entry.label}>
                        <span className="text-fred-muted">{entry.label}:</span> {entry.value}
                      </p>
                    ))}
                  </div>
                ) : null}
              </div>
            </details>
          ) : null}
        </>
      ),
    },
    {
      key: "break",
      title: "2. Break check",
      term: "regime_change",
      body: (
        <>
          <p>
            {rcLikelihood ? `Chance of a break ${rcLikelihood}` : "No break check recorded"}
            {rcMagnitude ? `, size ${rcMagnitude}` : ""}
            {rcLevel != null ? `. Level ${rcLevel}: ${RC_LEVEL_WORDS[rcLevel] ?? ""}` : ""}.
          </p>
          {track ? <p className="mt-1">Sent to {trackTerm}</p> : null}
          {modelsOf(groupedLlmCalls.regime_change) !== "—" ? (
            <p className="text-xs text-fred-muted">Run by {modelsOf(groupedLlmCalls.regime_change)}.</p>
          ) : null}
          {rcScore || rcDirection || rcWindow || rcRationaleBullets.length || rcConfidenceNote ? (
            <details className="mt-2 text-sm">
              <summary className="cursor-pointer text-fred-primary">More from the break check</summary>
              <div className="mt-2 space-y-2">
                <p className="text-fred-muted">
                  {[
                    rcScore ? `Score ${rcScore}` : null,
                    rcDirection ? `direction ${directionWords(rcDirection)}` : null,
                    rcWindow ? windowWords(rcWindow, windowStart) ?? null : null,
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                </p>
                {rcRationaleBullets.length ? (
                  <ul className="list-disc space-y-1 pl-5">
                    {rcRationaleBullets.map((b, i) => (
                      <li key={`rcb-${i}`}>{b}</li>
                    ))}
                  </ul>
                ) : null}
                {rcConfidenceNote ? <p>{rcConfidenceNote}</p> : null}
              </div>
            </details>
          ) : null}
        </>
      ),
    },
    {
      key: "forecast",
      title: "3. Forecast",
      term: "fred_forecast",
      body: (
        <>
          <p>{spdModels !== "—" ? `Made by ${spdModels}.` : "No forecast call recorded."}</p>
          {published.model ? (
            <p className="text-xs text-fred-muted">
              Published as {publishedLabel(published.model, memberCount)}{" "}
              <InfoTooltip
                label={publishedLabel(published.model, memberCount) ?? ""}
                plain={
                  published.model.toLowerCase() === "ensemble_mean_v2"
                    ? "Each model forecasts on its own; Fred publishes the simple average of their answers."
                    : forecasterName(published.model).plain || "The forecast Fred published for this question."
                }
                technical={`Stored as ${published.model}. ${forecasterName(published.model).technical}`}
              />
              .
            </p>
          ) : null}
          {scenarioModels !== "—" ? <p className="text-xs text-fred-muted">Scenario written by {scenarioModels}.</p> : null}
        </>
      ),
    },
    {
      key: "check",
      title: "4. Check",
      term: "usual_level",
      dashed: scoredMonths.length === 0,
      body:
        scoredMonths.length === 0 ? (
          <p>
            Not scored yet · Scored against {resolutionSource(hazard, metric)}, month by month, from{" "}
            {monthLabel(firstScoredMonth(windowStart))}.
          </p>
        ) : (
          <>
            <p className="font-semibold">
              {score?.verdict ? `${VERDICT_WORDS[score.verdict]} than the country's usual level` : "Scored"}
              {score?.model_error != null && score?.usual_error != null
                ? ` (error ${score.model_error.toFixed(3)} against ${score.usual_error.toFixed(3)})`
                : ""}
            </p>
            <ul className="mt-2 space-y-1 text-sm">
              {scoredMonths.map((m) => {
                const outcome = outcomeByHorizon.get(m.horizon_m);
                const value = outcome?.value;
                const ym = addMonths(windowStart, m.horizon_m - 1);
                return (
                  <li key={m.horizon_m} className="flex flex-wrap justify-between gap-2">
                    <span>
                      {ym ? monthLabel(ym) : `Month ${m.horizon_m}`}
                      {typeof value === "number"
                        ? `: ${published.isBinary ? (value >= 1 ? "alert raised" : "no alert") : compactFigure(value, true)}`
                        : ""}
                    </span>
                    <span className="tabular-nums text-fred-muted">
                      {m.model_error.toFixed(3)} vs {m.usual_error.toFixed(3)}
                    </span>
                  </li>
                );
              })}
            </ul>
          </>
        ),
    },
  ];

  const earlierSorted = [...earlier]
    .filter((e) => e.question_id !== questionId)
    .sort((a, b) => String(b.window_start ?? "").localeCompare(String(a.window_start ?? "")));

  const compareHref = withTest(
    `/questions?run=all&q=${encodeURIComponent(country)}${
      ["DR", "FL", "TC", "ACE"].includes(hazard.toUpperCase()) ? `&hazard=${hazard.toUpperCase()}` : ""
    }&metric=${encodeURIComponent(metric.toUpperCase())}`,
    includeTest
  );

  return (
    <div className="mx-auto max-w-[1240px] space-y-6">
      <nav aria-label="Breadcrumb" className="text-sm text-fred-muted">
        <Link className="text-fred-primary hover:underline" href={withTest("/questions", includeTest)}>
          All forecasts
        </Link>{" "}
        /{" "}
        <Link className="text-fred-primary hover:underline" href={withTest(`/countries/${iso3}`, includeTest)}>
          {country}
        </Link>{" "}
        / <span className="text-fred-text">{plainTitle(hazard, metric)}</span>
      </nav>

      <section className="space-y-3">
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <span className="rounded bg-fred-primary px-2 py-0.5 text-xs font-semibold uppercase tracking-wide text-white">
            Forecast
          </span>
          {flagged ? (
            <span className="rounded-full border border-fred-secondary px-2 py-0.5 text-xs font-semibold text-fred-secondary">
              Flagged for attention
            </span>
          ) : null}
          {track ? (
            <span className="rounded-full border border-fred-border px-2 py-0.5 text-xs text-fred-text">{trackTerm}</span>
          ) : null}
          <span className="rounded-full border border-fred-border px-2 py-0.5 text-xs text-fred-text" data-testid="status-tag">
            {statusText(windowStart, scoredMonths.length)}
          </span>
        </div>
        <h1 className="max-w-4xl text-2xl font-semibold leading-tight text-fred-primary sm:text-3xl">
          {withGlossaryTerms(plainQuestion(country, hazard, metric, windowText))}
        </h1>
        <p className="max-w-4xl text-sm text-fred-muted">
          Full wording: {asString(question.wording) ?? "—"}
          <br />
          <code className="font-mono text-xs">{questionId}</code>
        </p>
        {showRequestedRunBanner ? (
          <div className="rounded border border-fred-border bg-fred-surface px-3 py-2 text-sm text-fred-text">
            The requested scan run is not available; showing the latest run instead.
          </div>
        ) : null}
      </section>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,7fr)_minmax(0,3fr)]">
        <div className="min-w-0 space-y-6">
          {/* Answer */}
          <section className={cardClass} aria-labelledby="answer-heading" data-testid="answer-card">
            <h2 id="answer-heading" className="text-sm font-semibold uppercase tracking-wide text-fred-muted">
              Fred&apos;s answer
            </h2>
            {answer ? (
              <>
                <p className="mt-2 text-2xl font-semibold leading-snug text-fred-text" data-testid="answer-headline">
                  {answer.headline}
                </p>
                <p className="mt-1 text-sm text-fred-muted">
                  {answer.chanceLine ? `${answer.chanceLine} ` : ""}
                  {peakExpected != null ? `Expected figure in the peak month: ${compactFigure(peakExpected, true)}.` : ""}
                </p>
              </>
            ) : (
              <p className="mt-2 text-sm text-fred-muted">No published forecast is stored for this question.</p>
            )}
            {!published.isBinary ? (
              <p className="mt-3 text-sm">
                <Term term="usual_level">Compared with usual</Term>:{" "}
                <span className="font-semibold">
                  {overview?.usual_level_ratio != null
                    ? `${ratioLabel(overview.usual_level_ratio)} the country's usual level`
                    : "no usual level to compare with"}
                </span>
              </p>
            ) : null}

            {published.months.length ? (
              <div className="mt-4">
                <h3 className="text-sm font-semibold text-fred-text">Chance of each outcome</h3>
                <div className="mt-2 flex flex-wrap gap-1" role="tablist" aria-label="Month">
                  {(["peak", 0, 1, 2, 3, 4, 5] as Array<number | "peak">).map((t) => {
                    const ym = t === "peak" ? peakMonth : addMonths(windowStart, t);
                    const label = t === "peak" ? `Peak month (${shortMonth(ym)})` : shortMonth(ym) || `Month ${Number(t) + 1}`;
                    const active = tab === t;
                    return (
                      <button
                        key={String(t)}
                        type="button"
                        role="tab"
                        aria-selected={active}
                        onClick={() => setTab(t)}
                        className={`rounded-md border px-2 py-1 text-xs ${
                          active ? "border-fred-primary bg-[#E8F1F5] text-fred-primary" : "border-fred-border text-fred-text"
                        }`}
                      >
                        {label}
                      </button>
                    );
                  })}
                </div>
                <div className="mt-3">
                  <OutcomeBars
                    labels={published.labels}
                    probs={published.months[tabIndex] ?? []}
                    isBinary={published.isBinary}
                    highlight={published.isBinary ? null : argMax(published.months[tabIndex] ?? [])}
                  />
                </div>
              </div>
            ) : null}
            <div className="mt-4" id="calculation">
              <button
                type="button"
                aria-expanded={showCalc}
                className="text-sm text-fred-primary underline"
                onClick={() => setShowCalc((v) => !v)}
              >
                {showCalc ? "Hide the calculation" : "Show the calculation"}
              </button>
              {showCalc ? (
                <div className="mt-3">
                  {published.isBinary ? <BinaryPanel bundle={bundle} /> : <SpdPanel bundle={bundle} />}
                </div>
              ) : null}
            </div>
          </section>

          {/* Why */}
          <section className={cardClass}>
            <h2 className="text-lg font-semibold">Why Fred gave this answer</h2>
            <div className="mt-2 space-y-2 text-sm leading-relaxed">
              {forecastSummary ? <p data-testid="forecast-summary">{forecastSummary}</p> : null}
              {modelRationales.length === 1 ? (
                <>
                  <p className="text-xs font-semibold uppercase tracking-wide text-fred-muted">
                    {formatModelName(modelRationales[0].model)}, the single model behind this forecast
                  </p>
                  {modelRationales[0].paragraphs.map((p, i) => (
                    <p key={`r1-${i}`}>{p}</p>
                  ))}
                </>
              ) : modelRationales.length > 1 ? (
                <>
                  {!forecastSummary ? (
                    <p>
                      {modelRationales.length} AI models each made a forecast, and Fred combined them. Each one&apos;s
                      reasoning is below, in its own words.
                    </p>
                  ) : null}
                  <details className="rounded-md border border-fred-border" data-testid="model-rationales">
                    <summary className="cursor-pointer px-3 py-2 font-medium text-fred-primary">
                      What each model said ({modelRationales.length})
                    </summary>
                    <div className="space-y-3 border-t border-fred-border px-3 py-3">
                      {modelRationales.map((r) => (
                        <div key={r.model}>
                          <p className="text-xs font-semibold uppercase tracking-wide text-fred-muted">
                            {formatModelName(r.model)}
                          </p>
                          {r.paragraphs.map((p, i) => (
                            <p key={`${r.model}-${i}`} className="mt-1">
                              {p}
                            </p>
                          ))}
                        </div>
                      ))}
                    </div>
                  </details>
                </>
              ) : rationale.length ? (
                rationale.map((p, i) => <p key={`r-${i}`}>{p}</p>)
              ) : !forecastSummary ? (
                <p className="text-fred-muted">No rationale was stored with this forecast.</p>
              ) : null}
            </div>
            {drivers.length ? (
              <div className="mt-4">
                <h3 className="text-sm font-semibold">Evidence it drew on</h3>
                <ul className="mt-1 list-disc space-y-1 pl-5 text-sm">
                  {drivers.map((d, i) => (
                    <li key={`d-${i}`}>{d}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            {rcTriggerSignals.length ? (
              <div className="mt-4">
                <h3 className="text-sm font-semibold">What would change the forecast</h3>
                <ul className="mt-1 list-disc space-y-1 pl-5 text-sm">
                  {rcTriggerSignals.map((signal, i) => {
                    const item = rcTriggerList[i] as Record<string, unknown> | undefined;
                    const timeframe =
                      item && typeof item === "object" ? formatTimeframe(item.timeframe_months) : null;
                    return (
                      <li key={`t-${i}`}>
                        {signal}
                        {timeframe ? <span className="text-fred-muted"> (within {timeframe})</span> : null}
                      </li>
                    );
                  })}
                </ul>
              </div>
            ) : null}
            {selectedScenarioText ? (
              <div className="mt-4">
                {scenarioWriter.length > 1 ? (
                  <select
                    className="mt-1 rounded border border-fred-border bg-white px-2 py-1 text-sm"
                    value={scenarioIndex}
                    onChange={(e) => setScenarioIndex(Number(e.target.value))}
                    aria-label="Scenario"
                  >
                    {scenarioWriter.map((row, i) => (
                      <option key={`s-${i}`} value={i}>
                        {(row.scenario_type as string | undefined) ?? `Scenario ${i + 1}`}
                      </option>
                    ))}
                  </select>
                ) : null}
                <div className="mt-2">{renderScenarioBlocks(selectedScenarioText)}</div>
              </div>
            ) : null}
          </section>

          {/* How it was made */}
          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-fred-text">How the forecast was made</h2>
            <ol className="grid gap-3 sm:grid-cols-2">
              {steps.map((step) => (
                <li
                  key={step.key}
                  className={`rounded-lg border p-3 text-sm ${
                    step.dashed ? "border-dashed border-fred-border bg-[#FAFAF8]" : "border-fred-border bg-fred-surface"
                  }`}
                  data-testid={`step-${step.key}`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-fred-text">
                      {step.term ? <Term term={step.term}>{step.title}</Term> : step.title}
                    </span>
                    {STEP_STAGES[step.key] ? (
                      <button
                        type="button"
                        className="text-xs text-fred-primary underline"
                        aria-expanded={openStep === step.key}
                        onClick={() => setOpenStep((v) => (v === step.key ? null : step.key))}
                      >
                        Prompts
                      </button>
                    ) : null}
                  </div>
                  <div className="mt-2 space-y-1">{step.body}</div>
                </li>
              ))}
            </ol>
            {openStep && STEP_STAGES[openStep] ? (
              <div className="rounded-lg border border-fred-border bg-fred-surface p-3" data-testid="step-prompts">
                <PromptViewerSection
                  groupedLlmCalls={groupedLlmCalls}
                  tracesByModel={tracesByModel}
                  stageKeys={STEP_STAGES[openStep]}
                  heading={`Prompts: ${steps.find((s) => s.key === openStep)?.title.replace(/^\d+\.\s*/, "") ?? ""}`}
                />
              </div>
            ) : null}
          </section>

          {showAllPrompts ? (
            <section className={cardClass} id="all-prompts">
              <PromptViewerSection groupedLlmCalls={groupedLlmCalls} tracesByModel={tracesByModel} />
            </section>
          ) : null}

          {debugEnabled ? (
            <details className="rounded border border-fred-border bg-fred-surface px-3 py-2 text-xs text-fred-text">
              <summary className="cursor-pointer text-fred-primary">Question debug</summary>
              <div className="mt-2 space-y-2">
                <div>by_phase keys: {Object.keys(byPhase).length ? Object.keys(byPhase).join(", ") : "—"}</div>
                <pre className="whitespace-pre-wrap break-words">{JSON.stringify(llm.debug ?? null, null, 2)}</pre>
              </div>
            </details>
          ) : null}
        </div>

        {/* Side column */}
        <aside className="space-y-4">
          <section className={cardClass}>
            <h2 className="text-sm font-semibold uppercase tracking-wide text-fred-muted">Details</h2>
            <dl className="mt-2 space-y-2 text-sm">
              {[
                { term: "Forecast made", value: madeOn ? longDate(madeOn) ?? madeOn : "—" },
                { term: "Window", value: windowText ?? "—" },
                { term: "Hazard", value: hazardLabel(hazard, metric) },
                { term: "Measure", value: plainTitle(hazard, metric) },
                { term: "Resolves from", value: resolutionSource(hazard, metric) },
                { term: "Deep research", value: sibylRan ? "Run" : "Not run" },
              ].map((d) => (
                <div key={d.term} className="grid grid-cols-[7.5rem_1fr] gap-2">
                  <dt className="text-fred-muted">
                    {d.term === "Deep research" ? <Term term="sibyl">Deep research</Term> : d.term}
                  </dt>
                  <dd className="text-fred-text first-letter:uppercase">
                    {d.term === "Resolves from" ? withGlossaryTerms(d.value) : d.value}
                  </dd>
                </div>
              ))}
            </dl>
          </section>

          <section className={cardClass}>
            <h2 className="text-sm font-semibold uppercase tracking-wide text-fred-muted">Earlier forecasts</h2>
            {earlierSorted.length ? (
              <ul className="mt-2 space-y-1 text-sm">
                {earlierSorted.slice(0, 12).map((e) => (
                  <li key={e.question_id}>
                    <Link
                      className="text-fred-primary hover:underline"
                      href={withTest(`/questions/${encodeURIComponent(e.question_id)}`, includeTest)}
                    >
                      {windowLabel(e.window_start, addMonths(e.window_start, 5)) ?? e.question_id}
                    </Link>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-sm text-fred-muted">This is the first forecast of this question.</p>
            )}
            <Link className="mt-3 inline-block text-sm text-fred-primary underline" href={compareHref}>
              Compare forecasts over time
            </Link>
          </section>

          <section className={cardClass}>
            <h2 className="text-sm font-semibold uppercase tracking-wide text-fred-muted">For researchers</h2>
            <ul className="mt-2 space-y-2 text-sm">
              <li>
                <button
                  type="button"
                  className="text-fred-primary underline"
                  onClick={() => {
                    setShowCalc(true);
                    document.getElementById("calculation")?.scrollIntoView({ behavior: "smooth" });
                  }}
                >
                  Full band table
                </button>
              </li>
              <li>
                <button
                  type="button"
                  className="text-fred-primary underline"
                  aria-expanded={showAllPrompts}
                  onClick={() => setShowAllPrompts((v) => !v)}
                >
                  {showAllPrompts ? "Hide all prompts and responses" : "All prompts and responses"}
                </button>
              </li>
              <li>
                <button type="button" className="text-fred-primary underline" onClick={downloadJson}>
                  Download this forecast as JSON
                </button>
              </li>
            </ul>
          </section>
        </aside>
      </div>
    </div>
  );
};

export default QuestionDetailView;
