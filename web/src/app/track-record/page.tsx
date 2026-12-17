// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Track record (Dec 2026 redesign, prompt 4): one page for both audiences.
// The top half answers "How good are Fred's forecasts?" in plain words; the
// bottom half ("For researchers") holds every table and chart the old
// Performance and Performance Analysis pages had. /performance and
// /performance-analysis redirect here (next.config.js).
//
// Sources, each fetched independently so a failed one is named rather than
// shown as zero: /performance/track_record (the sums the top half reads),
// /performance/scores and /performance/sibyl_comparison (the researcher
// tabs), /diagnostics/resolution_rates (how many forecasts were checked),
// /interpreter/latest (best and worst calls) and /analysis_reports.

import { apiGet } from "../../lib/api";
import {
  type AnalysisReportsResponse,
  filtersFromParams,
  forecastReviewLinks,
} from "../../lib/analysis_reports";
import { isResearchTab, type TrackRecordResponse } from "../../lib/track_record";
import type {
  InterpreterLatestResponse,
  PerformanceScoresResponse,
  ResolutionRatesResponse,
  SibylComparisonResponse,
} from "../../lib/types";
import { PAGE_DESCRIPTIONS, SOCIAL_DESCRIPTIONS, pageMetadata } from "../../lib/site_meta";
import { requestUserAgent } from "../../lib/preview_ua";
import type { Metadata } from "next";
import ByRunTab from "./_components/ByRunTab";
import ResearchPanel from "./_components/ResearchPanel";
import TrackRecordTop from "./_components/TrackRecordTop";
import PerformanceAnalysisClient from "./reports/PerformanceAnalysisClient";

export async function generateMetadata(): Promise<Metadata> {
  return pageMetadata("Track record", PAGE_DESCRIPTIONS.trackRecord, "/track-record", SOCIAL_DESCRIPTIONS.trackRecord, await requestUserAgent());
}

export const dynamic = "force-dynamic";
export const revalidate = 0;

const EMPTY_SIBYL: SibylComparisonResponse = {
  has_sibyl: false,
  baseline_used: null,
  available_baselines: [],
  pairs: [],
  aggregate: {},
  by_hazard_metric: [],
  runs: [],
};

/** Hazards the site no longer forecasts; their questions are never checked. */
const BLOCKED_HAZARDS = new Set(["DI", "HW", "CU", "ACO"]);

export default async function TrackRecordPage(
  props: {
    searchParams: Promise<{ [key: string]: string | string[] | undefined }>;
  }
) {
  const searchParams = await props.searchParams;
  const includeTest = searchParams?.include_test === "true";
  const test = includeTest || undefined;
  const rawTab = typeof searchParams?.tab === "string" ? searchParams.tab : null;
  const tab = isResearchTab(rawTab) ? rawTab : "by-run";
  const sort = searchParams?.sort === "error" ? "error" : "newest";

  const [record, scores, sibyl, rates, latest, reports] = await Promise.allSettled([
    apiGet<TrackRecordResponse>("/performance/track_record", { include_test: test }),
    apiGet<PerformanceScoresResponse>("/performance/scores", { include_test: test }),
    apiGet<SibylComparisonResponse>("/performance/sibyl_comparison", { include_test: test }),
    apiGet<ResolutionRatesResponse>("/diagnostics/resolution_rates", { include_test: test }),
    apiGet<InterpreterLatestResponse>("/interpreter/latest", { kind: "combined", include_test: test }),
    apiGet<AnalysisReportsResponse>("/analysis_reports"),
  ]);

  const degraded: string[] = [];
  const data = record.status === "fulfilled" ? record.value : null;
  if (!data) degraded.push("the scores");
  if (scores.status === "rejected") degraded.push("the detailed score tables");

  let resolved: number | null = null;
  let eligible: number | null = null;
  if (rates.status === "fulfilled") {
    resolved = 0;
    eligible = 0;
    for (const row of rates.value.rows ?? []) {
      if (BLOCKED_HAZARDS.has(String(row.hazard_code).toUpperCase())) continue;
      resolved += row.resolved_questions;
      eligible += Math.max(0, row.total_questions - (row.pending_too_new ?? 0));
    }
  }

  const performance =
    latest.status === "fulfilled" && latest.value.has_interpretation
      ? latest.value.interpretation?.content_resolved?.performance ??
        latest.value.interpretation?.content?.performance ??
        null
      : null;

  const reportData = reports.status === "fulfilled" ? reports.value : null;
  const reportsNode = !reportData ? (
    <p role="alert" className="rounded-md border border-amber-400 bg-amber-50 px-4 py-3 text-sm text-amber-800">
      The report list could not be loaded right now.
    </p>
  ) : !reportData.available ? (
    <p className="rounded-md border border-fred-border bg-fred-surface p-4 text-sm text-fred-text shadow-fredCard">
      Reports have not been published yet.
    </p>
  ) : (
    <PerformanceAnalysisClient data={reportData} initialFilters={filtersFromParams(searchParams ?? {})} />
  );

  return (
    <div className="mx-auto max-w-[1240px] space-y-10">
      <TrackRecordTop
        data={data}
        performance={performance}
        resolved={resolved}
        eligible={eligible}
        degraded={degraded}
        includeTest={includeTest}
      />
      <ResearchPanel
        initialData={scores.status === "fulfilled" ? scores.value : { summary_rows: [], run_rows: [] }}
        initialSibyl={sibyl.status === "fulfilled" ? sibyl.value : EMPTY_SIBYL}
        includeTest={includeTest}
        initialTab={tab}
        byRun={
          <ByRunTab
            initial={data}
            includeTest={includeTest}
            reviewLinks={forecastReviewLinks(reportData)}
            initialSort={sort}
          />
        }
        reports={reportsNode}
      />
    </div>
  );
}
