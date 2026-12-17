// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// "This month's forecast": the home page. The same sources the full report
// uses (/interpreter/latest kind=combined, /interpreter/attention_map, the
// PDF URL from /version), plus the multiples of the usual level
// (/interpreter/country_outlook) and the track record card, which reads the
// Track record page's own response (/performance/track_record) so the two
// pages show the same verdicts. Every fetch is independent; a failed one
// is named in a visible banner rather than shown as "no data".

import { apiGet } from "../lib/api";
import type {
  CountryOutlookResponse,
  InterpreterAttentionMapResponse,
  InterpreterLatestResponse,
  InterpreterReport,
  VersionResponse,
} from "../lib/types";
import type { TrackRecordResponse } from "../lib/track_record";
import { PAGE_DESCRIPTIONS } from "../lib/site_meta";
import HomeView from "./_home/HomeView";

export const metadata = {
  description: PAGE_DESCRIPTIONS.home,
  alternates: { canonical: "/" },
};

export const dynamic = "force-dynamic";
export const revalidate = 0;

export default async function HomePage(
  props: {
    searchParams: Promise<{ [key: string]: string | string[] | undefined }>;
  }
) {
  const searchParams = await props.searchParams;
  const includeTest = searchParams?.include_test === "true";
  const test = includeTest || undefined;
  const [latest, map, version, outlook, verdicts] = await Promise.allSettled([
    apiGet<InterpreterLatestResponse>("/interpreter/latest", { kind: "combined", include_test: test }),
    apiGet<InterpreterAttentionMapResponse>("/interpreter/attention_map", { include_test: test }),
    apiGet<VersionResponse>("/version", { include_test: test }),
    apiGet<CountryOutlookResponse>("/interpreter/country_outlook", { include_test: test }),
    apiGet<TrackRecordResponse>("/performance/track_record", { include_test: test }),
  ]);

  const degraded: string[] = [];
  let report: InterpreterReport | null = null;
  if (latest.status === "fulfilled") {
    report = latest.value.has_interpretation ? latest.value.interpretation ?? null : null;
  } else {
    degraded.push("the forecast report");
  }
  if (map.status === "rejected") degraded.push("the map");
  if (verdicts.status === "rejected") degraded.push("the track record");
  const reportPdfUrl =
    version.status === "fulfilled" ? version.value.interpreter_report_url ?? null : null;

  return (
    <HomeView
      entryChanges={latest.status === "fulfilled" ? latest.value.entry_changes ?? null : null}
      hazardHighlights={latest.status === "fulfilled" ? latest.value.hazard_highlights ?? null : null}
      actionSizes={latest.status === "fulfilled" ? latest.value.action_sizes ?? null : null}
      rankMode={latest.status === "fulfilled" ? latest.value.rank_mode ?? null : null}
      report={report}
      attentionMap={map.status === "fulfilled" ? map.value : null}
      outlookRows={outlook.status === "fulfilled" ? outlook.value.rows ?? [] : []}
      trackRecord={verdicts.status === "fulfilled" ? verdicts.value : null}
      reportPdfUrl={reportPdfUrl}
      degraded={degraded}
      reportPublishedButMissing={Boolean(reportPdfUrl) && report === null && latest.status === "fulfilled"}
      includeTest={includeTest}
      todayMonth={new Date().toISOString().slice(0, 7)}
    />
  );
}
