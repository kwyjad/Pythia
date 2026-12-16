import { apiGet } from "../../../lib/api";
import HsTriageClient from "./HsTriageClient";
import SystemPageHeader from "../_components/SystemPageHeader";

export const metadata = {
  title: "Scan and break check",
};

type HsRunRow = {
  run_id: string;
  triage_date?: string | null;
  countries_triaged?: number | null;
};

type HsRunsResponse = {
  rows: HsRunRow[];
};

export default async function HsTriagePage(
  props: {
    searchParams: Promise<{ [key: string]: string | string[] | undefined }>;
  }
) {
  const searchParams = await props.searchParams;
  const includeTest = searchParams?.include_test === "true";

  let runs: HsRunRow[] = [];
  let loadError: string | null = null;

  try {
    const data = await apiGet<HsRunsResponse>("/hs_runs", {
      limit: 50,
      include_test: includeTest || undefined,
    });
    runs = data.rows ?? [];
  } catch (error) {
    loadError = error instanceof Error ? error.message : "Failed to load HS runs.";
  }

  return (
    <div className="space-y-6">
      <SystemPageHeader
        title="Scan and break check"
        intro="Each month Fred scans every country for each hazard, checks whether the situation may be breaking from its usual pattern, and scores how much attention it needs. Pick a run to see the scores, including each model call."
      />
      <HsTriageClient
        initialRuns={runs}
        initialRunId={runs[0]?.run_id ?? ""}
        initialError={loadError}
      />
    </div>
  );
}
