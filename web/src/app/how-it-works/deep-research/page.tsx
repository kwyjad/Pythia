import { apiGet } from "../../../lib/api";
import type {
  SibylQuestionsResponse,
  SibylRunsResponse,
  SibylSummaryResponse,
} from "../../../lib/types";
import SibylClient from "./SibylClient";
import SystemPageHeader from "../_components/SystemPageHeader";

export const metadata = { title: "Deep research (Sibyl)" };

export const dynamic = "force-dynamic";
export const revalidate = 0;

export default async function SibylPage(
  props: {
    searchParams: Promise<{ [key: string]: string | string[] | undefined }>;
  }
) {
  const searchParams = await props.searchParams;
  const includeTest = searchParams?.include_test === "true";
  const sibylRunId =
    typeof searchParams?.sibyl_run_id === "string"
      ? searchParams.sibyl_run_id
      : undefined;

  let summary: SibylSummaryResponse = { run: null, questions: [] };
  let questions: SibylQuestionsResponse = { sibyl_run_id: null, rows: [] };
  let runs: SibylRunsResponse = { rows: [] };
  let loadError: string | null = null;

  try {
    [summary, questions, runs] = await Promise.all([
      apiGet<SibylSummaryResponse>("/sibyl/summary", {
        include_test: includeTest || undefined,
        sibyl_run_id: sibylRunId,
      }),
      apiGet<SibylQuestionsResponse>("/sibyl/questions", {
        include_test: includeTest || undefined,
        sibyl_run_id: sibylRunId,
      }),
      apiGet<SibylRunsResponse>("/sibyl/runs", {
        include_test: includeTest || undefined,
      }),
    ]);
  } catch (error) {
    loadError = "Unable to load Sibyl data right now.";
    console.warn("Failed to load Sibyl data:", error);
  }

  return (
    <div className="space-y-6">
      <SystemPageHeader
        title="Deep research (Sibyl)"
        intro={
          <>
            A second opinion beside the main forecasts. For about 15 questions
            each run, Sibyl, an AI research agent, reads the open web in
            independent trials and makes its own forecast. The table shows
            where it disagrees with the main panel of models. Its forecasts are
            scored but never published as Fred&apos;s answer.
          </>
        }
      />

      {loadError ? (
        <div className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          {loadError}
        </div>
      ) : (
        <SibylClient
          summary={summary}
          questions={questions}
          runs={runs}
          includeTest={includeTest}
        />
      )}
    </div>
  );
}
