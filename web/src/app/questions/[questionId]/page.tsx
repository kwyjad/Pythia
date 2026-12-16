import { notFound } from "next/navigation";

import { apiGet } from "../../../lib/api";
import type {
  ForecastOverviewResponse,
  ForecastOverviewRow,
  QuestionBundleResponse,
  QuestionsResponse,
} from "../../../lib/types";
import QuestionDetailView, { type EarlierForecast } from "./QuestionDetailView";
import { countryName as lookupCountryName } from "../../../lib/country_names_server";
import { parseQuestionId, questionPageTitle } from "../../../lib/page_titles";

export async function generateMetadata(props: { params: Promise<{ questionId: string }> }) {
  const params = await props.params;
  const iso3 = parseQuestionId(params.questionId)?.iso3 ?? "";
  return { title: questionPageTitle(params.questionId, iso3 ? await lookupCountryName(iso3) : null) };
}

type QuestionPageProps = {
  params: Promise<{ questionId: string }>;
  searchParams?: Promise<{ hs_run_id?: string; include_test?: string; [key: string]: string | string[] | undefined }>;
};

const isNotFoundError = (error: unknown) =>
  error instanceof Error && error.message.includes("(404)");

const RUN = /^fc_\d{6,12}$/;

const QuestionPage = async (props: QuestionPageProps) => {
  const searchParams = await props.searchParams;
  const params = await props.params;
  const includeTest = searchParams?.include_test === "true";

  let bundle: QuestionBundleResponse;
  const fetchBundle = (hsRunId?: string) =>
    apiGet<QuestionBundleResponse>("/question_bundle", {
      question_id: params.questionId,
      hs_run_id: hsRunId,
      // Call metadata only. Prompt and response text is fetched by the page
      // when a reader opens a stage: sending every transcript with the page
      // ran the API out of memory (2026-10-10).
      include_llm_calls: true,
      limit_llm_calls: 200,
      include_test: includeTest || undefined,
    });
  try {
    bundle = await fetchBundle(searchParams?.hs_run_id);
  } catch (error) {
    if (isNotFoundError(error) && searchParams?.hs_run_id) {
      try {
        bundle = await fetchBundle();
      } catch (retryError) {
        if (isNotFoundError(retryError)) {
          notFound();
        }
        throw retryError;
      }
    } else if (isNotFoundError(error)) {
      notFound();
    } else {
      throw error;
    }
  }

  // The rest is decoration: a failure costs that piece and never the page.
  const question = (bundle.question ?? {}) as Record<string, unknown>;
  const forecast = (bundle.forecast ?? {}) as Record<string, unknown>;
  const runId = typeof forecast.forecaster_run_id === "string" ? forecast.forecaster_run_id : "";
  const [overviewResult, earlierResult] = await Promise.allSettled([
    apiGet<ForecastOverviewResponse>("/forecasts/overview", {
      run: RUN.test(runId) ? runId : "all",
      question_id: params.questionId,
      include_test: includeTest || undefined,
    }),
    apiGet<QuestionsResponse>("/questions", {
      iso3: typeof question.iso3 === "string" ? question.iso3 : undefined,
      hazard_code: typeof question.hazard_code === "string" ? question.hazard_code : undefined,
      metric: typeof question.metric === "string" ? question.metric : undefined,
      include_test: includeTest || undefined,
    }),
  ]);
  const overview: ForecastOverviewRow | null =
    overviewResult.status === "fulfilled"
      ? overviewResult.value.rows.find((r) => r.question_id === params.questionId) ?? null
      : null;
  const earlier: EarlierForecast[] =
    earlierResult.status === "fulfilled"
      ? earlierResult.value.rows.map((r) => ({
          question_id: r.question_id,
          window_start: r.window_start_date ? String(r.window_start_date).slice(0, 7) : null,
          hs_run_id: r.hs_run_id ?? null,
        }))
      : [];

  return (
    <QuestionDetailView
      bundle={bundle}
      overview={overview}
      earlier={earlier}
      countryName={overview?.country_name ?? null}
      includeTest={includeTest}
    />
  );
};

export default QuestionPage;
