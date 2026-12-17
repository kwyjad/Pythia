// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// "All forecasts": every question one run answered (?run=), read from
// /v1/forecasts/overview. The filters are applied in the browser.

import { apiGet } from "../../lib/api";
import type { ForecastOverviewResponse } from "../../lib/types";
import { PAGE_DESCRIPTIONS, SOCIAL_DESCRIPTIONS, pageMetadata } from "../../lib/site_meta";
import { requestUserAgent } from "../../lib/preview_ua";
import type { Metadata } from "next";
import ForecastsView from "./ForecastsView";
import { parseFilters } from "./filters";

export async function generateMetadata(): Promise<Metadata> {
  return pageMetadata("All forecasts", PAGE_DESCRIPTIONS.allForecasts, "/questions", SOCIAL_DESCRIPTIONS.allForecasts, await requestUserAgent());
}

export const dynamic = "force-dynamic";
export const revalidate = 0;

const RUN = /^(latest|all|fc_\d{6,12})$/;

export default async function QuestionsPage(
  props: {
    searchParams: Promise<{ [key: string]: string | string[] | undefined }>;
  }
) {
  const searchParams = await props.searchParams;
  const includeTest = searchParams?.include_test === "true";
  const rawRun = Array.isArray(searchParams?.run) ? searchParams.run[0] : searchParams?.run;
  const requestedRun = rawRun && RUN.test(rawRun) ? rawRun : "latest";
  const degraded: string[] = [];
  let data: ForecastOverviewResponse | null = null;
  try {
    data = await apiGet<ForecastOverviewResponse>("/forecasts/overview", {
      run: requestedRun,
      include_test: includeTest || undefined,
    });
  } catch (error) {
    console.warn("Failed to load the forecast overview:", error);
    degraded.push("the list of forecasts");
  }
  return (
    <ForecastsView
      data={data}
      requestedRun={requestedRun}
      initialFilters={parseFilters(searchParams ?? {})}
      includeTest={includeTest}
      degraded={degraded}
    />
  );
}
