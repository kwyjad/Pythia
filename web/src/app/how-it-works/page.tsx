// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// How it works (Dec 2026 redesign, prompt 5): replaces /about. The monthly
// cycle, the forecast table and "What Fred cannot see yet" are rendered from
// docs/fred_overview.md; the experiments count from
// docs/experiments_register.yml; the live figures from the run summary API.
// Any of them failing leaves its block or figure out, never the page.

import { fetchRunSummary } from "../../lib/api";
import { loadDecks } from "../../lib/decks";
import { countRunning, loadRegister } from "../../lib/experiments_register";
import {
  countOverviewExperiments,
  limitsMarkdown,
  loadCurrentOverview,
  parseCycle,
  parseForecastTable,
} from "../../lib/overview_sections";
import { PAGE_DESCRIPTIONS, SOCIAL_DESCRIPTIONS, pageMetadata } from "../../lib/site_meta";
import { requestUserAgent } from "../../lib/preview_ua";
import type { Metadata } from "next";
import HowItWorksView, { figuresFrom } from "./_components/HowItWorksView";

export const dynamic = "force-dynamic";

export async function generateMetadata(): Promise<Metadata> {
  return pageMetadata("How it works", PAGE_DESCRIPTIONS.howItWorks, "/how-it-works", SOCIAL_DESCRIPTIONS.howItWorks, await requestUserAgent());
}

export default async function HowItWorksPage() {
  const [overviewResult, decksResult, registerResult, summaryResult] = await Promise.allSettled([
    loadCurrentOverview(),
    loadDecks(),
    loadRegister(),
    fetchRunSummary(),
  ]);
  const overview = overviewResult.status === "fulfilled" ? overviewResult.value : null;
  const decks = decksResult.status === "fulfilled" ? decksResult.value : [];
  const register = registerResult.status === "fulfilled" ? registerResult.value : null;
  const summary = summaryResult.status === "fulfilled" ? summaryResult.value : null;
  if (summaryResult.status === "rejected") {
    console.warn("Run summary unavailable:", summaryResult.reason);
  }

  return (
    <HowItWorksView
      cycle={overview ? parseCycle(overview) : []}
      forecastRows={overview ? parseForecastTable(overview) : []}
      limitsMd={overview ? limitsMarkdown(overview) : null}
      decks={decks}
      figures={figuresFrom(
        summary,
        register && register.ok ? countRunning(register.experiments) : null,
        overview ? countOverviewExperiments(overview) : null
      )}
    />
  );
}
