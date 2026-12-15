// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// How it works / Experiments: docs/experiments_register.yml as a page. The
// register alone: the scoring round's follow-up (experiment_followup.csv)
// travels in the scored bundle and is reachable through no API route, so
// the page states each test's rule and status, not its current standing.

import { loadRegister } from "../../../lib/experiments_register";
import { countOverviewExperiments, loadCurrentOverview } from "../../../lib/overview_sections";
import ExperimentsView from "./ExperimentsView";

export const dynamic = "force-dynamic";

export const metadata = {
  title: "Experiments",
};

export default async function ExperimentsPage() {
  const [{ experiments, ok }, overview] = await Promise.all([
    loadRegister(),
    loadCurrentOverview().catch(() => null),
  ]);
  return (
    <ExperimentsView
      experiments={experiments}
      registerRead={ok}
      overviewExperiments={overview ? countOverviewExperiments(overview) : null}
    />
  );
}
