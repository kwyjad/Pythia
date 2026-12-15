// Pythia / Copyright (c) 2025 Kevin Wyjad

import { listOverviewVersions } from "../../../lib/overview_loader";
import { loadCurrentOverview } from "../../../lib/overview_sections";
import OverviewSection from "../_components/OverviewSection";
import SystemPageHeader from "../_components/SystemPageHeader";

export const dynamic = "force-dynamic";

export const metadata = {
  title: "Technical description",
};

/** The versioned system overview (docs/fred_overview.md). Only the current
 *  version travels with the page; an archived one is fetched from
 *  /how-it-works/technical/[version] when a reader picks it. */
export default async function TechnicalPage() {
  const [overviewMd, versions] = await Promise.all([
    loadCurrentOverview(),
    listOverviewVersions(),
  ]);
  return (
    <div className="mx-auto max-w-[1240px] space-y-6">
      <SystemPageHeader
        title="Technical description"
        intro="The full description of how Fred works, kept up to date with the code. Earlier versions are in the version list."
      />
      {overviewMd ? (
        <article className="max-w-none">
          <OverviewSection currentOverview={overviewMd} versions={versions} />
        </article>
      ) : (
        <p role="status" className="text-sm text-fred-text">
          The technical description could not be loaded.
        </p>
      )}
    </div>
  );
}
