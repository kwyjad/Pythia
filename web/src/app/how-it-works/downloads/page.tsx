"use client";

import { Suspense } from "react";
import { useSearchParams } from "next/navigation";

import SystemPageHeader from "../_components/SystemPageHeader";

const API_BASE =
  process.env.NEXT_PUBLIC_PYTHIA_API_BASE ?? "http://localhost:8000/v1";

const CSV_DOWNLOAD_URL = `${API_BASE}/downloads/forecasts.csv`;
const XLSX_DOWNLOAD_URL = `${API_BASE}/downloads/forecasts.xlsx`;
const TOTAL_COSTS_URL = `${API_BASE}/downloads/total_costs.csv`;
const MONTHLY_COSTS_URL = `${API_BASE}/downloads/monthly_costs.csv`;
const RUN_COSTS_URL = `${API_BASE}/downloads/run_costs.csv`;
const SCORES_ENSEMBLE_MEAN_URL = `${API_BASE}/downloads/scores_ensemble_mean.csv`;
const SCORES_ENSEMBLE_BAYESMC_URL = `${API_BASE}/downloads/scores_ensemble_bayesmc.csv`;
const SCORES_MODEL_URL = `${API_BASE}/downloads/scores_model.csv`;

const DownloadsContent = () => {
  const searchParams = useSearchParams();
  const includeTest = searchParams.get("include_test") === "true";

  const withTest = (url: string) => {
    if (!includeTest) return url;
    const sep = url.includes("?") ? "&" : "?";
    return `${url}${sep}include_test=true`;
  };

  return (
    <div className="space-y-6">
      <SystemPageHeader
        title="Downloads"
        intro="Fred's forecasts, scores and costs as spreadsheets, for your own analysis."
      />

      <section className="rounded-lg border border-fred-secondary bg-fred-surface p-6">
        <div className="space-y-2">
          <h2 className="text-lg font-semibold">
            Forecasts (every range and expected figure)
          </h2>
          <p className="text-sm text-fred-text">
            One row per country, hazard, model and forecast month: the
            probability of each range, the expected figure, the break-check
            result and the score columns.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <a
              href={withTest(CSV_DOWNLOAD_URL)}
              className="inline-flex items-center rounded-md bg-fred-secondary px-4 py-2 text-sm font-semibold text-white hover:opacity-90"
            >
              Download .csv
            </a>
            <a
              href={withTest(XLSX_DOWNLOAD_URL)}
              className="text-xs text-fred-primary underline underline-offset-4 hover:text-fred-secondary"
            >
              Excel (if available; otherwise downloads CSV)
            </a>
          </div>
        </div>
      </section>

      <section className="rounded-lg border border-fred-secondary bg-fred-surface p-6">
        <div className="space-y-2">
          <h2 className="text-lg font-semibold">Performance scores</h2>
          <p className="text-sm text-fred-text">
            How each forecast scored once its months had passed (Brier, log
            and ranked probability scores), for Fred&apos;s forecast and for each
            model. The per-question exports include the six-month forecasts,
            the expected figures, the outcomes and the scan results.
          </p>
          <div className="flex flex-wrap items-center gap-3 text-sm">
            <a
              href={withTest(SCORES_ENSEMBLE_MEAN_URL)}
              className="inline-flex items-center rounded-md bg-fred-secondary px-4 py-2 font-semibold text-white hover:opacity-90"
            >
              Fred&apos;s forecast scores (CSV)
            </a>
            <a
              className="text-fred-primary underline underline-offset-4 hover:text-fred-secondary"
              href={withTest(SCORES_ENSEMBLE_BAYESMC_URL)}
            >
              Weighted blend (BayesMC) scores (CSV)
            </a>
            <a
              className="text-fred-primary underline underline-offset-4 hover:text-fred-secondary"
              href={withTest(SCORES_MODEL_URL)}
            >
              Model summary scores (CSV)
            </a>
          </div>
        </div>
      </section>

      <section className="rounded-lg border border-fred-secondary bg-fred-surface p-6">
        <div className="space-y-2">
          <h2 className="text-lg font-semibold">Cost exports</h2>
          <p className="text-sm text-fred-text">
            Tidy CSVs for total, monthly, and run-level cost summaries.
          </p>
          <div className="flex flex-wrap items-center gap-3 text-sm">
            <a
              href={withTest(TOTAL_COSTS_URL)}
              className="inline-flex items-center rounded-md bg-fred-secondary px-4 py-2 font-semibold text-white hover:opacity-90"
            >
              Total costs (CSV)
            </a>
            <a
              className="text-fred-primary underline underline-offset-4 hover:text-fred-secondary"
              href={withTest(MONTHLY_COSTS_URL)}
            >
              Monthly costs (CSV)
            </a>
            <a
              className="text-fred-primary underline underline-offset-4 hover:text-fred-secondary"
              href={withTest(RUN_COSTS_URL)}
            >
              Run costs (CSV)
            </a>
          </div>
        </div>
      </section>

    </div>
  );
};

const DownloadsPage = () => (
  <Suspense>
    <DownloadsContent />
  </Suspense>
);

export default DownloadsPage;
