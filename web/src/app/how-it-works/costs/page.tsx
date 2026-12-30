import { Suspense } from "react";

import CostsClient, {
  CostsResponse,
  LatenciesResponse,
  RunRuntimesResponse,
} from "./CostsClient";
import { apiGet } from "../../../lib/api";
import CycleCost, { CycleCostResponse } from "./CycleCost";
import BillingReconciliation, { BillingResponse } from "./BillingReconciliation";

export const metadata = { title: "Costs" };

export const dynamic = "force-dynamic";
export const revalidate = 0;

type QueryParams = Record<string, string | number | boolean | null | undefined>;

const safeGet = async <T,>(path: string, fallback: T, params?: QueryParams): Promise<T> => {
  try {
    return await apiGet<T>(path, params);
  } catch (error) {
    console.warn(`Failed to load ${path}:`, error);
    return fallback;
  }
};

const CostsPage = async (
  props: {
    searchParams: Promise<{ [key: string]: string | string[] | undefined }>;
  }
) => {
  const searchParams = await props.searchParams;
  const includeTest = searchParams?.include_test === "true";
  const testParam: QueryParams = includeTest ? { include_test: true } : {};

  if (process.env.NODE_ENV !== "production") {
    console.log("[page] dynamic=force-dynamic", { route: "/how-it-works/costs" });
  }
  const [total, monthly, runs, latencies, runRuntimes, billing, cycle] = await Promise.all([
    safeGet<CostsResponse>("/costs/total", {
      tables: { summary: [], by_model: [], by_phase: [] },
    }, testParam),
    safeGet<CostsResponse>("/costs/monthly", {
      tables: { summary: [], by_model: [], by_phase: [] },
    }, testParam),
    safeGet<CostsResponse>("/costs/runs", {
      tables: { summary: [], by_model: [], by_phase: [] },
    }, testParam),
    safeGet<LatenciesResponse>("/costs/latencies", { rows: [] }, testParam),
    safeGet<RunRuntimesResponse>("/costs/run_runtimes", { rows: [] }, testParam),
    safeGet<BillingResponse>("/costs/billing_reconciliation", { has_table: false, rows: [] }),
    safeGet<CycleCostResponse | null>("/costs/cycle", null),
  ]);

  return (
    <Suspense fallback={<div />}>
      <div className="mb-8">
        <CycleCost data={cycle} />
      </div>
      <CostsClient
        total={total.tables}
        monthly={monthly.tables}
        runs={runs.tables}
        latencies={latencies.rows}
        runRuntimes={runRuntimes.rows}
      />
      <div className="mt-8">
        <BillingReconciliation data={billing} />
      </div>
    </Suspense>
  );
};

export default CostsPage;
