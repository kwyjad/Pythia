// Pythia / Copyright (c) 2025 Kevin Wyjad

import React from "react";
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }));
vi.mock("../../../components/RiskIndexMap", () => ({ default: () => <div data-testid="map" /> }));

import ForecastsView from "../ForecastsView";
import { DEFAULT_FILTERS } from "../filters";
import type { ForecastOverviewResponse } from "../../../lib/types";

const runs = [
  { run_id: "fc_1797159083", n_questions: 1, window_first: "2027-01", window_last: "2027-06" },
  { run_id: "fc_1794543371", n_questions: 1, window_first: "2026-12", window_last: "2027-05" },
];

const data = (isLatest: boolean): ForecastOverviewResponse => ({
  runs,
  run: isLatest ? "fc_1797159083" : "fc_1794543371",
  latest_run: "fc_1797159083",
  is_latest: isLatest,
  truncated: false,
  rows: [
    {
      question_id: "SDN_DR_PHASE3PLUS_IN_NEED_2027-01",
      run_id: isLatest ? "fc_1797159083" : "fc_1794543371",
      iso3: "SDN",
      country_name: "Sudan",
      hazard_code: "DR",
      metric: "PHASE3PLUS_IN_NEED",
      track: 2,
      window_start: "2027-01",
      window_end: "2027-06",
      is_binary: false,
      expected_peak: 19_425_000,
      usual_level_ratio: 1.42,
      change_p50: 2_000_000,
      flagged: true,
      ...(isLatest
        ? {}
        : { score: { months: [{ horizon_m: 1, model_error: 0.1, usual_error: 0.4 }], model_error: 0.1, usual_error: 0.4, verdict: "better" as const } }),
    },
  ],
});

describe("All forecasts", () => {
  it("hides the score column for the latest run", () => {
    render(<ForecastsView data={data(true)} requestedRun="latest" initialFilters={DEFAULT_FILTERS} />);
    expect(screen.getByRole("heading", { name: "All forecasts" })).toBeTruthy();
    expect(screen.getByTestId("forecast-stamp").textContent).toContain("Made 13 December 2026");
    expect(screen.getByTestId("forecast-stamp").textContent).toContain("looks ahead to January – June 2027");
    const table = screen.getByTestId("forecasts-table");
    expect(within(table).queryByText("How it did")).toBeNull();
    expect(within(table).queryAllByTestId("score-cell").length).toBe(0);
    expect(within(table).getByText("People in crisis-level hunger")).toBeTruthy();
    expect(within(table).getByText("Flagged for attention")).toBeTruthy();
    expect(within(table).getByText("19.4 M")).toBeTruthy();
    expect(within(table).getByText("1.4×")).toBeTruthy();
    expect(within(table).getByText("▲ 2 M")).toBeTruthy();
  });

  it("shows the score column for a past run", () => {
    render(<ForecastsView data={data(false)} requestedRun="fc_1794543371" initialFilters={DEFAULT_FILTERS} />);
    const table = screen.getByTestId("forecasts-table");
    expect(within(table).getByText("How it did")).toBeTruthy();
    expect(within(table).getByTestId("score-cell").textContent).toContain("Better");
  });

  it("says when the API did not answer", () => {
    render(<ForecastsView data={null} requestedRun="latest" initialFilters={DEFAULT_FILTERS} degraded={["the list of forecasts"]} />);
    expect(screen.getByRole("status").textContent).toContain("the list of forecasts");
  });
});
