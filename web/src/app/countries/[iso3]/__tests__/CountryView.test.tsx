// Pythia / Copyright (c) 2025 Kevin Wyjad

import React from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { decemberReport, DEC_RUN } from "../../../_home/__tests__/fixtures";
import CountryView from "../CountryView";

const outlook = {
  iso3: "SDN",
  run_id: DEC_RUN,
  rows: [
    {
      question_id: "SDN_DR_PHASE3PLUS_IN_NEED_2027-01", hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED",
      window_start: "2027-01", window_end: "2027-06", usual_level_ratio: 2.43, direction: "worsen" as const,
      peak_month: "2027-01", p50_peak: 24_812_345, p90_peak: 31_200_000, baserate_p50_peak: 10_150_000,
    },
    {
      question_id: "SDN_ACE_FATALITIES_2027-01", hazard_code: "ACE", metric: "FATALITIES",
      window_start: "2027-01", window_end: "2027-06", usual_level_ratio: null, direction: "level" as const,
      peak_month: null, p50_peak: 412, p90_peak: 1210, baserate_p50_peak: null,
    },
  ],
  flag_history: [
    { run_id: "fc_1", hs_run_id: "hs_20261113T000000", flagged: [] },
    { run_id: DEC_RUN, hs_run_id: "hs_20261213T041422", flagged: ["DR/PHASE3PLUS_IN_NEED"] },
  ],
  flag_streaks: {
    "DR/PHASE3PLUS_IN_NEED": { months: 1, reports: 1, phrase: "new this month (1 report)" },
  },
};

const questions = [
  { question_id: "SDN_DR_PHASE3PLUS_IN_NEED_2027-01", hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED", target_month: "2027-06", first_forecast_month: "2027-01", last_forecast_month: "2027-06", track: 1, status: "active", wording: "How many people..." },
  { question_id: "SDN_ACE_FATALITIES_2027-01", hazard_code: "ACE", metric: "FATALITIES", target_month: "2027-06", first_forecast_month: "2027-01", last_forecast_month: "2027-06", track: 2, status: "active" },
  { question_id: "SDN_ACE_FATALITIES_2026-12", hazard_code: "ACE", metric: "FATALITIES", target_month: "2027-05", first_forecast_month: "2026-12", last_forecast_month: "2027-05", track: 2, status: "active" },
];

describe("CountryView", () => {
  it("renders the outlook as a forecast, with the flagged sections", () => {
    render(
      <CountryView iso3="SDN" countryName="Sudan" report={decemberReport()} outlook={outlook} questions={questions} degraded={[]} />
    );
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Sudan");
    expect(screen.getByTestId("flagged-chip")).toBeInTheDocument();
    expect(screen.getByTestId("forecast-stamp")).toHaveTextContent("January – June 2027 · Made 13 December 2026");
    const cards = screen.getAllByTestId("outlook-card");
    expect(cards[0]).toHaveTextContent("People in crisis-level hunger");
    expect(cards[0]).toHaveTextContent("Forecast: 2.4×");
    expect(cards[0]).toHaveTextContent("forecast to worsen");
    expect(cards[0]).toHaveTextContent("Expected peak: January 2027");
    expect(cards[0]).toHaveTextContent("Most likely 24,800,000 people · bad case 31,200,000 people (usual 10,200,000 people)");
    expect(within(cards[0]).getByTestId("flag-strip")).toHaveTextContent(/13 Nov 2026.*13 Dec 2026/);
    expect(within(cards[0]).getByTestId("flag-summary")).toHaveTextContent("New this month (1 report).");
    expect(cards[1]).toHaveTextContent("Conflict deaths");
    expect(cards[1]).not.toHaveTextContent("Forecast:");
    expect(cards[1]).not.toHaveTextContent("Expected peak");
    // 412 vs 1,210 are distinct, so they show; equal figures would not.
    expect(cards[1]).toHaveTextContent("Most likely 412 deaths · bad case 1,210 deaths");
    expect(within(cards[1]).queryByTestId("flag-strip")).toBeNull();
    expect(screen.getByTestId("reading-figures")).toBeInTheDocument();

    const flagged = screen.getByTestId("flagged-entry");
    expect(flagged).toHaveTextContent("What the forecast is based on");
    expect(flagged).toHaveTextContent("Conditions reported up to December 2026");
    expect(flagged).toHaveTextContent("Likely impact if the forecast holds");
    expect(flagged).toHaveTextContent("What makes response hard");
    expect(within(flagged).getByTestId("decision-box")).toHaveTextContent("Decision point: overdue since October 2026");
  });

  it("says nothing is flagged when the country has no attention entry", () => {
    render(
      <CountryView iso3="SDN" countryName="Sudan" report={null} outlook={outlook} questions={questions} degraded={[]} />
    );
    expect(
      screen.getByText("Fred forecasts 2 hazards for Sudan this month; none is flagged for attention.")
    ).toBeInTheDocument();
    expect(screen.queryByTestId("flagged-chip")).toBeNull();
    expect(screen.queryByTestId("flagged-entry")).toBeNull();
  });

  it("question table: latest run by default, hazard chips, past runs on request", () => {
    render(
      <CountryView iso3="SDN" countryName="Sudan" report={null} outlook={null} questions={questions} degraded={["the country outlook"]} />
    );
    expect(screen.getByRole("status")).toHaveTextContent("the country outlook");
    const table = screen.getByRole("table");
    expect(within(table).getAllByRole("row")).toHaveLength(3);
    fireEvent.click(screen.getByRole("button", { name: "Hunger" }));
    expect(within(screen.getByRole("table")).getAllByRole("row")).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: "All" }));
    fireEvent.click(screen.getByLabelText("Show past runs"));
    expect(within(screen.getByRole("table")).getAllByRole("row")).toHaveLength(4);
    expect(screen.getByRole("link", { name: "People in crisis-level hunger" })).toHaveAttribute(
      "title",
      "How many people..."
    );
  });
});

describe("CountryView figures", () => {
  it("leaves out a most-likely / bad-case pair that lands on one value", () => {
    const same = {
      ...outlook,
      rows: [{ ...outlook.rows[0], p50_peak: 20_000_000, p90_peak: 20_000_000 }],
    };
    render(<CountryView iso3="SDN" countryName="Sudan" report={null} outlook={same} questions={[]} degraded={[]} />);
    expect(screen.getByTestId("outlook-card")).not.toHaveTextContent("Most likely");
  });
});

describe("flag summary", () => {
  // The stored reports of the Dec 2026 release for Sudan hunger: August once,
  // September and October twice (the 1st and mid-month), then monthly.
  const key = "DR/PHASE3PLUS_IN_NEED";
  const history = [
    { hs_run_id: "hs_20260801T025754", flagged: [key] },
    { hs_run_id: "hs_20260901T040916", flagged: [key] },
    { hs_run_id: "hs_20260915T130009", flagged: [key] },
    { hs_run_id: "hs_20261001T045127", flagged: [key] },
    { hs_run_id: "hs_20261013T041422", flagged: [key] },
    { hs_run_id: "hs_20261113T035247", flagged: [key] },
    { hs_run_id: "hs_20261213T103429", flagged: [key] },
  ];

  it("prints the report's own count: consecutive months, with the reports behind them", async () => {
    const { flagSummary } = await import("../CountryView");
    // The API's streak, from interpreter/persistence.flag_streak; the same
    // phrase the report's persistence line carries (pinned in
    // pythia/tests/test_api_country_outlook.py against the report's path).
    const streaks = { [key]: { months: 5, reports: 7, phrase: "flagged in each of the last 5 months (7 reports)" } };
    expect(flagSummary(history, key, streaks)).toBe("Flagged in each of the last 5 months (7 reports).");
    expect(flagSummary(history, "ACE/FATALITIES", streaks)).toBeNull();
  });

  it("without a streak from the API, counts only the reports shown", async () => {
    const { flagSummary } = await import("../CountryView");
    expect(flagSummary(history, key)).toBe("Flagged in 7 reports shown.");
  });
});
