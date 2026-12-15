// Pythia / Copyright (c) 2025 Kevin Wyjad

import React from "react";
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("../HomeMap", () => ({
  default: () => <div data-testid="home-map" />,
}));

import HomeView from "../HomeView";
import { decemberReport } from "./fixtures";

const baseProps = {
  attentionMap: {
    has_data: true,
    run_id: "x",
    rows: [
      { iso3: "SDN", js_vs_baserate: 0.2, hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED", eiv_nominal: 1, n_questions: 4, attention: 0.3, movement: 2 },
      { iso3: "PAK", js_vs_baserate: 0.2, hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED", eiv_nominal: 1, n_questions: 3, attention: 0.3, movement: 1 },
    ],
  },
  outlookRows: [
    { question_id: "SDN_DR_PHASE3PLUS_IN_NEED_2027-01", hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED", usual_level_ratio: 2.43 },
  ],
  verdicts: {
    n_checked: 658,
    hazards: [
      { hazard_code: "DR", n_questions: 40, skill: 0.1, verdict: "Better than history" },
      { hazard_code: "ACE", n_questions: 4, skill: null, verdict: "Too few checked yet" },
    ],
  },
  reportPdfUrl: "https://github.com/x/releases/download/pythia-data-latest/report.pdf",
  degraded: [] as string[],
  todayMonth: "2026-12",
};

describe("HomeView", () => {
  it("renders the stamp, headline, summary and buttons from the report's run", () => {
    render(<HomeView report={decemberReport()} {...baseProps} />);
    expect(screen.getByTestId("forecast-stamp")).toHaveTextContent(
      "ForecastMade 13 December 2026 · looks ahead to January – June 2027"
    );
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(
      "Hunger in Sudan and Pakistan is forecast to rise sharply."
    );
    expect(screen.getByText(/Five need attention\.$/)).toBeInTheDocument();
    expect(screen.queryByText(/third sentence/)).toBeNull();
    expect(screen.getByRole("link", { name: "Read the full forecast report" })).toHaveAttribute("href", "/interpreter");
    expect(screen.getByRole("link", { name: "Download PDF" })).toBeInTheDocument();
  });

  it("groups entries, keeps evidence apart and applies the decision rule", () => {
    render(<HomeView report={decemberReport()} {...baseProps} />);
    expect(screen.getByText("Forecast to get worse")).toBeInTheDocument();
    expect(screen.getByText("Forecast to stay high")).toBeInTheDocument();
    expect(screen.getByTestId("attention-subline")).toHaveTextContent("3 of 7 forecasts, from 2 countries");
    const cards = screen.getAllByTestId("worsening-card");
    expect(cards).toHaveLength(2);
    const sudan = cards[0];
    expect(within(sudan).getByRole("link", { name: "Sudan · People in crisis-level hunger" })).toHaveAttribute(
      "href",
      "/countries/SDN"
    );
    expect(within(sudan).getByText(/Forecast: 2\.4×/)).toBeInTheDocument();
    expect(within(sudan).getByText("Based on conditions now").parentElement).toHaveTextContent(
      "Fighting around El Fasher continues. Markets are closed."
    );
    expect(within(sudan).getByTestId("decision-box")).toHaveTextContent("Decision point: overdue since October 2026");
    expect(within(sudan).getByTestId("decision-box")).toHaveTextContent("Should responders preposition food stocks?");
    expect(within(sudan).getByTestId("decision-box")).toHaveTextContent("Peak expected January 2027");
    const timeline = within(sudan).getByTestId("mini-timeline");
    expect(timeline.querySelectorAll("li")).toHaveLength(9);
    expect(timeline.querySelector('[data-month="2027-01"]')?.getAttribute("data-marks")).toBe("expected peak");
    expect(timeline.querySelector('[data-month="2026-10"]')?.getAttribute("data-marks")).toBe("decision point, passed");
    expect(timeline.querySelector('[data-month="2026-12"]')?.getAttribute("data-marks")).toBe("today");

    const pakistan = cards[1];
    expect(within(pakistan).getByTestId("decision-box")).toHaveTextContent("Decision point: March 2027");
    expect(within(pakistan).getByTestId("decision-box")).toHaveTextContent("Peak expected June 2027");
    expect(within(pakistan).queryByText(/usual level/)).toBeNull();

    const stable = screen.getByTestId("stable-card");
    expect(stable).toHaveTextContent("Yemen · Conflict deaths");
    expect(stable).toHaveTextContent("Deaths stay near 300 a month.");
    expect(stable).not.toHaveTextContent("Nothing suggests a change.");
    expect(within(stable).getByTestId("decision-line")).toHaveTextContent("Decision point: February 2027.");
  });

  it("shows the track record verdicts and the changes since last month", () => {
    render(<HomeView report={decemberReport()} {...baseProps} />);
    const card = screen.getByTestId("track-record-card");
    expect(card).toHaveTextContent("658");
    expect(card).toHaveTextContent("HungerBetter than history");
    expect(card).toHaveTextContent("ConflictToo few checked yet");
    expect(screen.getByTestId("changes")).toHaveTextContent("How the forecast changed since November 2026");
    expect(screen.getByTestId("home-map")).toBeInTheDocument();
  });

  it("degrades visibly when the API fails, and never shows a blank page", () => {
    render(
      <HomeView
        {...baseProps}
        report={null}
        attentionMap={null}
        verdicts={null}
        outlookRows={[]}
        reportPdfUrl={null}
        degraded={["the forecast report", "the map"]}
      />
    );
    expect(screen.getByRole("status")).toHaveTextContent(
      "Live data unavailable. The API did not answer for: the forecast report, the map."
    );
    expect(screen.getByText(/No forecast report is available yet/)).toBeInTheDocument();
  });

  it("says the report is still loading when the release has a PDF", () => {
    render(
      <HomeView {...baseProps} report={null} reportPublishedButMissing degraded={[]} />
    );
    expect(screen.getByText(/the API is still loading it/)).toBeInTheDocument();
  });

  it("falls back to the report's own summary when the verdicts are unavailable", () => {
    render(<HomeView report={decemberReport()} {...baseProps} verdicts={null} />);
    expect(screen.getByTestId("track-record-card")).toHaveTextContent("Past forecasts have been checked.");
  });
});
