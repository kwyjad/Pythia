// Pythia / Copyright (c) 2025 Kevin Wyjad

import React from "react";
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("../HomeMap", () => ({
  default: () => <div data-testid="home-map" />,
}));

import HomeView from "../HomeView";
import { decemberReport } from "./fixtures";
import { reportCard, type MonthSumRow } from "../../../lib/track_record";

const month = (m: string, hz: string, metric: string, fred: number, usual: number, q: number): MonthSumRow => ({
  month: m,
  hazard_code: hz,
  metric,
  family: metric === "EVENT_OCCURRENCE" ? "binary" : "spd",
  paired_fred_usual_sum: fred * q,
  paired_fred_usual_cells: q,
  paired_usual_sum: usual * q,
  paired_usual_cells: q,
  paired_usual_questions: q,
});

// Track record's own sums: hunger better, conflict deaths worse but improving
// over three months, cyclone alerts too few to judge.
const byMonth: MonthSumRow[] = [
  month("2026-08", "DR", "PHASE3PLUS_IN_NEED", 0.1, 0.2, 40),
  month("2026-07", "ACE", "FATALITIES", 0.9, 0.3, 10),
  month("2026-08", "ACE", "FATALITIES", 0.6, 0.3, 10),
  month("2026-09", "ACE", "FATALITIES", 0.4, 0.3, 10),
  month("2026-10", "ACE", "FATALITIES", 0.35, 0.3, 10),
  month("2026-08", "TC", "EVENT_OCCURRENCE", 0.1, 0.2, 5),
];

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
  trackRecord: {
    score_type: "brier",
    by_month: byMonth,
    by_run: [],
    runs: [],
    last_scored_at: null,
    n_checked: 658,
    n_checkable: 841,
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
      "Fred's forecast for January – June 2027"
    );
    // The report's headline is the lead paragraph, not the H1.
    expect(screen.getByTestId("home-lead")).toHaveTextContent(
      "Hunger in Sudan and Pakistan is forecast to rise sharply."
    );
    // The model's run summary is replaced by a sentence computed from the data.
    expect(screen.queryByText(/Five need attention\.$/)).toBeNull();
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
    expect(card).toHaveTextContent("658 of 841 forecasts");
    expect(card).toHaveTextContent("Crisis-level hunger (40)Better");
    expect(card).toHaveTextContent("Conflict deaths (40)Worse, improving");
    expect(card).not.toHaveTextContent("Cyclone alerts");
    expect(screen.getByTestId("changes")).toHaveTextContent("How the forecast changed since November 2026");
    expect(screen.getByTestId("home-map")).toBeInTheDocument();
  });

  it("degrades visibly when the API fails, and never shows a blank page", () => {
    render(
      <HomeView
        {...baseProps}
        report={null}
        attentionMap={null}
        trackRecord={null}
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
    render(<HomeView report={decemberReport()} {...baseProps} trackRecord={null} />);
    expect(screen.getByTestId("track-record-card")).toHaveTextContent("Past forecasts have been checked.");
  });

  it("lists exactly the Track record report card's judged rows, in its order", () => {
    render(<HomeView report={decemberReport()} {...baseProps} />);
    const items = within(screen.getByTestId("track-record-card")).getAllByRole("listitem");
    const card = reportCard(byMonth).filter((r) => r.verdict !== "Too early");
    expect(items.map((li) => li.textContent)).toEqual(
      card.map((r) => `${r.type.label} (${r.nQuestions})${r.verdict}`),
    );
  });

  it("opens with the first-visit intro strip and the computed sentence", () => {
    render(
      <HomeView
        report={decemberReport()}
        {...baseProps}
        attentionMap={{ ...baseProps.attentionMap, n_forecasts: 132, n_countries_forecast: 87, n_countries_scanned: 120 }}
      />
    );
    const intro = screen.getByTestId("home-intro");
    expect(intro).toHaveTextContent(
      "Fred is an experimental system: AI models forecast floods, storms, conflict and hunger for about 120 countries each month, then check themselves against what happened."
    );
    expect(within(intro).getByRole("link", { name: /How it works/ })).toHaveAttribute("href", "/how-it-works");
    const n = decemberReport().content_resolved?.attention?.length ?? 0;
    expect(screen.getByTestId("home-summary")).toHaveTextContent(
      `This month Fred looked at 120 countries and made 132 forecasts for 87 of them. ${n} need attention.`
    );
  });

  it("keeps internal words out of the home page text outside tooltips", () => {
    const { container } = render(<HomeView report={decemberReport()} {...baseProps} />);
    const summary = screen.queryByTestId("home-summary")?.textContent ?? "";
    const intro = screen.getByTestId("home-intro").textContent ?? "";
    for (const word of [/regime/i, /ensemble/i, /\btrack\b/i, /\bscan/i]) {
      expect(summary).not.toMatch(word);
      expect(intro).not.toMatch(word);
    }
    expect(container).toBeTruthy();
  });

  it("puts the hunger tooltip on the first hunger entry only", () => {
    render(<HomeView report={decemberReport()} {...baseProps} />);
    expect(screen.getAllByRole("button", { name: "What is crisis-level hunger?" })).toHaveLength(1);
  });
});
