// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The "Top forecast for each hazard" section and the ranking note (Dec 2026).

import React from "react";
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("../HomeMap", () => ({
  default: () => <div data-testid="home-map" />,
}));

import HomeView from "../HomeView";
import { decemberReport } from "./fixtures";
import { actionSizeLines, actionSizeWords, highlightGateLabel } from "../format";
import type { ActionSize, HazardHighlight } from "../../../lib/types";

const highlights: HazardHighlight[] = [
  {
    slot: "hunger", status: "gated", question_id: "SDN_DR_PHASE3PLUS_IN_NEED_2027-01",
    iso3: "SDN", hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED",
    gate: "larger than usual", score: 6.46, score_kind: "movement_multiple",
    in_main_list: true, country_name: "Sudan",
    planning_sentence: "Plan against about 30 million people in March 2027. Hold contingency for more.",
    usual_level_ratio: 1.5,
  },
  {
    slot: "conflict", status: "gated", question_id: "IRN_ACE_FATALITIES_2027-01",
    iso3: "IRN", hazard_code: "ACE", metric: "FATALITIES",
    gate: "heavy burden", score: 8.5, score_kind: "burden_multiple",
    in_main_list: false, country_name: "Iran",
    planning_sentence: "Plan against about 99 deaths in June 2027.",
    usual_level_ratio: 1.81,
  },
  {
    slot: "flood", status: "none", question_id: "ECU_FL_PA_2027-01",
    iso3: "ECU", hazard_code: "FL", metric: "PA", gate: null, score: 0.4,
    in_main_list: false, country_name: "Ecuador", planning_sentence: null,
  },
  {
    slot: "storm", status: "no_forecast", question_id: null, iso3: null,
    hazard_code: null, metric: null, gate: null, score: null, in_main_list: false,
  },
];

const sizes: ActionSize[] = [
  { metric: "PA", absolute: 50000, unit: "people", population_share: 0.01 },
  { metric: "PHASE3PLUS_IN_NEED", absolute: 1000000, unit: "people", population_share: 0.1 },
  { metric: "FATALITIES", absolute: 100, unit: "deaths", population_share: null },
];

const baseProps = {
  attentionMap: null,
  outlookRows: [
    { question_id: "SDN_DR_PHASE3PLUS_IN_NEED_2027-01", hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED", usual_level_ratio: 2.43 },
  ],
  trackRecord: null,
  reportPdfUrl: null,
  degraded: [] as string[],
  todayMonth: "2026-12",
};

describe("action sizes", () => {
  it("states each size in words, read from the API", () => {
    expect(actionSizeWords(sizes[0])).toBe("50,000 people or 1% of the population, whichever is lower");
    expect(actionSizeWords(sizes[2])).toBe("100 deaths");
    expect(actionSizeLines(sizes)).toEqual([
      "People affected or displaced: 50,000 people or 1% of the population, whichever is lower",
      "Crisis-level hunger: 1,000,000 people or 10% of the population, whichever is lower",
      "Conflict deaths: 100 deaths",
    ]);
    expect(actionSizeLines(null)).toEqual([]);
  });

  it("names each gate in plain words", () => {
    expect(highlightGateLabel(highlights[0])).toBe("Forecast to get worse");
    expect(highlightGateLabel(highlights[1])).toBe("Forecast to stay high");
    expect(highlightGateLabel({ ...highlights[1], gate: "unusual, small scale" })).toBe("Unusual but small");
    expect(highlightGateLabel(highlights[2])).toBe("Nothing cleared Fred's attention tests this month");
    expect(highlightGateLabel(highlights[3])).toBe("No storms forecast this month");
  });
});

describe("Top forecast for each hazard", () => {
  it("renders one card per slot with the ratio, sentence and gate", () => {
    render(
      <HomeView
        report={decemberReport()}
        hazardHighlights={highlights}
        actionSizes={sizes}
        rankMode="multiple"
        {...baseProps}
      />
    );
    const section = screen.getByTestId("hazard-highlights");
    expect(within(section).getByText("Top forecast for each hazard")).toBeInTheDocument();
    const cards = within(section).getAllByTestId("highlight-card");
    expect(cards).toHaveLength(4);
    // Hunger: the outlook's ratio wins over the stored one; it is in the list.
    expect(cards[0]).toHaveTextContent("Sudan · People in crisis-level hunger");
    expect(cards[0]).toHaveTextContent("2.4× usual level");
    expect(cards[0]).toHaveTextContent("Plan against about 30 million people in March 2027.");
    expect(cards[0]).not.toHaveTextContent("Hold contingency");
    expect(cards[0]).toHaveTextContent("also listed above");
    // Conflict: the stored ratio, not in the main list.
    expect(cards[1]).toHaveTextContent("Iran · Conflict deaths");
    expect(cards[1]).toHaveTextContent("1.8× usual level");
    expect(cards[1]).toHaveTextContent("Forecast to stay high");
    expect(cards[1]).not.toHaveTextContent("also listed above");
    expect(cards[2]).toHaveTextContent("Nothing cleared Fred's attention tests this month");
    expect(cards[3]).toHaveTextContent("No storms forecast this month");
    expect(within(cards[0]).getByRole("link", { name: /Sudan/ })).toHaveAttribute("href", "/countries/SDN");
  });

  it("states the ranking with the action sizes in its tooltip", () => {
    render(
      <HomeView report={decemberReport()} actionSizes={sizes} rankMode="multiple" {...baseProps} />
    );
    expect(screen.getByTestId("ranking-note")).toHaveTextContent(
      "Ranked against the size that would call for action for each kind of hazard"
    );
    expect(
      screen.getByRole("button", { name: "What is the size that would call for action?" })
    ).toBeInTheDocument();
  });

  it("hides the section and the note for a report stored before them", () => {
    render(<HomeView report={decemberReport()} {...baseProps} />);
    expect(screen.queryByTestId("hazard-highlights")).toBeNull();
    expect(screen.queryByTestId("ranking-note")).toBeNull();
  });
});
