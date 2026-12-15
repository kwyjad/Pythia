// Pythia / Copyright (c) 2025 Kevin Wyjad

import { readFileSync } from "node:fs";
import path from "node:path";

import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: any) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import { parseDecks } from "../../../lib/decks";
import {
  limitsMarkdown,
  parseCycle,
  parseForecastTable,
  stripSectionRefs,
} from "../../../lib/overview_sections";
import type { RunSummaryResponse } from "../../../lib/types";
import HowItWorksView, {
  EMPTY_FIGURES,
  figuresFrom,
  lookInsideCards,
} from "../_components/HowItWorksView";

const REPO = path.resolve(__dirname, "../../../../..");
const OVERVIEW = readFileSync(path.join(REPO, "docs", "fred_overview.md"), "utf-8");

const DECKS = parseDecks({
  decks: [
    { number: 0, title: "Introductory System Overview", view_url: "https://drive.google.com/file/d/ID0/view", download_url: null },
    { number: 5, title: "Resolution and Calibration (plus performance note)", view_url: null, download_url: "https://example.org/5.pptx" },
  ],
});

const props = () => ({
  cycle: parseCycle(OVERVIEW),
  forecastRows: parseForecastTable(OVERVIEW),
  limitsMd: limitsMarkdown(OVERVIEW),
  decks: DECKS,
  figures: { countriesScanned: 120, questionsForecast: 210, modelErrorRate: 0.012, lastRunCostUsd: 54.3, testsRunning: 12, experimentsRunning: 5 },
});

describe("overview sections", () => {
  it("reads the monthly cycle, the forecast table and the limits from the document", () => {
    const cycle = parseCycle(OVERVIEW);
    expect(cycle.length).toBeGreaterThanOrEqual(4);
    expect(cycle[0].text).not.toMatch(/Section/);
    const rows = parseForecastTable(OVERVIEW);
    expect(rows.length).toBeGreaterThanOrEqual(4);
    expect(rows.map((r) => r.forecast)).toContain("Conflict deaths");
    expect(rows.every((r) => r.question && r.checkedAgainst)).toBe(true);
    expect(limitsMarkdown(OVERVIEW)).toMatch(/^- /);
  });

  it("drops section references", () => {
    expect(stripSectionRefs("Scores them and publishes (Sections 2, 7 and 8).")).toBe(
      "Scores them and publishes."
    );
  });
});

describe("HowItWorksView", () => {
  it("renders every section", () => {
    render(<HowItWorksView {...props()} />);
    expect(screen.getByRole("heading", { level: 1, name: "How Fred works" })).toBeInTheDocument();
    for (const name of [
      "Start here",
      "The monthly cycle",
      "How one forecast is made",
      "What Fred forecasts, and how it is checked",
      "Look inside the system",
      "Explainer slides",
      "For researchers",
      "What Fred cannot see yet",
    ]) {
      expect(screen.getByRole("heading", { level: 2, name })).toBeInTheDocument();
    }
    expect(screen.getByRole("link", { name: "Overview slides (10 min)" })).toHaveAttribute(
      "href",
      "https://drive.google.com/file/d/ID0/view"
    );
    expect(screen.getByRole("link", { name: "LinkedIn" })).toBeInTheDocument();
    expect(screen.queryByText(/Substack/)).toBeNull();
    expect(screen.queryByText(/astrologer/)).toBeNull();
  });

  it("has the limits anchor the banner links to", () => {
    const { container } = render(<HowItWorksView {...props()} />);
    const limits = container.querySelector("#limits");
    expect(limits).not.toBeNull();
    expect(limits).toHaveTextContent("What Fred cannot see yet");
  });

  it("says the combine step averages and never mentions BayesMC weighting there", () => {
    render(<HowItWorksView {...props()} />);
    const step = screen.getByRole("heading", { level: 3, name: "Combine" }).closest("li")!;
    expect(step).toHaveTextContent(/averaged into one forecast/);
    expect(step).toHaveTextContent(/conflict deaths/);
    expect(step.textContent).not.toMatch(/BayesMC|weight/i);
  });

  it("links each look-inside card to its page and shows live figures", () => {
    render(<HowItWorksView {...props()} />);
    const section = screen.getByRole("heading", { name: "Look inside the system" }).closest("section")!;
    const hrefs = within(section).getAllByRole("link").map((a) => a.getAttribute("href"));
    expect(hrefs).toEqual([
      "/how-it-works/latest-run",
      "/how-it-works/scan",
      "/how-it-works/data-sources",
      "/how-it-works/deep-research",
      "/how-it-works/experiments",
      "/how-it-works/costs",
    ]);
    const figures = within(section).getAllByTestId("live-figure").map((n) => n.textContent);
    expect(figures).toEqual([
      "120 countries scanned · 210 questions forecast · 1.2% of model calls failed",
      "5 experiments, 12 registered comparisons running now",
      "Last run: $54",
    ]);
  });

  it("degrades when the API and the overview are unavailable", () => {
    render(
      <HowItWorksView cycle={[]} forecastRows={[]} limitsMd={null} decks={[]} figures={EMPTY_FIGURES} />
    );
    expect(screen.queryAllByTestId("live-figure")).toHaveLength(0);
    expect(screen.getAllByText(/could not be loaded/)).toHaveLength(2);
    expect(screen.getByTestId("decks-unavailable")).toBeInTheDocument();
    // The cycle falls back to fixed text rather than an empty strip.
    expect(screen.getByText(/forecasts usually finish by the 17th/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Overview slides (10 min)" })).toHaveAttribute("href", "#slides");
  });

  it("takes figures from the run summary and none when there is no run", () => {
    const summary = {
      has_run: true,
      coverage: { countries_scanned: 118, total_questions: 196 },
      llm_health: { total_calls: 1000, errors: 3, error_rate: 0.003 },
      cost: { total_usd: 61.2, total_tokens: 0, by_phase: [] },
    } as unknown as RunSummaryResponse;
    expect(figuresFrom(summary, 4)).toEqual({
      countriesScanned: 118,
      questionsForecast: 196,
      modelErrorRate: 0.003,
      lastRunCostUsd: 61.2,
      testsRunning: 4,
      experimentsRunning: null,
    });
    expect(figuresFrom(null, 68, 17).experimentsRunning).toBe(17);
    expect(figuresFrom({ ...summary, has_run: false }, null)).toEqual(EMPTY_FIGURES);
    expect(figuresFrom(null, 3).testsRunning).toBe(3);
    expect(lookInsideCards(EMPTY_FIGURES).every((c) => c.figures.length === 0)).toBe(true);
  });
});
