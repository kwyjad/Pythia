// Pythia / Copyright (c) 2025 Kevin Wyjad

import React from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const apiGet = vi.fn(async (..._args: unknown[]) => ({ rows: [] }));
vi.mock("../../../../lib/api", () => ({ apiGet: (...args: unknown[]) => apiGet(...args) }));

import QuestionDetailView from "../QuestionDetailView";
import type { ForecastOverviewRow, QuestionBundleResponse } from "../../../../lib/types";
import sdn from "./fixtures/sdn_dr_phase3_2027_01.json";

const bundle = sdn as unknown as QuestionBundleResponse;

// /v1/forecasts/overview's row for this question (13 Dec 2026 release).
const overview: ForecastOverviewRow = {
  question_id: "SDN_DR_PHASE3PLUS_IN_NEED_2027-01",
  run_id: "fc_1797159083",
  iso3: "SDN",
  country_name: "Sudan",
  hazard_code: "DR",
  metric: "PHASE3PLUS_IN_NEED",
  track: 2,
  window_start: "2027-01",
  is_binary: false,
  expected_peak: 19_425_000,
  peak_month: "2027-01",
  usual_level_ratio: 1.4236,
  flagged: true,
  score: { months: [], model_error: null, usual_error: null, verdict: null },
};

beforeEach(() => apiGet.mockClear());

describe("single forecast page", () => {
  it("answers first, in words, from the published forecast", () => {
    render(<QuestionDetailView bundle={bundle} overview={overview} countryName="Sudan" />);
    // The tooltip trigger ("?") on "crisis-level hunger" is left out of the text.
    const h1 = screen.getByRole("heading", { level: 1 }).cloneNode(true) as HTMLElement;
    h1.querySelectorAll("button, [role=button]").forEach((b) => b.remove());
    expect(h1.textContent).toBe(
      "Sudan: how many people will be in crisis-level hunger, January – June 2027?"
    );
    expect(
      within(screen.getByRole("heading", { level: 1 })).getByRole("button", { name: "What is IPC?" })
    ).toBeInTheDocument();
    const card = screen.getByTestId("answer-card");
    expect(within(card).getByTestId("answer-headline").textContent).toBe("Very likely 15 million or more each month");
    expect(card.textContent).toContain("95% chance in that band.");
    expect(card.textContent).toContain("Expected figure in the peak month: 19.4 million.");
    expect(card.textContent).toContain("1.4× the country's usual level");
    expect(within(card).getByText("15 M or more")).toBeTruthy();
    expect(screen.getByTestId("status-tag").textContent).toBe("Open · first month scored February 2027");
    expect(screen.getByText("Flagged for attention")).toBeTruthy();
  });

  it("shows the trail: triage, break check, model and an unscored check", () => {
    render(<QuestionDetailView bundle={bundle} overview={overview} countryName="Sudan" />);
    const scan = screen.getByTestId("step-scan").textContent ?? "";
    expect(scan).toContain("0.82");
    expect(scan).toContain("Priority");
    const brk = screen.getByTestId("step-break").textContent ?? "";
    expect(brk).toContain("Level 0: no break expected");
    expect(brk).toContain("Single model (Track 2)");
    expect(screen.getByTestId("step-forecast").textContent).toContain("Gemini 3.8 Flash");
    const forecastStep = screen.getByTestId("step-forecast").textContent ?? "";
    expect(forecastStep).toContain("Published as Single model (Track 2)");
    expect(forecastStep).not.toMatch(/track2_flash|Ensemble \(mean\)/);
    expect(screen.getByTestId("step-check").textContent).toContain("Not scored yet");
  });

  it("reads an old RC-promoted row's placeholder score as not triaged", () => {
    const triage = { ...(bundle.hs as { triage: Record<string, unknown> }).triage, tier: "quiet", triage_score: 0, data_quality_json: { status: "rc_promoted" } };
    const promoted = { ...bundle, hs: { ...bundle.hs, triage } } as unknown as QuestionBundleResponse;
    render(<QuestionDetailView bundle={promoted} overview={overview} countryName="Sudan" />);
    const scan = screen.getByTestId("step-scan").textContent ?? "";
    expect(scan).toContain("Skipped: the break check flagged this hazard, so it went straight to the full panel.");
    expect(scan).not.toContain("0.00");
  });

  it("cleans the rationale and leaves out an absent scenario", () => {
    render(<QuestionDetailView bundle={bundle} overview={overview} countryName="Sudan" />);
    const text = document.body.textContent ?? "";
    expect(text).toContain("The regime change level is 0");
    expect(text).not.toContain("track2_flash:");
    expect(text).not.toContain("RC: The regime");
    expect(text).not.toContain("No scenario narrative available");
  });

  it("fetches no transcript text until a stage's prompts are opened", () => {
    const { container } = render(<QuestionDetailView bundle={bundle} overview={overview} countryName="Sudan" />);
    expect(apiGet).not.toHaveBeenCalled();
    fireEvent.click(within(screen.getByTestId("step-scan")).getByText("Prompts"));
    expect(apiGet).not.toHaveBeenCalled();
    const panel = container.querySelector('[data-testid="step-prompts"] details') as HTMLDetailsElement;
    panel.open = true;
    fireEvent(panel, new Event("toggle"));
    expect(apiGet).toHaveBeenCalledTimes(1);
    expect(apiGet.mock.calls[0][0]).toBe("/llm_call_text");
  });

  it("words a yes/no question as a chance of an alert", () => {
    const rows = [1, 2, 3, 4, 5, 6].flatMap((m) => [
      { model_name: "track2_flash", month_index: m, bucket_index: 1, probability: m === 1 ? 0.72 : 0.5 },
      { model_name: "track2_flash", month_index: m, bucket_index: 2, probability: m === 1 ? 0.28 : 0.5 },
    ]);
    const binary = {
      ...bundle,
      question: { ...bundle.question, question_id: "SDN_DR_EVENT_OCCURRENCE_2027-01", metric: "EVENT_OCCURRENCE" },
      forecast: { ...bundle.forecast, ensemble_spd: rows, bucket_labels: [], bucket_centroids: [], primary_model: "track2_flash" },
    } as unknown as QuestionBundleResponse;
    render(<QuestionDetailView bundle={binary} countryName="Sudan" />);
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(
      "Will a drought alert be raised for Sudan, January – June 2027?"
    );
    expect(screen.getByTestId("answer-headline").textContent).toBe(
      "Likely (72%) that an alert is raised in January 2027"
    );
  });
});
