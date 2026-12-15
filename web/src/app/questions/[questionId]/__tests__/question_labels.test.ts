// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The question page shows no internal label (Dec 2026 post-redesign review).

import { describe, expect, it } from "vitest";

import {
  SCAN_SKIPPED_TEXT,
  directionWords,
  publishedLabel,
  tierWords,
  windowWords,
} from "../question_view";

describe("question page labels", () => {
  it("names the published aggregate in plain words", () => {
    expect(publishedLabel("ensemble_mean_v2", 5)).toBe("Fred's forecast (average of 5 models)");
    expect(publishedLabel("ensemble_bayesmc_v2", 5)).toBe("Weighted blend (BayesMC)");
    expect(publishedLabel("ensemble_anchored_v2", 5)).toBe("Blended with history");
    expect(publishedLabel("track2_flash", 1)).toBe("Single model (Track 2)");
    expect(publishedLabel(null, 5)).toBeNull();
  });

  it("puts the break-check window in months of the window", () => {
    expect(windowWords("month_1-2", "2027-01-01")).toBe("in months 1–2 of the window (Jan–Feb 2027)");
    expect(windowWords("months_3", "2027-01")).toBe("in month 3 of the window (March 2027)");
    expect(windowWords("month_5-6", "2026-11-01")).toBe("in months 5–6 of the window (Mar–Apr 2027)");
    expect(windowWords("month_2-3", "2026-11-01")).toBe("in months 2–3 of the window (Dec 2026–Jan 2027)");
    expect(windowWords("month_1-2", null)).toBe("in months 1–2 of the window");
    expect(windowWords("whenever", "2027-01")).toBeNull();
  });

  it("puts directions and tiers in words, never codes", () => {
    expect(directionWords("up")).toBe("upward");
    expect(directionWords("some_code")).toBe("some code");
    expect(tierWords("priority")).toMatch(/^Priority/);
    expect(tierWords("unknown_tier")).toBeNull();
    expect(SCAN_SKIPPED_TEXT).toBe(
      "Skipped: the break check flagged this hazard, so it went straight to the full panel.",
    );
  });
});
