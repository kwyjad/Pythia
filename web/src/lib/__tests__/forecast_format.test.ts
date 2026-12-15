// Pythia / Copyright (c) 2025 Kevin Wyjad

import { describe, expect, it } from "vitest";

import {
  answerSummary,
  bandLabelLong,
  bandLabelShort,
  compactFigure,
  expectedValue,
  percentLabel,
} from "../forecast_format";
import { cleanRationale } from "../forecast_rationale";
import { plainQuestion, resolutionSource } from "../plain_titles";

const P3_LABELS = ["0", "1-<100k", "100k-<1M", "1M-<5M", "5M-<15M", ">=15M"];
const P3_CENTROIDS = [0, 50000, 500000, 2500000, 10000000, 20000000];
// SDN_DR_PHASE3PLUS_IN_NEED_2027-01, the 13 December 2026 run.
const SDN_MONTHS = [
  [0, 0, 0, 0.01, 0.04, 0.95],
  [0, 0, 0, 0.01, 0.04, 0.95],
  [0, 0, 0, 0.01, 0.03, 0.96],
  [0, 0, 0, 0.01, 0.03, 0.96],
  [0, 0, 0, 0.01, 0.02, 0.97],
  [0, 0, 0, 0.01, 0.02, 0.97],
];

describe("answer wording", () => {
  it("names the band holding most probability in the peak month (range question)", () => {
    const a = answerSummary({
      metric: "PHASE3PLUS_IN_NEED",
      labels: P3_LABELS,
      months: SDN_MONTHS,
      peakIndex: 0,
      peakMonthLabel: "January 2027",
    });
    expect(a?.headline).toBe("Very likely 15 million or more each month");
    expect(a?.chanceLine).toBe("95% chance in that band.");
    expect(compactFigure(expectedValue(SDN_MONTHS[0], P3_CENTROIDS), true)).toBe("19.4 million");
  });

  it("says 'in {month}' when the leading band changes over the window", () => {
    const months = [
      [0.1, 0.6, 0.3, 0, 0, 0],
      [0.1, 0.2, 0.7, 0, 0, 0],
    ];
    const a = answerSummary({
      metric: "PA",
      labels: ["0", "1-<10k", "10k-<50k", "50k-<250k", "250k-<500k", ">=500k"],
      months,
      peakIndex: 1,
      peakMonthLabel: "March 2027",
    });
    expect(a?.headline).toBe("Likely 10,000 to 50,000 in March 2027");
  });

  it("gives deaths their unit", () => {
    expect(bandLabelLong("100-<500", "FATALITIES")).toBe("100 to 500 deaths");
    expect(bandLabelLong("0", "FATALITIES")).toBe("no deaths");
    expect(bandLabelLong("0", "PA")).toBe("none");
  });

  it("words a yes/no question as a chance of an alert", () => {
    const a = answerSummary({
      metric: "EVENT_OCCURRENCE",
      labels: [],
      months: [[0.3], [0.72], [0.4]],
      peakIndex: 1,
      peakMonthLabel: "February 2027",
    });
    expect(a?.headline).toBe("Likely (72%) that an alert is raised in February 2027");
    expect(a?.chanceLine).toBeNull();
  });
});

describe("figures and bands", () => {
  it("formats figures compactly", () => {
    expect(compactFigure(19_425_000)).toBe("19.4 M");
    expect(compactFigure(2_500_000)).toBe("2.5 M");
    expect(compactFigure(12_345)).toBe("12.3 k");
    expect(compactFigure(12_345, true)).toBe("12,300");
    expect(compactFigure(450)).toBe("450");
    expect(compactFigure(null)).toBeNull();
    expect(percentLabel(0.004)).toBe("<1%");
  });

  it("labels bands for people", () => {
    expect(bandLabelShort("1M-<5M")).toBe("1 M – 5 M");
    expect(bandLabelShort(">=15M")).toBe("15 M or more");
    expect(bandLabelShort("1-<100k")).toBe("1 – 100 k");
    expect(bandLabelShort("0")).toBe("None");
    expect(bandLabelShort(">=1000")).toBe("1,000 or more");
  });
});

describe("rationale cleaner", () => {
  it("drops model and RC prefixes and keeps the words", () => {
    expect(
      cleanRationale(
        "track2_flash: RC: The regime change level is 0.\n\ngemini-3.8-flash: Both observed figures   agree.\n\nModel: Both observed figures agree."
      )
    ).toEqual(["The regime change level is 0.", "Both observed figures agree."]);
  });

  it("leaves capitalised sentence openers alone", () => {
    expect(cleanRationale("Note: the IPC analysis is late.")).toEqual(["Note: the IPC analysis is late."]);
    expect(cleanRationale(null)).toEqual([]);
  });
});

describe("plain questions", () => {
  it("asks the question in words", () => {
    expect(plainQuestion("Sudan", "DR", "PHASE3PLUS_IN_NEED", "January – June 2027")).toBe(
      "Sudan: how many people will be in crisis-level hunger, January – June 2027?"
    );
    expect(plainQuestion("Sudan", "DR", "EVENT_OCCURRENCE", "January – June 2027")).toBe(
      "Will a drought alert be raised for Sudan, January – June 2027?"
    );
    expect(resolutionSource("ACE", "FATALITIES")).toContain("ACLED");
  });
});
