// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Every map legend names grey, and the hover box reads as one plain line
// (Dec 2026 post-redesign review).

import { describe, expect, it } from "vitest";

import { NOT_FORECAST_LEGEND, hoverText, withNotForecastEntry } from "../RiskIndexMap";
import { mapScale } from "../../app/questions/map_scale";
import { movementLegend } from "../../app/interpreter/lib";

describe("map legends", () => {
  it("adds the grey not-forecast entry once", () => {
    const items = withNotForecastEntry([{ label: "Above", color: "#f00" }]);
    expect(items[items.length - 1]).toEqual({ ...NOT_FORECAST_LEGEND });
    expect(withNotForecastEntry(items)).toHaveLength(items.length);
    expect(withNotForecastEntry(movementLegend()).filter((i) => i.label === NOT_FORECAST_LEGEND.label)).toHaveLength(1);
  });

  it("states the ranges on the usual-level legend, matching the colours", () => {
    const scale = mapScale("hunger", "usual", [1.2]);
    expect(scale.legend.map((l) => l.label)).toEqual([
      "Below usual (under 0.8×)",
      "About usual (0.8–1.25×)",
      "Up to 2× usual (1.25–2×)",
      "2–4× usual",
      "Over 4× usual",
    ]);
    // 1.2× sits in "About usual": the legend says why.
    expect(scale.colorFor(1.2)).toBe(scale.legend[1].color);
    expect(scale.colorFor(1.25)).toBe(scale.legend[2].color);
    expect(scale.labelFor(1.4)).toBe("1.4× usual level");
  });
});

describe("map hover text", () => {
  it("says the country, the measure and the figure in one line", () => {
    expect(hoverText("Sudan", "People in crisis-level hunger", "1.4× usual level")).toBe(
      "Sudan · People in crisis-level hunger · 1.4× usual level",
    );
    expect(hoverText("Chile", null, "Not in country list")).toBe("Chile · Not in country list");
  });
});
