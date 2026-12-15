// Pythia / Copyright (c) 2025 Kevin Wyjad

import { describe, expect, it } from "vitest";

import type { ForecastOverviewRow } from "../../../lib/types";
import {
  DEFAULT_FILTERS,
  applyFilters,
  filtersToQuery,
  mapValues,
  parseFilters,
  sortRows,
} from "../filters";

const row = (over: Partial<ForecastOverviewRow>): ForecastOverviewRow => ({
  question_id: "SDN_DR_PHASE3PLUS_IN_NEED_2027-01",
  run_id: "fc_1797159083",
  iso3: "SDN",
  country_name: "Sudan",
  hazard_code: "DR",
  metric: "PHASE3PLUS_IN_NEED",
  track: 2,
  window_start: "2027-01",
  is_binary: false,
  flagged: false,
  ...over,
});

describe("URL state", () => {
  it("leaves defaults out and round-trips every filter", () => {
    expect(filtersToQuery("latest", DEFAULT_FILTERS)).toBe("");
    const f = {
      ...DEFAULT_FILTERS,
      q: "sudan",
      hazard: "DR" as const,
      track: "2" as const,
      sort: "change" as const,
      flagged: true,
      country: "SDN",
      measure: "conflict_deaths" as const,
      scale: "per1000" as const,
      metric: "PHASE3PLUS_IN_NEED",
      windowFrom: "2026-11",
      expectedMin: "1000",
    };
    const query = filtersToQuery("fc_1794543371", f, true);
    expect(query).toContain("run=fc_1794543371");
    expect(query).toContain("include_test=true");
    expect(parseFilters(new URLSearchParams(query.slice(1)))).toEqual(f);
  });

  it("refuses malformed values", () => {
    const f = parseFilters({ hazard: "XX", track: "9", sort: "bad", country: "sudan!", window_from: "2026", expected_min: "abc" });
    expect(f).toEqual(DEFAULT_FILTERS);
  });
});

describe("filtering and sorting", () => {
  const rows = [
    row({ question_id: "a", usual_level_ratio: 1.4, expected_peak: 19e6, change_p50: 0, flagged: true }),
    row({ question_id: "b", iso3: "AFG", country_name: "Afghanistan", hazard_code: "ACE", metric: "FATALITIES", track: 1, usual_level_ratio: 2.1, expected_peak: 300, change_p50: -500 }),
    row({ question_id: "c", metric: "EVENT_OCCURRENCE", is_binary: true, expected_peak: 0.7 }),
  ];
  it("filters by hazard, track, flag, country and search", () => {
    expect(applyFilters(rows, { ...DEFAULT_FILTERS, hazard: "ACE" }).map((r) => r.question_id)).toEqual(["b"]);
    expect(applyFilters(rows, { ...DEFAULT_FILTERS, track: "1" }).map((r) => r.question_id)).toEqual(["b"]);
    expect(applyFilters(rows, { ...DEFAULT_FILTERS, flagged: true }).map((r) => r.question_id)).toEqual(["a"]);
    expect(applyFilters(rows, { ...DEFAULT_FILTERS, country: "AFG" }).map((r) => r.question_id)).toEqual(["b"]);
    expect(applyFilters(rows, { ...DEFAULT_FILTERS, q: "conflict deaths" }).map((r) => r.question_id)).toEqual(["b"]);
  });
  it("sorts by multiple of usual, expected figure (yes/no last) and change", () => {
    expect(sortRows(rows, "above_usual").map((r) => r.question_id)).toEqual(["b", "a", "c"]);
    expect(sortRows(rows, "expected").map((r) => r.question_id)).toEqual(["a", "b", "c"]);
    expect(sortRows(rows, "change").map((r) => r.question_id)).toEqual(["b", "a", "c"]);
    expect(sortRows(rows, "country").map((r) => r.question_id)[0]).toBe("b");
  });
  it("gives the map one value per country, the larger where two rows share a measure", () => {
    const fl = [
      row({ question_id: "f", hazard_code: "FL", metric: "PA", expected_peak: 5000, usual_level_ratio: 1.1 }),
      row({ question_id: "t", hazard_code: "TC", metric: "PA", expected_peak: 9000, usual_level_ratio: 0.9 }),
    ];
    expect(mapValues(fl, "floods_storms", "number")).toEqual({ SDN: 9000 });
    expect(mapValues(fl, "floods_storms", "usual")).toEqual({ SDN: 1.1 });
    expect(mapValues(rows, "alert", "usual")).toEqual({ SDN: 0.7 });
  });
});
