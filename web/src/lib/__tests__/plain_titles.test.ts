// Pythia / Copyright (c) 2025 Kevin Wyjad

import { describe, expect, it } from "vitest";

import { hazardWord, plainTitle } from "../plain_titles";

describe("plainTitle", () => {
  it("names each forecast question in plain words", () => {
    expect(plainTitle("DR", "PHASE3PLUS_IN_NEED")).toBe("People in crisis-level hunger");
    expect(plainTitle("ACE", "FATALITIES")).toBe("Conflict deaths");
    expect(plainTitle("ACE", "PA")).toBe("People displaced by conflict");
    expect(plainTitle("FL", "PA")).toBe("People affected by floods");
    expect(plainTitle("tc", "pa")).toBe("People affected by cyclones");
    expect(plainTitle("DR", "EVENT_OCCURRENCE")).toBe("Chance of a drought alert");
    expect(plainTitle("FL", "EVENT_OCCURRENCE")).toBe("Chance of a flood alert");
    expect(plainTitle("TC", "EVENT_OCCURRENCE")).toBe("Chance of a cyclone alert");
  });

  it("falls back to the codes, never an invented name", () => {
    expect(plainTitle("XX", "YY")).toBe("XX YY");
    expect(plainTitle(null, null)).toBe("Forecast");
    expect(hazardWord("ACE")).toBe("conflict");
    expect(hazardWord("ZZ")).toBe("hazard");
  });
});
