// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// /countries/[iso3] is a 404 for a code that names no country (Dec 2026
// post-redesign review: /countries/ZZZ rendered a page titled "ZZZ").

import { describe, expect, it } from "vitest";

import { countryName, isKnownCountry } from "../country_names_server";

describe("country codes", () => {
  it("knows a real code and refuses an unknown or malformed one", async () => {
    expect(await isKnownCountry("SDN")).toBe(true);
    expect(await isKnownCountry("sdn")).toBe(true);
    expect(await isKnownCountry("ZZZ")).toBe(false);
    expect(await isKnownCountry("SUDAN")).toBe(false);
    expect(await countryName("SDN")).toBe("Sudan");
  });
});
