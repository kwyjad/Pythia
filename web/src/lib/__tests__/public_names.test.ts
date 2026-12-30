import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { isEnsembleAggregate, isIndividualForecaster } from "../performance_data";
import { GLOSSARY, PANEL_SIZE_WORD, forecasterName, isGlossaryKey, publicName } from "../public_names";

describe("public_names", () => {
  it("states the panel size the config has", () => {
    const text = readFileSync(path.join(process.cwd(), "..", "pythia", "config.yaml"), "utf-8");
    const block = text.slice(text.indexOf("      ensemble:\n"), text.indexOf("      # Role -> model assignments"));
    const members = block.match(/^ {8}- model: /gm) ?? [];
    expect(["zero", "one", "two", "three", "four", "five", "six"][members.length]).toBe(PANEL_SIZE_WORD);
    expect(GLOSSARY.track1.plain).toContain(`panel of ${PANEL_SIZE_WORD} AI models`);
  });

  it("names the unpublished twin of a published blend as one", () => {
    expect(forecasterName("ensemble_anchored_v2_earned").label).toBe("Blended with history (earned weight only)");
    expect(forecasterName("ensemble_anchored_v2").label).toBe("Blended with history");
    expect(isEnsembleAggregate("ensemble_anchored_v2_earned")).toBe(false);
    expect(isIndividualForecaster("ensemble_anchored_v2_earned")).toBe(false);
  });

  it("every entry has a non-empty label, plain and technical text", () => {
    const entries = Object.entries(GLOSSARY);
    expect(entries.length).toBeGreaterThanOrEqual(14);
    for (const [key, entry] of entries) {
      expect(entry.label.trim(), key).not.toBe("");
      expect(entry.plain.trim(), key).not.toBe("");
      expect(entry.technical.trim(), key).not.toBe("");
    }
  });

  it("looks entries up by key", () => {
    expect(publicName("track1").label).toBe("Full panel (Track 1)");
    expect(isGlossaryKey("sibyl")).toBe(true);
    expect(isGlossaryKey("nope")).toBe(false);
  });

  it("uses no em dashes in plain text", () => {
    for (const entry of Object.values(GLOSSARY)) {
      expect(entry.plain).not.toContain("—");
    }
  });
});
