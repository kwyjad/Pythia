import { describe, expect, it } from "vitest";

import { GLOSSARY, isGlossaryKey, publicName } from "../public_names";

describe("public_names", () => {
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
