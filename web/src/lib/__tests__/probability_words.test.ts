// Pythia / Copyright (c) 2025 Kevin Wyjad

import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { PROBABILITY_BANDS, probabilityWord, probabilityWordCapitalised } from "../probability_words";

// The bands are a port of interpreter/lexicon.py; this reads the Python and
// fails when the two disagree, so the site and the report never call one
// chance by two words.
function pythonBands(): Array<{ word: string; lo: number; hi: number }> {
  const file = path.join(process.cwd(), "..", "interpreter", "lexicon.py");
  const text = readFileSync(file, "utf-8");
  const out: Array<{ word: string; lo: number; hi: number }> = [];
  for (const m of text.matchAll(/Band\("([^"]+)",\s*([0-9.]+),\s*([0-9.]+)\)/g)) {
    out.push({ word: m[1], lo: Number(m[2]), hi: Number(m[3]) });
  }
  return out;
}

describe("probability words", () => {
  it("are pinned to interpreter/lexicon.py, in order", () => {
    const py = pythonBands();
    expect(py.length).toBe(7);
    expect(PROBABILITY_BANDS.map((b) => ({ word: b.word, lo: b.lo, hi: b.hi }))).toEqual(py);
  });

  it("put each boundary in the band above it, as lexicon.word_for does", () => {
    expect(probabilityWord(0.95)).toBe("very likely");
    expect(probabilityWord(0.9)).toBe("very likely");
    expect(probabilityWord(0.99)).toBe("virtually certain");
    expect(probabilityWord(1)).toBe("virtually certain");
    expect(probabilityWord(0.66)).toBe("likely");
    expect(probabilityWord(0.5)).toBe("about as likely as not");
    expect(probabilityWord(0.1)).toBe("unlikely");
    expect(probabilityWord(0.05)).toBe("very unlikely");
    expect(probabilityWord(0)).toBe("exceptionally unlikely");
    expect(probabilityWord(-1)).toBe("exceptionally unlikely");
    expect(probabilityWordCapitalised(0.95)).toBe("Very likely");
  });
});
