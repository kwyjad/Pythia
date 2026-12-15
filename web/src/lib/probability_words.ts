// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The probability lexicon, ported from interpreter/lexicon.py so the site and
// the monthly report call the same chance by the same word. A probability p
// takes the FIRST band (highest first) with lo <= p < hi; the boundaries
// belong to the band above them. A test reads lexicon.py and pins these
// values to it; change the Python first.

export type ProbabilityBand = { word: string; lo: number; hi: number };

export const PROBABILITY_BANDS: readonly ProbabilityBand[] = [
  { word: "virtually certain", lo: 0.99, hi: 1.0000001 },
  { word: "very likely", lo: 0.9, hi: 0.99 },
  { word: "likely", lo: 0.66, hi: 0.9 },
  { word: "about as likely as not", lo: 0.33, hi: 0.66 },
  { word: "unlikely", lo: 0.1, hi: 0.33 },
  { word: "very unlikely", lo: 0.01, hi: 0.1 },
  { word: "exceptionally unlikely", lo: 0.0, hi: 0.01 },
];

/** The lexicon word for a probability in [0, 1] ("very likely"). */
export function probabilityWord(p: number): string {
  const v = Math.max(0, Math.min(Number.isFinite(p) ? p : 0, 1));
  for (const band of PROBABILITY_BANDS) {
    if (band.lo <= v && v < band.hi) return band.word;
  }
  return PROBABILITY_BANDS[PROBABILITY_BANDS.length - 1].word;
}

/** The word with a capital first letter, for the start of a sentence. */
export function probabilityWordCapitalised(p: number): string {
  const w = probabilityWord(p);
  return w.charAt(0).toUpperCase() + w.slice(1);
}
