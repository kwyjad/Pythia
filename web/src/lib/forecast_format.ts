// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Pure formatters for forecast figures, bands and the answer sentence on the
// All forecasts and single forecast pages. Unit-tested; no figure is ever
// invented here, only read and worded.

import { probabilityWordCapitalised } from "./probability_words";

const SUFFIX_VALUE: Record<string, number> = { "": 1, k: 1e3, K: 1e3, M: 1e6, m: 1e6 };

function threeSig(value: number): number {
  if (value === 0) return 0;
  const digits = Math.floor(Math.log10(Math.abs(value))) + 1 - 3;
  return Math.round(value / 10 ** digits) * 10 ** digits;
}

/**
 * A figure for a table cell: 19425000 -> "19.4 M", 12345 -> "12.3 k",
 * 450 -> "450". With `long`, "19.4 million" / "12,300" / "450".
 */
export function compactFigure(value?: number | null, long = false): string | null {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  const sign = value < 0 ? "-" : "";
  const v = threeSig(Math.abs(value));
  if (v >= 1e6) {
    const n = v / 1e6;
    const text = n >= 100 ? n.toFixed(0) : n >= 10 ? n.toFixed(1) : n.toFixed(2);
    const trimmed = text.replace(/\.0+$/, "").replace(/(\.\d*[1-9])0+$/, "$1");
    return `${sign}${trimmed}${long ? " million" : " M"}`;
  }
  if (v >= 1e3 && !long) {
    const n = v / 1e3;
    const text = n >= 100 ? n.toFixed(0) : n >= 10 ? n.toFixed(1) : n.toFixed(2);
    const trimmed = text.replace(/\.0+$/, "").replace(/(\.\d*[1-9])0+$/, "$1");
    return `${sign}${trimmed} k`;
  }
  return `${sign}${Math.round(v).toLocaleString("en-GB")}`;
}

/** A probability as a whole percent, "<1%" below one. */
export function percentLabel(p?: number | null): string | null {
  if (typeof p !== "number" || !Number.isFinite(p)) return null;
  const pct = p * 100;
  if (pct > 0 && pct < 1) return "<1%";
  if (pct < 100 && pct > 99) return ">99%";
  return `${Math.round(pct)}%`;
}

type Bound = { value: number; short: string; long: string };

function parseBound(token: string): Bound | null {
  const match = /^(\d+(?:\.\d+)?)([kKmM]?)$/.exec(token.trim());
  if (!match) return null;
  const value = Number(match[1]) * (SUFFIX_VALUE[match[2]] ?? 1);
  const suffix = match[2] ? ` ${match[2].toUpperCase() === "K" ? "k" : "M"}` : "";
  const short = `${Number(match[1]).toLocaleString("en-GB")}${suffix}`;
  const long =
    value >= 1e6 && value % 1e6 === 0
      ? `${(value / 1e6).toLocaleString("en-GB")} million`
      : value.toLocaleString("en-GB");
  return { value, short, long };
}

function splitLabel(label: string): { lo: Bound | null; hi: Bound | null; kind: "zero" | "range" | "top" | "other" } {
  const text = String(label ?? "").trim();
  if (text === "0") return { lo: null, hi: null, kind: "zero" };
  const top = /^>=\s*(.+)$/.exec(text);
  if (top) return { lo: parseBound(top[1]), hi: null, kind: "top" };
  const range = /^(.+?)-<\s*(.+)$/.exec(text);
  if (range) return { lo: parseBound(range[1]), hi: parseBound(range[2]), kind: "range" };
  return { lo: null, hi: null, kind: "other" };
}

/** A band for a bar label: "1M-<5M" -> "1 M – 5 M", ">=15M" -> "15 M or more". */
export function bandLabelShort(label: string): string {
  const parts = splitLabel(label);
  if (parts.kind === "zero") return "None";
  if (parts.kind === "top" && parts.lo) return `${parts.lo.short} or more`;
  if (parts.kind === "range" && parts.lo && parts.hi) return `${parts.lo.short} – ${parts.hi.short}`;
  return label;
}

/**
 * A band in a sentence: ">=15M" -> "15 million or more", "1M-<5M" ->
 * "1 million to 5 million"; a death count carries its unit ("100 to 500
 * deaths"), and the zero band reads "none" / "no deaths".
 */
export function bandLabelLong(label: string, metric?: string | null): string {
  const deaths = String(metric ?? "").toUpperCase() === "FATALITIES";
  const parts = splitLabel(label);
  if (parts.kind === "zero") return deaths ? "no deaths" : "none";
  let text = label;
  if (parts.kind === "top" && parts.lo) text = `${parts.lo.long} or more`;
  if (parts.kind === "range" && parts.lo && parts.hi) text = `${parts.lo.long} to ${parts.hi.long}`;
  return deaths ? `${text} deaths` : text;
}

/** Index of the largest value; the earliest on ties. */
export function argMax(values: number[]): number {
  let best = -1;
  let bestValue = -Infinity;
  values.forEach((v, i) => {
    if (v > bestValue + 1e-12) {
      best = i;
      bestValue = v;
    }
  });
  return best;
}

export type AnswerInput = {
  metric: string;
  labels: string[];
  /** One probability vector per window month, month 1 first. */
  months: number[][];
  /** 0-based index of the peak month in `months`. */
  peakIndex: number;
  /** "January 2027". */
  peakMonthLabel: string;
};

export type Answer = {
  headline: string;
  /** "95% chance in that band." (range) or null (yes/no). */
  chanceLine: string | null;
  bandIndex: number | null;
  probability: number;
};

/**
 * Fred's answer in words. A range question names the band holding most
 * probability in the peak month, worded from the lexicon: "Very likely 15
 * million or more each month" ("each month" only when that band leads every
 * month, else "in {peak month}"). A yes/no question: "Likely (72%) that an
 * alert is raised in January 2027".
 */
export function answerSummary(input: AnswerInput): Answer | null {
  const { metric, labels, months, peakIndex, peakMonthLabel } = input;
  const peak = months[peakIndex];
  if (!peak || !peak.length) return null;
  if (String(metric).toUpperCase() === "EVENT_OCCURRENCE") {
    const p = peak[0] ?? 0;
    return {
      headline: `${probabilityWordCapitalised(p)} (${percentLabel(p)}) that an alert is raised in ${peakMonthLabel}`,
      chanceLine: null,
      bandIndex: null,
      probability: p,
    };
  }
  const band = argMax(peak);
  if (band < 0 || !labels[band]) return null;
  const p = peak[band];
  const sameEveryMonth = months.every((m) => m.length && argMax(m) === band);
  const when = sameEveryMonth && months.length > 1 ? "each month" : `in ${peakMonthLabel}`;
  return {
    headline: `${probabilityWordCapitalised(p)} ${bandLabelLong(labels[band], metric)} ${when}`,
    chanceLine: `${percentLabel(p)} chance in that band.`,
    bandIndex: band,
    probability: p,
  };
}

/** Expected value of a probability vector over bucket centroids. */
export function expectedValue(probs: number[], centroids: number[]): number {
  return probs.reduce((sum, p, i) => sum + p * (centroids[i] ?? 0), 0);
}
