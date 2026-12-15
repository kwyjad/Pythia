// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Small pure formatters for the home and country pages (unit-tested).

import { monthLabel } from "../interpreter/lib";

/** "2027-01".."2027-06" -> "January – June 2027"; across a year boundary both years. */
export function windowLabel(first?: string | null, last?: string | null): string | null {
  if (!first || !last) return null;
  const a = monthLabel(first);
  const b = monthLabel(last);
  if (a === "no dated deadline" || b === "no dated deadline") return null;
  const [aMonth, aYear] = a.split(" ");
  const [, bYear] = b.split(" ");
  return aYear === bYear ? `${aMonth} – ${b}` : `${a} – ${b}`;
}

/** 2.43 -> "2.4×", 13.6 -> "14×"; null for anything not a positive number. */
export function ratioLabel(ratio?: number | null): string | null {
  if (typeof ratio !== "number" || !Number.isFinite(ratio) || ratio <= 0) return null;
  return ratio >= 10 ? `${Math.round(ratio)}×` : `${ratio.toFixed(1)}×`;
}

export function withTest(href: string, includeTest: boolean): string {
  if (!includeTest) return href;
  return `${href}${href.includes("?") ? "&" : "?"}include_test=true`;
}

/** A figure rounded to three significant figures, with its unit ("12,300 people"). */
export function figureLabel(value?: number | null, metric?: string | null): string | null {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return null;
  const m = String(metric ?? "").toUpperCase();
  if (m === "EVENT_OCCURRENCE") return null;
  const unit = m === "FATALITIES" ? "deaths" : "people";
  if (value === 0) return `0 ${unit}`;
  const digits = Math.max(0, Math.floor(Math.log10(value)) + 1 - 3);
  const rounded = Math.round(value / 10 ** digits) * 10 ** digits;
  return `${rounded.toLocaleString("en-GB")} ${unit}`;
}

export const DIRECTION_WORDS: Record<string, string> = {
  worsen: "forecast to worsen",
  level: "forecast to stay level",
  ease: "forecast to ease",
};
