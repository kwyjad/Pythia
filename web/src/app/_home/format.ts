// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Small pure formatters for the home and country pages (unit-tested).

import { monthLabel } from "../interpreter/lib";
import { plainTitle } from "../../lib/plain_titles";
import type { ActionSize, EntryChangeRow, EntryChanges, HazardHighlight } from "../../lib/types";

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

/** "A", "A and B", "A, B and C". */
export function joinWords(items: string[]): string {
  if (items.length <= 1) return items[0] ?? "";
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** "people in crisis-level hunger in Chad and South Sudan; conflict deaths in Yemen" */
function describeRows(rows: EntryChangeRow[]): string {
  const groups = new Map<string, string[]>();
  rows.forEach((r) => {
    const title = plainTitle(r.hazard_code, r.metric);
    const what = title.charAt(0).toLowerCase() + title.slice(1);
    const list = groups.get(what) ?? [];
    list.push(r.country_name || r.iso3);
    groups.set(what, list);
  });
  return Array.from(groups.entries())
    .map(([what, countries]) => `${what} in ${joinWords(countries)}`)
    .join("; ");
}

/**
 * The "How the forecast changed" lines, generated from the list's own
 * entries against the previous report's (Dec 2026 review: the model's prose
 * there described the whole run, naming flood alerts the list did not show).
 */
export function entryChangeLines(changes?: EntryChanges | null): string[] {
  if (!changes) return [];
  const lines: string[] = [];
  if (changes.entered.length) lines.push(`New on this list: ${describeRows(changes.entered)}.`);
  if (changes.stayed.length) lines.push(`Still on it: ${describeRows(changes.stayed)}.`);
  if (changes.left.length) lines.push(`No longer on it: ${describeRows(changes.left)}.`);
  return lines;
}

/** "Fred's forecast for January – June 2027" (the home page H1). */
export function homeTitle(first?: string | null, last?: string | null): string {
  const w = windowLabel(first, last);
  return `Fred's forecast for ${w ?? "the coming six months"}`;
}

const plural = (n: number, one: string, many: string) => (n === 1 ? one : many);

/**
 * The home page's one plain sentence, computed from the data:
 * "This month Fred looked at 120 countries and made 132 forecasts for 87 of
 * them. 5 need attention." A part whose figure is missing is left out.
 */
export function homeIntroSentence({
  scanned,
  forecasts,
  countries,
  needAttention,
}: {
  scanned: number | null | undefined;
  forecasts: number | null | undefined;
  countries: number | null | undefined;
  needAttention: number | null | undefined;
}): string | null {
  const fmt = (n: number) => n.toLocaleString("en-GB");
  let first: string | null = null;
  if (forecasts && countries) {
    const made = `made ${fmt(forecasts)} ${plural(forecasts, "forecast", "forecasts")}`;
    first =
      scanned && scanned >= countries
        ? `This month Fred looked at ${fmt(scanned)} countries and ${made} for ${fmt(countries)} of them.`
        : `This month Fred ${made} for ${fmt(countries)} ${plural(countries, "country", "countries")}.`;
  } else if (scanned) {
    first = `This month Fred looked at ${fmt(scanned)} countries.`;
  }
  if (!first) return null;
  if (needAttention == null) return first;
  const second =
    needAttention === 0
      ? "None needs attention."
      : `${fmt(needAttention)} ${plural(needAttention, "needs", "need")} attention.`;
  return `${first} ${second}`;
}

/** One action size in words: "50,000 people or 1% of the population,
 * whichever is lower". Read from the API (interpreter.packs.action_sizes), so
 * the report panel and this page state the same sizes. */
export function actionSizeWords(size: ActionSize): string {
  const n = Math.round(size.absolute).toLocaleString("en-GB");
  const base = `${n} ${size.unit}`;
  const share = size.population_share;
  if (typeof share === "number" && share > 0) {
    const pct = share * 100;
    const pctText = Number.isInteger(pct) ? `${pct}` : pct.toFixed(1);
    return `${base} or ${pctText}% of the population, whichever is lower`;
  }
  return base;
}

const ACTION_SIZE_LABELS: Record<string, string> = {
  PA: "People affected or displaced",
  PHASE3PLUS_IN_NEED: "Crisis-level hunger",
  FATALITIES: "Conflict deaths",
};

/** The tooltip lines for the ranking note, one per kind of measure. */
export function actionSizeLines(sizes: ActionSize[] | null | undefined): string[] {
  return (sizes ?? []).map(
    (s) => `${ACTION_SIZE_LABELS[s.metric] ?? s.label ?? s.metric}: ${actionSizeWords(s)}`
  );
}

/** The plain-words name of each highlight slot. */
export const HIGHLIGHT_SLOT_LABELS: Record<string, string> = {
  hunger: "Hunger",
  conflict: "Conflict",
  flood: "Floods",
  storm: "Storms",
  drought: "Drought",
};

/** The gate a highlight passed, in plain words. */
export function highlightGateLabel(h: HazardHighlight): string {
  if (h.status === "no_forecast") return `No ${(HIGHLIGHT_SLOT_LABELS[h.slot] ?? h.slot).toLowerCase()} forecast this month`;
  switch (h.gate) {
    case "larger than usual":
      return "Forecast to get worse";
    case "heavy burden":
      return "Forecast to stay high";
    case "unusual, small scale":
      return "Unusual but small";
    default:
      return "Nothing cleared Fred's attention tests this month";
  }
}
