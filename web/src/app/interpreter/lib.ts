// Pythia
// Copyright (c) 2025 Kevin Wyjad
// Licensed under the Pythia Non-Commercial Public License v1.0.
// See the LICENSE file in the project root for details.

// Pure helpers for the interpreter page (unit-tested in __tests__/lib.test.ts).

import type {
  InterpreterReasonCode,
  InterpreterVersionRow,
} from "../../lib/types";

// A run's month is the month the report is ABOUT, taken from the HS run id
// (hs_YYYYMMDDTHHMMSS) rather than when it was generated — the same rule
// interpreter/pdf.py::month_label uses, so a backfilled July report reads as
// July here and in its filename. Falls back to created_at.
const HS_RUN_MONTH = /^hs_(\d{4})(\d{2})\d{2}T/;
const MONTHS = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

export const runMonthLabel = (
  hsRunId?: string | null,
  createdAt?: string | null
): string => {
  const match = HS_RUN_MONTH.exec(hsRunId ?? "");
  let year: number | null = null;
  let monthIdx: number | null = null;
  if (match) {
    year = Number(match[1]);
    monthIdx = Number(match[2]) - 1;
  } else if (createdAt) {
    const parts = /^(\d{4})-(\d{2})/.exec(String(createdAt));
    if (parts) {
      year = Number(parts[1]);
      monthIdx = Number(parts[2]) - 1;
    }
  }
  if (year === null || monthIdx === null || monthIdx < 0 || monthIdx > 11) {
    return "Unknown month";
  }
  return `${MONTHS[monthIdx]} ${year}`;
};

/** "2026-08" as "August 2026", for a decision deadline. */
export const monthLabel = (ym?: string | null): string => {
  const parts = /^(\d{4})-(\d{2})$/.exec(String(ym ?? ""));
  if (!parts) return "no dated deadline";
  const monthIdx = Number(parts[2]) - 1;
  if (monthIdx < 0 || monthIdx > 11) return "no dated deadline";
  return `${MONTHS[monthIdx]} ${parts[1]}`;
};

export type InterpreterRunOption = {
  runKey: string;
  label: string;
  latest: InterpreterVersionRow;
  versions: InterpreterVersionRow[];
};

/** Group version rows into one option per run, newest run first.
 *
 * The API returns rows already ordered created_at DESC, version DESC, so the
 * FIRST row seen for a run is that run's newest version — which is what the
 * selector selects. Rows with no run key at all are grouped under "" rather
 * than dropped, so a report can never become unreachable through the picker.
 */
export const groupVersionsByRun = (
  rows: InterpreterVersionRow[]
): InterpreterRunOption[] => {
  const byRun = new Map<string, InterpreterRunOption>();
  for (const row of rows ?? []) {
    const runKey = row.run_id || row.scored_run_id || "";
    const existing = byRun.get(runKey);
    if (existing) {
      existing.versions.push(row);
      continue;
    }
    byRun.set(runKey, {
      runKey,
      label: runMonthLabel(row.hs_run_id, row.created_at),
      latest: row,
      versions: [row],
    });
  }
  return Array.from(byRun.values());
};

// Plain-word reason labels — mirrors interpreter/render.py's _REASON_LABELS.
export const REASON_LABELS: Record<InterpreterReasonCode, string> = {
  base_rate_deviation: "far from its base rate",
  large_impact_nominal: "large expected impact",
  large_impact_per_capita: "large expected impact per capita",
  rc_deviation_disagreement: "the system disagrees with itself here",
};

// Movement choropleth: a DIVERGING scale over the signed movement, in
// multiples of the size worth mobilising against. Mirrors
// interpreter/mapviz.py's SCALE_ABOVE / SCALE_BELOW / SCALE_BREAKS, so the
// printed map in the PDF and this one cannot disagree.
//
// The scale used to be sequential over an UNDIRECTED divergence, which shaded
// a country whose forecast had fallen exactly like one whose forecast had
// risen: Uganda appeared among the countries furthest from usual on the same
// page as text saying its ensemble had moved down.
export const MOVEMENT_BREAKS = [0.1, 0.4, 1.0, 2.0];

export const MOVEMENT_ABOVE = ["#F6D6C4", "#EFAF8C", "#DE7F53", "#B85527", "#8A3410"];
export const MOVEMENT_BELOW = ["#D6E3EE", "#A9C4DA", "#7398B8", "#456F92", "#274C68"];
export const MOVEMENT_NEUTRAL = "#F2F0EC";

export const movementColor = (value: number): string => {
  const v = Math.max(-3, Math.min(value, 3));
  const magnitude = Math.abs(v);
  if (magnitude < MOVEMENT_BREAKS[0]) return MOVEMENT_NEUTRAL;
  const ramp = v > 0 ? MOVEMENT_ABOVE : MOVEMENT_BELOW;
  for (let i = 0; i < MOVEMENT_BREAKS.length; i += 1) {
    if (magnitude < MOVEMENT_BREAKS[i]) return ramp[i];
  }
  return ramp[ramp.length - 1];
};

export const movementLegend = (): Array<{ label: string; color: string }> => [
  { label: "Far above its usual level", color: MOVEMENT_ABOVE[4] },
  { label: "Above its usual level", color: MOVEMENT_ABOVE[2] },
  { label: "Near its usual level", color: MOVEMENT_NEUTRAL },
  { label: "Below its usual level", color: MOVEMENT_BELOW[2] },
  { label: "Far below its usual level", color: MOVEMENT_BELOW[4] },
  { label: "Not forecast this month", color: "var(--risk-map-no-questions)" },
];

// Words, not a multiple: the reader needs the direction first and the size
// second, and "1.4x the action threshold" is not a phrase anyone thinks in.
export const movementLabel = (value: number): string => {
  const v = Math.max(-3, Math.min(value, 3));
  const magnitude = Math.abs(v);
  if (magnitude < MOVEMENT_BREAKS[0]) return "near its usual level";
  const direction = v > 0 ? "above" : "below";
  if (magnitude >= MOVEMENT_BREAKS[3]) return `far ${direction} its usual level`;
  if (magnitude >= MOVEMENT_BREAKS[2]) return `well ${direction} its usual level`;
  return `${direction} its usual level`;
};

// The report's four boxes. Order and labels mirror interpreter/selection.py.
export const CATEGORY_LABELS: Record<string, string> = {
  worsening: "Potentially worsening situations",
  stable_major: "Major impact but roughly stable",
};

export const FAMILY_LABELS: Record<string, string> = {
  climate: "Climate hazards",
  conflict: "Conflict",
  other: "Other hazards",
};

export const SECTION_ORDER: Array<{ category: string; family: string }> = [
  { category: "worsening", family: "climate" },
  { category: "worsening", family: "conflict" },
  { category: "stable_major", family: "climate" },
  { category: "stable_major", family: "conflict" },
];

export const sectionHeading = (category: string, family: string): string =>
  `${CATEGORY_LABELS[category] ?? category}: ${(
    FAMILY_LABELS[family] ?? family
  ).toLowerCase()}`;

// One entry's heading, in words. The API stamps the names on each entry from
// interpreter/names.py; the codes are the fallback, never the first choice.
export const entryHeading = (entry: {
  country_name?: string;
  iso3?: string;
  hazard_name?: string;
  hazard_code?: string;
  metric_name?: string;
  metric?: string;
}): string => {
  const country = entry.country_name || entry.iso3 || "";
  const hazard = (entry.hazard_name || entry.hazard_code || "").toLowerCase();
  const metric = entry.metric_name || entry.metric || "";
  return `${country}, ${hazard}: ${metric}`;
};

// Entries grouped into the four boxes, in report order, with anything the
// model failed to place kept in a trailing group rather than dropped.
export const groupAttention = <T extends { category?: string; hazard_family?: string; rank?: number }>(
  entries: T[]
): Array<{ key: string; heading: string; entries: T[] }> => {
  const out: Array<{ key: string; heading: string; entries: T[] }> = [];
  const placed = new Set<T>();
  const byRank = (a: T, b: T) => (a.rank ?? 99) - (b.rank ?? 99);
  for (const { category, family } of SECTION_ORDER) {
    const group = entries.filter(
      (e) => e.category === category && e.hazard_family === family
    );
    group.forEach((e) => placed.add(e));
    if (group.length) {
      out.push({
        key: `${category}-${family}`,
        heading: sectionHeading(category, family),
        entries: group.slice().sort(byRank),
      });
    }
  }
  const stragglers = entries.filter((e) => !placed.has(e));
  if (stragglers.length) {
    out.push({
      key: "other",
      heading: "Other situations of note",
      entries: stragglers.slice().sort(byRank),
    });
  }
  return out;
};

// The fixed probability lexicon — FIXED BY DESIGN (interpreter/lexicon.py);
// printed in the report appendix so the reader can check the writer.
export const LEXICON_TABLE: Array<{ word: string; band: string }> = [
  { word: "virtually certain", band: "≥ 99%" },
  { word: "very likely", band: "90–99%" },
  { word: "likely", band: "66–90%" },
  { word: "about as likely as not", band: "33–66%" },
  { word: "unlikely", band: "10–33%" },
  { word: "very unlikely", band: "1–10%" },
  { word: "exceptionally unlikely", band: "< 1%" },
];

export const countryAnchorId = (iso3: string): string =>
  `country-${(iso3 || "").toUpperCase()}`;

export const statusBanner = (
  status: string
): { tone: "ok" | "warn" | "error"; text: string } | null => {
  if (status === "ok") return null;
  if (status === "failed_validation") {
    return {
      tone: "warn",
      text:
        "This report FAILED automated validation (schema, referential, " +
        "numeric or prose checks) and is shown for inspection only — treat " +
        "its statements with caution.",
    };
  }
  if (status === "failed_generation") {
    return {
      tone: "error",
      text:
        "Report generation failed for this cycle — no readable content was " +
        "produced.",
    };
  }
  return { tone: "warn", text: `Unexpected report status: ${status}` };
};

// The version number inside a published PDF's filename, e.g.
// "report__2026-08__v10.pdf" -> 10. The release and the API's database are
// two different stores that catch up at different speeds, and the page has
// no other way to tell that the Download PDF button is offering something
// newer than anything it can show on screen.
export const pdfVersionFromAsset = (asset?: string | null): number | null => {
  const match = /__v(\d+)\.pdf$/i.exec(String(asset ?? ""));
  if (!match) return null;
  const n = Number(match[1]);
  return Number.isFinite(n) ? n : null;
};

// The newest version the API actually served, across every run.
export const newestServedVersion = (
  rows: Array<{ version?: number | null }>
): number | null => {
  const versions = (rows ?? [])
    .map((r) => (typeof r.version === "number" ? r.version : null))
    .filter((v): v is number => v != null);
  return versions.length ? Math.max(...versions) : null;
};

// ---------------------------------------------------------------------------
// Dates shared by the home page, the country page and the report.
// ---------------------------------------------------------------------------

/** Months since year 0 for "YYYY-MM"; null when the value is not a month. */
export const ymIndex = (ym?: string | null): number | null => {
  const parts = /^(\d{4})-(\d{2})/.exec(String(ym ?? ""));
  if (!parts) return null;
  const month = Number(parts[2]);
  if (month < 1 || month > 12) return null;
  return Number(parts[1]) * 12 + (month - 1);
};

export const ymFromIndex = (idx: number): string =>
  `${String(Math.floor(idx / 12)).padStart(4, "0")}-${String((idx % 12) + 1).padStart(2, "0")}`;

export const addMonths = (ym: string | null | undefined, n: number): string | null => {
  const idx = ymIndex(ym);
  return idx == null ? null : ymFromIndex(idx + n);
};

/** "2027-01" -> "Jan" (for a timeline cell). */
export const shortMonth = (ym?: string | null): string => {
  const idx = ymIndex(ym);
  return idx == null ? "" : MONTHS[idx % 12].slice(0, 3);
};

const FC_RUN = /^fc_(\d{9,11})$/;

/**
 * The date the forecast was made, as YYYY-MM-DD: the forecaster run's own
 * minting time (fc_<epoch>), else the HS run's date (hs_YYYYMMDDT...), else
 * null. Never today's date.
 */
export const forecastRunDate = (
  runId?: string | null,
  hsRunId?: string | null
): string | null => {
  const fc = FC_RUN.exec(String(runId ?? ""));
  if (fc) {
    const d = new Date(Number(fc[1]) * 1000);
    if (!Number.isNaN(d.getTime())) return d.toISOString().slice(0, 10);
  }
  const hs = /^hs_(\d{4})(\d{2})(\d{2})T/.exec(String(hsRunId ?? ""));
  if (hs) return `${hs[1]}-${hs[2]}-${hs[3]}`;
  return null;
};

/** "2026-12-13" -> "13 December 2026". */
export const longDate = (iso?: string | null): string | null => {
  const parts = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(iso ?? ""));
  if (!parts) return null;
  const m = Number(parts[2]) - 1;
  if (m < 0 || m > 11) return null;
  return `${Number(parts[3])} ${MONTHS[m]} ${parts[1]}`;
};

/**
 * The forecast window, from the questions' own epoch (the YYYY-MM suffix of a
 * question id is the window's first month), else the month after the run.
 * Six months, first and last inclusive.
 */
export const forecastWindow = (
  questionIds: string[],
  runDate?: string | null
): { first: string; last: string } | null => {
  for (const qid of questionIds ?? []) {
    const match = /_(\d{4}-\d{2})$/.exec(String(qid));
    if (match && ymIndex(match[1]) != null) {
      return { first: match[1], last: addMonths(match[1], 5) as string };
    }
  }
  const first = runDate ? addMonths(runDate.slice(0, 7), 1) : null;
  return first ? { first, last: addMonths(first, 5) as string } : null;
};

export type DecisionTiming = {
  peakMonth: string | null;
  deadlineMonth: string | null;
  leadMonths: number | null;
  /** The deadline is on or before the month the report was issued. */
  overdue: boolean;
};

/**
 * The decision-point rule, in one place (interpreter/decisions.py's
 * OVERDUE_LABEL): the deadline is the peak month less the hazard's lead time,
 * and a deadline on or before the month the report was issued has passed, so
 * the decision is "now". The home page, the country page and the report all
 * call this, so the three cannot disagree.
 */
export const decisionTiming = (
  deadlineMonth?: string | null,
  leadTimeMonths?: number | null,
  issuedMonth?: string | null
): DecisionTiming => {
  const deadlineIdx = ymIndex(deadlineMonth);
  const lead =
    typeof leadTimeMonths === "number" && Number.isFinite(leadTimeMonths)
      ? leadTimeMonths
      : null;
  const issuedIdx = ymIndex(issuedMonth);
  return {
    deadlineMonth: deadlineIdx == null ? null : ymFromIndex(deadlineIdx),
    peakMonth: deadlineIdx != null && lead != null ? ymFromIndex(deadlineIdx + lead) : null,
    leadMonths: lead,
    overdue: deadlineIdx != null && issuedIdx != null && deadlineIdx <= issuedIdx,
  };
};

/** The decision box's label: "Decision point: March 2027", "Decision point:
 *  this month" when the deadline is the issue month, and "Decision point:
 *  overdue since October 2026" when it has gone by (Dec 2026 review: "now"
 *  beside a month that had passed hid how late it was). */
export const decisionLabel = (t: DecisionTiming, issuedMonth?: string | null): string | null => {
  if (t.overdue) {
    const d = ymIndex(t.deadlineMonth);
    const i = ymIndex(issuedMonth);
    if (d != null && i != null && d < i) {
      return `Decision point: overdue since ${monthLabel(t.deadlineMonth)}`;
    }
    if (d != null && i != null && d === i) return "Decision point: this month";
    return "Decision point: now";
  }
  if (!t.deadlineMonth) return null;
  return `Decision point: ${monthLabel(t.deadlineMonth)}`;
};

/** The line explaining the date, or null when it cannot be stated. */
export const decisionExplanation = (t: DecisionTiming, hazardWord: string): string | null => {
  if (!t.peakMonth || t.leadMonths == null) return null;
  const peak = monthLabel(t.peakMonth);
  const months = `${t.leadMonths} month${t.leadMonths === 1 ? "" : "s"}`;
  if (t.overdue) {
    return `Peak expected ${peak}. With ${months} needed to prepare, preparation should already be under way.`;
  }
  const hazard = hazardWord.charAt(0).toUpperCase() + hazardWord.slice(1);
  return `Peak expected ${peak}. ${hazard} responses need about ${months} to prepare, so ${monthLabel(t.deadlineMonth)} is the last month to decide.`;
};

/**
 * Stored reports written before template v6 say "the planning figure has
 * risen, by 12.7 million more people". That figure is measured against the
 * country's usual level, not against the last forecast, and "has risen" reads
 * as a change since last month (All forecasts then showed "No change"). This
 * rewrites the stock phrases into the v6 wording so the country page, the
 * home page and the report say the same thing whichever template wrote them.
 */
export const againstUsualLevel = (text?: string | null): string => {
  let s = String(text ?? "");
  if (!s) return s;
  s = s.replace(
    /\b([Tt])he (planning|contingency) figure has (?:risen|gone up|increased),? by ([^;:]*?\bmore (?:people|deaths))(?: than usual)?/g,
    (_m, t, which, amount) => `${t}he ${which} figure is ${amount} than usual`
  );
  s = s.replace(
    /\bboth the planning figure and the contingency figure have risen\b/gi,
    "both the planning figure and the contingency figure are well above the country's usual level"
  );
  s = s.replace(
    /\b([Tt])he contingency figure has risen while the planning figure has barely moved\b/g,
    (_m, t) => `${t}he contingency figure is well above the country's usual level while the planning figure is close to it`
  );
  s = s.replace(
    /\b([Tt])he (planning|contingency) figure has risen\b/g,
    (_m, t, which) => `${t}he ${which} figure is well above the country's usual level`
  );
  s = s.replace(
    /\b([Tt])he (planning|contingency) figure has barely moved\b/g,
    (_m, t, which) => `${t}he ${which} figure is close to the country's usual level`
  );
  s = s.replace(
    /\bplanning figures have risen\b/g,
    "planning figures sit above the usual level"
  );
  return s;
};

/** Up to `n` sentences of a paragraph (a sentence ends ". " / "! " / "? "). */
export const firstSentences = (text?: string | null, n = 2): string => {
  const s = String(text ?? "").trim();
  if (!s) return "";
  // A sentence ends at . ! or ? followed by whitespace (or the end), so a
  // decimal point ("6.5 million") never splits one.
  const out: string[] = [];
  let start = 0;
  for (let i = 0; i < s.length && out.length < n; i += 1) {
    if (".!?".includes(s[i]) && (i + 1 === s.length || /\s/.test(s[i + 1]))) {
      out.push(s.slice(start, i + 1).trim());
      start = i + 1;
    }
  }
  if (out.length < n && start < s.length) out.push(s.slice(start).trim());
  return out.join(" ");
};
