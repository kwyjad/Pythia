// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The All forecasts page's filter state: read from and written to the URL so
// a view can be shared, applied to the rows, and sorted. Pure and unit-tested.

import { forecastRunDate } from "../interpreter/lib";
import { plainTitle } from "../../lib/plain_titles";
import type { ForecastOverviewRow } from "../../lib/types";

export const HAZARD_OPTIONS = [
  { value: "all", label: "All" },
  { value: "DR", label: "Drought and hunger" },
  { value: "FL", label: "Floods" },
  { value: "TC", label: "Tropical cyclones" },
  { value: "ACE", label: "Armed conflict" },
] as const;

export const SORT_OPTIONS = [
  // The default is the report's own ordering: how many more people (or
  // deaths) than usual. Sorting by the multiple put Ecuador floods (52 times
  // a usual level of 7,560 people) at the top (Dec 2026 review).
  { value: "excess", label: "Most above usual, in people" },
  { value: "above_usual", label: "Furthest above usual, as a multiple" },
  { value: "expected", label: "Largest expected figure" },
  { value: "change", label: "Biggest change since last run" },
  { value: "country", label: "Country A–Z" },
] as const;

export const MEASURES = [
  { value: "hunger", label: "People in crisis-level hunger" },
  { value: "floods_storms", label: "People affected by floods and storms" },
  { value: "conflict_deaths", label: "Conflict deaths" },
  { value: "displacement", label: "Conflict displacement" },
  { value: "alert", label: "Chance of a disaster alert" },
] as const;

export const SCALES = [
  { value: "usual", label: "vs usual level" },
  { value: "number", label: "Number of people" },
  { value: "per1000", label: "Per 1,000 people" },
] as const;

/** The "How it did" verdict in words. */
export const VERDICT_WORDS: Record<string, string> = {
  better: "Better",
  close: "Close",
  worse: "Worse",
};

export type HazardValue = (typeof HAZARD_OPTIONS)[number]["value"];
export type SortValue = (typeof SORT_OPTIONS)[number]["value"];
export type MeasureValue = (typeof MEASURES)[number]["value"];
export type ScaleValue = (typeof SCALES)[number]["value"];
export type TrackValue = "both" | "1" | "2";

export type Filters = {
  q: string;
  hazard: HazardValue;
  track: TrackValue;
  sort: SortValue;
  flagged: boolean;
  country: string;
  measure: MeasureValue;
  scale: ScaleValue;
  // "More filters"
  metric: string;
  status: string;
  windowFrom: string;
  windowTo: string;
  madeFrom: string;
  madeTo: string;
  expectedMin: string;
  expectedMax: string;
};

export const DEFAULT_FILTERS: Filters = {
  q: "",
  hazard: "all",
  track: "both",
  sort: "excess",
  flagged: false,
  country: "",
  measure: "hunger",
  scale: "usual",
  metric: "",
  status: "",
  windowFrom: "",
  windowTo: "",
  madeFrom: "",
  madeTo: "",
  expectedMin: "",
  expectedMax: "",
};

// URL parameter for each filter.
const PARAM: Record<keyof Filters, string> = {
  q: "q",
  hazard: "hazard",
  track: "track",
  sort: "sort",
  flagged: "flagged",
  country: "country",
  measure: "measure",
  scale: "scale",
  metric: "metric",
  status: "status",
  windowFrom: "window_from",
  windowTo: "window_to",
  madeFrom: "made_from",
  madeTo: "made_to",
  expectedMin: "expected_min",
  expectedMax: "expected_max",
};

type ParamSource = URLSearchParams | Record<string, string | string[] | undefined>;

function read(source: ParamSource, key: string): string {
  if (source instanceof URLSearchParams) return source.get(key) ?? "";
  const v = source[key];
  return Array.isArray(v) ? v[0] ?? "" : v ?? "";
}

function oneOf<T extends string>(value: string, options: readonly { value: T }[], fallback: T): T {
  return (options.find((o) => o.value === value)?.value ?? fallback) as T;
}

const YM = /^\d{4}-\d{2}$/;

/** Filters from the URL; anything unknown or malformed falls back to the default. */
export function parseFilters(source: ParamSource): Filters {
  const ym = (key: keyof Filters) => {
    const v = read(source, PARAM[key]);
    return YM.test(v) ? v : "";
  };
  const num = (key: keyof Filters) => {
    const v = read(source, PARAM[key]);
    return v !== "" && Number.isFinite(Number(v)) ? v : "";
  };
  const track = read(source, PARAM.track);
  const country = read(source, PARAM.country).toUpperCase();
  return {
    q: read(source, PARAM.q).slice(0, 100),
    hazard: oneOf(read(source, PARAM.hazard), HAZARD_OPTIONS, "all"),
    track: track === "1" || track === "2" ? track : "both",
    sort: oneOf(read(source, PARAM.sort), SORT_OPTIONS, "excess"),
    flagged: read(source, PARAM.flagged) === "1",
    country: /^[A-Z]{3}$/.test(country) ? country : "",
    measure: oneOf(read(source, PARAM.measure), MEASURES, "hunger"),
    scale: oneOf(read(source, PARAM.scale), SCALES, "usual"),
    metric: read(source, PARAM.metric).toUpperCase().replace(/[^A-Z0-9_]/g, ""),
    status: read(source, PARAM.status).replace(/[^a-z_]/gi, ""),
    windowFrom: ym("windowFrom"),
    windowTo: ym("windowTo"),
    madeFrom: ym("madeFrom"),
    madeTo: ym("madeTo"),
    expectedMin: num("expectedMin"),
    expectedMax: num("expectedMax"),
  };
}

/** The query string for a run and its filters; defaults are left out. */
export function filtersToQuery(run: string | null, filters: Filters, includeTest = false): string {
  const params = new URLSearchParams();
  if (run && run !== "latest") params.set("run", run);
  (Object.keys(PARAM) as Array<keyof Filters>).forEach((key) => {
    const value = filters[key];
    if (value === DEFAULT_FILTERS[key]) return;
    params.set(PARAM[key], typeof value === "boolean" ? (value ? "1" : "0") : String(value));
  });
  if (includeTest) params.set("include_test", "true");
  const text = params.toString();
  return text ? `?${text}` : "";
}

export function countAdvanced(filters: Filters): number {
  return (["metric", "status", "windowFrom", "windowTo", "madeFrom", "madeTo", "expectedMin", "expectedMax"] as const)
    .filter((k) => filters[k] !== "").length;
}

const contains = (hay: string | null | undefined, needle: string) =>
  String(hay ?? "").toLowerCase().includes(needle);

/** The rows the table shows. */
export function applyFilters(rows: ForecastOverviewRow[], f: Filters): ForecastOverviewRow[] {
  const needle = f.q.trim().toLowerCase();
  const min = f.expectedMin !== "" ? Number(f.expectedMin) : null;
  const max = f.expectedMax !== "" ? Number(f.expectedMax) : null;
  return rows.filter((row) => {
    if (f.country && row.iso3 !== f.country) return false;
    if (f.hazard !== "all" && String(row.hazard_code).toUpperCase() !== f.hazard) return false;
    if (f.track !== "both" && String(row.track ?? "") !== f.track) return false;
    if (f.flagged && !row.flagged) return false;
    if (f.metric && String(row.metric).toUpperCase() !== f.metric) return false;
    if (f.status && String(row.status ?? "") !== f.status) return false;
    const win = row.window_start ?? "";
    if (f.windowFrom && (!win || win < f.windowFrom)) return false;
    if (f.windowTo && (!win || win > f.windowTo)) return false;
    if (f.madeFrom || f.madeTo) {
      const made = (forecastRunDate(row.run_id, row.hs_run_id) ?? "").slice(0, 7);
      if (!made) return false;
      if (f.madeFrom && made < f.madeFrom) return false;
      if (f.madeTo && made > f.madeTo) return false;
    }
    if (min != null || max != null) {
      const v = row.is_binary ? null : row.expected_peak;
      if (v == null) return false;
      if (min != null && v < min) return false;
      if (max != null && v > max) return false;
    }
    if (needle) {
      const title = plainTitle(row.hazard_code, row.metric);
      if (
        !contains(row.country_name, needle) &&
        !contains(row.iso3, needle) &&
        !contains(title, needle) &&
        !contains(row.wording, needle) &&
        !contains(row.question_id, needle)
      )
        return false;
    }
    return true;
  });
}

const desc = (a: number | null | undefined, b: number | null | undefined) => {
  const av = a == null || !Number.isFinite(a) ? null : a;
  const bv = b == null || !Number.isFinite(b) ? null : b;
  if (av == null && bv == null) return 0;
  if (av == null) return 1;
  if (bv == null) return -1;
  return bv - av;
};

const byCountry = (a: ForecastOverviewRow, b: ForecastOverviewRow) =>
  String(a.country_name ?? a.iso3).localeCompare(String(b.country_name ?? b.iso3)) ||
  plainTitle(a.hazard_code, a.metric).localeCompare(plainTitle(b.hazard_code, b.metric));

export function sortRows(rows: ForecastOverviewRow[], sort: SortValue): ForecastOverviewRow[] {
  const out = [...rows];
  out.sort((a, b) => {
    let c = 0;
    if (sort === "excess") {
      // Range forecasts by expected excess; yes/no questions after them.
      if (a.is_binary !== b.is_binary) return a.is_binary ? 1 : -1;
      c = desc(a.expected_excess, b.expected_excess);
    } else if (sort === "above_usual") c = desc(a.usual_level_ratio, b.usual_level_ratio);
    else if (sort === "expected") {
      // Range forecasts first (people and deaths), then yes/no chances.
      if (a.is_binary !== b.is_binary) return a.is_binary ? 1 : -1;
      c = desc(a.expected_peak, b.expected_peak);
    } else if (sort === "change")
      c = desc(
        a.change_p50 == null ? null : Math.abs(a.change_p50),
        b.change_p50 == null ? null : Math.abs(b.change_p50)
      );
    return c || byCountry(a, b);
  });
  return out;
}

/** Which rows a map measure reads. */
export function rowsForMeasure(rows: ForecastOverviewRow[], measure: MeasureValue): ForecastOverviewRow[] {
  return rows.filter((r) => {
    const hz = String(r.hazard_code).toUpperCase();
    const m = String(r.metric).toUpperCase();
    if (measure === "hunger") return hz === "DR" && m === "PHASE3PLUS_IN_NEED";
    if (measure === "floods_storms") return (hz === "FL" || hz === "TC") && m === "PA";
    if (measure === "conflict_deaths") return hz === "ACE" && m === "FATALITIES";
    if (measure === "displacement") return hz === "ACE" && m === "PA";
    return m === "EVENT_OCCURRENCE";
  });
}

/**
 * One value per country for the map. Where a country has several rows for a
 * measure (floods and cyclones, or several alert hazards), the larger value
 * stands: the figures are peaks in different months and are never added.
 */
export function mapValues(
  rows: ForecastOverviewRow[],
  measure: MeasureValue,
  scale: ScaleValue
): Record<string, number> {
  const out: Record<string, number> = {};
  rowsForMeasure(rows, measure).forEach((r) => {
    let v: number | null | undefined;
    if (measure === "alert") v = r.expected_peak;
    else if (scale === "usual") v = r.usual_level_ratio;
    else if (scale === "per1000") v = r.per_1000;
    else v = r.expected_peak;
    if (v == null || !Number.isFinite(v)) return;
    if (out[r.iso3] == null || v > out[r.iso3]) out[r.iso3] = v;
  });
  return out;
}
