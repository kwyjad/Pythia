// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Pure helpers for the single forecast page: the published forecast as month
// vectors, its peak month, and the plain words for the steps that made it.

import { addMonths, monthLabel, ymIndex } from "../../interpreter/lib";
import { argMax, expectedValue } from "../../../lib/forecast_format";
import { dashboardModel } from "../../../lib/track_record";
import type { QuestionBundleResponse } from "../../../lib/types";

type Row = Record<string, unknown>;

const num = (v: unknown): number | null => {
  const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : NaN;
  return Number.isFinite(n) ? n : null;
};

export type PublishedForecast = {
  model: string | null;
  labels: string[];
  centroids: number[];
  isBinary: boolean;
  /** One vector per window month (month 1 first). Yes/no: [P(alert)]. */
  months: number[][];
};


/**
 * The forecast the dashboard shows (the API's primary_model, with the simple
 * average in place of BayesMC, as the home page and report do) as six month
 * vectors over the bundle's band labels.
 */
export function publishedForecast(bundle: QuestionBundleResponse): PublishedForecast {
  const question = (bundle.question ?? {}) as Row;
  const forecast = (bundle.forecast ?? {}) as Row;
  const isBinary = String(question.metric ?? "").toUpperCase() === "EVENT_OCCURRENCE";
  const labels = Array.isArray(forecast.bucket_labels)
    ? (forecast.bucket_labels as unknown[]).filter((l): l is string => typeof l === "string")
    : [];
  const centroids = Array.isArray(forecast.bucket_centroids)
    ? (forecast.bucket_centroids as unknown[]).map((c) => num(c) ?? 0)
    : [];
  const rows = (Array.isArray(forecast.ensemble_spd) ? forecast.ensemble_spd : []) as Row[];
  const names = new Set(rows.map((r) => String(r.model_name ?? "")));
  const primary = typeof forecast.primary_model === "string" ? forecast.primary_model : null;
  // The simple average in place of BayesMC, any other published choice (the
  // anchored blend, Track 2) kept: the same order as the home page, report
  // and map (interpreter/names.py AGGREGATE_PREFERENCE; lib/track_record.dashboardModel).
  const picked = dashboardModel(primary, Array.from(names));
  const model =
    (picked ? Array.from(names).find((nm) => nm.toLowerCase() === picked) ?? picked : null) ??
    (rows[0] ? String(rows[0].model_name ?? "") || null : null);
  const chosen = rows.filter((r) => String(r.model_name ?? "") === (model ?? ""));
  const width = isBinary ? 1 : labels.length;
  const months: number[][] = [];
  if (width > 0) {
    for (let m = 1; m <= 6; m += 1) months.push(Array.from({ length: width }, () => 0));
    let seen = false;
    chosen.forEach((r) => {
      const m = num(r.month_index ?? r.horizon_m);
      const b = num(r.bucket_index ?? r.class_bin);
      const p = num(r.probability ?? r.p);
      if (m == null || b == null || p == null || m < 1 || m > 6) return;
      if (isBinary) {
        if (b === 1) {
          months[m - 1][0] = p;
          seen = true;
        }
        return;
      }
      if (b >= 1 && b <= width) {
        months[m - 1][b - 1] = p;
        seen = true;
      }
    });
    if (!seen) months.length = 0;
  }
  return { model, labels, centroids, isBinary, months };
}

/**
 * 0-based peak month: the month the API names (the deviation table's peak,
 * which the home and country pages also use), else the month with the
 * largest expected value (yes/no: the largest chance).
 */
export function peakIndexFor(
  f: PublishedForecast,
  windowStart?: string | null,
  peakMonth?: string | null
): number {
  const a = ymIndex(windowStart);
  const b = ymIndex(peakMonth);
  if (a != null && b != null && b - a >= 0 && b - a < f.months.length) return b - a;
  if (!f.months.length) return 0;
  const values = f.isBinary ? f.months.map((m) => m[0] ?? 0) : f.months.map((m) => expectedValue(m, f.centroids));
  return Math.max(0, argMax(values));
}

/** The month scoring of a window starts: its first month is read the next month. */
export function firstScoredMonth(windowStart?: string | null): string | null {
  return addMonths(windowStart, 1);
}

export function statusText(windowStart: string | null, scoredMonths: number): string {
  if (scoredMonths > 0) return "Checked";
  const first = firstScoredMonth(windowStart);
  return first ? `Open · first month scored ${monthLabel(first)}` : "Open";
}

export const RC_LEVEL_WORDS: Record<number, string> = {
  0: "no break expected",
  1: "a break is possible",
  2: "a break is likely",
  3: "a break is very likely",
};

export const TIER_WORDS: Record<string, string> = {
  priority: "Priority: taken forward to forecasting",
  quiet: "Quiet: not forecast unless the break check flags it",
  rc_promoted: "Sent straight to the full panel by the break check",
};
