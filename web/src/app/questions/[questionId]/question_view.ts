// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Pure helpers for the single forecast page: the published forecast as month
// vectors, its peak month, and the plain words for the steps that made it.

import { addMonths, monthLabel, shortMonth, ymIndex } from "../../interpreter/lib";
import { forecasterName } from "../../../lib/public_names";
import { argMax, expectedValue } from "../../../lib/forecast_format";
import { publishedModel } from "../../../lib/track_record";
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
  // The API's published choice (pythia/primary_aggregate.py: the simple
  // average first, the anchored blend where an override names it).
  const picked = publishedModel(primary, Array.from(names));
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
  standing_crisis: "Asked because the recorded figures show a large crisis; the scan did not select it",
  rule_only: "Not scored: conflict questions come from the break check and the deaths rule",
};

/** What the Scan card says when triage did not run because the break check
 *  had already flagged the hazard (tier rc_promoted). */
export const SCAN_SKIPPED_TEXT =
  "Skipped: the break check flagged this hazard, so it went straight to the full panel.";

/** A tier code in words; an unknown code is never shown raw. */
export function tierWords(tier: string | null | undefined): string | null {
  if (!tier) return null;
  return TIER_WORDS[tier] ?? null;
}

const DIRECTION_WORDS: Record<string, string> = {
  up: "upward",
  down: "downward",
  mixed: "mixed, up in some ways and down in others",
  unclear: "unclear",
};

/** A break direction code ("up") in words ("upward"). */
export function directionWords(code: string | null | undefined): string | null {
  if (!code) return null;
  return DIRECTION_WORDS[code.trim().toLowerCase()] ?? code.replace(/_/g, " ");
}

/** A break-check window code ("month_1-2", "months_3", "1-3") in words:
 *  "in months 1–2 of the window (Jan–Feb 2027)". The calendar months are
 *  named only when the window start is known. Unreadable codes return null. */
export function windowWords(code: string | null | undefined, windowStart: string | null | undefined): string | null {
  if (!code) return null;
  const m = /(\d+)\s*(?:[-–to]+\s*(\d+))?/.exec(code);
  if (!m) return null;
  const a = Number(m[1]);
  const b = m[2] ? Number(m[2]) : a;
  if (!(a >= 1 && b >= a && b <= 12)) return null;
  const span = a === b ? `month ${a}` : `months ${a}–${b}`;
  const start = windowStart ? String(windowStart).slice(0, 7) : null;
  if (!start || ymIndex(start) == null) return `in ${span} of the window`;
  const first = addMonths(start, a - 1);
  const last = addMonths(start, b - 1);
  if (!first || !last) return `in ${span} of the window`;
  const year = (ym: string) => ym.slice(0, 4);
  const cal =
    a === b
      ? monthLabel(first)
      : year(first) === year(last)
        ? `${shortMonth(first)}–${shortMonth(last)} ${year(last)}`
        : `${shortMonth(first)} ${year(first)}–${shortMonth(last)} ${year(last)}`;
  return `in ${span} of the window (${cal})`;
}

/** The "Published as" line on the Forecast step: the public name of the
 *  aggregate, with the number of models for the simple average. */
export function publishedLabel(model: string | null | undefined, nMembers: number): string | null {
  if (!model) return null;
  const lower = model.toLowerCase();
  if (lower === "ensemble_mean_v2") {
    return nMembers > 0
      ? `Fred's forecast (average of ${nMembers} model${nMembers === 1 ? "" : "s"})`
      : "Fred's forecast (average of the models)";
  }
  return forecasterName(model).label;
}
