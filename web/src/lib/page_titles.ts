// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Browser-tab titles. The root layout appends " | Fred" to every title
// (`title.template`), so each page states only what it is about. A page that
// depends on its route parameter (a country, a question) builds its title
// here, so the rule is tested in one place.

import { plainTitle } from "./plain_titles";

export const SITE_SUFFIX = "Fred";
export const TITLE_TEMPLATE = `%s | ${SITE_SUFFIX}`;
export const HOME_TITLE = `${SITE_SUFFIX}: monthly AI forecasts of humanitarian impact`;

/** "Pakistan" (or the ISO3 code when the name is unknown). */
export function countryPageTitle(iso3: string, name?: string | null): string {
  const code = String(iso3 ?? "").toUpperCase();
  return (name && name.trim()) || code || "Country";
}

/**
 * Split a question id such as "PAK_DR_PHASE3PLUS_IN_NEED_2027-01" into its
 * parts. The metric may itself contain underscores.
 */
export function parseQuestionId(
  questionId: string,
): { iso3: string; hazard: string; metric: string; window: string | null } | null {
  const parts = String(questionId ?? "").split("_");
  if (parts.length < 3) return null;
  const last = parts[parts.length - 1];
  const hasWindow = /^\d{4}-\d{2}$/.test(last);
  const body = hasWindow ? parts.slice(0, -1) : parts;
  if (body.length < 3) return null;
  return {
    iso3: body[0].toUpperCase(),
    hazard: body[1].toUpperCase(),
    metric: body.slice(2).join("_").toUpperCase(),
    window: hasWindow ? last : null,
  };
}

/** "Crisis-level hunger, Pakistan" style title for a question page. */
export function questionPageTitle(questionId: string, countryName?: string | null): string {
  const parsed = parseQuestionId(questionId);
  if (!parsed) return "Forecast";
  const what = plainTitle(parsed.hazard, parsed.metric);
  const where = (countryName && countryName.trim()) || parsed.iso3;
  return `${what}, ${where}`;
}
