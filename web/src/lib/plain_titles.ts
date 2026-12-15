// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Plain titles for a forecast question: what is being forecast, in words a
// newcomer reads without a glossary. One helper, used by the home page, the
// country page and the country question table, so a question never carries
// two names on the site.

const HAZARD_WORDS: Record<string, string> = {
  DR: "drought",
  FL: "flood",
  TC: "cyclone",
  ACE: "conflict",
  HW: "heatwave",
};

/** The filter chip a hazard belongs to. */
export const HAZARD_FILTER_LABELS: Record<string, string> = {
  DR: "Hunger",
  ACE: "Conflict",
  FL: "Floods",
  TC: "Cyclones",
};

export const HAZARD_FILTER_ORDER = ["DR", "ACE", "FL", "TC"] as const;

/**
 * The one hazard name a QUESTION carries, everywhere it is shown (details,
 * country table, filter chips). Drought questions split by what they ask: a
 * count of people in crisis-level hunger is "Hunger"; a drought alert is
 * "Drought", never filed under Hunger (Dec 2026 review: one question read
 * "Drought" on its page and "Hunger" on its country's).
 */
export const HAZARD_GROUP_LABELS: Record<string, string> = {
  HUNGER: "Hunger",
  DROUGHT: "Drought",
  ACE: "Conflict",
  FL: "Floods",
  TC: "Cyclones",
};
export const HAZARD_GROUP_ORDER = ["HUNGER", "DROUGHT", "ACE", "FL", "TC"] as const;

export function hazardGroup(hazard?: string | null, metric?: string | null): string {
  const hz = String(hazard ?? "").toUpperCase();
  const m = String(metric ?? "").toUpperCase();
  if (hz === "DR") return m === "PHASE3PLUS_IN_NEED" ? "HUNGER" : "DROUGHT";
  return hz;
}

export function hazardLabel(hazard?: string | null, metric?: string | null): string {
  const g = hazardGroup(hazard, metric);
  return HAZARD_GROUP_LABELS[g] ?? (String(hazard ?? "") || "—");
}

/**
 * Plain title for a (hazard, metric) pair, e.g. DR/PHASE3PLUS_IN_NEED ->
 * "People in crisis-level hunger". Unknown pairs fall back to the codes,
 * never to an invented name.
 */
export function plainTitle(hazard?: string | null, metric?: string | null): string {
  const hz = String(hazard ?? "").toUpperCase();
  const m = String(metric ?? "").toUpperCase();
  if (m === "EVENT_OCCURRENCE") {
    const word = HAZARD_WORDS[hz];
    return word ? `Chance of a ${word} alert` : `Chance of an alert (${hz})`;
  }
  if (hz === "DR" && m === "PHASE3PLUS_IN_NEED") return "People in crisis-level hunger";
  if (hz === "ACE" && m === "FATALITIES") return "Conflict deaths";
  if (hz === "ACE" && m === "PA") return "People displaced by conflict";
  if (hz === "FL" && m === "PA") return "People affected by floods";
  if (hz === "TC" && m === "PA") return "People affected by cyclones";
  if (hz === "DR" && m === "PA") return "People affected by drought";
  return [hz, m].filter(Boolean).join(" ") || "Forecast";
}

/** Lower-case hazard word for prose ("drought responses ..."). */
export function hazardWord(hazard?: string | null): string {
  return HAZARD_WORDS[String(hazard ?? "").toUpperCase()] ?? "hazard";
}

/**
 * The question as a reader would ask it, e.g. "Sudan: how many people will be
 * in crisis-level hunger, January – June 2027?". A yes/no question reads
 * "Will a drought alert be raised for Sudan, January – June 2027?". The full
 * wording is shown beside it; this is never a substitute for it.
 */
export function plainQuestion(
  country: string,
  hazard?: string | null,
  metric?: string | null,
  window?: string | null
): string {
  const hz = String(hazard ?? "").toUpperCase();
  const m = String(metric ?? "").toUpperCase();
  const when = window ? `, ${window}` : "";
  if (m === "EVENT_OCCURRENCE") {
    const word = HAZARD_WORDS[hz] ?? "disaster";
    return `Will a ${word} alert be raised for ${country}${when}?`;
  }
  let body: string | null = null;
  if (hz === "DR" && m === "PHASE3PLUS_IN_NEED") body = "how many people will be in crisis-level hunger";
  else if (hz === "ACE" && m === "FATALITIES") body = "how many people will be killed in conflict";
  else if (hz === "ACE" && m === "PA") body = "how many people will be newly displaced by conflict";
  else if (hz === "FL" && m === "PA") body = "how many people will floods affect";
  else if (hz === "TC" && m === "PA") body = "how many people will cyclones affect";
  else if (hz === "DR" && m === "PA") body = "how many people will drought affect";
  if (!body) return `${country}: ${plainTitle(hazard, metric)}${when}`;
  return `${country}: ${body}${when}?`;
}

/** Where the outcome is read from, in words. */
export function resolutionSource(hazard?: string | null, metric?: string | null): string {
  const hz = String(hazard ?? "").toUpperCase();
  const m = String(metric ?? "").toUpperCase();
  if (m === "EVENT_OCCURRENCE") return "GDACS alerts (Orange or Red)";
  if (m === "PHASE3PLUS_IN_NEED") return "IPC and FEWS NET Current Situation analyses";
  if (hz === "ACE" && m === "FATALITIES") return "ACLED (deaths in all conflict events)";
  if (hz === "ACE" && m === "PA") return "IDMC, then OCHA and UN reports, then IOM DTM";
  if ((hz === "FL" || hz === "TC") && m === "PA")
    return "Fred's people-affected record (EM-DAT, ReliefWeb reports, IFRC GO, IDMC)";
  return "The source named in the full wording";
}
