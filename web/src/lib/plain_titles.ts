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
