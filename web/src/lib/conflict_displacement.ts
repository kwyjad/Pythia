// Pythia / Copyright (c) 2025 Kevin Wyjad
// Conflict displacement (ACE/PA) is forecast only for countries some source on the
// displacement ladder (IDMC, OCHA/UN reports, IOM DTM) reports regularly (pythia/tools/ace_pa_eligibility.py). Where a country has a
// conflict-deaths question and no displacement question, say so: a missing
// question must never read as no displacement risk.

export const CONFLICT_DISPLACEMENT_NOT_FORECAST =
  "Conflict displacement not forecast (no source reports this country's displacement regularly)";

type QuestionLike = {
  iso3?: string | null;
  hazard_code?: string | null;
  metric?: string | null;
  target_month?: string | null;
};

/** ISO3s from a risk-index response's not-forecast list. */
export function notForecastSet(
  list: { iso3: string }[] | null | undefined
): Set<string> {
  return new Set((list ?? []).map((c) => c.iso3.toUpperCase()));
}

/** A map tooltip value with the note appended where it applies. */
export function withDisplacementNote(
  label: string,
  iso3: string,
  notForecast: Set<string> | null | undefined
): string {
  if (!notForecast || !notForecast.has(iso3.toUpperCase())) return label;
  return `${label} · ${CONFLICT_DISPLACEMENT_NOT_FORECAST}`;
}

/** Windows (target months) for which a country's questions include conflict
 * deaths but not conflict displacement. */
export function displacementNotForecastWindows(rows: QuestionLike[]): string[] {
  const fat = new Set<string>();
  const pa = new Set<string>();
  for (const r of rows) {
    if ((r.hazard_code ?? "").toUpperCase() !== "ACE") continue;
    const tm = r.target_month ?? "";
    const metric = (r.metric ?? "").toUpperCase();
    if (metric === "FATALITIES") fat.add(tm);
    if (metric === "PA") pa.add(tm);
  }
  return Array.from(fat).filter((tm) => !pa.has(tm)).sort();
}

const MONTHS = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

/** "2027-06" (a window's last month) -> "January – June 2027". */
function windowFromEnd(end: string): string | null {
  const m = /^(\d{4})-(\d{2})/.exec(end);
  if (!m) return null;
  const endIdx = Number(m[1]) * 12 + Number(m[2]) - 1;
  const startIdx = endIdx - 5;
  const sy = Math.floor(startIdx / 12);
  const ey = Math.floor(endIdx / 12);
  const s = MONTHS[startIdx % 12];
  const e = MONTHS[endIdx % 12];
  return sy === ey ? `${s} – ${e} ${ey}` : `${s} ${sy} – ${e} ${ey}`;
}

/**
 * The country page's footnote where conflict deaths are forecast and
 * displacement is not: plain dates and words, no source names or codes
 * (Dec 2026 review: "IDMC" and "windows ending 2027-05").
 */
export function displacementNotForecastNote(country: string, windowEnds: string[]): string | null {
  const windows = windowEnds.map(windowFromEnd).filter((w): w is string => Boolean(w));
  if (!windows.length) return null;
  const when = windows.length === 1 ? windows[0] : `${windows.slice(0, -1).join(", ")} and ${windows[windows.length - 1]}`;
  return (
    `Fred does not forecast how many people conflict will force from their homes in ${country} ` +
    `for ${when}, because no source reports displacement there month by month. ` +
    `The forecast of conflict deaths still covers the conflict. A missing forecast does not mean no one will be displaced.`
  );
}
