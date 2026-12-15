// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The Track record page's rules (Dec 2026 redesign, prompt 4), pure so the
// tests pin them: which ensemble the dashboard shows, the report-card
// verdicts and sentences, the progress charts' series and the By run rows.
// The page reads sums from /v1/performance/track_record; every mean, skill
// and word on the page is made here.

// ---------------------------------------------------------------------------
// Which forecast the dashboard shows
// ---------------------------------------------------------------------------

/** The simple average of the ensemble members scores better overall than
 *  the BayesMC blend, so it is "Fred's forecast" wherever the dashboard
 *  chooses an ensemble (owner decision, Dec 2026). Since 15 Dec 2026 the
 *  pipeline's published map (pythia/primary_aggregate.py) leads with it too.
 *  BayesMC stays visible to researchers. */
export const DASHBOARD_ENSEMBLE = "ensemble_mean_v2";
export const DASHBOARD_ENSEMBLE_CHAIN = [
  "ensemble_mean_v2",
  "ensemble_bayesmc_v2",
  "track2_flash",
] as const;

/** The ensemble a selector starts on: the simple average when present. */
export function pickDashboardEnsemble(models: string[]): string | null {
  for (const m of DASHBOARD_ENSEMBLE_CHAIN) {
    if (models.includes(m)) return m;
  }
  const anyEnsemble = models.find((m) => m.toLowerCase().startsWith("ensemble"));
  return anyEnsemble ?? models[0] ?? null;
}

/** The model a forecast panel shows: the API's published choice
 *  (primary_model, which follows pythia/primary_aggregate.py and leads with
 *  the simple average since 15 Dec 2026) where the question has it, else the
 *  first of the dashboard chain the question carries. */
export function publishedModel(primary: string | null | undefined, available: string[]): string | null {
  const lower = available.map((a) => a.toLowerCase());
  const has = (m: string) => lower.includes(m.toLowerCase());
  const p = primary ? primary.toLowerCase() : null;
  if (p && has(p)) return p;
  for (const m of DASHBOARD_ENSEMBLE_CHAIN) {
    if (has(m)) return m;
  }
  return null;
}

// ---------------------------------------------------------------------------
// The "For researchers" tabs
// ---------------------------------------------------------------------------

export type ResearchTab =
  | "by-run"
  | "by-model"
  | "by-hazard"
  | "benchmarks"
  | "sibyl"
  | "coverage"
  | "reports";

export const RESEARCH_TABS: { key: ResearchTab; label: string }[] = [
  { key: "by-run", label: "By run" },
  { key: "by-model", label: "By model" },
  { key: "by-hazard", label: "By hazard" },
  { key: "benchmarks", label: "Benchmarks" },
  { key: "sibyl", label: "Deep research (Sibyl)" },
  { key: "coverage", label: "Coverage" },
  { key: "reports", label: "Analysis reports" },
];

export const isResearchTab = (v: string | null | undefined): v is ResearchTab =>
  RESEARCH_TABS.some((t) => t.key === v);

// ---------------------------------------------------------------------------
// Forecast types
// ---------------------------------------------------------------------------

export type Family = "spd" | "binary";

export type ForecastType = {
  key: string;
  label: string;
  /** Lower-case name used inside a sentence. */
  phrase: string;
  /** A short word for a label ("Sudan hunger"). */
  short: string;
  hazard: string;
  metric: string;
  family: Family;
};

/** The report card's rows, in display order. */
export const FORECAST_TYPES: ForecastType[] = [
  { key: "fl_alert", short: "flood alerts", label: "Flood alerts", phrase: "flood alerts", hazard: "FL", metric: "EVENT_OCCURRENCE", family: "binary" },
  { key: "fl_pa", short: "floods", label: "People affected by floods", phrase: "people affected by floods", hazard: "FL", metric: "PA", family: "spd" },
  { key: "tc_pa", short: "cyclones", label: "People affected by cyclones", phrase: "people affected by cyclones", hazard: "TC", metric: "PA", family: "spd" },
  { key: "tc_alert", short: "cyclone alerts", label: "Cyclone alerts", phrase: "cyclone alerts", hazard: "TC", metric: "EVENT_OCCURRENCE", family: "binary" },
  { key: "dr_phase3", short: "hunger", label: "Crisis-level hunger", phrase: "crisis-level hunger", hazard: "DR", metric: "PHASE3PLUS_IN_NEED", family: "spd" },
  { key: "dr_alert", short: "drought alerts", label: "Drought alerts", phrase: "drought alerts", hazard: "DR", metric: "EVENT_OCCURRENCE", family: "binary" },
  { key: "ace_fat", short: "conflict deaths", label: "Conflict deaths", phrase: "conflict deaths", hazard: "ACE", metric: "FATALITIES", family: "spd" },
  { key: "ace_pa", short: "displacement", label: "Conflict displacement", phrase: "conflict displacement", hazard: "ACE", metric: "PA", family: "spd" },
];

const typeKey = (hazard: string, metric: string) => `${hazard.toUpperCase()}|${metric.toUpperCase()}`;
const TYPE_BY_HM = new Map(FORECAST_TYPES.map((t) => [typeKey(t.hazard, t.metric), t]));

export function forecastTypeOf(hazard: string, metric: string): ForecastType | null {
  return TYPE_BY_HM.get(typeKey(hazard, metric)) ?? null;
}

// ---------------------------------------------------------------------------
// API shapes (/v1/performance/track_record)
// ---------------------------------------------------------------------------

/** Sums for one (month or run) x hazard x measure. Any key may be absent. */
export type SumRow = {
  hazard_code: string;
  metric: string;
  family?: Family;
  [key: string]: string | number | undefined;
};

export type MonthSumRow = SumRow & { month: string };
export type RunSumRow = SumRow & { run_id: string };

export type TrackRecordRun = {
  run_id: string;
  n_questions?: number;
  window_first?: string | null;
  window_last?: string | null;
  is_test?: boolean;
};

export type TrackRecordResponse = {
  dashboard_chain?: string[];
  score_type: string;
  by_month: MonthSumRow[];
  by_run: RunSumRow[];
  runs: TrackRecordRun[];
  last_scored_at: string | null;
  country_names?: Record<string, string>;
  /** Questions with a resolved month, and those whose first month has
   *  ended (the one "checked" definition, performance.checked_counts). */
  n_checked?: number;
  n_checkable?: number;
};

const n = (row: SumRow, key: string): number => {
  const v = row[key];
  return typeof v === "number" && Number.isFinite(v) ? v : 0;
};

type Acc = { sum: number; cells: number; questions: number };
const emptyAcc = (): Acc => ({ sum: 0, cells: 0, questions: 0 });
const addInto = (acc: Acc, row: SumRow, line: string, qKey = line) => {
  acc.sum += n(row, `${line}_sum`);
  acc.cells += n(row, `${line}_cells`);
  acc.questions += n(row, `${qKey}_questions`);
};
const mean = (a: Acc): number | null => (a.cells > 0 ? a.sum / a.cells : null);

/** 1 − model / reference; null when the reference error is not positive. */
export function skill(model: number | null, reference: number | null): number | null {
  if (model == null || reference == null || !(reference > 0)) return null;
  return 1 - model / reference;
}

// ---------------------------------------------------------------------------
// Report card verdicts
// ---------------------------------------------------------------------------

/** Below this many questions checked against the usual level, "Too early":
 *  under thirty, one or two unusual months move the average more than any
 *  real difference between Fred and history. */
export const VERDICT_MIN_QUESTIONS = 30;
/** Skill (1 − Fred's error ÷ the usual level's) at or above +5% is "Better",
 *  below −5% "Worse"; between them the two are "About the same". The band
 *  matches the home page's verdicts (pythia/api/routes/performance.py). */
export const VERDICT_BAND = 0.05;
/** "Worse, improving" needs skill rising in each of this many scored months. */
export const VERDICT_TREND_MONTHS = 3;
/** "Ahead of history in k of the last m months" looks back this far. */
export const RECENT_MONTHS = 6;

export type Verdict = "Too early" | "Better" | "About the same" | "Worse" | "Worse, improving";

/** True when the values rise strictly, month after month. */
export function improvingSteadily(values: Array<number | null>): boolean {
  if (values.length < VERDICT_TREND_MONTHS || values.some((v) => v == null)) return false;
  for (let i = 1; i < values.length; i += 1) {
    if ((values[i] as number) <= (values[i - 1] as number)) return false;
  }
  return true;
}

/**
 * One verdict word for a forecast type. `monthlySkills` are the skills of
 * the scored months in date order; the last VERDICT_TREND_MONTHS decide
 * whether a "Worse" is improving.
 */
export function verdictFor(nQuestions: number, overallSkill: number | null, monthlySkills: Array<number | null>): Verdict {
  if (overallSkill == null || nQuestions < VERDICT_MIN_QUESTIONS) return "Too early";
  if (overallSkill >= VERDICT_BAND) return "Better";
  if (overallSkill >= -VERDICT_BAND) return "About the same";
  return improvingSteadily(monthlySkills.slice(-VERDICT_TREND_MONTHS)) ? "Worse, improving" : "Worse";
}

export type ReportCardRow = {
  type: ForecastType;
  nQuestions: number;
  fred: number | null;
  usual: number | null;
  skill: number | null;
  months: Array<{ month: string; skill: number | null; nQuestions: number }>;
  verdict: Verdict;
  meaning: string;
};

const pct = (v: number) => `${Math.round(Math.abs(v) * 100)}%`;

/** The "What it means" line, from the same numbers as the verdict. */
export function meaningFor(row: Pick<ReportCardRow, "nQuestions" | "skill" | "months" | "verdict">): string {
  if (row.nQuestions === 0 || row.skill == null) return "No forecasts of this kind checked yet.";
  const recent = row.months.filter((m) => m.skill != null).slice(-RECENT_MONTHS);
  const ahead = recent.filter((m) => (m.skill as number) > 0).length;
  const recentPart = recent.length
    ? ` Ahead of history in ${ahead} of the last ${recent.length} month${recent.length === 1 ? "" : "s"}.`
    : "";
  if (row.verdict === "Too early") {
    return `Only ${row.nQuestions} checked so far; at least ${VERDICT_MIN_QUESTIONS} are needed.${recentPart}`;
  }
  const s = row.skill;
  const size =
    s >= 0
      ? `${pct(s)} less error than the usual level.`
      : `${pct(s)} more error than the usual level.`;
  return `${size}${recentPart}`;
}

/** The report card, one row per forecast type, from the monthly sums. */
export function reportCard(byMonth: MonthSumRow[]): ReportCardRow[] {
  return FORECAST_TYPES.map((type) => {
    const rows = byMonth.filter((r) => typeKey(r.hazard_code, r.metric) === typeKey(type.hazard, type.metric));
    const fred = emptyAcc();
    const usual = emptyAcc();
    const months = rows
      .map((r) => {
        const f = emptyAcc();
        const u = emptyAcc();
        addInto(f, r, "paired_fred_usual", "paired_usual");
        addInto(u, r, "paired_usual");
        addInto(fred, r, "paired_fred_usual", "paired_usual");
        addInto(usual, r, "paired_usual");
        return { month: r.month, skill: skill(mean(f), mean(u)), nQuestions: u.questions };
      })
      .filter((m) => m.nQuestions > 0)
      .sort((a, b) => a.month.localeCompare(b.month));
    const s = skill(mean(fred), mean(usual));
    const verdict = verdictFor(usual.questions, s, months.map((m) => m.skill));
    const base = { nQuestions: usual.questions, skill: s, months, verdict };
    return { type, fred: mean(fred), usual: mean(usual), ...base, meaning: meaningFor(base) };
  });
}

/** The most report-card rows the home page's track-record card lists. */
export const HOME_CARD_MAX_ROWS = 6;

/** The home page's track-record card: the report card's own rows (same
 *  forecast types, verdicts and counts), leaving out "Too early", in the
 *  report card's order, at most HOME_CARD_MAX_ROWS. One verdict engine for
 *  both pages (Dec 2026 post-redesign review). */
export function homeCardRows(byMonth: MonthSumRow[]): ReportCardRow[] {
  return reportCard(byMonth)
    .filter((r) => r.verdict !== "Too early")
    .slice(0, HOME_CARD_MAX_ROWS);
}

const joinWords = (items: string[]): string =>
  items.length <= 1
    ? items.join("")
    : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;

/** The one-sentence verdict under the page title, from the report card. */
export function summarySentence(rows: ReportCardRow[]): string {
  const better = rows.filter((r) => r.verdict === "Better").map((r) => r.type.phrase);
  const same = rows.filter((r) => r.verdict === "About the same").map((r) => r.type.phrase);
  const worse = rows
    .filter((r) => r.verdict === "Worse" || r.verdict === "Worse, improving")
    .map((r) => r.type.phrase);
  const parts: string[] = [];
  if (better.length) parts.push(`beats that on ${joinWords(better)}`);
  if (same.length) parts.push(`is about level with it on ${joinWords(same)}`);
  if (worse.length) parts.push(`trails it on ${joinWords(worse)}`);
  if (!parts.length) return "It is too early to say how Fred compares on any kind of forecast.";
  return `So far Fred ${joinWords(parts)}.`;
}

// ---------------------------------------------------------------------------
// Progress charts
// ---------------------------------------------------------------------------

export type Line = "fred" | "history" | "usual";

/** Line colours on the Track record page: Fred, the history-based
 *  reference, and the usual level (drawn dashed grey). */
export const LINE_COLORS: Record<Line, string> = {
  fred: "#80350E",
  history: "#156082",
  usual: "#8a8a82",
};

export type ChartTypeOption = { key: string; label: string; types: ForecastType[] };

const byKeys = (...keys: string[]) => FORECAST_TYPES.filter((t) => keys.includes(t.key));

export const COUNT_OPTIONS: ChartTypeOption[] = [
  { key: "all", label: "All", types: FORECAST_TYPES.filter((t) => t.family === "spd") },
  { key: "hunger", label: "Hunger", types: byKeys("dr_phase3") },
  { key: "floods", label: "Floods", types: byKeys("fl_pa") },
  { key: "cyclones", label: "Cyclones", types: byKeys("tc_pa") },
  { key: "deaths", label: "Conflict deaths", types: byKeys("ace_fat") },
  { key: "displacement", label: "Displacement", types: byKeys("ace_pa") },
];

export const ALERT_OPTIONS: ChartTypeOption[] = [
  { key: "all", label: "All", types: FORECAST_TYPES.filter((t) => t.family === "binary") },
  { key: "drought", label: "Drought", types: byKeys("dr_alert") },
  { key: "floods", label: "Floods", types: byKeys("fl_alert") },
  { key: "cyclones", label: "Cyclones", types: byKeys("tc_alert") },
];

/** Below this many questions a month's point is hollow (the page-wide rule). */
export const LOW_N = 10;

export type ChartPoint = { month: string; value: number; n: number; lowN: boolean };

/** One line of a progress chart: each month's mean error over every question
 *  that line scored that month (unpaired), for the chosen forecast types. */
export function chartSeries(byMonth: MonthSumRow[], types: ForecastType[], line: Line): ChartPoint[] {
  const keys = new Set(types.map((t) => typeKey(t.hazard, t.metric)));
  const accs = new Map<string, Acc>();
  for (const r of byMonth) {
    if (!keys.has(typeKey(r.hazard_code, r.metric))) continue;
    const acc = accs.get(r.month) ?? emptyAcc();
    addInto(acc, r, line);
    accs.set(r.month, acc);
  }
  const out: ChartPoint[] = [];
  for (const [month, acc] of accs) {
    const v = mean(acc);
    if (v == null) continue;
    out.push({ month, value: v, n: acc.questions, lowN: acc.questions < LOW_N });
  }
  return out.sort((a, b) => a.month.localeCompare(b.month));
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export const shortMonth = (ym: string): string => {
  const [y, m] = ym.split("-");
  return `${MONTHS[Number(m) - 1] ?? m} ${y}`;
};
const fmt2 = (v: number) => v.toFixed(2);

/** One sentence under a progress chart, describing what the lines show. */
export function trendSentence(fred: ChartPoint[], usual: ChartPoint[], history: ChartPoint[] = []): string {
  if (fred.length === 0) return "Nothing of this kind has been checked yet.";
  const first = fred[0];
  const last = fred[fred.length - 1];
  let s: string;
  if (fred.length === 1) {
    s = `Only ${shortMonth(first.month)} has been checked so far: Fred's error was ${fmt2(first.value)}.`;
  } else {
    const dir = last.value < first.value ? "fell" : last.value > first.value ? "rose" : "held";
    s =
      dir === "held"
        ? `Fred's error held at ${fmt2(last.value)} from ${shortMonth(first.month)} to ${shortMonth(last.month)}.`
        : `Fred's error ${dir} from ${fmt2(first.value)} in ${shortMonth(first.month)} to ${fmt2(last.value)} in ${shortMonth(last.month)}.`;
  }
  const usualBy = new Map(usual.map((p) => [p.month, p.value]));
  const shared = fred.filter((p) => usualBy.has(p.month)).slice(-3);
  if (shared.length) {
    const below = shared.filter((p) => p.value < (usualBy.get(p.month) as number)).length;
    s += ` It was below the usual level in ${below} of the last ${shared.length} month${shared.length === 1 ? "" : "s"} shown.`;
  }
  const histBy = new Map(history.map((p) => [p.month, p.value]));
  const sharedH = fred.filter((p) => histBy.has(p.month)).slice(-3);
  if (sharedH.length) {
    const below = sharedH.filter((p) => p.value < (histBy.get(p.month) as number)).length;
    s += ` It was below the history-based reference in ${below} of ${sharedH.length}.`;
  }
  return s;
}

/** Every check so far, per line, for one family: the mean error and the
 *  question count, over each line's own questions. */
export function totals(byMonth: MonthSumRow[], family: Family, line: Line): { value: number | null; n: number } {
  const keys = new Set(FORECAST_TYPES.filter((t) => t.family === family).map((t) => typeKey(t.hazard, t.metric)));
  const acc = emptyAcc();
  for (const r of byMonth) if (keys.has(typeKey(r.hazard_code, r.metric))) addInto(acc, r, line);
  return { value: mean(acc), n: acc.questions };
}

// ---------------------------------------------------------------------------
// By run
// ---------------------------------------------------------------------------

export type RunRow = {
  runId: string;
  runDate: string | null;
  windowFirst: string | null;
  checksFrom: string | null;
  fredCounts: number | null;
  historyCounts: number | null;
  fredAlerts: number | null;
  usualAlerts: number | null;
  /** Fred's error beat the comparison on the questions both scored. */
  beatHistory: boolean;
  beatUsual: boolean;
  checked: number;
};

const addMonthsYm = (ym: string, k: number): string => {
  const [y, m] = ym.split("-").map(Number);
  const idx = y * 12 + (m - 1) + k;
  return `${Math.floor(idx / 12)}-${String((idx % 12) + 1).padStart(2, "0")}`;
};

/** The run's date from its id (fc_<epoch seconds>), as YYYY-MM-DD. */
export function runDateFromId(runId: string): string | null {
  const m = /^fc_(\d{9,11})$/.exec(runId);
  if (!m) return null;
  const d = new Date(Number(m[1]) * 1000);
  return Number.isNaN(d.getTime()) ? null : d.toISOString().slice(0, 10);
}

const runEpoch = (runId: string): number => {
  const m = /^fc_(\d+)$/.exec(runId);
  return m ? Number(m[1]) : -1;
};

/**
 * One row per forecast run, newest first. `hazards` limits the sums to
 * those hazards (empty = all). A run with no checks yet still appears, with
 * the month its first checks are due: a window's first month resolves on
 * the 11th of the month after it.
 */
export function runRows(byRun: RunSumRow[], runs: TrackRecordRun[], hazards: string[] = []): RunRow[] {
  const keep = (r: SumRow) => !hazards.length || hazards.includes(String(r.hazard_code).toUpperCase());
  const ids = new Set<string>([...runs.map((r) => r.run_id), ...byRun.map((r) => r.run_id)]);
  const meta = new Map(runs.map((r) => [r.run_id, r]));
  const out: RunRow[] = [];
  for (const id of ids) {
    const rows = byRun.filter((r) => r.run_id === id && keep(r));
    const famOf = (r: SumRow): Family =>
      r.family ?? (String(r.metric).toUpperCase() === "EVENT_OCCURRENCE" ? "binary" : "spd");
    const acc = (family: Family, line: string, qKey = line) => {
      const a = emptyAcc();
      for (const r of rows) if (famOf(r) === family) addInto(a, r, line, qKey);
      return a;
    };
    const fredS = acc("spd", "fred");
    const fredB = acc("binary", "fred");
    const pairedFredHist = mean(acc("spd", "paired_fred_history"));
    const pairedHist = mean(acc("spd", "paired_history"));
    const pairedFredUsual = mean(acc("binary", "paired_fred_usual"));
    const pairedUsual = mean(acc("binary", "paired_usual"));
    const windowFirst = meta.get(id)?.window_first ?? null;
    out.push({
      runId: id,
      runDate: runDateFromId(id),
      windowFirst,
      checksFrom: windowFirst ? addMonthsYm(windowFirst, 1) : null,
      fredCounts: mean(fredS),
      historyCounts: mean(acc("spd", "history")),
      fredAlerts: mean(fredB),
      usualAlerts: mean(acc("binary", "usual")),
      beatHistory: pairedFredHist != null && pairedHist != null && pairedFredHist < pairedHist,
      beatUsual: pairedFredUsual != null && pairedUsual != null && pairedFredUsual < pairedUsual,
      checked: fredS.questions + fredB.questions,
    });
  }
  return out.sort((a, b) => runEpoch(b.runId) - runEpoch(a.runId) || b.runId.localeCompare(a.runId));
}

/** By run sorted by error, worst first: the "All calls, best to worst" view
 *  sorts runs by Fred's error on counts. */
export function sortRunsByError(rows: RunRow[], direction: "asc" | "desc" = "desc"): RunRow[] {
  const v = (r: RunRow) => r.fredCounts ?? r.fredAlerts;
  return [...rows].sort((a, b) => {
    const av = v(a);
    const bv = v(b);
    if (av == null && bv == null) return 0;
    if (av == null) return 1;
    if (bv == null) return -1;
    return direction === "desc" ? bv - av : av - bv;
  });
}

// ---------------------------------------------------------------------------
// Best and worst calls
// ---------------------------------------------------------------------------

/** Country, forecast type and window month read off a question id
 *  (ISO3_HAZARD_METRIC_YYYY-MM). Null fields where the id does not say. */
export function parseQuestionId(qid: string): { iso3: string | null; type: ForecastType | null; window: string | null } {
  const m = /^([A-Z]{3})_([A-Z]+)_(.+)_(\d{4}-\d{2})$/.exec(qid.trim());
  if (!m) return { iso3: null, type: null, window: null };
  return { iso3: m[1], type: forecastTypeOf(m[2], m[3]), window: m[4] };
}

/** A short caps label for a best or worst call:
 *  "BEST · SUDAN HUNGER, FROM OCT 2026". */
/** "2026-11" + 5 -> "2027-04". */
function addYm(ym: string, n: number): string {
  const [y, m] = ym.split("-").map(Number);
  const idx = y * 12 + (m - 1) + n;
  return `${Math.floor(idx / 12)}-${String((idx % 12) + 1).padStart(2, "0")}`;
}

export function callLabel(side: "best" | "worst", qid: string, names: Record<string, string> = {}): string {
  const { iso3, type, window } = parseQuestionId(qid);
  const country = iso3 ? names[iso3] ?? iso3 : qid;
  const what = type ? ` ${type.short}` : "";
  // The question id carries the forecast WINDOW, not the run: a call is
  // labelled as such, because the By run table beside it dates rows by the
  // run (Dec 2026 review: "from Nov 2026" read as a run month).
  const when = window ? `, window ${shortMonth(window)} – ${shortMonth(addYm(window, 5))}` : "";
  return `${side === "best" ? "Best" : "Worst"} · ${country}${what}${when}`.toUpperCase();
}
