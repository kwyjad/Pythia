// Pythia / Copyright (c) 2025 Kevin Wyjad

import { describe, expect, it } from "vitest";

import {
  DASHBOARD_ENSEMBLE,
  FORECAST_TYPES,
  homeCardRows,
  VERDICT_BAND,
  VERDICT_MIN_QUESTIONS,
  callLabel,
  chartSeries,
  COUNT_OPTIONS,
  publishedModel,
  isResearchTab,
  meaningFor,
  pickDashboardEnsemble,
  reportCard,
  runDateFromId,
  runRows,
  sortRunsByError,
  summarySentence,
  totals,
  trendSentence,
  verdictFor,
  type MonthSumRow,
  type ReportCardRow,
} from "../track_record";

describe("the dashboard's default ensemble", () => {
  it("is the simple average", () => {
    expect(DASHBOARD_ENSEMBLE).toBe("ensemble_mean_v2");
    expect(pickDashboardEnsemble(["ensemble_bayesmc_v2", "ensemble_mean_v2"])).toBe("ensemble_mean_v2");
    expect(pickDashboardEnsemble(["ensemble_bayesmc_v2"])).toBe("ensemble_bayesmc_v2");
    expect(pickDashboardEnsemble(["ensemble_anchored_v2"])).toBe("ensemble_anchored_v2");
  });

  it("shows the API's published choice, else the simple average", () => {
    const both = ["ensemble_bayesmc_v2", "ensemble_mean_v2", "ensemble_anchored_v2"];
    expect(publishedModel("ensemble_mean_v2", both)).toBe("ensemble_mean_v2");
    expect(publishedModel("ensemble_bayesmc_v2", both)).toBe("ensemble_bayesmc_v2");
    expect(publishedModel(null, both)).toBe("ensemble_mean_v2");
    expect(publishedModel("ensemble_anchored_v2", both)).toBe("ensemble_anchored_v2");
    expect(publishedModel("track2_flash", ["track2_flash"])).toBe("track2_flash");
    expect(publishedModel("ensemble_bayesmc_v2", ["ensemble_bayesmc_v2"])).toBe("ensemble_bayesmc_v2");
    expect(publishedModel(null, [])).toBeNull();
  });
});

describe("verdict rules", () => {
  it("is too early below the question threshold or with no skill", () => {
    expect(verdictFor(VERDICT_MIN_QUESTIONS - 1, 0.5, [])).toBe("Too early");
    expect(verdictFor(100, null, [])).toBe("Too early");
  });
  it("is better at or above the band", () => {
    expect(verdictFor(30, VERDICT_BAND, [])).toBe("Better");
    expect(verdictFor(30, 0.2, [])).toBe("Better");
  });
  it("is about the same inside the band", () => {
    expect(verdictFor(30, 0.04, [])).toBe("About the same");
    expect(verdictFor(30, -VERDICT_BAND, [])).toBe("About the same");
  });
  it("is worse below the band", () => {
    expect(verdictFor(30, -0.2, [-0.3, -0.1, -0.2])).toBe("Worse");
    expect(verdictFor(30, -0.2, [-0.1, -0.1, 0])).toBe("Worse");
  });
  it("is worse, improving when the last three months rise steadily", () => {
    expect(verdictFor(30, -0.2, [-0.9, -0.5, -0.3, -0.1])).toBe("Worse, improving");
    expect(verdictFor(30, -0.2, [-0.5, -0.1])).toBe("Worse");
    expect(verdictFor(30, -0.2, [-0.5, null, -0.1])).toBe("Worse");
  });
});

const month = (m: string, hz: string, metric: string, extra: Record<string, number>): MonthSumRow => ({
  month: m,
  hazard_code: hz,
  metric,
  family: metric === "EVENT_OCCURRENCE" ? "binary" : "spd",
  ...extra,
});

const paired = (fred: number, usual: number, q: number) => ({
  paired_fred_usual_sum: fred * q,
  paired_fred_usual_cells: q,
  paired_usual_sum: usual * q,
  paired_usual_cells: q,
  paired_usual_questions: q,
});

describe("home card", () => {
  it("lists every judged report-card row, seven of eight here, Conflict deaths included", () => {
    // Every forecast type judged except displacement, which is too early.
    const rows = FORECAST_TYPES.map((t) =>
      month("2026-09", t.hazard, t.metric, paired(0.2, 0.3, t.key === "ace_pa" ? 5 : 40)),
    );
    const card = reportCard(rows);
    const judged = card.filter((r) => r.verdict !== "Too early");
    expect(judged).toHaveLength(7);
    const home = homeCardRows(rows);
    expect(home.map((r) => r.type.key)).toEqual(judged.map((r) => r.type.key));
    expect(home.map((r) => r.type.key)).toContain("ace_fat");
  });
});

describe("report card and summary sentence", () => {
  const rows = [
    month("2026-08", "FL", "EVENT_OCCURRENCE", paired(0.05, 0.1, 20)),
    month("2026-09", "FL", "EVENT_OCCURRENCE", paired(0.05, 0.1, 20)),
    month("2026-08", "ACE", "FATALITIES", paired(0.5, 0.3, 40)),
    month("2026-08", "DR", "EVENT_OCCURRENCE", paired(0.31, 0.3, 40)),
  ];
  const card = reportCard(rows);
  const row = (k: string) => card.find((r) => r.type.key === k) as ReportCardRow;

  it("has one row per forecast type, in order", () => {
    expect(card.map((r) => r.type.label)).toEqual([
      "Flood alerts",
      "People affected by floods",
      "People affected by cyclones",
      "Cyclone alerts",
      "Crisis-level hunger",
      "Drought alerts",
      "Conflict deaths",
      "Conflict displacement",
    ]);
  });

  it("computes paired skill and counts", () => {
    expect(row("fl_alert").nQuestions).toBe(40);
    expect(row("fl_alert").skill).toBeCloseTo(0.5);
    expect(row("fl_alert").verdict).toBe("Better");
    expect(row("ace_fat").verdict).toBe("Worse");
    expect(row("dr_alert").verdict).toBe("About the same");
    expect(row("tc_pa").verdict).toBe("Too early");
    expect(row("fl_alert").meaning).toBe("50% less error than the usual level. Ahead of history in 2 of the last 2 months.");
  });

  it("generates the summary sentence from the verdicts", () => {
    expect(summarySentence(card)).toBe(
      "So far Fred beats that on flood alerts, is about level with it on drought alerts and trails it on conflict deaths.",
    );
    expect(summarySentence(reportCard([]))).toBe(
      "It is too early to say how Fred compares on any kind of forecast.",
    );
  });

  it("explains a too-early row", () => {
    expect(meaningFor({ nQuestions: 0, skill: null, months: [], verdict: "Too early" })).toBe(
      "No forecasts of this kind checked yet.",
    );
    expect(meaningFor({ nQuestions: 12, skill: 0.1, months: [], verdict: "Too early" })).toContain("Only 12 checked");
  });
});

describe("progress charts", () => {
  const rows = [
    month("2026-07", "ACE", "FATALITIES", { fred_sum: 6, fred_cells: 10, fred_questions: 10, usual_sum: 5, usual_cells: 10, usual_questions: 10 }),
    month("2026-07", "FL", "PA", { fred_sum: 2, fred_cells: 10, fred_questions: 5 }),
    month("2026-08", "ACE", "FATALITIES", { fred_sum: 4, fred_cells: 10, fred_questions: 10, usual_sum: 5, usual_cells: 10, usual_questions: 10 }),
  ];

  it("pools the chosen types by cell, per month, and marks low n", () => {
    const all = chartSeries(rows, COUNT_OPTIONS[0].types, "fred");
    expect(all.map((p) => p.month)).toEqual(["2026-07", "2026-08"]);
    expect(all[0].value).toBeCloseTo(0.4);
    expect(all[0].n).toBe(15);
    expect(all[1].lowN).toBe(false);
    const floods = chartSeries(rows, COUNT_OPTIONS.find((o) => o.key === "floods")!.types, "fred");
    expect(floods).toHaveLength(1);
    expect(floods[0].lowN).toBe(true);
  });

  it("describes the trend in one sentence", () => {
    const deaths = COUNT_OPTIONS.find((o) => o.key === "deaths")!.types;
    const s = trendSentence(chartSeries(rows, deaths, "fred"), chartSeries(rows, deaths, "usual"));
    expect(s).toBe(
      "Fred's error fell from 0.60 in Jul 2026 to 0.40 in Aug 2026. It was below the usual level in 1 of the last 2 months shown.",
    );
    expect(trendSentence([], [])).toBe("Nothing of this kind has been checked yet.");
  });

  it("totals each line over its own questions", () => {
    expect(totals(rows, "spd", "fred")).toEqual({ value: 12 / 30, n: 25 });
    expect(totals(rows, "binary", "fred")).toEqual({ value: null, n: 0 });
  });
});

describe("by run", () => {
  const byRun = [
    { run_id: "fc_1786600000", hazard_code: "ACE", metric: "FATALITIES", family: "spd" as const,
      fred_sum: 1, fred_cells: 2, fred_questions: 2, history_sum: 0.3, history_cells: 1,
      paired_fred_history_sum: 0.2, paired_fred_history_cells: 1, paired_history_sum: 0.3, paired_history_cells: 1 },
    { run_id: "fc_1789300000", hazard_code: "FL", metric: "EVENT_OCCURRENCE", family: "binary" as const,
      fred_sum: 0.1, fred_cells: 1, fred_questions: 1, usual_sum: 0.05, usual_cells: 1,
      paired_fred_usual_sum: 0.1, paired_fred_usual_cells: 1, paired_usual_sum: 0.05, paired_usual_cells: 1 },
  ];
  const runs = [
    { run_id: "fc_1786600000", window_first: "2026-09" },
    { run_id: "fc_1789300000", window_first: "2026-10" },
    { run_id: "fc_1794543371", window_first: "2026-12" },
  ];

  it("lists runs newest first, including runs with no checks yet", () => {
    const rows = runRows(byRun, runs);
    expect(rows.map((r) => r.runId)).toEqual(["fc_1794543371", "fc_1789300000", "fc_1786600000"]);
    expect(rows[0].checked).toBe(0);
    expect(rows[0].checksFrom).toBe("2027-01");
    expect(rows[2].fredCounts).toBeCloseTo(0.5);
    expect(rows[2].beatHistory).toBe(true);
    expect(rows[1].beatUsual).toBe(false);
  });

  it("filters by hazard and sorts by error", () => {
    expect(runRows(byRun, runs, ["FL"]).find((r) => r.runId === "fc_1786600000")?.checked).toBe(0);
    const sorted = sortRunsByError(runRows(byRun, runs));
    expect(sorted[0].runId).toBe("fc_1786600000");
    expect(sorted[sorted.length - 1].fredCounts).toBeNull();
  });

  it("dates a run from its id", () => {
    expect(runDateFromId("fc_1794543371")).toBe("2026-11-13");
    expect(runDateFromId("nope")).toBeNull();
  });
});

describe("labels and tabs", () => {
  it("labels a call in caps from its question id", () => {
    expect(callLabel("best", "SDN_DR_PHASE3PLUS_IN_NEED_2026-10", { SDN: "Sudan" })).toBe(
      "BEST · SUDAN HUNGER, WINDOW OCT 2026 – MAR 2027",
    );
    // The window, named as such, never "from" a month read as a run month.
    expect(callLabel("worst", "YEM_ACE_FATALITIES_2026-09")).toBe(
      "WORST · YEM CONFLICT DEATHS, WINDOW SEP 2026 – FEB 2027",
    );
  });

  it("knows the researcher tabs", () => {
    expect(isResearchTab("by-run")).toBe(true);
    expect(isResearchTab("reports")).toBe(true);
    expect(isResearchTab("nope")).toBe(false);
  });
});
