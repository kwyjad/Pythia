// Pythia / Copyright (c) 2025 Kevin Wyjad

import { describe, expect, it } from "vitest";

import { actionAsQuestion } from "../../../components/DecisionBox";
import {
  decisionExplanation,
  decisionLabel,
  decisionTiming,
  firstSentences,
  forecastRunDate,
  forecastWindow,
  longDate,
} from "../lib";

const DEC_RUN = `fc_${Date.UTC(2026, 11, 13, 6) / 1000}`;

describe("decisionTiming", () => {
  it("a deadline after the issued month is not overdue; peak = deadline + lead", () => {
    const t = decisionTiming("2027-03", 3, "2026-12");
    expect(t).toEqual({ deadlineMonth: "2027-03", peakMonth: "2027-06", leadMonths: 3, overdue: false });
    expect(decisionLabel(t)).toBe("Decision point: March 2027");
    expect(decisionExplanation(t, "drought")).toBe(
      "Peak expected June 2027. Drought responses need about 3 months to prepare, so March 2027 is the last month to decide."
    );
  });

  it("a passed deadline reads 'overdue since', one in the issue month 'this month'", () => {
    const t = decisionTiming("2026-10", 3, "2026-12");
    expect(t.overdue).toBe(true);
    expect(t.peakMonth).toBe("2027-01");
    // Dec 2026 review: "now" beside a month that had passed hid how late it was.
    expect(decisionLabel(t, "2026-12")).toBe("Decision point: overdue since October 2026");
    expect(decisionLabel(decisionTiming("2026-12", 1, "2026-12"), "2026-12")).toBe(
      "Decision point: this month"
    );
    // With no issue month to compare, it still reads as immediate.
    expect(decisionLabel(t)).toBe("Decision point: now");
    expect(decisionExplanation(t, "drought")).toBe(
      "Peak expected January 2027. With 3 months needed to prepare, preparation should already be under way."
    );
    expect(decisionTiming("2026-12", 1, "2026-12").overdue).toBe(true);
  });

  it("missing lead time: no peak and no explanation, but the label stands", () => {
    const t = decisionTiming("2027-02", null, "2026-12");
    expect(t.peakMonth).toBeNull();
    expect(decisionLabel(t)).toBe("Decision point: February 2027");
    expect(decisionExplanation(t, "flood")).toBeNull();
  });

  it("missing deadline: nothing is invented", () => {
    const t = decisionTiming(null, 2, "2026-12");
    expect(t).toEqual({ deadlineMonth: null, peakMonth: null, leadMonths: 2, overdue: false });
    expect(decisionLabel(t)).toBeNull();
    expect(decisionExplanation(t, "conflict")).toBeNull();
  });

  it("singular month", () => {
    expect(decisionExplanation(decisionTiming("2027-02", 1, "2026-12"), "flood")).toContain(
      "need about 1 month to prepare"
    );
  });

  it("matches the December 2026 report's cases", () => {
    const issued = forecastRunDate(DEC_RUN, null)?.slice(0, 7);
    expect(issued).toBe("2026-12");
    // Sudan / Afghanistan / South Sudan: peak January 2027 behind a passed deadline.
    const sdn = decisionTiming("2026-10", 3, issued);
    expect([decisionLabel(sdn, issued), sdn.peakMonth]).toEqual([
      "Decision point: overdue since October 2026",
      "2027-01",
    ]);
    // Pakistan: decide March 2027 for a June 2027 peak.
    const pak = decisionTiming("2027-03", 3, issued);
    expect([decisionLabel(pak), pak.peakMonth]).toEqual(["Decision point: March 2027", "2027-06"]);
  });
});

describe("run dates and windows", () => {
  it("dates a run from fc_<epoch>, else from the HS run, never today", () => {
    expect(forecastRunDate(DEC_RUN, null)).toBe("2026-12-13");
    expect(forecastRunDate(null, "hs_20261213T041422")).toBe("2026-12-13");
    expect(forecastRunDate(null, null)).toBeNull();
    expect(longDate("2026-12-13")).toBe("13 December 2026");
  });

  it("takes the window from the question epoch, else the month after the run", () => {
    expect(forecastWindow(["SDN_ACE_FATALITIES_2027-01"], "2026-12-13")).toEqual({ first: "2027-01", last: "2027-06" });
    expect(forecastWindow([], "2026-12-13")).toEqual({ first: "2027-01", last: "2027-06" });
    expect(forecastWindow([], null)).toBeNull();
  });

  it("cuts a paragraph to whole sentences", () => {
    expect(firstSentences("One. Two! Three? Four.", 2)).toBe("One. Two!");
    expect(firstSentences("No full stop", 2)).toBe("No full stop");
    expect(firstSentences(null)).toBe("");
    expect(firstSentences("Risen by 6.5 million people. Second.", 1)).toBe("Risen by 6.5 million people.");
  });
});

describe("actionAsQuestion", () => {
  it("rewrites only the 'Decide whether to' shape", () => {
    expect(actionAsQuestion("Decide whether to preposition food stocks.")).toBe(
      "Should responders preposition food stocks?"
    );
    expect(actionAsQuestion("Is funding in place?")).toBe("Is funding in place?");
    expect(actionAsQuestion("Scale up cholera surveillance.")).toBe("Scale up cholera surveillance.");
  });
});
