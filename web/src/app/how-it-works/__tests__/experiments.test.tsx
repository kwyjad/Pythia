// Pythia / Copyright (c) 2025 Kevin Wyjad

import { readFileSync } from "node:fs";
import path from "node:path";

import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: any) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import {
  countRunning,
  parseFlowMap,
  parseRegister,
  scopeInWords,
} from "../../../lib/experiments_register";
import ExperimentsView, { comparisonInWords, judgedInWords } from "../experiments/ExperimentsView";

const FIXTURE = readFileSync(path.join(__dirname, "fixtures", "register.yml"), "utf-8");
const REPO = path.resolve(__dirname, "../../../../..");

describe("parseRegister", () => {
  const exps = parseRegister(FIXTURE);

  it("reads every entry with its id, title and status", () => {
    expect(exps.map((e) => e.id)).toEqual([
      "calibration_advice_arm",
      "sibyl_critic_shadow",
      "adversarial_withheld_arm",
      "published_watch",
    ]);
    expect(exps.map((e) => e.status)).toEqual(["running", "planned", "decided", "decide"]);
  });

  it("reads quoted, folded and inline values", () => {
    expect(exps[0].hypothesis).toBe(
      "Showing members their calibration findings lowers the primary aggregate's RPS."
    );
    expect(exps[1].hypothesis).toBe("A debate with a critic improves Sibyl's forecast.");
    expect(exps[1].stoppingNote).toBe("The loop runs from January 2027 through June 2027.");
    expect(exps[0].scope).toEqual({ hazard: "all", metric: "SPD metrics", track: "both" });
    expect(exps[0].minPerArm).toBe(40);
    expect(exps[0].reviewBy).toBe("2027-04-15");
    expect(exps[0].proposed).toBe(true);
    expect(exps[3].watch).toBe(true);
  });

  it("keeps a comma inside a quoted inline value", () => {
    expect(exps[2].decisionDate).toBe("2026-12-04");
    expect(exps[2].decisionOutcome).toContain("no information, see");
    expect(parseFlowMap('{a: "x, y", b: [1, 2]}')).toEqual({ a: "x, y", b: [1, 2] });
  });

  it("counts running and awaiting-decision tests", () => {
    expect(countRunning(exps)).toBe(2);
  });

  it("gives nothing for text with no experiments list", () => {
    expect(parseRegister("schema_version: 1\n")).toEqual([]);
  });

  it("reads the real register: every entry has an id, title and known status", () => {
    const text = readFileSync(path.join(REPO, "docs", "experiments_register.yml"), "utf-8");
    const real = parseRegister(text);
    const ids = text.match(/^  - id: /gm) ?? [];
    expect(real).toHaveLength(ids.length);
    for (const e of real) {
      expect(e.title.length).toBeGreaterThan(3);
      expect(["planned", "running", "decide", "decided", "abandoned"]).toContain(e.status);
    }
    expect(countRunning(real)).toBeGreaterThan(0);
  });
});

describe("plain words", () => {
  it("describes scope, comparison and the stopping rule", () => {
    expect(scopeInWords({ hazard: "ACE", metric: "FATALITIES", track: 1 })).toBe(
      "Conflict deaths, ensemble track"
    );
    expect(comparisonInWords("advice minus no_advice")).toBe("advice against no advice");
    const [first] = parseRegister(FIXTURE);
    expect(judgedInWords(first)).toBe(
      "Judged at 40 resolved questions in each arm; review by 15 April 2027 (proposed)."
    );
  });
});

describe("ExperimentsView", () => {
  it("shows running tests first and hides finished ones behind a toggle", () => {
    render(<ExperimentsView experiments={parseRegister(FIXTURE)} registerRead />);
    expect(screen.getByRole("heading", { level: 1, name: "Experiments" })).toBeInTheDocument();
    expect(screen.getByTestId("running-count")).toHaveTextContent(
      "2 registered comparisons running now, 1 starting soon.",
    );
    const summary = screen.getByText(/Show finished experiments \(1\)/);
    const details = summary.closest("details") as HTMLDetailsElement;
    expect(details.open).toBe(false);
    expect(within(details).getByText("Adversarial counter-evidence block withheld")).toBeInTheDocument();
    fireEvent.click(summary);
    const cards = screen.getAllByTestId("experiment");
    expect(cards[0]).toHaveTextContent("Awaiting a decision");
  });

  it("says when the register cannot be read", () => {
    render(<ExperimentsView experiments={[]} registerRead={false} />);
    expect(screen.getByRole("status")).toHaveTextContent("could not be read");
  });
});

describe("experiment counts", () => {
  it("counts the overview's experiments and the register's comparisons apart", async () => {
    const { countOverviewExperiments, experimentsFigure } = await import("../../../lib/overview_sections");
    const fs = await import("node:fs");
    const path = await import("node:path");
    const md = fs.readFileSync(path.join(process.cwd(), "..", "docs", "fred_overview.md"), "utf-8");
    const n = countOverviewExperiments(md);
    expect(n).toBeGreaterThan(5);
    expect(experimentsFigure(17, 68)).toBe("17 experiments, 68 registered comparisons");
    expect(experimentsFigure(null, 1)).toBe("1 registered comparison");
    render(<ExperimentsView experiments={parseRegister(FIXTURE)} registerRead overviewExperiments={n} />);
    expect(screen.getByTestId("running-count")).toHaveTextContent(
      `${n} experiments running now, judged through 2 registered comparisons, 1 starting soon.`,
    );
  });
});
