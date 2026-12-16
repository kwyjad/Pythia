// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The Dec 2026 dashboard review (forecaster-fred.onrender.com, 15 Dec 2026):
// one regression test per web-side fault, named for the review item.

import React from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import SortableTable from "../../components/SortableTable";
import { tooltipPlacement } from "../../components/RiskIndexMap";
import CountriesTable from "../../app/countries/CountriesTable";
import CountryQuestionsTable from "../../app/countries/[iso3]/CountryQuestionsTable";
import { againstUsualLevel } from "../../app/interpreter/lib";
import { entryChangeLines } from "../../app/_home/format";
import { DEFAULT_FILTERS, sortRows } from "../../app/questions/filters";
import { displacementNotForecastNote } from "../conflict_displacement";
import { extractModelRationales, plainJargon } from "../forecast_rationale";
import { HOME_TITLE, TITLE_TEMPLATE, countryPageTitle, questionPageTitle } from "../page_titles";
import { hazardGroup, hazardLabel } from "../plain_titles";
import { GLOSSARY } from "../public_names";
import { formatScenario } from "../scenario_format";
import type { ForecastOverviewRow } from "../types";

describe("1. tables scroll on a phone instead of squeezing", () => {
  it("SortableTable defaults to auto layout and takes nowrap and a minimum width", () => {
    const { container } = render(
      <SortableTable
        columns={[{ key: "a", label: "A", render: (r: { a: string }) => r.a }]}
        rows={[{ a: "x" }]}
        rowKey={(r) => r.a}
        nowrap
        minWidthClassName="min-w-[560px]"
      />
    );
    const table = container.querySelector("table") as HTMLTableElement;
    expect(table.className).toContain("table-auto");
    expect(table.className).not.toContain("table-fixed");
    expect(table.className).toContain("whitespace-nowrap");
    expect(table.className).toContain("min-w-[560px]");
  });

  it("the Countries table hides Questions and Last scanned below md", () => {
    const { container } = render(
      <CountriesTable
        rows={[{ iso3: "PAK", country_name: "Pakistan", n_questions: 6, n_forecasted: 6 }]}
      />
    );
    const headers = Array.from(container.querySelectorAll("th"));
    const questions = headers.find((h) => h.textContent?.includes("Questions"));
    const scanned = headers.find((h) => h.textContent?.includes("Last scanned"));
    expect(questions?.className).toContain("hidden");
    expect(questions?.className).toContain("md:table-cell");
    expect(scanned?.className).toContain("hidden");
  });
});

describe("2. links use the site's link colour", () => {
  it("the ISO3 link is fred-primary, not sky-300", () => {
    render(<CountriesTable rows={[{ iso3: "PAK", n_questions: 1, n_forecasted: 1 }]} />);
    const link = screen.getByRole("link", { name: "PAK" });
    expect(link.className).toContain("text-fred-primary");
    expect(link.className).not.toContain("sky");
  });
});

describe("4. page titles end '| Fred'", () => {
  it("templates and builds specific titles", () => {
    expect(TITLE_TEMPLATE).toBe("%s | Fred");
    expect(HOME_TITLE).toBe("Fred: monthly AI forecasts of humanitarian impact");
    expect(countryPageTitle("pak", "Pakistan")).toBe("Pakistan");
    expect(countryPageTitle("xyz", null)).toBe("XYZ");
    expect(questionPageTitle("PAK_DR_PHASE3PLUS_IN_NEED_2027-01", "Pakistan")).toBe(
      "People in crisis-level hunger, Pakistan"
    );
    expect(questionPageTitle("SOM_ACE_FATALITIES_2027-01")).toBe("Conflict deaths, SOM");
  });
});

describe("6. the planning figure is against the usual level, not last month", () => {
  it("rewrites the stored pre-v6 phrases", () => {
    expect(
      againstUsualLevel(
        "The planning figure has risen, by 12.7 million more people; the contingency figure was already at the top of the scale."
      )
    ).toBe(
      "The planning figure is 12.7 million more people than usual; the contingency figure was already at the top of the scale."
    );
    expect(
      againstUsualLevel("and the planning figure has barely moved. The contingency figure has risen, by 5.9 million more people: the")
    ).toBe(
      "and the planning figure is close to the country's usual level. The contingency figure is 5.9 million more people than usual: the"
    );
    expect(againstUsualLevel("*What moved:* The planning figure has risen.")).not.toContain("has risen");
    // A stored pre-v6 sentence whose figure the API now renders "than usual".
    expect(againstUsualLevel("The planning figure has risen, by 12.7 million more people than usual; x")).toBe(
      "The planning figure is 12.7 million more people than usual; x"
    );
    // A v6 sentence is left alone.
    const v6 = "The planning figure is 2 million more people than usual.";
    expect(againstUsualLevel(v6)).toBe(v6);
  });
});

describe("10. the changes box describes the list beside it", () => {
  it("is generated from the entries, with full names", () => {
    const lines = entryChangeLines({
      entered: [
        { iso3: "TCD", hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED", country_name: "Chad" },
        { iso3: "SSD", hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED", country_name: "South Sudan" },
      ],
      stayed: [{ iso3: "PAK", hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED", country_name: "Pakistan" }],
      left: [
        { iso3: "YEM", hazard_code: "ACE", metric: "FATALITIES", country_name: "Yemen" },
        { iso3: "COG", hazard_code: "FL", metric: "EVENT_OCCURRENCE", country_name: "Republic of the Congo" },
      ],
    });
    expect(lines).toEqual([
      "New on this list: people in crisis-level hunger in Chad and South Sudan.",
      "Still on it: people in crisis-level hunger in Pakistan.",
      "No longer on it: conflict deaths in Yemen; chance of a flood alert in Republic of the Congo.",
    ]);
    expect(entryChangeLines(null)).toEqual([]);
  });
});

describe("11. All forecasts sorts by expected excess by default", () => {
  const row = (id: string, excess: number | null, ratio: number | null, binary = false): ForecastOverviewRow => ({
    question_id: id,
    run_id: "fc_1",
    iso3: id,
    hazard_code: "FL",
    metric: binary ? "EVENT_OCCURRENCE" : "PA",
    is_binary: binary,
    expected_excess: excess,
    usual_level_ratio: ratio,
  } as ForecastOverviewRow);

  it("ranks people above usual, not the multiple", () => {
    expect(DEFAULT_FILTERS.sort).toBe("excess");
    const rows = [row("ECU", 392_888, 52.9), row("PAK", 11_219_190, 1.85), row("BIN", null, null, true)];
    expect(sortRows(rows, DEFAULT_FILTERS.sort).map((r) => r.question_id)).toEqual(["PAK", "ECU", "BIN"]);
    expect(sortRows(rows, "above_usual")[0].question_id).toBe("ECU");
  });
});

describe("13. model rationales are labelled and in words", () => {
  const bundle = {
    forecast: {
      raw_spd: [
        { model_name: "claude-opus-5-5", human_explanation: "The prior centres on >=15M because the HS RC flag is up and the resolver history is thin." },
        { model_name: "claude-opus-5-5__raw", human_explanation: "The prior centres on >=15M because the HS RC flag is up and the resolver history is thin." },
        { model_name: "ensemble_mean_v2", human_explanation: "ensemble_meta: ok=5/5 failed=[]" },
        { model_name: "gpt-6.1-sol", human_explanation: "Recent values of 16M and projections of 17-18M raise the top band." },
      ],
    },
  };
  it("one entry per member, aggregates and copies left out", () => {
    expect(extractModelRationales(bundle).map((r) => r.model)).toEqual(["claude-opus-5-5", "gpt-6.1-sol"]);
  });
  it("puts the pipeline jargon into words", () => {
    expect(plainJargon("The prior centres on >=15M because the HS RC flag is up and the resolver history is thin.")).toBe(
      "The prior centres on 15 million or more because the break-check flag is up and the grading source history is thin."
    );
  });
});

describe("14. scenario headings read as words", () => {
  it("FoodSecurity reads Food security", () => {
    expect(formatScenario("FoodSecurity: cash transfers")).toEqual([
      { type: "h3", text: "Food security" },
      { type: "p", text: "cash transfers" },
    ]);
  });
});

describe("15. one hazard name per question; no empty chips", () => {
  it("splits drought alerts from hunger", () => {
    expect(hazardLabel("DR", "PHASE3PLUS_IN_NEED")).toBe("Hunger");
    expect(hazardLabel("DR", "EVENT_OCCURRENCE")).toBe("Drought");
    expect(hazardGroup("FL", "PA")).toBe("FL");
  });
  it("shows a chip only for a group with questions on show", () => {
    const rows = [
      { question_id: "PAK_DR_PHASE3PLUS_IN_NEED_2027-01", hazard_code: "DR", metric: "PHASE3PLUS_IN_NEED", target_month: "2027-06", first_forecast_month: "2027-01", last_forecast_month: "2027-06" },
      { question_id: "PAK_DR_EVENT_OCCURRENCE_2027-01", hazard_code: "DR", metric: "EVENT_OCCURRENCE", target_month: "2027-06", first_forecast_month: "2027-01", last_forecast_month: "2027-06" },
      // A flood question from an earlier run only.
      { question_id: "PAK_FL_PA_2026-10", hazard_code: "FL", metric: "PA", target_month: "2027-03", first_forecast_month: "2026-10", last_forecast_month: "2027-03" },
    ];
    render(<CountryQuestionsTable rows={rows} />);
    const names = screen.getAllByRole("button").map((b) => b.textContent);
    expect(names).toContain("Hunger");
    expect(names).toContain("Drought");
    expect(names).not.toContain("Floods");
    fireEvent.click(screen.getByLabelText("Show past runs"));
    expect(screen.getAllByRole("button").map((b) => b.textContent)).toContain("Floods");
    // The drought alert is not under Hunger.
    fireEvent.click(screen.getByRole("button", { name: "Hunger" }));
    expect(screen.queryByText("Chance of a drought alert")).toBeNull();
  });
});

describe("17. the missing displacement footnote is plain", () => {
  it("names dates in words and no source or code", () => {
    const note = displacementNotForecastNote("Pakistan", ["2027-06"]) ?? "";
    expect(note).toContain("January – June 2027");
    expect(note).not.toMatch(/IDMC|2027-06|window/);
    expect(displacementNotForecastNote("Pakistan", [])).toBeNull();
  });
});

describe("18. tooltip technical text carries no code identifiers", () => {
  it("has no table names, model ids or file paths", () => {
    for (const [key, entry] of Object.entries(GLOSSARY)) {
      expect(entry.technical, key).not.toMatch(/__ext_|_v2\b|track2_flash|\.py\b|EVENT_OCCURRENCE|PHASE3PLUS/);
    }
  });
});

describe("20. the map tooltip opens away from the legend", () => {
  it("opens up and to the left in the bottom-right corner", () => {
    expect(tooltipPlacement(380, 280, 400, 300)).toEqual({ right: 32, bottom: 32 });
    expect(tooltipPlacement(10, 10, 400, 300)).toEqual({ left: 22, top: 22 });
  });
});
