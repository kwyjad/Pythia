// Pythia / Copyright (c) 2025 Kevin Wyjad
// A December 2026 report, trimmed: two worsening entries and one stable one.

import type { InterpreterReport } from "../../../lib/types";

export const DEC_RUN = `fc_${Date.UTC(2026, 11, 13, 6) / 1000}`;

export const decemberReport = (): InterpreterReport => {
  const content = {
    schema_version: "1",
    template_version: "v5",
    kind: "combined" as const,
    headline: "Hunger in Sudan and Pakistan is forecast to rise sharply.",
    run_summary:
      "Fred forecast 190 questions in 120 countries. Five need attention. A third sentence that is cut.",
    attention: [
      {
        rank: 1,
        reason_code: "large_impact_nominal" as const,
        iso3: "SDN",
        country_name: "Sudan",
        hazard_code: "DR",
        metric: "PHASE3PLUS_IN_NEED",
        category: "worsening" as const,
        hazard_family: "climate" as const,
        question_ids: ["SDN_DR_PHASE3PLUS_IN_NEED_2027-01"],
        planning_sentence: "about 25 million people in crisis-level hunger in January 2027.",
        what_the_model_was_reacting_to:
          "Fighting around El Fasher continues. Markets are closed. Rains failed in the west.",
        decision_point: { action: "Decide whether to preposition food stocks.", deadline_month: "2026-10" },
        lead_time_months: 3,
        impacts: ["Famine conditions spread."],
        operational_challenges: ["Access is blocked."],
      },
      {
        rank: 2,
        reason_code: "base_rate_deviation" as const,
        iso3: "PAK",
        country_name: "Pakistan",
        hazard_code: "DR",
        metric: "PHASE3PLUS_IN_NEED",
        category: "worsening" as const,
        hazard_family: "climate" as const,
        question_ids: ["PAK_DR_PHASE3PLUS_IN_NEED_2027-01"],
        planning_sentence: "about 12 million people in crisis-level hunger by June 2027.",
        decision_point: { action: "Decide whether to scale up cash transfers.", deadline_month: "2027-03" },
        lead_time_months: 3,
      },
      {
        rank: 3,
        reason_code: "large_impact_nominal" as const,
        iso3: "YEM",
        country_name: "Yemen",
        hazard_code: "ACE",
        metric: "FATALITIES",
        category: "stable_major" as const,
        hazard_family: "conflict" as const,
        question_ids: ["YEM_ACE_FATALITIES_2027-01"],
        why_it_stands_out: "Deaths stay near 300 a month. Nothing suggests a change.",
        decision_point: { action: "Keep the trauma response funded.", deadline_month: "2027-02" },
        lead_time_months: 2,
      },
    ],
    changes_since_last_run: ["Pakistan joined the list."],
    performance: { plain_summary: "Past forecasts have been checked." },
  };
  return {
    interpretation_id: "int_combined_x_v1",
    kind: "combined",
    run_id: DEC_RUN,
    hs_run_id: "hs_20261213T041422",
    scored_run_id: null,
    version: 1,
    template_version: "v5",
    model_name: "claude-opus-5-5",
    thinking_level: "high",
    status: "ok",
    cost_usd: 1,
    input_tokens: 1,
    output_tokens: 1,
    created_at: "2026-12-13T08:00:00",
    is_test: false,
    content,
    content_resolved: content,
  };
};
