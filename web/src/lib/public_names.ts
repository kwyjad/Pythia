// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The single source of the plain names the dashboard shows and the tooltip
// text behind them. Each entry carries a short `label`, a `plain` sentence
// for a newcomer, and a `technical` description for a researcher. Pages and
// tooltips read from here so one term never has two definitions on the site.
//
// The technical sentences describe what the code does now; when the pipeline
// changes (pythia/primary_aggregate.py, interpreter/config.py, the routing),
// change them here.

export type PublicName = {
  label: string;
  plain: string;
  technical: string;
};

export const GLOSSARY = {
  fred_forecast: {
    label: "Fred's forecast",
    plain: "What Fred expects, from its AI models combined into one forecast.",
    technical:
      "The published forecast, chosen per hazard, measure and track by pythia/primary_aggregate.py. Track 1 publishes the BayesMC aggregate of the ensemble members (ensemble_bayesmc_v2), falling back to their simple average (ensemble_mean_v2); Track 2 publishes the single model (track2_flash). Since the 13 Dec 2026 run conflict deaths publish the anchored blend (ensemble_anchored_v2 / track2_anchored_v2) on both tracks.",
  },
  track1: {
    label: "Full panel (Track 1)",
    plain:
      "Questions where a break from the usual pattern looks possible go to a panel of five AI models.",
    technical:
      "Track 1: questions routed by the regime-change assessment (RC level 1 or above) to the full five-member ensemble; the members' forecasts are pooled into one aggregate.",
  },
  track2: {
    label: "Single model (Track 2)",
    plain:
      "Serious hazards where no break is expected are forecast by one cheaper AI model.",
    technical:
      "Track 2: priority-tier triaged questions at RC level 0, forecast by one model (stored as track2_flash), without scenarios.",
  },
  usual_level: {
    label: "Country's usual level",
    plain: "What the country's own history would predict for the same months.",
    technical:
      "Climatology benchmark (__ext_climatology): the base-rate distribution from the country's historical record for that hazard and measure, using only data from before the forecast window.",
  },
  history_reference: {
    label: "History-based reference",
    plain:
      "A statistical forecast built only from past data. A tougher yardstick than the usual level.",
    technical:
      "Reference pool v2 (ref_pool_v2): 0.75 × the country's last 12 complete months as bucket shares plus 0.25 × a size-banded bootstrap of count changes. Currently defined for conflict deaths.",
  },
  blended: {
    label: "Blended with history",
    plain:
      "Fred's models combined with the history-based reference, weighted by how each has done before.",
    technical:
      "Anchored forecast (ensemble_anchored_v2): w × member mean + (1 − w) × ref_pool_v2 per horizon group, with w fitted on resolved questions and shrunk toward a per-track target.",
  },
  decision_point: {
    label: "Decision point",
    plain:
      "The latest month a response could still be prepared in time for the expected peak.",
    technical:
      "Peak horizon month minus a per-hazard lead time (interpreter/config.py: drought 3, conflict 2, flood and cyclone 1 month). The model writes the action; the date is computed.",
  },
  planning_figure: {
    label: "Most likely figure",
    plain: "The middle of the forecast range.",
    technical:
      "Median (p50) of the forecast distribution in the peak month, interpolated within the bucket.",
  },
  bad_case_figure: {
    label: "Bad-case figure",
    plain: "A worse outcome with about a 1 in 10 chance of being exceeded.",
    technical:
      "90th percentile (p90) of the forecast distribution in the peak month.",
  },
  brier: {
    label: "Error",
    plain:
      "How far a forecast was from what happened. 0 is perfect; lower is better.",
    technical:
      "Brier score: squared difference between forecast probabilities and the outcome, summed across bands for a range forecast (SPD Brier, 0 to 2) or for a yes/no event (binary Brier, 0 to 1). The two scales are never averaged together.",
  },
  skill: {
    label: "Skill vs usual level",
    plain:
      "How much less error than the usual level. +10% means 10% less error; a minus sign means history did better.",
    technical:
      "Brier skill score against climatology: 1 − (model Brier ÷ climatology Brier), on the questions and months both scored.",
  },
  regime_change: {
    label: "Break check",
    plain:
      "A check on whether the coming months may break from the usual pattern, and by how much.",
    technical:
      "Regime-change (RC) assessment: likelihood × magnitude gives an RC score; the level (0 to 3) is set by likelihood thresholds and decides routing to Track 1.",
  },
  triage: {
    label: "Triage",
    plain: "A score of how serious a hazard is now. Low scores are not forecast.",
    technical:
      "Horizon-scan triage score (0 to 1) and tier from a web-grounded model. Hazards flagged by the break check skip it and go straight to Track 1.",
  },
  sibyl: {
    label: "Deep research (Sibyl)",
    plain:
      "An AI research agent that re-forecasts about 15 hard questions a month from the open web, as a second opinion.",
    technical:
      "Sibyl: independent deep-research agent trials per question (two by default), pooled with a history reference, then scored against the ensemble on the same questions.",
  },
} as const satisfies Record<string, PublicName>;

export type GlossaryKey = keyof typeof GLOSSARY;

export function publicName(key: GlossaryKey): PublicName {
  return GLOSSARY[key];
}

export function isGlossaryKey(key: string): key is GlossaryKey {
  return Object.prototype.hasOwnProperty.call(GLOSSARY, key);
}
