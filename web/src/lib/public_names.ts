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
      "On the dashboard: the simple average of the ensemble members (ensemble_mean_v2) on Track 1 and the single model (track2_flash) on Track 2; conflict deaths show the published anchored blend (ensemble_anchored_v2 / track2_anchored_v2). The simple average scores better overall than the BayesMC blend, so the dashboard shows it; the pipeline's published map (pythia/primary_aggregate.py) and the Interpreter still name BayesMC (ensemble_bayesmc_v2) first.",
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
  log_score: {
    label: "Log score",
    plain:
      "Punishes a forecast hard for being confidently wrong. Lower is better.",
    technical:
      "Log loss: minus the natural log of the probability the forecast gave the band that happened. Range forecasts only; 0 is perfect and there is no upper limit.",
  },
  crps: {
    label: "CRPS",
    plain:
      "How far, in bands, the forecast's weight sat from what happened. Lower is better.",
    technical:
      "Ranked probability score (stored as crps): the mean squared gap between the forecast's and the outcome's cumulative probabilities over the ordered bands, divided by K − 1. Range 0 to 1; range forecasts only.",
  },
  weighted_blend: {
    label: "Weighted blend (BayesMC)",
    plain:
      "Another way of combining the models, weighting each by its past record. It scores a little worse than the simple average.",
    technical:
      "ensemble_bayesmc_v2: a Bayesian Monte Carlo pool of the member forecasts with calibration-weighted evidence and a flat Dirichlet prior. Still the first choice of the pipeline's published map; shown here for comparison.",
  },
  counts_forecast: {
    label: "How many people (counts)",
    plain:
      "Forecasts of how many people are affected, displaced, in crisis-level hunger or killed, given as chances for each range of numbers.",
    technical:
      "SPD questions (PA, FATALITIES, PHASE3PLUS_IN_NEED): a probability for each bucket, scored by multiclass Brier (0 to 2), log loss and RPS.",
  },
  alert_forecast: {
    label: "Yes-or-no alerts",
    plain: "Forecasts of the chance that an alert is raised in a month.",
    technical:
      "EVENT_OCCURRENCE questions: P(GDACS Orange or Red alert) per month, scored by binary Brier (0 to 1). Never averaged with the counts scores.",
  },
} as const satisfies Record<string, PublicName>;

export type GlossaryKey = keyof typeof GLOSSARY;

export function publicName(key: GlossaryKey): PublicName {
  return GLOSSARY[key];
}

export function isGlossaryKey(key: string): key is GlossaryKey {
  return Object.prototype.hasOwnProperty.call(GLOSSARY, key);
}

// ---------------------------------------------------------------------------
// Forecasters and benchmarks (Track record page, Dec 2026 prompt 4)
// ---------------------------------------------------------------------------

/** Public names for the stored model names a scores table shows. Anything
 *  not listed keeps its own name (formatModelName); external benchmarks not
 *  listed get a one-line meaning from BENCHMARK_MEANINGS. */
const FORECASTERS: Record<string, PublicName> = {
  ensemble_mean_v2: {
    label: "Fred's forecast",
    plain: "The simple average of Fred's AI models. The forecast the dashboard shows.",
    technical: "Simple average of ensemble members, ensemble_mean_v2.",
  },
  ensemble_bayesmc_v2: GLOSSARY.weighted_blend,
  track2_flash: {
    label: "Single model (Track 2)",
    plain: "The one cheaper AI model that forecasts the questions where no break is expected.",
    technical:
      "track2_flash: the Track 2 model's forecast; the stored name stays the same when the model behind it is swapped.",
  },
  __ext_climatology: GLOSSARY.usual_level,
  __ext_ref_pool_v2: GLOSSARY.history_reference,
  ref_pool_v2: GLOSSARY.history_reference,
  sibyl: GLOSSARY.sibyl,
};

/** Plain one-line meanings for the benchmarks that keep their own names. */
export const BENCHMARK_MEANINGS: Record<string, string> = {
  __ext_persistence: "Assumes next month looks like the last month seen.",
  __ext_uniform: "Gives every range of numbers the same chance: the know-nothing forecast.",
  __ext_views: "The ViEWS conflict forecasting project's own forecast of deaths.",
  __ext_count_bootstrap: "Replays the country's own past month-to-month changes from the last count.",
  __ext_count_bootstrap_banded: "Replays past month-to-month changes of countries at a similar level.",
  __ext_level_volatility: "Starts from the last month seen and spreads it by how much the country usually moves.",
  __ext_level_transition: "Starts from the last month seen and moves it as months at that level moved before.",
  __ext_conflictology12: "The share of the last 12 months that fell in each range of deaths.",
  __ext_ref_pool: "The first version of the history-based reference.",
  __ext_nowcast_pool: "The history-based reference, updated with a nowcast of the month in progress.",
  __ext_rc_conditional: "The history-based reference, tilted by what a break flag has meant before.",
  __ext_rc_conditional_shadow: "As above, using the shadow break check.",
  __ext_dr_event_ref: "A statistical chance of a drought alert from the country's alert record.",
  __ext_tc_event_ref: "A statistical chance of a cyclone alert from the season and basin record.",
  __ext_phase3_proj: "FEWS NET's or IPC's own projection of people in crisis-level hunger.",
};

const ANCHORED_RE = /^(ensemble|track2)_anchored_(v\d+|bin_v\d+|p3_v\d+)(_backfill)?$/;

/** The public name and tooltip text for a stored model name. */
export function forecasterName(model: string): PublicName & { isPublic: boolean } {
  const key = model.trim();
  const lower = key.toLowerCase();
  const known = FORECASTERS[key] ?? FORECASTERS[lower];
  if (known) return { ...known, isPublic: true };
  const anchored = ANCHORED_RE.exec(lower);
  if (anchored) {
    const backfill = Boolean(anchored[3]);
    return {
      label: backfill ? "Blended with history (tested on past questions)" : "Blended with history",
      plain: backfill
        ? "Fred's models blended with a history-based reference, rebuilt for past questions to test the blend."
        : GLOSSARY.blended.plain,
      technical: `${key}: ${GLOSSARY.blended.technical}${backfill ? " Backfill: built after the fact for past runs, with weights fitted only on outcomes known before each run." : ""}`,
      isPublic: true,
    };
  }
  if (key.startsWith("__ext_")) {
    const name = key.replace(/^__ext_/, "").replace(/_/g, " ");
    return {
      label: name.charAt(0).toUpperCase() + name.slice(1),
      plain: BENCHMARK_MEANINGS[key] ?? "A benchmark forecast built outside Fred's AI models.",
      technical: `External reference ${key}, scored on the same questions as Fred.`,
      isPublic: false,
    };
  }
  return { label: key, plain: "", technical: key, isPublic: false };
}
