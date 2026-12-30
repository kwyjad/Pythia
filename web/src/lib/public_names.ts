// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The single source of the plain names the dashboard shows and the tooltip
// text behind them. Each entry carries a short `label`, a `plain` sentence
// for a newcomer, and a `technical` description for a researcher. Pages and
// tooltips read from here so one term never has two definitions on the site.
//
// The technical sentences describe what the code does now, in words: no
// code identifiers, table names or file paths (Dec 2026 review). When the
// pipeline changes (the published aggregate, the lead times, the routing),
// change them here.

export type PublicName = {
  label: string;
  plain: string;
  technical: string;
};

/** How many AI models the full panel has today. A test holds it to the
 *  ensemble in pythia/config.yaml. Pages about a past run count that run's own
 *  models instead. */
export const PANEL_SIZE_WORD = "four";

export const GLOSSARY = {
  fred_forecast: {
    label: "Fred's forecast",
    plain: "What Fred expects, from its AI models combined into one forecast.",
    technical:
      "The forecast shown on the home page, the country and question pages, All forecasts, the report and the map: on the full panel, the simple average of the panel's forecasts, which has the better record so far and is the pipeline's published forecast since 15 December 2026; on the single-model track, that model's forecast; for conflict deaths, the panel blended with the history-based reference. The weighted blend (BayesMC) is kept beside it in the detail views and the Track record tabs.",
  },
  track1: {
    label: "Full panel (Track 1)",
    plain:
      `Questions where a break from the usual pattern looks possible go to a panel of ${PANEL_SIZE_WORD} AI models.`,
    technical:
      `Track 1: questions the break check rates level 1 or above go to the full panel of ${PANEL_SIZE_WORD} models; their forecasts are pooled into one.`,
  },
  track2: {
    label: "Single model (Track 2)",
    plain:
      "Serious hazards where no break is expected are forecast by one cheaper AI model.",
    technical:
      "Track 2: questions rated serious by triage but level 0 on the break check, forecast by one model, without written scenarios.",
  },
  usual_level: {
    label: "Country's usual level",
    plain: "What the country's own history would predict for the same months.",
    technical:
      "Climatology benchmark: the spread of outcomes in the country's own record for that hazard and measure, using only data from before the forecast window.",
  },
  history_reference: {
    label: "History-based reference",
    plain:
      "A statistical forecast built only from past data. A tougher yardstick than the usual level.",
    technical:
      "Three quarters: the share of the country's last 12 complete months that fell in each range; one quarter: past month-to-month changes of countries at a similar level, replayed from the last count. Defined for conflict deaths.",
  },
  blended: {
    label: "Blended with history",
    plain:
      "Fred's models combined with the history-based reference, weighted by how each has done before.",
    technical:
      "Anchored forecast: a weight times the average of the models plus the rest times the history-based reference, for each group of months ahead. The weight is fitted on questions already checked and pulled toward a set value for each track until there is enough evidence.",
  },
  decision_point: {
    label: "Decision point",
    plain:
      "The latest month a response could still be prepared in time for the expected peak.",
    technical:
      "The peak month less a lead time for the hazard: 3 months for drought, 2 for conflict, 1 for floods and cyclones. The model writes the action; the date is computed.",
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
      "Brier score: squared difference between forecast probabilities and the outcome, summed across bands for a range forecast (0 to 2) or for a yes-or-no event (0 to 1). The two scales are never averaged together.",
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
      "Regime-change assessment: likelihood times magnitude gives a score; the level (0 to 3) is set by how likely a break is, and level 1 or above sends the question to the full panel.",
  },
  triage: {
    label: "Triage",
    plain: "A score of how serious a hazard is now. Low scores are not forecast.",
    technical:
      "A triage score (0 to 1) and tier from a model that reads current web sources. Hazards flagged by the break check skip it and go straight to the full panel.",
  },
  sibyl: {
    label: "Deep research (Sibyl)",
    plain:
      "An AI research agent that re-forecasts about 15 hard questions a month from the open web, as a second opinion.",
    technical:
      "Independent research trials per question (two by default), pooled with a history-based reference, then scored against the panel on the same questions.",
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
      "Ranked probability score: the squared gap between the forecast's and the outcome's running totals of probability over the ordered bands, averaged over the band edges. Range 0 to 1; range forecasts only.",
  },
  weighted_blend: {
    label: "Weighted blend (BayesMC)",
    plain:
      "Another way of combining the models, weighting each by its past record. It scores a little worse than the simple average.",
    technical:
      "A Bayesian pool of the panel's forecasts, giving more weight to models with a better past record and starting from an even spread. It is shown for comparison; the dashboard's headline figures use the simple average.",
  },
  counts_forecast: {
    label: "How many people (counts)",
    plain:
      "Forecasts of how many people are affected, displaced, in crisis-level hunger or killed, given as chances for each range of numbers.",
    technical:
      "Range forecasts (people affected, deaths, people in crisis-level hunger): a probability for each range of numbers, scored by Brier score (0 to 2), log score and ranked probability score.",
  },
  alert_forecast: {
    label: "Yes-or-no alerts",
    plain: "Forecasts of the chance that an alert is raised in a month.",
    technical:
      "Yes-or-no questions: the chance of an Orange or Red GDACS alert in each month, scored by the yes-or-no Brier score (0 to 1). Never averaged with the counts scores.",
  },
  ipc: {
    label: "IPC",
    plain:
      "The Integrated Food Security Phase Classification: the standard scale for how severe hunger is. Phase 3 means crisis.",
    technical:
      "IPC phases run from 1 (minimal) to 5 (famine). Fred's hunger questions count people in Phase 3 or worse, read from IPC and FEWS NET Current Situation analyses; where a source gives a range, the lower end is the figure.",
  },
  fews_net: {
    label: "FEWS NET",
    plain: "The Famine Early Warning Systems Network, which publishes food security outlooks.",
    technical:
      "FEWS NET publishes IPC-compatible Current Situation and Most Likely projections for about 30 countries. Fred resolves hunger questions on the Current Situation figure and shows the projection as context.",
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
    technical: "The simple average of the panel's forecasts, with every model weighted equally.",
  },
  ensemble_bayesmc_v2: GLOSSARY.weighted_blend,
  track2_flash: {
    label: "Single model (Track 2)",
    plain: "The one cheaper AI model that forecasts the questions where no break is expected.",
    technical:
      "The single-model track's forecast; its name stays the same when the model behind it is swapped.",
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

const ANCHORED_RE = /^(ensemble|track2)_anchored_(v\d+|bin_v\d+|p3_v\d+)(_backfill|_earned)?$/;

/** The public name and tooltip text for a stored model name. */
export function forecasterName(model: string): PublicName & { isPublic: boolean } {
  const key = model.trim();
  const lower = key.toLowerCase();
  const known = FORECASTERS[key] ?? FORECASTERS[lower];
  if (known) return { ...known, isPublic: true };
  const anchored = ANCHORED_RE.exec(lower);
  if (anchored) {
    const backfill = anchored[3] === "_backfill";
    if (anchored[3] === "_earned") {
      return {
        label: "Blended with history (earned weight only)",
        plain:
          "The same blend with the models given only the weight they earned on past questions. Not published; it shows what the minimum model share costs.",
        technical:
          "The published blend gives the models at least a quarter. This copy uses the fitted weight alone, on the same questions, so the difference between the two is the price of that minimum.",
        isPublic: true,
      };
    }
    return {
      label: backfill ? "Blended with history (tested on past questions)" : "Blended with history",
      plain: backfill
        ? "Fred's models blended with a history-based reference, rebuilt for past questions to test the blend."
        : GLOSSARY.blended.plain,
      technical: `${GLOSSARY.blended.technical}${backfill ? " Backfill: built after the fact for past runs, with weights fitted only on outcomes known before each run." : ""}`,
      isPublic: true,
    };
  }
  if (key.startsWith("__ext_")) {
    const name = key.replace(/^__ext_/, "").replace(/_/g, " ");
    return {
      label: name.charAt(0).toUpperCase() + name.slice(1),
      plain: BENCHMARK_MEANINGS[key] ?? "A benchmark forecast built outside Fred's AI models.",
      technical: "A reference forecast built outside Fred's AI models, scored on the same questions as Fred.",
      isPublic: false,
    };
  }
  return { label: key, plain: "", technical: "A forecast stored under this name.", isPublic: false };
}
