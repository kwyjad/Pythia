// Pythia
// Copyright (c) 2025 Kevin Wyjad
// Licensed under the Pythia Non-Commercial Public License v1.0.
// See the LICENSE file in the project root for details.

// The shared plain-language score/metric glossary. One copy, two consumers:
// the Performance page tooltips and the Interpreter page glossary — moved
// here (from PerformancePanel's module-private constants) so the two can
// never drift. Keep in sync with pythia/tools/compute_scores.py and
// web/src/app/performance/AboutScores.tsx's long-form copy.

export const TOOLTIP_BRIER_SPD =
  "Multiclass Brier score for range forecasts (people affected, deaths, people in crisis-level hunger). " +
  "Lower is better. Range: 0 (perfect) to 2. Not comparable to Binary Brier.";

export const TOOLTIP_BRIER_BINARY =
  "Brier score for yes-or-no alert questions: (forecast probability − outcome)². " +
  "Lower is better. Range: 0 (perfect) to 1. Structurally near-zero for rare events " +
  "correctly forecast as unlikely. Not comparable to SPD Brier — the two families " +
  "are never averaged together.";

export const TOOLTIP_LOG =
  "Logarithmic scoring rule. Lower is better. Heavily penalises confident wrong predictions. Range: 0 (perfect) to +∞.";

export const TOOLTIP_CRPS =
  "Normalized Ranked Probability Score (the discrete form of CRPS): squared cumulative-distribution error across the ordered buckets, divided by K−1. Lower is better. Range: 0 (perfect) to 1 (all probability in the bucket farthest from the outcome).";

export const TOOLTIP_SAMPLES =
  "Number of individual scored data points (question × horizon combinations). Each question can produce multiple samples across different forecast horizons.";

export const TOOLTIP_EXTERNAL_BENCHMARK =
  "ViEWS (Violence & Impacts Early-Warning System) is an external conflict fatality " +
  "forecasting model from Uppsala University that produces monthly point forecasts " +
  "(expected fatality counts) for every country at lead times of 1–6 months — the " +
  "same horizons Fred uses.\n\n" +
  "Scoring method: ViEWS point forecasts are converted into synthetic 7-bucket " +
  "probability distributions using a log-normal model. Given a point forecast of X " +
  "fatalities, we construct a log-normal distribution with E[X] = point forecast and " +
  "integrate over Fred’s fatality bucket boundaries (0, 1–4, 5–24, 25–99, 100–499, 500–999, ≥1000) " +
  "to get bucket probabilities. These synthetic SPDs are then scored with the same " +
  "Brier, Log Loss, and CRPS functions used for Fred’s own models.\n\n" +
  "The log-normal spread parameter (σ) controls how uncertain the synthetic SPD is " +
  "around the point forecast. It is periodically optimized to minimize ViEWS’s Brier " +
  "score against resolved outcomes.\n\n" +
  "Purpose: This lets us directly compare ViEWS accuracy against Fred’s ensemble and " +
  "individual models on the same scale. The comparison also feeds back into Fred’s " +
  "calibration advice — if ViEWS outperforms the ensemble, forecasting models are " +
  "told to anchor more strongly on ViEWS conflict forecasts when they are provided as input.";

// --- Interpreter-page additions (deviation metrics + reference forecasters).
// Definitions mirror pythia/tools/compute_deviation.py and score_baselines.py.

export const TOOLTIP_JS_VS_BASERATE =
  "Jensen–Shannon divergence between the published forecast distribution " +
  "(averaged over the six window months) and the base-rate anchor the " +
  "forecaster was shown at prompt time. 0 = the forecast came back at the " +
  "base rate; the maximum (ln 2) = total disagreement. Shown as a share of " +
  "that maximum.";

export const TOOLTIP_LOG_EV_RATIO =
  "ln(expected impact of the forecast ÷ expected impact of the base rate), " +
  "signed: positive = the forecast expects MORE impact than history alone " +
  "would suggest, negative = less.";

export const TOOLTIP_EIV =
  "Expected impact value over the six-month window: the probability-weighted " +
  "bucket midpoints, blended with the same surge formula the risk index " +
  "uses. Binary event questions have no impact centroid, so no EIV.";

export const TOOLTIP_ATTENTION =
  "Blended attention rank across four orderings: deviation from base rate, " +
  "nominal expected impact, per-capita expected impact (with an absolute " +
  "floor so small islands don't dominate), and disagreement between the " +
  "Horizon Scanner's regime-change view and the ensemble's deviation.";

export const TOOLTIP_SKILL =
  "skill = 1 − (model score ÷ climatology score), computed per score family " +
  "and score type against the country's usual level (the climatology " +
  "forecast). Positive = beat the base rate; zero = matched it; negative = " +
  "lost to it. Track 1 and Track 2 are disjoint populations — compare each " +
  "track against its own climatology, never raw scores across tracks.";

// --- The plain-English copy the monthly report prints -----------------------
// Mirrored verbatim in interpreter/performance.py (SCORE_EXPLANATIONS) and
// pinned by interpreter/tests/test_performance.py, so the PDF and the
// dashboard can never explain the same score two different ways. The tooltips
// above stay technical for the Performance page; these are for a reader who
// has never seen a Brier score.
export const REPORT_SCORE_EXPLANATIONS: Array<{ term: string; text: string }> = [
  {
    term: "Brier score",
    text:
      "How far the forecast sat from what happened, squared and averaged. " +
      "Lower is better, and zero is perfect. It rewards a forecast that put " +
      "its weight in the right place and punishes one that was confident " +
      "and wrong.",
  },
  {
    term: "Log loss",
    text:
      "The same idea, but far harsher on confidence. A forecast that ruled " +
      "something out and then watched it happen scores very badly indeed. " +
      "Lower is better.",
  },
  {
    term: "Ranked probability score",
    text:
      "Brier's cousin for questions about size. It gives partial credit for " +
      "being close: a forecast that expected the band next door scores " +
      "better than one that expected the other end of the scale. Lower is " +
      "better.",
  },
  {
    term: "Skill",
    text:
      "The score set against what you would have got by assuming a normal " +
      "year. Above zero means the system beat that; below zero means it " +
      "lost to it. This is the number that says whether the forecasting was " +
      "worth doing.",
  },
];

export const SCORE_GLOSSARY: Array<{ term: string; plain: string; text: string }> = [
  { term: "SPD Brier", plain: "The error of a forecast across ranges of figures; lower is better.", text: TOOLTIP_BRIER_SPD },
  { term: "Binary Brier", plain: "The error of a yes-or-no forecast; lower is better.", text: TOOLTIP_BRIER_BINARY },
  { term: "Log loss", plain: "Punishes being confident and wrong; lower is better.", text: TOOLTIP_LOG },
  { term: "CRPS (RPS)", plain: "How far off the forecast was, counting near misses as partly right; lower is better.", text: TOOLTIP_CRPS },
  { term: "Skill vs climatology", plain: "How much less error Fred made than the country's usual level.", text: TOOLTIP_SKILL },
  { term: "Deviation from base rate", plain: "How different the forecast is from the country's usual pattern.", text: TOOLTIP_JS_VS_BASERATE },
  { term: "Expected impact (EIV)", plain: "The number of people Fred expects to be affected, on average.", text: TOOLTIP_EIV },
  { term: "Direction (log EV ratio)", plain: "Whether the forecast is above or below the usual level, and by how much.", text: TOOLTIP_LOG_EV_RATIO },
  { term: "Attention rank", plain: "Where a forecast stands in the order of what needs attention.", text: TOOLTIP_ATTENTION },
];

// Conflict displacement (ACE/PA) questions IDMC cannot score fairly
// (Oct 2026). A month resolves only when IDMC reports it for a country it
// does not report every month, so those resolved months are a selected
// sample. Keep in sync with pythia/tools/scoring_class.py INDICATIVE_REASON.
export const ACE_PA_INDICATIVE_NOTE =
  "Conflict displacement: the forecast stands, but for some countries it cannot be " +
  "marked, because no source reports them most months. A month resolves on IDMC " +
  "first, then a figure OCHA or a UN agency reported, then the rise in IOM DTM's " +
  "displaced count (a floor). Only countries with a figure from any of them in at " +
  "least 8 of the 12 months before a month are scored (a month answered by DTM alone " +
  "does not count); the rest are indicative and kept out of calibration and the skill " +
  "figures. A country that reaches 8 months only with the OCHA/UN figures is kept out " +
  "too until six of its months have resolved.";

export function isAcePa(hazard: string | null | undefined, metric: string | null | undefined): boolean {
  return (hazard || "").toUpperCase() === "ACE" && (metric || "").toUpperCase() === "PA";
}

// --- Performance page (Nov 2026 overhaul) ------------------------------------
// Copy for the headline cards, the time series and the skill bars. Keep the
// thresholds named here in step with web/src/lib/performance_data.ts.

export const TOOLTIP_LOWER_IS_BETTER =
  "Brier, Log Loss and CRPS are all lower-is-better: 0 is a perfect forecast.";

export const TOOLTIP_MODELS_KPI =
  "Individual LLM forecasters with at least one scored question. Not counted: " +
  "the ensemble aggregates (mean, BayesMC), the Track 2 aggregate row, Sibyl " +
  "(deep research), the external reference forecasters (climatology, " +
  "persistence, ViEWS and the rest) and the recalibration copies " +
  "(uncorrected / shadow).";

export const TOOLTIP_PAIRED_REFERENCE =
  "The line under each value compares the ensemble with the toughest external " +
  "reference forecaster for that family, on the questions and horizons BOTH " +
  "scored (paired), so the two numbers describe the same forecasts. Green: " +
  "the ensemble scored lower (better). Red: the reference did. The large value " +
  "above it covers every scored question, so it can differ from the paired one.";

export const NA_BINARY_SCORE_TYPE =
  "Yes-or-no forecasts get one score only, the Brier score. The other two apply " +
  "to forecasts over ranges of figures.";

export const NA_BINARY_ENSEMBLE =
  "Yes-or-no forecasts are scored for Fred's forecast (the simple average) only. " +
  "Pick it to see the figure.";

export const NA_NO_SCORES =
  "Nothing checked yet. Scores appear once forecasts are checked against what happened.";

export const TOOLTIP_SCORES_OVER_TIME =
  "The ensemble's score by forecast month: the month the forecasting run took " +
  "place, not the month the outcome happened. A month's value moves as more of " +
  "its six horizons resolve. The dashed benchmark is paired: each month it " +
  "covers only the questions both the ensemble and the reference scored.";

export const LEGEND_LOW_N =
  "Hollow point and dashed segment: fewer than 10 scored questions in that " +
  "month, so the value is still unsettled.";

export const TOOLTIP_SKILL_BAR =
  "Skill vs climatology = 1 − model score ÷ climatology score, on the questions " +
  "and horizons the model actually forecast (paired), using the score shown " +
  "beside the table's selector. Right and green: the model beat the base rate. " +
  "Left and red: it lost to it. Paired because models cover very different " +
  "question sets, so their raw scores cannot be compared across rows. A hatched " +
  "bar rests on fewer than 30 paired questions.";

export const TOOLTIP_ACTIVE_MODEL =
  "Active: in the current forecasting lineup (a voting ensemble member or the " +
  "Track 2 model). A model new to the lineup shows no scores until its first " +
  "forecasts resolve: resolutions and scores run on the 11th of each month, for " +
  "the months that have ended. Until then its row reads \"awaiting first scores\". " +
  "\"Superseded by\" marks the version an active model replaced; its record " +
  "still seeds the new version's calibration weight, so its skill bar stays. " +
  "Retired: an older model with no successor in the lineup, kept for the record.";

export const TOOLTIP_TRACK2_NAME =
  "Track 2: one fast model forecasts each question with no regime-change flag. " +
  "Its forecasts keep one name whichever model backs the role, so the record " +
  "spans model swaps.";

export const TOOLTIP_TRACK_SPLIT =
  "Breakdown of scored questions by track. Track 1 = full ensemble; Track 2 = " +
  "a single fast model. The Track 2 forecasts keep one name whichever model " +
  "backs it, so the record spans model swaps. Older questions predate this " +
  "split and are counted only in Scored " +
  "Questions above.";

// Plain halves for the two-part tooltips (Dec 2026 post-redesign review): one
// or two short sentences for a newcomer, the TOOLTIP_* text beside it as the
// technical half.
export const PLAIN_SAMPLES = "How many question-and-month pairs were checked.";
export const PLAIN_EXTERNAL_BENCHMARK =
  "A forecast made outside Fred, used to see whether Fred does better.";
export const PLAIN_MODELS_KPI = "How many AI models have had a forecast checked.";
export const PLAIN_TRACK2_NAME = "Questions forecast by one cheaper AI model.";
export const PLAIN_TRACK_SPLIT = "How many checked questions came from each track.";
export const PLAIN_RESOLVED_QUESTIONS = "Questions with at least one month checked against what happened.";
export const TOOLTIP_RESOLVED_QUESTIONS =
  "Questions with at least one resolved horizon (ground truth from the Resolver). " +
  "Excludes blocked hazards (DI/HW/CU/ACO). Pending questions whose earliest horizon is " +
  "in the future are not counted here.";
export const PLAIN_SCORED_QUESTIONS = "Questions that have received a score.";
export const TOOLTIP_SCORED_QUESTIONS =
  "Distinct questions with at least one row in the scores table. Includes legacy " +
  "pre-Track questions that don't carry a track tag.";
