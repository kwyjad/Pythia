export type VersionResponse = {
  latest_hs_run_id?: string | null;
  latest_hs_created_at?: string | null;
  latest_data_at?: string | null;
  latest_calibration_at?: string | null;
  latest_scores_at?: string | null;
  manifest?: Record<string, unknown> | null;
  // Interpreter PDF on the release (Phase 6): the publish workflow stamps
  // these into manifest.json, and /v1/version passes manifest keys through.
  interpreter_report_url?: string | null;
  interpreter_report_asset?: string | null;
  // e.g. "report__2026-08__v10.pdf" — the version the RELEASE carries. The
  // page compares it against the newest version the API can serve, because
  // a v10 download button beside a v9 report tells the reader nothing.
  interpreter_report_versioned_asset?: string | null;
  // The DB the API serves against the newest release it has seen
  // (pythia/api/db_sync.py::get_sync_status). in_sync === false means the
  // dashboard is behind what was published.
  sync_status?: {
    last_error?: string | null;
    last_ok_at?: string | null;
    last_attempt_at?: string | null;
    manifest_key?: string | null;
    downloaded_key?: string | null;
    in_sync?: boolean | null;
  } | null;
};

export type DiagnosticsSummaryResponse = {
  questions_by_status?: Array<{ status?: string | null; n?: number | null }>;
  questions_with_forecasts?: number | null;
  questions_with_resolutions?: number | null;
  questions_with_scores?: number | null;
  latest_hs_run?: Record<string, unknown> | null;
  latest_calibration?: Record<string, unknown> | null;
};

export type DiagnosticsKpiScope = {
  label: string;
  questions: number;
  forecasts: number;
  countries?: number;
  countries_triaged?: number;
  countries_total?: number;
  countries_with_forecasts?: number;
  resolved_questions: number;
  forecasts_by_hazard: Record<string, number>;
};

export type ForecastRun = {
  run_id: string;
  started_at: string | null;
  n_questions: number;
  is_latest: boolean;
  is_test?: boolean;
};

export type DiagnosticsKpiScopesResponse = {
  available_months: Array<{
    year_month: string;
    label: string;
    is_latest: boolean;
  }>;
  available_runs?: ForecastRun[];
  selected_month: string | null;
  selected_run_id?: string | null;
  scopes: Record<string, DiagnosticsKpiScope>;
  explanations?: string[] | null;
  diagnostics?: Record<string, unknown> | null;
  notes?: string[] | null;
};

export type RiskIndexResponse = {
  metric: "PA" | "FATALITIES" | "EVENT_OCCURRENCE" | "PHASE3PLUS_IN_NEED" | string;
  target_month: string | null;
  horizon_m?: number | null;
  normalize?: boolean | null;
  rows?: RiskIndexRow[];
  metric_type?: "binary" | "spd" | null;
  // Countries with a conflict-deaths question but no conflict displacement
  // question (asked only where IDMC reports regularly).
  conflict_displacement_not_forecast?: { iso3: string; country_name?: string | null }[];
  conflict_displacement_note?: string | null;
};

export type RiskView =
  | "ALL_METRICS_SUMMARY"
  | "PA_EIV"
  | "PA_PC"
  | "FATALITIES_EIV"
  | "FATALITIES_PC"
  | "EVENT_OCCURRENCE"
  | "PHASE3PLUS_EIV"
  | "PHASE3PLUS_PC";

export type CountriesRow = {
  iso3: string;
  n_questions: number;
  n_forecasted: number;
  country_name?: string | null;
  last_triaged?: string | null;
  last_forecasted?: string | null;
  highest_rc_level?: number | null;
  highest_rc_score?: number | null;
  in_country_list?: boolean;
};

export type CountriesResponse = {
  rows: CountriesRow[];
};

export type RiskIndexRow = {
  iso3: string;
  country_name?: string | null;
  conflict_displacement_forecast?: boolean | null;
  n_hazards_forecasted?: number | null;
  m1?: number | null;
  m2?: number | null;
  m3?: number | null;
  m4?: number | null;
  m5?: number | null;
  m6?: number | null;
  total?: number | null;
  expected_value?: number | null;
  population?: number | null;
  m1_pc?: number | null;
  m2_pc?: number | null;
  m3_pc?: number | null;
  m4_pc?: number | null;
  m5_pc?: number | null;
  m6_pc?: number | null;
  total_pc?: number | null;
  per_capita?: number | null;
  metric_type?: "binary" | "spd" | null;
};

export type RunSummaryHazardBreakdown = {
  hazard_code: string;
  count: number;
};

export type RunSummaryMetric = {
  metric: string;
  label: string;
  questions: number;
  countries: number;
  hazards: RunSummaryHazardBreakdown[];
};

export type RunSummaryRcByHazard = {
  hazard_code: string;
  L0: number;
  L1: number;
  L2: number;
  L3: number;
};

export type RunSummaryResponse = {
  run_id: string | null;
  hs_run_id: string | null;
  /** False when no run matched the current include_test filter (empty state). */
  has_run?: boolean;
  updated_at: string | null;
  coverage: {
    countries_scanned: number;
    hazard_pairs_assessed: number;
    seasonal_screenouts: number;
    acled_low_activity: number;
    pairs_with_questions: number;
    total_questions: number;
    countries_with_forecasts: number;
    countries_no_questions: number;
    triaged_quiet: number;
  };
  metrics: RunSummaryMetric[];
  rc_assessment: {
    total_assessed: number;
    levels: { L0: number; L1: number; L2: number; L3: number };
    l1_plus_rate: number;
    by_hazard: RunSummaryRcByHazard[];
    countries_by_level: { L1: number; L2: number; L3: number };
  };
  tracks: {
    track1: { questions: number; countries: number; models: number };
    /** model = specific Track 2 model id (e.g. "gemini-3.6-flash") from config. */
    track2: { questions: number; countries: number; model?: string | null };
  };
  ensemble: { expected: number; ok: number };
  cost: {
    total_usd: number;
    total_tokens: number;
    /**
     * Rows add up to total_usd to the cent. search_usd is the part of a row
     * spent on web search (Brave); llm_usd the rest. Both absent on older APIs.
     */
    by_phase: Array<{
      phase: string;
      label: string;
      cost_usd: number;
      search_usd?: number;
      llm_usd?: number;
    }>;
    /** Web search (Brave) across the whole run; absent on older APIs. */
    search_usd?: number;
  };
  llm_health: {
    total_calls: number;
    errors: number;
    error_rate: number;
  };
  performance: {
    resolved_questions: number;
    total_questions: number;
    brier: { avg: number | null; median: number | null };
    log: { avg: number | null; median: number | null };
    crps: { avg: number | null; median: number | null };
  };
  /** Parallel deep-research track coverage; null when no Sibyl run exists. */
  sibyl?: {
    sibyl_run_id: string;
    budget_capped: boolean;
    /** Trial loop stopped at SIBYL_MAX_RUNTIME_MIN; absent on older APIs. */
    time_capped?: boolean;
    n_skipped_time_cap?: number;
    run_cost_usd: number;
    opus_cost_usd: number;
    brave_cost_usd: number;
    /** Haiku document extraction; absent on older APIs. */
    extraction_cost_usd?: number;
    /** Shadow-arm trials (their model calls and searches); absent on older APIs. */
    shadow_cost_usd?: number;
    n_selected: number;
    n_forecast: number;
    n_skipped: number;
    n_skipped_budget_cap: number;
    k: number;
    aggregation: string | null;
  } | null;
};

export type QuestionsResponse = {
  rows: Array<{
    question_id: string;
    hs_run_id?: string | null;
    iso3: string;
    hazard_code: string;
    metric: string;
    target_month: string;
    window_start_date?: string | null;
    forecast_date?: string | null;
    forecast_horizon_max?: number | null;
    eiv_total?: number | null;
    eiv_peak?: number | null;
    triage_score?: number | null;
    triage_tier?: string | null;
    triage_need_full_spd?: boolean | null;
    triage_date?: string | null;
    regime_change_likelihood?: number | null;
    regime_change_direction?: string | null;
    regime_change_magnitude?: number | null;
    regime_change_score?: number | null;
    regime_change_level?: number | null;
    status?: string | null;
    wording?: string | null;
    track?: number | null;
  }>;
};

/**
 * Brier score family. `binary` = EVENT_OCCURRENCE (range 0-1); `spd` =
 * multiclass PA/FATALITIES/PHASE3PLUS_IN_NEED (range 0-2). The two are on
 * different scales and must never be averaged together. Optional because a
 * frontend build may be deployed ahead of the API that adds the field.
 */
export type ScoreFamily = "binary" | "spd";

export type PerformanceSummaryRow = {
  hazard_code: string;
  metric: string;
  score_family?: ScoreFamily;
  score_type: string;
  model_name: string | null;
  n_samples: number;
  n_questions: number;
  avg_value: number | null;
  median_value: number | null;
  resolution_rate?: number | null;
  n_scored?: number | null;
  n_total?: number | null;
};

export type PerformanceRunRow = {
  forecaster_run_id: string | null;
  hs_run_id: string;
  run_date: string | null;
  hazard_code: string;
  metric: string;
  score_family?: ScoreFamily;
  score_type: string;
  model_name: string | null;
  n_samples: number;
  n_questions: number;
  avg_value: number | null;
  median_value: number | null;
};

export type ResolutionRateRow = {
  hazard_code: string;
  metric: string;
  total_questions: number;
  resolved_questions: number;
  skipped_questions: number;
  /**
   * Questions whose earliest horizon (window_start_date) is after the
   * resolution pipeline's calendar cutoff (previous complete month). These
   * are structurally unresolvable until the calendar advances — typically
   * brand-new questions from the latest epoch. The dashboard uses this to
   * distinguish a "waiting for first horizon" state from a real 0% scored.
   * Optional for backward compatibility with older API versions.
   */
  pending_too_new?: number;
  resolution_rate: number;
};

export type ResolutionRatesResponse = {
  rows: ResolutionRateRow[];
};

/** A left model against a right model on the cells BOTH scored (Nov 2026).
 *  ``model_*`` is the left side, ``reference_*`` the right; ``month`` only in
 *  the time series. Lower is better for every score type. */
export type PairedScoreRow = {
  month?: string;
  model_name: string;
  reference: string;
  score_family: ScoreFamily;
  score_type: string;
  n_samples: number;
  n_questions: number;
  model_avg: number | null;
  model_median: number | null;
  reference_avg: number | null;
  reference_median: number | null;
};

/** A model the current profile forecasts with, named as scores names it. */
export type ActiveModel = {
  model_id: string;
  model_name: string;
  role: "ensemble" | "track2";
  /** llm.model_families key; absent from an older API, null outside a family. */
  family?: string | null;
  /** Earlier versions of the family, newest first, as their scores name them. */
  predecessors?: string[];
};

export type PerformanceTimeseriesRow = {
  month: string;
  score_family: ScoreFamily;
  score_type: string;
  model_name: string;
  n_samples: number;
  n_questions: number;
  avg_value: number | null;
  median_value: number | null;
};

export type PerformanceTimeseriesResponse = {
  month_basis: "forecast_month";
  rows: PerformanceTimeseriesRow[];
  paired_rows: PairedScoreRow[];
};

export type PerformanceScoresResponse = {
  summary_rows: PerformanceSummaryRow[];
  run_rows: PerformanceRunRow[];
  /** One row per (family, score type, model) across every hazard, with a
   *  true SQL median. */
  overall_rows?: PerformanceSummaryRow[];
  /** Ensemble aggregates against each external reference, paired. */
  reference_rows?: PairedScoreRow[];
  /** Every model against __ext_climatology, paired. */
  skill_rows?: PairedScoreRow[];
  active_models?: ActiveModel[];
  track_counts?: {
    track1: number;
    track2: number;
    /**
     * Total distinct scored questions, including legacy questions that
     * pre-date the Track 1/2 split (where ``q.track IS NULL``). Optional
     * for backward compatibility with older API versions.
     */
    total?: number;
  };
};

// ---------------------------------------------------------------------------
// Sibyl vs. main-pipeline head-to-head (Performance page)
// ---------------------------------------------------------------------------

/** One paired (question × horizon × score_type) comparison row. */
export type SibylComparisonPair = {
  question_id: string;
  iso3: string | null;
  hazard_code: string;
  metric: string;
  score_family: ScoreFamily;
  horizon_m: number;
  score_type: string;
  sibyl_value: number | null;
  standard_value: number | null;
  standard_model_name: string | null;
  js_divergence_vs_standard: number | null;
  js_divergence_inter_trial: number | null;
  volatility_score: number | null;
  cost_usd: number | null;
};

/** Aggregate stats for one score_type within a family. Lower is better, so a
 *  negative ``mean_delta`` (= sibyl − standard) means Sibyl won. */
export type SibylComparisonStat = {
  n_pairs: number;
  n_questions: number;
  sibyl_mean: number | null;
  standard_mean: number | null;
  mean_delta: number | null;
  median_delta: number | null;
  sibyl_wins: number;
  standard_wins: number;
  ties: number;
  win_rate: number | null;
};

/** aggregate[family][score_type] -> stats. Families never blend. */
export type SibylComparisonAggregate = Record<
  string,
  Record<string, SibylComparisonStat>
>;

export type SibylComparisonHazardMetricRow = {
  hazard_code: string;
  metric: string;
  score_family: ScoreFamily;
  n_questions: number;
  sibyl_brier: number | null;
  standard_brier: number | null;
  delta: number | null;
};

export type SibylComparisonRunRow = {
  sibyl_run_id: string;
  hs_run_id: string | null;
  created_at: string | null;
  n_selected: number | null;
  n_forecast: number | null;
  n_skipped: number | null;
  budget_capped: boolean | null;
  time_capped?: boolean | null;
  run_cost_usd: number | null;
  opus_cost_usd: number | null;
  brave_cost_usd: number | null;
  run_hard_cap_usd: number | null;
};

export type SibylComparisonResponse = {
  has_sibyl: boolean;
  baseline_used: string | null;
  available_baselines: string[];
  pairs: SibylComparisonPair[];
  aggregate: SibylComparisonAggregate;
  by_hazard_metric: SibylComparisonHazardMetricRow[];
  runs: SibylComparisonRunRow[];
  // Oct 2026: Sibyl against its own reference, the 12-month conflictology
  // and its raw pool; "sibyl_*" in each aggregate is the left series.
  variants?: Record<string, SibylVariantComparison>;
};

export type SibylVariantComparison = {
  left: string;
  right: string;
  n_questions: number;
  aggregate: SibylComparisonAggregate;
  by_selection_pass: Record<string, SibylComparisonAggregate>;
  // Rearranged variants (Oct 2026): variant minus Sibyl with a 90% interval,
  // "not_yet" below the question threshold.
  paired?: SibylVariantPaired;
};

export type SibylPairedStat = {
  status: "ok" | "not_yet";
  n_questions: number;
  min_questions?: number;
  mean_diff?: number | null;
  lo?: number | null;
  hi?: number | null;
};

export type SibylVariantPaired = {
  all: Record<string, SibylPairedStat>;
  where_different?: Record<string, SibylPairedStat>;
  n_questions_different?: number;
};

export type QuestionBundleResponse = {
  question: Record<string, unknown>;
  hs?:
    | {
        hs_run?: unknown;
        triage?: unknown;
        scenarios?: unknown[];
        scenario_ids?: unknown[];
        country_report?: unknown;
      }
    | null;
  forecast?:
    | {
        forecaster_run_id?: string | null;
        research?: unknown;
        ensemble_spd?: unknown[];
        raw_spd?: unknown[];
        scenario_writer?: unknown[];
        bucket_labels?: string[];
        bucket_centroids?: number[];
      }
    | null;
  context?:
    | {
        question_context?: unknown;
        resolutions?: unknown[];
        scores?: unknown[];
      }
    | null;
  llm_calls?:
    | {
        included?: boolean;
        transcripts_included?: boolean;
        rows?: unknown[];
        by_phase?: Record<string, unknown[]>;
      }
    | null;
};

// --- Sibyl (parallel deep-research track) ----------------------------------

export type SibylRun = {
  sibyl_run_id: string;
  hs_run_id?: string | null;
  as_of?: string | null;
  model?: string | null;
  k?: number | null;
  max_steps?: number | null;
  aggregation?: string | null;
  run_hard_cap_usd?: number | null;
  budget_capped?: boolean | null;
  time_capped?: boolean | null;
  run_cost_usd?: number | null;
  opus_cost_usd?: number | null;
  brave_cost_usd?: number | null;
  n_selected?: number | null;
  n_forecast?: number | null;
  n_skipped?: number | null;
  created_at?: string | null;
  config?: Record<string, unknown> | null;
  // Process measures (Oct 2026): how Sibyl researched, never a score.
  share_resolver_done?: number | null;
  docs_per_trial?: number | null;
  share_ledger_dated_figure?: number | null;
  share_forecasts_at_floor?: number | null;
  mean_jsd_from_reference?: number | null;
  reference_weight?: number | null;
  reference_weight_source?: string | null;
  // Research depth (Oct 2026): documents, steps, tool calls, Wikipedia share.
  median_docs_per_trial?: number | null;
  share_trials_under_doc_gate?: number | null;
  steps_per_trial?: number | null;
  tool_calls_per_trial?: number | null;
  share_docs_wikipedia?: number | null;
  n_submit_gate_unmet?: number | null;
  share_nowcast_done?: number | null;
  n_resolver_live_ok?: number | null;
  n_resolver_live_failed?: number | null;
  // The shadow arm (Oct 2026): whether it ran, on what, and its own spend.
  shadow_status?: string | null;
  shadow_model?: string | null;
  n_shadow_trials?: number | null;
  n_shadow_series?: number | null;
  n_shadow_skipped?: number | null;
  shadow_cost_usd?: number | null;
};

// Shadow minus Sibyl, one score type (negative: the shadow arm scored better).
export type SibylShadowStat = {
  status: "ok" | "not_yet";
  n_questions: number;
  min_questions?: number;
  mean_diff?: number | null;
  lo?: number | null;
  hi?: number | null;
};

export type SibylShadowComparison = {
  series: Record<string, SibylShadowStat>;
  trial: Record<string, SibylShadowStat>;
  min_questions: number;
  model: string | null;
};

// The structured-data pack arms (sibyl/pack.py, Oct 2026 review Part 6).
export type SibylPackStat = {
  status: "ok" | "not_yet";
  brier_diff?: number | null;
  lo?: number | null;
  hi?: number | null;
  n_pack?: number;
  n_no_pack?: number;
};

export type SibylPackArm = {
  n_questions: number;
  n_scored: number;
  immediate: { status: "ok" | "not_yet"; [measure: string]: number | null | string | undefined };
  gain_over_reference: SibylPackStat;
};

export type SibylPackGroup = {
  arms: Record<string, SibylPackArm>;
  pack_minus_no_pack: SibylPackStat;
};

// The paired design (2026-10-14): the pack trial minus the no-pack trial of
// the same question.
export type SibylPackPairedMeasure = {
  pack_minus_no_pack: number;
  lo: number;
  hi: number;
  n: number;
} | null;

export type SibylPackPaired = {
  n_paired: number;
  n_scored: number;
  min_questions_immediate: number;
  min_questions_scored: number;
  immediate: { status: string; [measure: string]: SibylPackPairedMeasure | string };
  outcome: { status: string; brier_pack_minus_no_pack?: number; lo?: number; hi?: number };
};

export type SibylPackComparison = {
  // The earlier, question-level design (9 to 13 October 2026).
  min_questions_immediate: number;
  min_questions_scored: number;
  groups: Record<string, SibylPackGroup>;
  design?: string;
  earlier_design?: string;
  paired?: SibylPackPaired;
};

export type SibylQuestionRow = {
  sibyl_run_id?: string;
  run_id?: string | null;
  question_id: string;
  iso3?: string | null;
  hazard_code?: string | null;
  metric?: string | null;
  status?: string | null;
  skip_reason?: string | null;
  as_of?: string | null;
  k?: number | null;
  aggregation?: string | null;
  volatility_score?: number | null;
  triage_score?: number | null;
  js_divergence_vs_standard?: number | null;
  js_divergence_inter_trial?: number | null;
  cost_usd?: number | null;
  opus_cost_usd?: number | null;
  brave_cost_usd?: number | null;
  pooled_quantiles?: Record<string, number> | null;
  // FALSE: the forecast rested on no evidence (e.g. the July 2026 run, whose
  // searches all failed). Kept and scored, left out of every comparison.
  evidence_ok?: boolean | null;
  // 2026-10-14: pooled from one valid trial.
  single_trial?: boolean | null;
};

export type SibylSummaryResponse = {
  run: SibylRun | null;
  questions: SibylQuestionRow[];
  shadow?: SibylShadowComparison | null;
  pack?: SibylPackComparison | null;
};

export type SibylQuestionsResponse = {
  sibyl_run_id: string | null;
  rows: SibylQuestionRow[];
};

export type SibylTrialStep = {
  step: number;
  action: string;
  action_input: string;
  tool_ok?: boolean | null;
  belief?: {
    quantiles?: Record<string, number>;
    confidence?: string;
    evidence_higher?: string[];
    evidence_lower?: string[];
    open_questions?: string[];
    baserate_reconciliation?: string;
    step_rationale?: string;
  };
  repaired?: boolean;
};

export type SibylTrial = {
  trial_index: number;
  perspective?: string;
  quantiles?: Record<string, number> | null;
  confidence?: string;
  belief_trace?: SibylTrialStep[];
  evidence_higher?: string[];
  evidence_lower?: string[];
  source_urls?: string[];
  steps_used?: number;
  submitted?: boolean;
  cost?: { opus_usd?: number; brave_usd?: number; total_usd?: number };
  error?: string | null;
};

export type SibylQuestionDetailResponse = {
  record: SibylQuestionRow & {
    trials?: SibylTrial[] | null;
    bucket_probs?: number[] | null;
    leakage?: Record<string, unknown> | null;
    // Oct 2026: Sibyl's reference and its published vectors by window month.
    reference?: { source?: string; by_month?: Record<string, number[]> } | null;
    final_by_month?: Record<string, number[]> | null;
    // 2026-10-14: pooled from one valid trial (K=2, one valid trial needed).
    single_trial?: boolean | null;
  };
  question?: Record<string, unknown> | null;
  bucket_labels: string[];
  // 2026-10-14: set when this Sibyl forecast is from an earlier forecaster
  // run than the question's run of record.
  carried_forward?: { carried_forward: boolean; label: string; sibyl_date?: string | null } | null;
  standard_spd: {
    model_name: string | null;
    by_month: Record<string, number[]>;
  };
};

export type SibylRunsResponse = {
  rows: SibylRun[];
};

// ---------------------------------------------------------------------------
// Interpreter (plain-language report) — /v1/interpreter/*
// ---------------------------------------------------------------------------

export type InterpreterReasonCode =
  | "base_rate_deviation"
  | "large_impact_nominal"
  | "large_impact_per_capita"
  | "rc_deviation_disagreement";

export type InterpreterCategory = "worsening" | "stable_major";
export type InterpreterHazardFamily = "climate" | "conflict" | "other";

export type InterpreterAttentionEntry = {
  rank: number;
  reason_code: InterpreterReasonCode;
  iso3: string;
  hazard_code: string;
  metric: string;
  // Which of the report's four boxes this entry belongs to. Decided by the
  // pack, copied by the model, checked by the validator.
  category?: InterpreterCategory;
  hazard_family?: InterpreterHazardFamily;
  // Stamped by the API from interpreter/names.py, so the dashboard never
  // carries a second copy of the country table.
  country_name?: string;
  hazard_name?: string;
  metric_name?: string;
  question_ids: string[];
  figure_refs?: string[];
  why_it_stands_out?: string;
  // The two figures a response planner can act on, as a sentence. The
  // placeholders are resolved server-side, like every other figure.
  planning_sentence?: string;
  // Generated server-side for a conflict displacement entry IDMC cannot
  // score fairly (Oct 2026).
  scoring_note?: string;
  spd_shape?: string;
  how_to_read_the_distribution?: string;
  what_the_model_was_reacting_to?: string;
  // What has to be decided, and by when. The month is DERIVED (the peak
  // horizon less the hazard's lead time) and overwritten server-side; only
  // the action is the model's.
  decision_point?: {
    action?: string;
    deadline_month?: string;
    basis?: string;
  };
  impacts?: string[];
  operational_challenges?: string[];
  lead_time_months?: number;
};

export type InterpreterCallEntry = {
  question_ids: string[];
  what_was_right?: string;
  what_went_wrong?: string;
  figure_refs?: string[];
};

export type InterpreterPerformance = {
  plain_summary?: string;
  /** Set by the code when outcomes moved a little after the section was written. */
  revision_note?: string;
  skill_statement?: string;
  best_calls?: InterpreterCallEntry[];
  worst_calls?: InterpreterCallEntry[];
  track_comparison?: string;
  sibyl_comparison?: string;
  vs_system_average?: string;
};

export type InterpreterContent = {
  schema_version: string;
  template_version: string;
  kind: "current" | "scored" | "combined";
  headline: string;
  run_summary?: string;
  attention?: InterpreterAttentionEntry[];
  performance?: InterpreterPerformance;
  changes_since_last_run?: string[];
  blind_spots?: string[];
  confidence_notes?: string[];
};

export type InterpreterReport = {
  interpretation_id: string;
  kind: string;
  run_id: string | null;
  hs_run_id: string | null;
  scored_run_id: string | null;
  version: number;
  template_version: string | null;
  model_name: string | null;
  thinking_level: string | null;
  status: string;
  cost_usd: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  created_at: string | null;
  is_test: boolean | null;
  content: InterpreterContent | null;
  content_resolved: InterpreterContent | null;
  content_md?: string | null;
  validation?: Record<string, unknown> | null;
  unresolved_figures?: string[];
};

export type InterpreterVersionRow = {
  interpretation_id: string;
  kind: string;
  run_id: string | null;
  // Served by the API's _LIGHT_COLUMNS; the run selector derives each run's
  // month label from it (the month the report is ABOUT).
  hs_run_id: string | null;
  scored_run_id: string | null;
  version: number;
  status: string;
  model_name: string | null;
  template_version: string | null;
  created_at: string | null;
  is_test: boolean | null;
};

export type EntryChangeRow = {
  iso3: string;
  hazard_code: string;
  metric: string;
  country_name: string;
};

/** Generated by the API from this report's entries and the previous
 *  report's (never model prose), so the home page's "How the forecast
 *  changed" box describes the list it sits beside. */
export type EntryChanges = {
  entered: EntryChangeRow[];
  stayed: EntryChangeRow[];
  left: EntryChangeRow[];
  previous_run_id?: string | null;
  previous_hs_run_id?: string | null;
};

/** Fred's top forecast for one kind of hazard (Dec 2026), generated by
 * interpreter/selection.select_hazard_highlights and stored with the report. */
export type HazardHighlight = {
  slot: string;
  /** gated: passed an attention test; none: nothing did; no_forecast: no
   * question of this kind this month. */
  status: "gated" | "none" | "no_forecast" | string;
  question_id: string | null;
  iso3: string | null;
  hazard_code: string | null;
  metric: string | null;
  gate: string | null;
  score: number | null;
  score_kind?: string | null;
  in_main_list: boolean;
  country_name?: string | null;
  planning_sentence?: string | null;
  usual_level_ratio?: number | null;
  peak_month?: string | null;
};

/** The size that would call for action for one kind of measure. */
export type ActionSize = {
  metric: string;
  label?: string | null;
  absolute: number;
  unit: string;
  population_share?: number | null;
};

export type InterpreterLatestResponse = {
  has_interpretation: boolean;
  kind: string;
  interpretation?: InterpreterReport;
  entry_changes?: EntryChanges | null;
  hazard_highlights?: HazardHighlight[] | null;
  action_sizes?: ActionSize[] | null;
  /** multiple: the lists are ranked against the action size; raw (or absent,
   * an older report): by people or deaths. */
  rank_mode?: string | null;
};

export type InterpreterVersionsResponse = { rows: InterpreterVersionRow[] };

export type InterpreterAttentionMapRow = {
  iso3: string;
  js_vs_baserate: number | null;
  hazard_code: string | null;
  metric: string | null;
  eiv_nominal: number | null;
  n_questions: number;
  // Undirected divergence, scaled to [0, 1]. Retained so an older build keeps
  // rendering; the map is coloured by `movement`.
  attention: number | null;
  // SIGNED movement in the figure a planner acts on, as a multiple of the
  // size worth mobilising against. Positive is above the historical level.
  movement: number | null;
};

export type InterpreterAttentionMapResponse = {
  has_data: boolean;
  // Whether the map can be DRAWN, reported separately from whether rows
  // exist. A database that predates the movement columns, or whose deviation
  // rows have not been recomputed, has rows whose movement is null for every
  // country — a grey world under a legend promising colours.
  has_movement?: boolean;
  movement_columns_present?: boolean;
  run_id: string | null;
  rows: InterpreterAttentionMapRow[];
  /** Every question the run forecast (the All forecasts / Latest run count). */
  n_forecasts?: number | null;
  n_countries_forecast?: number | null;
  /** Countries the horizon scan looked at for the run (hs_triage). */
  n_countries_scanned?: number | null;
};

/** One diagnostic from sibyl/advice.py: a bootstrap estimate over questions. */
export type SibylCalibrationStat = {
  value: number | null;
  lo: number | null;
  hi: number | null;
  n_questions: number;
  numerator?: number | null;
  denominator?: number | null;
};

export type SibylCalibrationRow = {
  as_of_month: string;
  hazard_code: string;
  metric: string;
  scope: "group" | "pooled" | string;
  n_questions: number;
  advice: string;
  gate: string | null;
  advice_version?: string | null;
  created_at?: string | null;
  diagnostics: Record<string, SibylCalibrationStat>;
  calibrated_values: Record<string, number>;
  perspective_bias: Record<string, SibylCalibrationStat>;
  paired_skill: Record<string, Record<string, SibylCalibrationStat>>;
};

export type SibylArmComparison = {
  status: "ok" | "not yet" | string;
  min_questions_per_arm: number;
  n_questions: Record<string, number>;
  brier?: Record<string, SibylCalibrationStat>;
  crps?: Record<string, SibylCalibrationStat>;
};

export type SibylCalibrationResponse = {
  has_advice_table: boolean;
  as_of_month: string | null;
  months: string[];
  min_questions: number | null;
  rows: SibylCalibrationRow[];
  arm_comparison: SibylArmComparison | null;
  // Failure types from the post-mortems (Oct 2026); null on older generations.
  failure_types?: SibylFailureRates | null;
};

export type SibylFailureSummary = {
  n_labelled_questions: number;
  n_unlabelled_questions: number;
  status: "ok" | "not_yet";
  counts: Record<string, number>;
  shares: Record<string, number | null>;
};

export type SibylFailureRates = {
  min_questions: number;
  labels: string[];
  classes: Record<string, SibylFailureSummary>;
  pooled: SibylFailureSummary | null;
};

// ---------------------------------------------------------------------------
// /v1/interpreter/country_outlook (Dec 2026)
// ---------------------------------------------------------------------------

export type CountryOutlookRow = {
  question_id: string;
  iso3?: string | null;
  hazard_code: string;
  metric: string;
  score_family?: string | null;
  window_start?: string | null;
  window_end?: string | null;
  // exp(log_ev_ratio): the forecast's expected impact as a multiple of the
  // country's usual level. Null where it cannot be stated (yes/no forecasts,
  // a usual level too small to divide by).
  usual_level_ratio?: number | null;
  direction?: "worsen" | "level" | "ease" | null;
  peak_month?: string | null;
  p50_peak?: number | null;
  p90_peak?: number | null;
  baserate_p50_peak?: number | null;
};

export type CountryOutlookResponse = {
  iso3: string | null;
  run_id: string | null;
  rows: CountryOutlookRow[];
  flag_history: Array<{ run_id: string | null; hs_run_id: string | null; flagged: string[] }>;
  /** Per "HAZARD/METRIC" the newest report flags: consecutive calendar
   *  months flagged, the reports behind them, and the report's own phrase
   *  (interpreter/persistence.py flag_streak + persistence_phrase). */
  flag_streaks?: Record<string, { months: number; reports: number; phrase: string }>;
};

// /v1/forecasts/overview (the All forecasts page; Dec 2026)
export type ForecastOverviewRun = {
  run_id: string;
  n_questions: number;
  window_first?: string | null;
  window_last?: string | null;
  is_test?: boolean;
};

export type ForecastOverviewScore = {
  months: Array<{ horizon_m: number; model_error: number; usual_error: number }>;
  model_error: number | null;
  usual_error: number | null;
  verdict: "better" | "close" | "worse" | null;
};

export type ForecastOverviewRow = {
  question_id: string;
  run_id: string;
  hs_run_id?: string | null;
  iso3: string;
  country_name?: string | null;
  hazard_code: string;
  metric: string;
  wording?: string | null;
  status?: string | null;
  track?: number | null;
  window_start?: string | null;
  window_end?: string | null;
  model?: string | null;
  is_binary: boolean;
  expected_peak?: number | null;
  peak_month?: string | null;
  per_1000?: number | null;
  usual_level_ratio?: number | null;
  /** Expected people (or deaths) above the usual level: the report's ordering. */
  expected_excess?: number | null;
  usual_level?: number | null;
  /** The ratio rests on a usual level near zero (under a fifth of the size
   *  worth planning for): a large multiple that says little. */
  usual_level_small?: boolean | null;
  p50_peak?: number | null;
  previous_p50_peak?: number | null;
  change_p50?: number | null;
  flagged: boolean;
  score?: ForecastOverviewScore | null;
};

export type ForecastOverviewResponse = {
  runs: ForecastOverviewRun[];
  run: string | null;
  latest_run: string | null;
  is_latest: boolean;
  rows: ForecastOverviewRow[];
  truncated: boolean;
  verdict_margin?: number;
};
