// Aggregate / track slugs that are not base models. Kept here so every surface
// (Costs, Performance) renders them the same way.
const AGGREGATE_LABELS: Record<string, string> = {
  sibyl: "Sibyl (deep research)",
  ensemble_bayesmc_v2: "Ensemble (BayesMC)",
  ensemble_mean_v2: "Ensemble (mean)",
  ensemble: "Ensemble",
  track2_flash: "Track 2 (flash)",
  ensemble_anchored_v1: "Ensemble (anchored to reference pool)",
  track2_anchored_v1: "Track 2 (anchored to reference pool)",
  ensemble_anchored_v1_backfill: "Ensemble (anchored, backfill)",
  track2_anchored_v1_backfill: "Track 2 (anchored, backfill)",
  ensemble_anchored_v2: "Ensemble (anchored to reference pool v2)",
  track2_anchored_v2: "Track 2 (anchored to reference pool v2)",
  ensemble_anchored_v2_backfill: "Ensemble (anchored v2, backfill)",
  track2_anchored_v2_backfill: "Track 2 (anchored v2, backfill)",
  // Prompt 11 Part F (Dec 2026): drought and cyclone events, drought Phase 3+.
  ensemble_anchored_bin_v1: "Ensemble (anchored to event reference)",
  track2_anchored_bin_v1: "Track 2 (anchored to event reference)",
  ensemble_anchored_bin_v1_backfill: "Ensemble (anchored to event reference, backfill)",
  track2_anchored_bin_v1_backfill: "Track 2 (anchored to event reference, backfill)",
  ensemble_anchored_p3_v1: "Ensemble (anchored to Phase 3+ projection)",
  track2_anchored_p3_v1: "Track 2 (anchored to Phase 3+ projection)",
  ensemble_anchored_p3_v1_backfill: "Ensemble (anchored to Phase 3+ projection, backfill)",
  track2_anchored_p3_v1_backfill: "Track 2 (anchored to Phase 3+ projection, backfill)",
  // The published blends on the fitted model weight alone (29 Dec 2026).
  ensemble_anchored_v2_earned: "Ensemble (anchored v2, earned weight only)",
  track2_anchored_v2_earned: "Track 2 (anchored v2, earned weight only)",
  ensemble_anchored_p3_v1_earned: "Ensemble (anchored to Phase 3+ projection, earned weight only)",
  track2_anchored_p3_v1_earned: "Track 2 (anchored to Phase 3+ projection, earned weight only)",
};

// Not models: sentinels written by the HS grounding log sites when no backend produced
// a model id, so a grounding failure reads as a failure instead of a mystery model.
// Keep in sync with the GROUNDING_*_MODEL_ID constants in horizon_scanner/llm_logging.py.
const GROUNDING_SENTINEL_LABELS: Record<string, string> = {
  "grounding-failed": "Grounding failed (no backend)",
  "grounding-breaker-tripped": "Grounding unavailable (breaker)",
  "grounding-unavailable": "Grounding unavailable (no API key)",
  "grounding-disabled": "Grounding disabled (flag off)",
  "grounding-budget-exceeded": "Grounding skipped (budget)",
};

// Family recalibration stores copies of a member's forecast: "<model>__raw" is
// the member's own forecast where a correction was applied, "<model>__recal"
// the corrected forecast where it was only shadowed. Neither is a member.
const RECALIBRATION_SUFFIXES: Array<[string, string]> = [
  ["__raw", "uncorrected"],
  ["__recal_rel", "recalibrated around the anchor, shadow"],
  ["__recal", "recalibrated, shadow"],
];

export function formatModelName(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return raw;
  for (const [suffix, label] of RECALIBRATION_SUFFIXES) {
    if (trimmed.toLowerCase().endsWith(suffix) && trimmed.length > suffix.length) {
      return `${formatModelName(trimmed.slice(0, -suffix.length))} (${label})`;
    }
  }
  // Prompt lanes (Dec 2026): "<model>__lane_<variant>", a paired shadow.
  const laneAt = trimmed.toLowerCase().indexOf("__lane_");
  if (laneAt > 0) {
    const variant = trimmed.slice(laneAt + "__lane_".length);
    return `${formatModelName(trimmed.slice(0, laneAt))} (prompt lane ${variant})`;
  }
  const lowered = trimmed.toLowerCase();

  if (AGGREGATE_LABELS[lowered]) {
    return AGGREGATE_LABELS[lowered];
  }

  if (GROUNDING_SENTINEL_LABELS[lowered]) {
    return GROUNDING_SENTINEL_LABELS[lowered];
  }

  if (lowered.startsWith("gemini-")) {
    const parts = lowered.replace(/^gemini-/, "").split("-");
    const version = parts.shift();
    if (version) {
      const tokens = parts.filter((token) => token !== "preview");
      const rest = tokens
        .map((token) => token.charAt(0).toUpperCase() + token.slice(1))
        .join(" ");
      return `Gemini ${version}${rest ? ` ${rest}` : ""}`;
    }
  }

  // GPT models: gpt-6-sol, gpt-6-luna, gpt-5.6-sol, gpt-5.4-mini, etc.
  const gptMatch = lowered.match(/^gpt-([\d.]+)(?:-(.+))?$/);
  if (gptMatch) {
    const version = gptMatch[1];
    const suffix = gptMatch[2];
    if (suffix) {
      const suffixLabel = suffix.charAt(0).toUpperCase() + suffix.slice(1);
      return `GPT-${version} ${suffixLabel}`;
    }
    return `GPT-${version}`;
  }

  const claudeMatch = lowered.match(/^claude-([a-z]+)-(\d+)(?:-(\d+))?/);
  if (claudeMatch) {
    const tier = claudeMatch[1];
    const major = claudeMatch[2];
    const minor = claudeMatch[3];
    const version = minor ? `${major}.${minor}` : major;
    const tierLabel = tier.charAt(0).toUpperCase() + tier.slice(1);
    return `Claude ${tierLabel} ${version}`;
  }

  return raw;
}

export function formatModelList(values: string[]): string {
  const deduped = Array.from(new Set(values.map((value) => value.trim()).filter(Boolean)));
  if (!deduped.length) return "—";
  return deduped.map(formatModelName).sort((a, b) => a.localeCompare(b)).join(", ");
}
