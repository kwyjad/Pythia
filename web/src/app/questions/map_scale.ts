// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Colours and plain-word legends for the All forecasts map. Pure.

import { compactFigure } from "../../lib/forecast_format";
import { MOVEMENT_ABOVE, MOVEMENT_BELOW, MOVEMENT_NEUTRAL } from "../interpreter/lib";
import type { MeasureValue, ScaleValue } from "./filters";

export type MapScale = {
  colorFor: (value: number) => string;
  labelFor: (value: number) => string;
  legend: Array<{ label: string; color: string }>;
};

const RATIO_STEPS: Array<{ max: number; color: string; label: string }> = [
  // The labels state the thresholds the colours use, so 1.2× reading "About
  // usual" on the map beside "1.2×" in the table is explained.
  { max: 0.8, color: MOVEMENT_BELOW[2], label: "Below usual (under 0.8×)" },
  { max: 1.25, color: MOVEMENT_NEUTRAL, label: "About usual (0.8–1.25×)" },
  { max: 2, color: MOVEMENT_ABOVE[1], label: "Up to 2× usual (1.25–2×)" },
  { max: 4, color: MOVEMENT_ABOVE[3], label: "2–4× usual" },
  { max: Infinity, color: MOVEMENT_ABOVE[4], label: "Over 4× usual" },
];

const PROB_STEPS: Array<{ max: number; color: string; label: string }> = [
  { max: 0.05, color: MOVEMENT_ABOVE[0], label: "Under 5% chance" },
  { max: 0.15, color: MOVEMENT_ABOVE[1], label: "5–15%" },
  { max: 0.3, color: MOVEMENT_ABOVE[2], label: "15–30%" },
  { max: 0.5, color: MOVEMENT_ABOVE[3], label: "30–50%" },
  { max: Infinity, color: MOVEMENT_ABOVE[4], label: "Over 50%" },
];

function stepped(steps: typeof RATIO_STEPS) {
  return (value: number) => (steps.find((s) => value < s.max) ?? steps[steps.length - 1]).color;
}

/** Four breaks at the 20/40/60/80% points of the values (fewer when values repeat). */
export function quantileBreaks(values: number[]): number[] {
  const sorted = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (!sorted.length) return [];
  const breaks = [0.2, 0.4, 0.6, 0.8].map((q) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]);
  return breaks.filter((b, i) => i === 0 || b > breaks[i - 1]);
}

export function mapScale(measure: MeasureValue, scale: ScaleValue, values: number[]): MapScale {
  if (measure === "alert") {
    return {
      colorFor: stepped(PROB_STEPS),
      labelFor: (v) => `${Math.round(v * 100)}% chance of an alert in the riskiest month`,
      legend: PROB_STEPS.map((s) => ({ label: s.label, color: s.color })),
    };
  }
  if (scale === "usual") {
    return {
      colorFor: stepped(RATIO_STEPS),
      labelFor: (v) => `${v >= 10 ? Math.round(v) : v.toFixed(1)}× usual level`,
      legend: RATIO_STEPS.map((s) => ({ label: s.label, color: s.color })),
    };
  }
  const unit = measure === "conflict_deaths" ? "deaths" : "people";
  const breaks = quantileBreaks(values);
  const colors = MOVEMENT_ABOVE.slice(5 - (breaks.length + 1));
  const fmt = (v: number) =>
    scale === "per1000" ? (v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(2)) : compactFigure(v) ?? "0";
  const suffix = scale === "per1000" ? ` per 1,000 people` : ` ${unit}`;
  const legend = colors.map((color, i) => {
    if (i === 0) return { color, label: breaks.length ? `Under ${fmt(breaks[0])}${suffix}` : `Any${suffix}` };
    if (i === colors.length - 1) return { color, label: `${fmt(breaks[i - 1])} or more` };
    return { color, label: `${fmt(breaks[i - 1])} – ${fmt(breaks[i])}` };
  });
  return {
    colorFor: (v) => {
      let i = 0;
      while (i < breaks.length && v >= breaks[i]) i += 1;
      return colors[i];
    },
    labelFor: (v) => `Expected ${fmt(v)}${suffix} in the peak month`,
    legend,
  };
}
