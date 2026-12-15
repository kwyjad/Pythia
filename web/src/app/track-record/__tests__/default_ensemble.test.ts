// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Wherever the web picks an ensemble it starts on the simple average
// (ensemble_mean_v2), even where the API publishes BayesMC.

import { describe, expect, it } from "vitest";

import { publishedForecast } from "../../questions/[questionId]/question_view";
import type { QuestionBundleResponse } from "../../../lib/types";

const row = (model: string, bucket: number, p: number) => ({
  model_name: model,
  month_index: 1,
  bucket_index: bucket,
  probability: p,
});

const bundle = (primary: string | null): QuestionBundleResponse =>
  ({
    question: { question_id: "SOM_FL_PA_2027-01", metric: "PA" },
    forecast: {
      primary_model: primary,
      bucket_labels: ["0", "1-<10k"],
      bucket_centroids: [0, 5000],
      ensemble_spd: [
        row("ensemble_bayesmc_v2", 1, 0.9),
        row("ensemble_bayesmc_v2", 2, 0.1),
        row("ensemble_mean_v2", 1, 0.2),
        row("ensemble_mean_v2", 2, 0.8),
        row("ensemble_anchored_v2", 1, 0.5),
        row("ensemble_anchored_v2", 2, 0.5),
      ],
    },
  }) as unknown as QuestionBundleResponse;

describe("the question page's forecast", () => {
  it("shows the simple average the API publishes", () => {
    const f = publishedForecast(bundle("ensemble_mean_v2"));
    expect(f.model).toBe("ensemble_mean_v2");
    expect(f.months[0]).toEqual([0.2, 0.8]);
  });
  it("follows the API, which leads with the simple average since 15 Dec 2026", () => {
    // The API's map now names the mean; a BayesMC answer is shown as named.
    expect(publishedForecast(bundle("ensemble_bayesmc_v2")).model).toBe("ensemble_bayesmc_v2");
  });
  it("shows the simple average when the API names none", () => {
    expect(publishedForecast(bundle(null)).model).toBe("ensemble_mean_v2");
  });
  it("keeps a published anchored blend", () => {
    expect(publishedForecast(bundle("ensemble_anchored_v2")).model).toBe("ensemble_anchored_v2");
  });
});
