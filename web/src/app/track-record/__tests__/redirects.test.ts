// Pythia / Copyright (c) 2025 Kevin Wyjad

import { describe, expect, it } from "vitest";

// @ts-expect-error next.config.js is untyped JavaScript
import nextConfig, { TRACK_RECORD_REDIRECTS } from "../../../../next.config.js";

describe("old performance URLs redirect to the Track record page", () => {
  it("are permanent redirects", async () => {
    const redirects = await nextConfig.redirects();
    expect(redirects).toEqual(expect.arrayContaining(TRACK_RECORD_REDIRECTS));
    const find = (source: string) => redirects.find((r: { source: string }) => r.source === source);
    expect(find("/performance")).toMatchObject({ destination: "/track-record", permanent: true });
    expect(find("/performance-analysis")).toMatchObject({
      destination: "/track-record?tab=reports",
      permanent: true,
    });
    expect(find("/performance-analysis/:reportId")).toMatchObject({
      destination: "/track-record/reports/:reportId",
      permanent: true,
    });
  });
});
