// Pythia / Copyright (c) 2025 Kevin Wyjad

import { describe, expect, it } from "vitest";

// @ts-expect-error next.config.js is untyped JavaScript
import nextConfig, { HOW_IT_WORKS_REDIRECTS } from "../../../../next.config.js";

const EXPECTED: [string, string][] = [
  ["/about", "/how-it-works"],
  ["/about/overview/:version", "/how-it-works/technical/:version"],
  ["/about/prompts/:version", "/how-it-works/prompts/:version"],
  ["/run-summary", "/how-it-works/latest-run"],
  ["/hs-triage", "/how-it-works/scan"],
  ["/resolver", "/how-it-works/data-sources"],
  ["/sibyl", "/how-it-works/deep-research"],
  ["/costs", "/how-it-works/costs"],
  ["/downloads", "/how-it-works/downloads"],
];

describe("old system page URLs redirect under How it works", () => {
  it.each(EXPECTED)("%s -> %s, permanently", async (source, destination) => {
    const redirects = await nextConfig.redirects();
    const found = redirects.find((r: { source: string }) => r.source === source);
    expect(found).toMatchObject({ destination, permanent: true });
  });

  it("lists exactly these redirects and keeps the Track record ones", async () => {
    expect(HOW_IT_WORKS_REDIRECTS).toHaveLength(EXPECTED.length);
    const redirects = await nextConfig.redirects();
    expect(redirects.find((r: { source: string }) => r.source === "/performance")).toBeTruthy();
    // Next.js carries the query string on a redirect unless the destination
    // sets its own; none of these do.
    for (const r of HOW_IT_WORKS_REDIRECTS) expect(r.destination).not.toContain("?");
  });

  it("does not redirect /debug", async () => {
    const redirects = await nextConfig.redirects();
    expect(redirects.find((r: { source: string }) => r.source.startsWith("/debug"))).toBeUndefined();
  });
});
