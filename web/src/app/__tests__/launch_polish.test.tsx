// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Launch polish (Dec 2026): link preview metadata, branded error and
// not-found pages, the glossary additions, the API cache rule and the
// revalidate token.

import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import ErrorPage from "../error";
import NotFound, { NOT_FOUND_LINKS } from "../not-found";
import robots from "../robots";
import sitemap from "../sitemap";
import { metadata as homeMetadata } from "../page";
import { generateMetadata as howItWorksMetadata } from "../how-it-works/page";
import { generateMetadata as questionsMetadata } from "../questions/page";
import { generateMetadata as trackRecordMetadata } from "../track-record/page";
import { homeIntroSentence, homeTitle } from "../_home/format";
import { withGlossaryTerms } from "../../components/GlossaryText";
import PageSkeleton from "../../components/PageSkeleton";
import { API_CACHE_SECONDS, API_CACHE_TAG, fetchCacheOptions } from "../../lib/api";
import { GLOSSARY } from "../../lib/public_names";
import { tokenMatches } from "../../lib/revalidate_token";
import {
  DEFAULT_SITE_URL,
  PAGE_DESCRIPTIONS,
  SITE_DESCRIPTION,
  SOCIAL_DESCRIPTION,
  SOCIAL_DESCRIPTIONS,
  SOCIAL_DESCRIPTION_MAX,
  SOCIAL_DESCRIPTION_LONG,
  LINKEDIN_DESCRIPTION_MIN,
  pageMetadata,
  rootMetadata,
  siteUrl,
} from "../../lib/site_meta";

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("link preview metadata", () => {
  it("sets the site-wide title, description, Open Graph and Twitter card", () => {
    const m = rootMetadata();
    expect(m.metadataBase?.toString()).toBe(`${DEFAULT_SITE_URL}/`);
    expect(m.title).toEqual({
      default: "Fred: monthly AI forecasts of humanitarian impact",
      template: "%s | Fred",
    });
    expect(m.description).toBe(SITE_DESCRIPTION);
    expect(m.openGraph).toMatchObject({
      type: "website",
      siteName: "Fred",
      locale: "en_GB",
      title: "Fred: monthly AI forecasts of humanitarian impact",
      description: SOCIAL_DESCRIPTION_LONG,
    });
    expect(m.twitter).toMatchObject({ card: "summary_large_image", description: SOCIAL_DESCRIPTION_LONG });
  });

  it("gives LinkedIn a description of 100 characters or more and WhatsApp the short one", () => {
    const linkedin = rootMetadata("LinkedInBot/1.0 (compatible; Mozilla/5.0; Apache-HttpClient +http://www.linkedin.com)");
    const whatsapp = rootMetadata("WhatsApp/2.23.20.0 A");
    expect(linkedin.openGraph?.description).toBe(SOCIAL_DESCRIPTION_LONG);
    expect(SOCIAL_DESCRIPTION_LONG.length).toBeGreaterThanOrEqual(LINKEDIN_DESCRIPTION_MIN);
    expect(whatsapp.openGraph?.description).toBe(SOCIAL_DESCRIPTION);
  });

  it("reads the site URL from NEXT_PUBLIC_SITE_URL", () => {
    vi.stubEnv("NEXT_PUBLIC_SITE_URL", "https://fred.example.org/some/path");
    expect(siteUrl()).toBe("https://fred.example.org");
    vi.stubEnv("NEXT_PUBLIC_SITE_URL", "not a url");
    expect(siteUrl()).toBe(DEFAULT_SITE_URL);
  });

  it("gives the home page its own description", () => {
    expect(homeMetadata.description).toBe(PAGE_DESCRIPTIONS.home);
  });

  it("keeps the long description for search and a short one for the preview", () => {
    const m = pageMetadata(
      "Track record",
      PAGE_DESCRIPTIONS.trackRecord,
      "/track-record",
      SOCIAL_DESCRIPTIONS.trackRecord,
    );
    expect(m.title).toBe("Track record");
    expect(m.description).toBe(PAGE_DESCRIPTIONS.trackRecord);
    expect(m.openGraph).toMatchObject({ title: "Track record | Fred", description: SOCIAL_DESCRIPTIONS.trackRecord });
    expect(m.twitter).toMatchObject({ card: "summary_large_image", description: SOCIAL_DESCRIPTIONS.trackRecord });
  });

  it("keeps every preview description short enough for WhatsApp to show whole", async () => {
    const previews = [
      rootMetadata("WhatsApp/2.23.20.0 A").openGraph?.description,
      (await trackRecordMetadata()).openGraph?.description,
      (await questionsMetadata()).openGraph?.description,
      (await howItWorksMetadata()).openGraph?.description,
      ...Object.values(SOCIAL_DESCRIPTIONS),
    ];
    for (const d of previews) {
      expect(typeof d).toBe("string");
      expect((d as string).length).toBeLessThanOrEqual(SOCIAL_DESCRIPTION_MAX);
    }
    expect(Object.keys(SOCIAL_DESCRIPTIONS).sort()).toEqual(Object.keys(PAGE_DESCRIPTIONS).sort());
  });

  it("serves robots.txt and a sitemap of the main pages, not questions", () => {
    expect(robots().sitemap).toBe(`${DEFAULT_SITE_URL}/sitemap.xml`);
    const urls = sitemap().map((e) => e.url);
    expect(urls).toContain(DEFAULT_SITE_URL);
    expect(urls).toContain(`${DEFAULT_SITE_URL}/track-record`);
    expect(urls).toContain(`${DEFAULT_SITE_URL}/how-it-works/experiments`);
    expect(urls).toContain(`${DEFAULT_SITE_URL}/countries`);
    expect(urls.some((u) => u.includes("/questions/"))).toBe(false);
  });
});

describe("branded pages", () => {
  it("not-found links to the three main destinations", () => {
    render(<NotFound />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("We couldn't find that page");
    for (const l of NOT_FOUND_LINKS) {
      expect(screen.getByRole("link", { name: l.label })).toHaveAttribute("href", l.href);
    }
  });

  it("error page offers a retry and never shows the error text", () => {
    const reset = vi.fn();
    const spy = vi.spyOn(console, "error").mockImplementation(() => {});
    render(<ErrorPage error={new Error("SECRET stack detail")} reset={reset} />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(
      "Something went wrong loading this page"
    );
    expect(screen.queryByText(/SECRET/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(reset).toHaveBeenCalled();
    expect(screen.getByRole("link", { name: /this month's forecast/i })).toHaveAttribute("href", "/");
    expect(spy).toHaveBeenCalled();
    spy.mockRestore();
  });

  it("loading skeleton renders a status region", () => {
    render(<PageSkeleton label="Loading all forecasts" />);
    expect(screen.getByRole("status", { name: "Loading all forecasts" })).toBeInTheDocument();
  });
});

describe("home page wording", () => {
  it("titles the page by its window", () => {
    expect(homeTitle("2027-01", "2027-06")).toBe("Fred's forecast for January – June 2027");
    expect(homeTitle(null, null)).toBe("Fred's forecast for the coming six months");
  });

  it("computes the one plain sentence from the data", () => {
    expect(homeIntroSentence({ scanned: 120, forecasts: 132, countries: 87, needAttention: 5 })).toBe(
      "This month Fred looked at 120 countries and made 132 forecasts for 87 of them. 5 need attention."
    );
    expect(homeIntroSentence({ scanned: null, forecasts: 132, countries: 87, needAttention: 1 })).toBe(
      "This month Fred made 132 forecasts for 87 countries. 1 needs attention."
    );
    expect(homeIntroSentence({ scanned: null, forecasts: null, countries: null, needAttention: 3 })).toBeNull();
  });
});

describe("glossary additions", () => {
  it("defines IPC and FEWS NET with a plain and a technical half", () => {
    expect(GLOSSARY.ipc.plain).toBe(
      "The Integrated Food Security Phase Classification: the standard scale for how severe hunger is. Phase 3 means crisis."
    );
    expect(GLOSSARY.fews_net.plain).toBe(
      "The Famine Early Warning Systems Network, which publishes food security outlooks."
    );
    expect(GLOSSARY.ipc.technical.length).toBeGreaterThan(0);
    expect(GLOSSARY.fews_net.technical.length).toBeGreaterThan(0);
  });

  it("wraps the first mention of each term only", () => {
    render(<p>{withGlossaryTerms("IPC and FEWS NET Current Situation analyses; FEWS NET again")}</p>);
    expect(screen.getByRole("button", { name: "What is IPC?" })).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "What is FEWS NET?" })).toHaveLength(1);
  });

  it("treats crisis-level hunger as the IPC term and leaves IPCC alone", () => {
    render(<p>{withGlossaryTerms("How many people will be in crisis-level hunger?")}</p>);
    expect(screen.getByRole("button", { name: "What is IPC?" })).toBeInTheDocument();
    expect(withGlossaryTerms("The IPCC report")).toBe("The IPCC report");
  });
});

describe("API caching", () => {
  it("caches public server reads for five minutes, tagged", () => {
    expect(API_CACHE_SECONDS).toBe(300);
    expect(fetchCacheOptions("/interpreter/latest", { kind: "combined" }, false)).toEqual({
      next: { revalidate: 300, tags: [API_CACHE_TAG] },
    });
  });

  it("never caches test data, transcripts, debug routes or browser fetches", () => {
    expect(fetchCacheOptions("/interpreter/latest", { include_test: true }, false)).toEqual({ cache: "no-store" });
    expect(fetchCacheOptions("/interpreter/latest", { include_test: "true" }, false)).toEqual({ cache: "no-store" });
    expect(fetchCacheOptions("/llm_call_text", { call_ids: "1" }, false)).toEqual({ cache: "no-store" });
    expect(fetchCacheOptions("/debug/hs_runs", {}, false)).toEqual({ cache: "no-store" });
    expect(fetchCacheOptions("/interpreter/latest", {}, true)).toEqual({ cache: "no-store" });
  });
});

describe("revalidate token", () => {
  it("matches only an exact, non-empty token", () => {
    expect(tokenMatches("abc123", "abc123")).toBe(true);
    expect(tokenMatches("abc124", "abc123")).toBe(false);
    expect(tokenMatches("abc", "abc123")).toBe(false);
    expect(tokenMatches(null, "abc123")).toBe(false);
    expect(tokenMatches("abc123", "")).toBe(false);
  });
});
