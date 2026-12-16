// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// What a link preview (LinkedIn, Slack, X) shows for the site, and the
// per-page descriptions. One place, so the layout, the pages and the tests
// read the same words. The preview image itself is app/opengraph-image.tsx.

import type { Metadata } from "next";

import { HOME_TITLE, TITLE_TEMPLATE } from "./page_titles";

export const DEFAULT_SITE_URL = "https://forecaster-fred.onrender.com";

/** The public origin, from NEXT_PUBLIC_SITE_URL; the Render URL by default. */
export function siteUrl(): string {
  const raw = (process.env.NEXT_PUBLIC_SITE_URL ?? "").trim();
  try {
    if (raw) return new URL(raw).origin;
  } catch {
    // fall through to the default
  }
  return DEFAULT_SITE_URL;
}

export const SITE_NAME = "Fred";
export const SITE_TITLE = HOME_TITLE;
export const SITE_DESCRIPTION =
  "An experimental system in which AI models forecast floods, storms, conflict and hunger for about 120 countries each month, then check themselves against what happened.";
export const OG_IMAGE_ALT = "Fred: monthly AI forecasts of humanitarian impact";
export const OG_HEADLINE = "Monthly AI forecasts of humanitarian impact";
export const OG_SMALL_LINE = "Experimental · open source";

/** One plain sentence per main page. */
export const PAGE_DESCRIPTIONS = {
  home: SITE_DESCRIPTION,
  trackRecord:
    "How Fred's past forecasts compare with what actually happened, checked month by month against each country's usual level.",
  allForecasts:
    "Every forecast Fred made this month, by country and hazard, with a map and filters.",
  howItWorks:
    "How Fred scans about 120 countries each month, asks a panel of AI models for forecasts, and grades them against what happened.",
} as const;

/** The site-wide defaults the root layout exports. */
export function rootMetadata(): Metadata {
  const url = siteUrl();
  return {
    metadataBase: new URL(url),
    title: { default: SITE_TITLE, template: TITLE_TEMPLATE },
    description: SITE_DESCRIPTION,
    openGraph: {
      type: "website",
      siteName: SITE_NAME,
      locale: "en_GB",
      title: SITE_TITLE,
      description: SITE_DESCRIPTION,
      url,
    },
    twitter: {
      card: "summary_large_image",
      title: SITE_TITLE,
      description: SITE_DESCRIPTION,
    },
  };
}

/**
 * A page's own title and description, carried into the link preview too.
 * Next replaces a parent's openGraph object rather than merging it, so the
 * page restates type, site name and locale; the image comes from the root
 * opengraph-image file, which Next adds to every page under it.
 */
export function pageMetadata(title: string, description: string, path: string): Metadata {
  const full = `${title} | ${SITE_NAME}`;
  return {
    title,
    description,
    alternates: { canonical: path },
    openGraph: {
      type: "website",
      siteName: SITE_NAME,
      locale: "en_GB",
      title: full,
      description,
      url: path,
    },
    twitter: { card: "summary_large_image", title: full, description },
  };
}

/** The paths the sitemap lists: the main pages, not individual questions. */
export const SITEMAP_PATHS = [
  "/",
  "/countries",
  "/questions",
  "/track-record",
  "/how-it-works",
  "/how-it-works/latest-run",
  "/how-it-works/scan",
  "/how-it-works/data-sources",
  "/how-it-works/deep-research",
  "/how-it-works/costs",
  "/how-it-works/downloads",
  "/how-it-works/experiments",
  "/how-it-works/technical",
  "/how-it-works/prompts",
] as const;
