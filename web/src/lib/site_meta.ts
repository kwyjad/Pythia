// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// What a link preview (LinkedIn, Slack, X, WhatsApp) shows for the site,
// and the per-page descriptions. One place, so the layout, the pages and the tests
// read the same words. The preview image is the static public/static/og-fred-v6.png,
// drawn from web/scripts/og/og-fred-v6.svg by web/scripts/og/render_og.js.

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
/**
 * The longest description a link preview shows whole. WhatsApp keeps about
 * two lines, roughly 90 characters, and cut the 168-character search
 * description off at "for about 120". Search engines show the long one.
 */
export const SOCIAL_DESCRIPTION_MAX = 90;
export const SOCIAL_DESCRIPTION =
  "AI forecasts of floods, storms, conflict and hunger in 120 countries, checked every month.";
export const OG_IMAGE_ALT = "Fred: monthly AI forecasts of humanitarian impact";
/**
 * The square in the middle of the 1200x630 card, in pixels from the left.
 * WhatsApp shows a centre square cut from the wide card as its thumbnail,
 * so everything that matters sits in here; the rest is background.
 */
export const OG_SAFE_SQUARE = { left: 285, right: 915 } as const;
/**
 * The preview image. The version is in the filename because WhatsApp and
 * LinkedIn cache an image by its URL: a new card needs a new name.
 */
export const OG_IMAGE_PATH = "/static/og-fred-v6.png";
export const OG_IMAGE_SIZE = { width: 1200, height: 630 } as const;

/** The one og:image every page carries, as an absolute https URL. */
export function ogImage() {
  return {
    url: `${siteUrl()}${OG_IMAGE_PATH}`,
    width: OG_IMAGE_SIZE.width,
    height: OG_IMAGE_SIZE.height,
    type: "image/png",
    alt: OG_IMAGE_ALT,
  };
}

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

/** The same pages in words short enough for a link preview (90 characters at most). */
export const SOCIAL_DESCRIPTIONS = {
  home: SOCIAL_DESCRIPTION,
  trackRecord: "How Fred's past forecasts compare with what happened, checked month by month.",
  allForecasts: "Every forecast Fred made this month, by country and hazard, with a map and filters.",
  howItWorks: "How Fred scans 120 countries, asks AI models for forecasts and grades them each month.",
} as const satisfies Record<keyof typeof PAGE_DESCRIPTIONS, string>;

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
      description: SOCIAL_DESCRIPTION,
      url,
      images: [ogImage()],
    },
    twitter: {
      card: "summary_large_image",
      title: SITE_TITLE,
      description: SOCIAL_DESCRIPTION,
      images: [ogImage().url],
    },
  };
}

/**
 * A page's own title and description, carried into the link preview too.
 * Next replaces a parent's openGraph object rather than merging it, so the
 * page restates type, site name, locale and the one preview image. The search
 * description may be long; the preview takes `social`, which should be at
 * most SOCIAL_DESCRIPTION_MAX characters.
 */
export function pageMetadata(
  title: string,
  description: string,
  path: string,
  social: string = description,
): Metadata {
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
      description: social,
      url: path,
      images: [ogImage()],
    },
    twitter: { card: "summary_large_image", title: full, description: social, images: [ogImage().url] },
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
