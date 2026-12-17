// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// What a link preview (LinkedIn, Slack, X, WhatsApp) shows for the site,
// and the per-page descriptions. One place, so the layout, the pages and the tests
// read the same words. The preview image depends on who asks (ogImageFor):
// WhatsApp gets the square public/static/og-whatsapp-v7.png, everyone else the
// landscape og-linkedin-v7.png, both built by web/scripts/og/build_og_v7.py.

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
/**
 * The preview description every client but WhatsApp gets for the site. LinkedIn
 * warns below 100 characters, so this one is longer than WhatsApp can show;
 * WhatsApp keeps SOCIAL_DESCRIPTION (see socialDescriptionFor).
 */
export const SOCIAL_DESCRIPTION_LONG =
  "AI forecasts of floods, storms, conflict and hunger in 120 countries, every month, with resolution and accuracy scoring";
/** LinkedIn's minimum before its Post Inspector warns. */
export const LINKEDIN_DESCRIPTION_MIN = 100;

/** The site's preview description for a request with this User-Agent. */
export function socialDescriptionFor(userAgent?: string | null): string {
  return isWhatsApp(userAgent) ? SOCIAL_DESCRIPTION : SOCIAL_DESCRIPTION_LONG;
}
export const OG_IMAGE_ALT = "Fred: monthly AI forecasts of humanitarian impact";
/**
 * The square in the middle of the 1200x630 card, in pixels from the left.
 * WhatsApp shows a centre square cut from the wide card as its thumbnail,
 * so everything that matters sits in here; the rest is background.
 */
export const OG_SAFE_SQUARE = { left: 285, right: 915 } as const;
/**
 * The two preview images. The version is in the filename because WhatsApp and
 * LinkedIn cache an image by its URL: a new card needs a new name.
 * WhatsApp shows a small square, so it gets the robot alone at 600x600;
 * every other client (LinkedIn, Slack, X) gets the 1200x627 landscape card.
 */
export const OG_IMAGES = {
  whatsapp: { path: "/static/og-whatsapp-v7.png", width: 600, height: 600 },
  landscape: { path: "/static/og-linkedin-v7.png", width: 1200, height: 627 },
} as const;

/** True for WhatsApp's link-preview fetcher ("WhatsApp/2.23.20.0 A", ...). */
export function isWhatsApp(userAgent: string | null | undefined): boolean {
  return /whatsapp/i.test(userAgent ?? "");
}

/** The one og:image for a request with this User-Agent, as an absolute https URL. */
export function ogImageFor(userAgent?: string | null) {
  const img = isWhatsApp(userAgent) ? OG_IMAGES.whatsapp : OG_IMAGES.landscape;
  return {
    url: `${siteUrl()}${img.path}`,
    width: img.width,
    height: img.height,
    type: "image/png",
    alt: OG_IMAGE_ALT,
  };
}

/** The landscape card, which X's summary_large_image wants whoever asks. */
function twitterImage(): string {
  return `${siteUrl()}${OG_IMAGES.landscape.path}`;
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

/** The site-wide defaults the root layout returns for a request with this User-Agent. */
export function rootMetadata(userAgent?: string | null): Metadata {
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
      description: socialDescriptionFor(userAgent),
      url,
      images: [ogImageFor(userAgent)],
    },
    twitter: {
      card: "summary_large_image",
      title: SITE_TITLE,
      description: SOCIAL_DESCRIPTION_LONG,
      images: [twitterImage()],
    },
  };
}

/**
 * A page's own title and description, carried into the link preview too.
 * Next replaces a parent's openGraph object rather than merging it, so the
 * page restates type, site name, locale and the one preview image, chosen by
 * the request's User-Agent (see requestUserAgent in preview_ua.ts). The search
 * description may be long; the preview takes `social`, which should be at
 * most SOCIAL_DESCRIPTION_MAX characters.
 */
export function pageMetadata(
  title: string,
  description: string,
  path: string,
  social: string = description,
  userAgent?: string | null,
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
      images: [ogImageFor(userAgent)],
    },
    twitter: { card: "summary_large_image", title: full, description: social, images: [twitterImage()] },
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
