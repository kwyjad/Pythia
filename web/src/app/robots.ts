// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// /robots.txt: every page may be crawled; the sitemap names the main ones.

import type { MetadataRoute } from "next";

import { siteUrl } from "../lib/site_meta";

export default function robots(): MetadataRoute.Robots {
  return {
    rules: { userAgent: "*", allow: "/" },
    sitemap: `${siteUrl()}/sitemap.xml`,
  };
}
