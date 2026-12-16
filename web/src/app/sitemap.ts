// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// /sitemap.xml: the five top-level pages, the How it works pages and the
// country list. Individual questions are left out: there are hundreds a
// month and they are reached from the pages listed here.

import type { MetadataRoute } from "next";

import { SITEMAP_PATHS, siteUrl } from "../lib/site_meta";

export default function sitemap(): MetadataRoute.Sitemap {
  const base = siteUrl();
  return SITEMAP_PATHS.map((path) => ({
    url: `${base}${path === "/" ? "" : path}`,
    changeFrequency: "weekly",
    priority: path === "/" ? 1 : path.split("/").length > 2 ? 0.5 : 0.8,
  }));
}
