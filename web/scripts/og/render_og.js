// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Renders og-fred-v6.svg to public/static/og-fred-v6.png at exactly 1200x630
// (scale 1, no downscaling) with the Chromium Playwright ships. Not run by the
// build: the PNG is committed. Run: node scripts/og/render_og.js
// When the card changes, bump the version in both filenames and in site_meta.ts,
// because WhatsApp and LinkedIn cache an image by its URL.
// Playwright is not a dependency of the dashboard; it comes preinstalled with
// the browser in the build environment, so it is required, not imported.
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const here = path.dirname(fileURLToPath(import.meta.url));

(async () => {
  const svg = path.join(here, "og-fred-v6.svg");
  const out = path.join(here, "..", "..", "public", "static", "og-fred-v6.png");
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
  await page.goto("file://" + svg);
  await page.screenshot({ path: out, clip: { x: 0, y: 0, width: 1200, height: 630 } });
  await browser.close();
  console.log("wrote", out);
})();
