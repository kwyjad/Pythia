// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The User-Agent of the request being rendered, for choosing the link-preview
// image (site_meta.ogImageFor). Server only. Every page is rendered per
// request (the site runs as a Next.js server on Render, and its responses are
// private, no-store), so the choice is made per fetcher and never cached for
// another; Next renders metadata into <head> for both WhatsApp and LinkedInBot.

import { headers } from "next/headers";

export async function requestUserAgent(): Promise<string | null> {
  try {
    return (await headers()).get("user-agent");
  } catch {
    // Outside a request (a static build step): the landscape card.
    return null;
  }
}
