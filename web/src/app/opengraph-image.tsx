// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The link-preview card LinkedIn, Slack, X and WhatsApp show for every
// page (1200x630), laid out to survive WhatsApp's centre square crop. WhatsApp
// shrinks that square to about 140px, where any line of text smaller than the
// name turns to a smear, so the card carries only the robot and "Fred"; the logo is fred_logo_og.png, the site logo with its strokes thickened (11px max filter on
// the 500px original) and drawn in Fred blue, because the original's 15px grey strokes come out about
// two pixels wide in the thumbnail and break up when WhatsApp shrinks and recompresses it; the
// tagline is the preview's bold title beside it. Drawn with next/og at build time from the logo in
// public/brand: no external font or image, which the CSP would refuse.

import { readFile } from "node:fs/promises";
import path from "node:path";

import { ImageResponse } from "next/og";

import { OG_IMAGE_ALT } from "../lib/site_meta";

export const alt = OG_IMAGE_ALT;
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

async function logoDataUrl(): Promise<string | null> {
  try {
    const bytes = await readFile(path.join(process.cwd(), "public", "brand", "fred_logo_og.png"));
    return `data:image/png;base64,${bytes.toString("base64")}`;
  } catch {
    return null;
  }
}

export default async function OpengraphImage() {
  const logo = await logoDataUrl();
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          background: "#FAFAF8",
          gap: "0px",
        }}
      >
        {logo ? (
          <img src={logo} width={380} height={380} alt="" />
        ) : null}
        <div style={{ fontSize: 150, fontWeight: 700, color: "#156082", lineHeight: 1 }}>Fred</div>
      </div>
    ),
    { ...size },
  );
}
