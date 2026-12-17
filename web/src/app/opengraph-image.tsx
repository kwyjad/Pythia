// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The link-preview card LinkedIn, Slack, X and WhatsApp show for every
// page (1200x630), laid out to survive WhatsApp's centre square crop. WhatsApp
// shrinks that square to about 140px, where any line of text smaller than the
// name turns to a smear, so the card carries only the robot and "Fred", white on Fred blue (the grey line logo on off-white washed out at that size); the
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
    const bytes = await readFile(path.join(process.cwd(), "public", "brand", "fred_logo_white.png"));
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
          background: "#156082",
          gap: "0px",
        }}
      >
        {logo ? (
          <img src={logo} width={360} height={360} alt="" />
        ) : null}
        <div style={{ fontSize: 150, fontWeight: 700, color: "#FFFFFF", lineHeight: 1 }}>Fred</div>
      </div>
    ),
    { ...size },
  );
}
