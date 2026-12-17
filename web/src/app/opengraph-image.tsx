// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The link-preview card LinkedIn, Slack, X and WhatsApp show for every
// page (1200x630), laid out to survive WhatsApp's centre square crop. Drawn with next/og at build time from the logo in
// public/brand: no external font or image, which the CSP would refuse.

import { readFile } from "node:fs/promises";
import path from "node:path";

import { ImageResponse } from "next/og";

import { OG_HEADLINE, OG_IMAGE_ALT } from "../lib/site_meta";

export const alt = OG_IMAGE_ALT;
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

async function logoDataUrl(): Promise<string | null> {
  try {
    const bytes = await readFile(path.join(process.cwd(), "public", "brand", "fred_logo.png"));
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
          gap: "12px",
        }}
      >
        {logo ? (
          <img src={logo} width={210} height={210} alt="" />
        ) : null}
        <div style={{ fontSize: 112, fontWeight: 700, color: "#156082", lineHeight: 1 }}>Fred</div>
        <div
          style={{
            display: "flex",
            fontSize: 40,
            color: "#3A3A3A",
            lineHeight: 1.2,
            maxWidth: 520,
            textAlign: "center",
          }}
        >
          {OG_HEADLINE}
        </div>
      </div>
    ),
    { ...size },
  );
}
