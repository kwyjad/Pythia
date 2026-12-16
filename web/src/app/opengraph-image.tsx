// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The link-preview card LinkedIn, Slack and X show for every page
// (1200x630). Drawn with next/og at build time from the logo in
// public/brand: no external font or image, which the CSP would refuse.

import { readFile } from "node:fs/promises";
import path from "node:path";

import { ImageResponse } from "next/og";

import { OG_HEADLINE, OG_IMAGE_ALT, OG_SMALL_LINE } from "../lib/site_meta";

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
          alignItems: "center",
          background: "#FAFAF8",
          padding: "80px",
          gap: "64px",
        }}
      >
        {logo ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={logo} width={280} height={280} alt="" />
        ) : null}
        <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
          <div style={{ fontSize: 140, fontWeight: 700, color: "#156082", lineHeight: 1 }}>Fred</div>
          <div style={{ fontSize: 46, color: "#3A3A3A", maxWidth: 680, lineHeight: 1.2 }}>
            {OG_HEADLINE}
          </div>
          <div style={{ fontSize: 28, color: "#6B7280" }}>{OG_SMALL_LINE}</div>
        </div>
      </div>
    ),
    { ...size },
  );
}
