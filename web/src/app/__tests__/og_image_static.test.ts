// @vitest-environment node
// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The link-preview card is one static PNG, 1200x630 and under 300 KB, named
// on every page by exactly one og:image (absolute https). The robot and the
// wordmark sit inside the centre square WhatsApp crops; the side text is for
// LinkedIn and nothing straddles the square's edges.

import { existsSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { inflateSync } from "node:zlib";

import { describe, expect, it } from "vitest";

import {
  OG_IMAGE_ALT,
  OG_IMAGE_PATH,
  OG_SAFE_SQUARE,
  ogImage,
  pageMetadata,
  rootMetadata,
} from "../../lib/site_meta";

const CARD = path.join(process.cwd(), "public", OG_IMAGE_PATH);

type Decoded = { width: number; height: number; channels: number; pixels: Uint8Array };

/** Decode an 8-bit RGB or RGBA, non-interlaced PNG: enough for the committed card. */
function decodePng(bytes: Uint8Array): Decoded {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const width = view.getUint32(16);
  const height = view.getUint32(20);
  const bitDepth = bytes[24];
  const colorType = bytes[25];
  const interlace = bytes[28];
  if (bitDepth !== 8 || (colorType !== 6 && colorType !== 2) || interlace !== 0) {
    throw new Error(`unsupported PNG: depth ${bitDepth}, colour ${colorType}, interlace ${interlace}`);
  }
  const channels = colorType === 6 ? 4 : 3;
  const idat: Uint8Array[] = [];
  let off = 8;
  while (off < bytes.length) {
    const len = view.getUint32(off);
    const type = String.fromCharCode(...bytes.slice(off + 4, off + 8));
    if (type === "IDAT") idat.push(bytes.slice(off + 8, off + 8 + len));
    if (type === "IEND") break;
    off += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const stride = width * channels;
  const pixels = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const line = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let x = 0; x < stride; x++) {
      const a = x >= channels ? pixels[y * stride + x - channels] : 0;
      const b = y > 0 ? pixels[(y - 1) * stride + x] : 0;
      const c = x >= channels && y > 0 ? pixels[(y - 1) * stride + x - channels] : 0;
      let v = line[x];
      if (filter === 1) v += a;
      else if (filter === 2) v += b;
      else if (filter === 3) v += (a + b) >> 1;
      else if (filter === 4) {
        const p = a + b - c;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - b);
        const pc = Math.abs(p - c);
        v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      pixels[y * stride + x] = v & 0xff;
    }
  }
  return { width, height, channels, pixels };
}


function ink(img: Decoded, x: number, y: number): boolean {
  const i = (y * img.width + x) * img.channels;
  return [0, 1, 2].some((k) => img.pixels[i + k] < 245);
}

describe("link-preview card", () => {
  it("is a 1200x630 PNG under 300 KB", () => {
    expect(statSync(CARD).size).toBeLessThan(300 * 1024);
    const img = decodePng(new Uint8Array(readFileSync(CARD)));
    expect([img.width, img.height]).toEqual([1200, 630]);
  });

  it("keeps the robot and wordmark inside the centre square and nothing across its edges", () => {
    expect(OG_SAFE_SQUARE.right - OG_SAFE_SQUARE.left).toBe(630);
    expect(OG_SAFE_SQUARE.left + OG_SAFE_SQUARE.right).toBe(1200);
    const img = decodePng(new Uint8Array(readFileSync(CARD)));
    const band = 15;
    let onEdges = 0;
    let inside = 0;
    for (let y = 0; y < img.height; y++) {
      for (let x = 0; x < img.width; x++) {
        if (!ink(img, x, y)) continue;
        const nearEdge =
          Math.abs(x - OG_SAFE_SQUARE.left) < band || Math.abs(x - OG_SAFE_SQUARE.right) < band;
        if (nearEdge) onEdges++;
        if (x >= OG_SAFE_SQUARE.left && x < OG_SAFE_SQUARE.right) inside++;
      }
    }
    expect(onEdges).toBe(0);
    expect(inside).toBeGreaterThan(50000);
  });

  it("is named by exactly one absolute og:image and the twitter image", () => {
    for (const meta of [rootMetadata(), pageMetadata("Track record", "x", "/track-record")]) {
      const images = (meta.openGraph as { images: ReturnType<typeof ogImage>[] }).images;
      expect(images).toHaveLength(1);
      expect(images[0]).toEqual({
        url: `https://forecaster-fred.onrender.com${OG_IMAGE_PATH}`,
        width: 1200,
        height: 630,
        type: "image/png",
        alt: OG_IMAGE_ALT,
      });
      expect((meta.twitter as { card: string }).card).toBe("summary_large_image");
      expect((meta.twitter as { images: string[] }).images).toEqual([images[0].url]);
    }
  });

  it("has no generated opengraph or twitter image route that would add a second tag", () => {
    for (const f of ["opengraph-image.tsx", "twitter-image.tsx", "opengraph-image.png"]) {
      expect(existsSync(path.join(process.cwd(), "src", "app", f))).toBe(false);
    }
  });
});
