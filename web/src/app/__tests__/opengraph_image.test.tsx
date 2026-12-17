// @vitest-environment node
// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The link-preview card renders to a 1200x630 PNG, and everything on it sits
// inside the centre square WhatsApp crops for its thumbnail.

import { inflateSync } from "node:zlib";

import { describe, expect, it } from "vitest";

import { OG_SAFE_SQUARE } from "../../lib/site_meta";
import OpengraphImage, { alt, contentType, size } from "../opengraph-image";

type Decoded = { width: number; height: number; channels: number; pixels: Uint8Array };

/** Decode an 8-bit RGB or RGBA, non-interlaced PNG: enough for next/og output. */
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

describe("opengraph image", () => {
  it("renders a 1200x630 PNG with nothing outside the centre square", async () => {
    expect(size).toEqual({ width: 1200, height: 630 });
    expect(contentType).toBe("image/png");
    expect(alt).toMatch(/Fred/);
    const res = await OpengraphImage();
    const bytes = new Uint8Array(await res.arrayBuffer());
    expect(Array.from(bytes.slice(0, 4))).toEqual([0x89, 0x50, 0x4e, 0x47]);

    const img = decodePng(bytes);
    expect(img.width).toBe(1200);
    expect(img.height).toBe(630);

    // The square WhatsApp shows is exactly 630 wide and centred.
    expect(OG_SAFE_SQUARE.right - OG_SAFE_SQUARE.left).toBe(630);
    expect(OG_SAFE_SQUARE.left + OG_SAFE_SQUARE.right).toBe(1200);

    const bg = [0xfa, 0xfa, 0xf8];
    const margin = 40;
    let outside = 0;
    let inside = 0;
    for (let y = 0; y < img.height; y++) {
      for (let x = 0; x < img.width; x++) {
        const i = (y * img.width + x) * img.channels;
        const isBg = bg.every((v, k) => Math.abs(img.pixels[i + k] - v) <= 6);
        const safe = x >= OG_SAFE_SQUARE.left + margin && x < OG_SAFE_SQUARE.right - margin;
        if (!isBg && !safe) outside++;
        if (!isBg && safe) inside++;
      }
    }
    expect(outside).toBe(0);
    expect(inside).toBeGreaterThan(5000); // the logo and the words are drawn
  }, 30000);
});
