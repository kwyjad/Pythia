// @vitest-environment node
// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Two link-preview images, one per platform: WhatsApp's user agent gets the
// square robot, every other client (LinkedInBot included) the landscape card.
// Each page names exactly one og:image as an absolute https URL. The request-
// level check (real pages, both user agents) is web/scripts/og/check_og_by_ua.mjs,
// run against the built server by web-ci.

import { existsSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { inflateSync } from "node:zlib";

import { afterEach, describe, expect, it, vi } from "vitest";

import { OG_IMAGE_ALT, OG_IMAGES, isWhatsApp, ogImageFor, pageMetadata, rootMetadata } from "../../lib/site_meta";

export const WHATSAPP_UA = "WhatsApp/2.23.20.0 A";
export const LINKEDIN_UA = "LinkedInBot/1.0 (compatible; Mozilla/5.0; Apache-HttpClient +http://www.linkedin.com)";
const SITE = "https://forecaster-fred.onrender.com";

const file = (p: string) => path.join(process.cwd(), "public", p);

/** Width, height and RGB pixels of an 8-bit RGB/RGBA non-interlaced PNG. */
function decodePng(bytes: Uint8Array) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const width = view.getUint32(16);
  const height = view.getUint32(20);
  const colorType = bytes[25];
  if (bytes[24] !== 8 || (colorType !== 2 && colorType !== 6) || bytes[28] !== 0) throw new Error("unsupported PNG");
  const ch = colorType === 6 ? 4 : 3;
  const idat: Uint8Array[] = [];
  for (let off = 8; off < bytes.length; ) {
    const len = view.getUint32(off);
    const type = String.fromCharCode(...bytes.slice(off + 4, off + 8));
    if (type === "IDAT") idat.push(bytes.slice(off + 8, off + 8 + len));
    if (type === "IEND") break;
    off += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const stride = width * ch;
  const px = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const f = raw[y * (stride + 1)];
    for (let x = 0; x < stride; x++) {
      const a = x >= ch ? px[y * stride + x - ch] : 0;
      const b = y > 0 ? px[(y - 1) * stride + x] : 0;
      const c = x >= ch && y > 0 ? px[(y - 1) * stride + x - ch] : 0;
      let v = raw[y * (stride + 1) + 1 + x];
      if (f === 1) v += a;
      else if (f === 2) v += b;
      else if (f === 3) v += (a + b) >> 1;
      else if (f === 4) {
        const p = a + b - c;
        const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
        v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      px[y * stride + x] = v & 0xff;
    }
  }
  const ink = (x: number, y: number) => [0, 1, 2].some((k) => px[(y * width + x) * ch + k] < 245);
  const corner = Array.from(px.slice(0, 3));
  return { width, height, ink, corner };
}

describe("the two preview images", () => {
  it.each([
    ["whatsapp", OG_IMAGES.whatsapp],
    ["landscape", OG_IMAGES.landscape],
  ])("%s is a PNG of its stated size on white, under 300 KB", (_name, img) => {
    expect(statSync(file(img.path)).size).toBeLessThan(300 * 1024);
    const d = decodePng(new Uint8Array(readFileSync(file(img.path))));
    expect([d.width, d.height]).toEqual([img.width, img.height]);
    expect(d.corner).toEqual([255, 255, 255]);
  });

  it("puts the robot alone in WhatsApp's square, centred, filling about 80%", () => {
    expect(OG_IMAGES.whatsapp).toMatchObject({ width: 600, height: 600 });
    expect(OG_IMAGES.landscape).toMatchObject({ width: 1200, height: 627 });
    const d = decodePng(new Uint8Array(readFileSync(file(OG_IMAGES.whatsapp.path))));
    let x0 = d.width, y0 = d.height, x1 = 0, y1 = 0;
    for (let y = 0; y < d.height; y++)
      for (let x = 0; x < d.width; x++)
        if (d.ink(x, y)) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
    expect(Math.max(x1 - x0, y1 - y0) / 600).toBeGreaterThan(0.75);
    expect(Math.max(x1 - x0, y1 - y0) / 600).toBeLessThan(0.85);
    expect(Math.abs((x0 + x1) / 2 - 300)).toBeLessThan(6);
    expect(Math.abs((y0 + y1) / 2 - 300)).toBeLessThan(6);
  });

  it("has no generated opengraph or twitter image route that would add a second tag", () => {
    for (const f of ["opengraph-image.tsx", "twitter-image.tsx", "opengraph-image.png"]) {
      expect(existsSync(path.join(process.cwd(), "src", "app", f))).toBe(false);
    }
  });
});

describe("choosing the image by user agent", () => {
  afterEach(() => {
    vi.doUnmock("next/headers");
    vi.resetModules();
  });

  it("gives WhatsApp the square and everyone else the landscape card", () => {
    expect(isWhatsApp(WHATSAPP_UA)).toBe(true);
    expect(isWhatsApp(LINKEDIN_UA)).toBe(false);
    expect(ogImageFor(WHATSAPP_UA)).toEqual({
      url: `${SITE}/static/og-whatsapp-v7.png`, width: 600, height: 600, type: "image/png", alt: OG_IMAGE_ALT,
    });
    for (const ua of [LINKEDIN_UA, "Mozilla/5.0 Chrome/130", "", null, undefined]) {
      expect(ogImageFor(ua)).toEqual({
        url: `${SITE}/static/og-linkedin-v7.png`, width: 1200, height: 627, type: "image/png", alt: OG_IMAGE_ALT,
      });
    }
  });

  it("names exactly one og:image on the root and on a page, for either agent", () => {
    for (const ua of [WHATSAPP_UA, LINKEDIN_UA]) {
      for (const meta of [rootMetadata(ua), pageMetadata("Track record", "x", "/track-record", "x", ua)]) {
        const images = (meta.openGraph as { images: unknown[] }).images;
        expect(images).toEqual([ogImageFor(ua)]);
        expect((meta.twitter as { images: string[] }).images).toEqual([`${SITE}/static/og-linkedin-v7.png`]);
      }
    }
  });

  it.each([
    [WHATSAPP_UA, "/static/og-whatsapp-v7.png"],
    [LINKEDIN_UA, "/static/og-linkedin-v7.png"],
  ])("a page rendered for %s reads its User-Agent", async (ua, expected) => {
    vi.resetModules();
    vi.doMock("next/headers", () => ({ headers: async () => new Headers({ "user-agent": ua }) }));
    const { generateMetadata } = await import("../track-record/page");
    const meta = await generateMetadata();
    const images = (meta.openGraph as { images: { url: string }[] }).images;
    expect(images).toHaveLength(1);
    expect(images[0].url).toBe(`${SITE}${expected}`);
  });
});
