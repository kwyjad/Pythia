// @vitest-environment node
// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The link-preview card renders to a 1200x630 PNG.

import { describe, expect, it } from "vitest";

import OpengraphImage, { alt, contentType, size } from "../opengraph-image";

describe("opengraph image", () => {
  it("renders a 1200x630 PNG", async () => {
    expect(size).toEqual({ width: 1200, height: 630 });
    expect(contentType).toBe("image/png");
    expect(alt).toMatch(/Fred/);
    const res = await OpengraphImage();
    const bytes = new Uint8Array(await res.arrayBuffer());
    // PNG signature, then width and height in the IHDR chunk.
    expect(Array.from(bytes.slice(0, 4))).toEqual([0x89, 0x50, 0x4e, 0x47]);
    const view = new DataView(bytes.buffer, bytes.byteOffset);
    expect(view.getUint32(16)).toBe(1200);
    expect(view.getUint32(20)).toBe(630);
  }, 30000);
});
