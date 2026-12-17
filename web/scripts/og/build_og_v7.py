# Pythia / Copyright (c) 2025 Kevin Wyjad
#
# Builds the two v7 link-preview images, one per platform:
#   public/static/og-whatsapp-v7.png  600x600   robot only (WhatsApp shows a square)
#   public/static/og-linkedin-v7.png  1200x627  robot left, "Fred" and the tagline right
#
# Both are rendered by cairosvg straight from SVG at their final pixel size, so
# nothing is scaled after rasterising. The robot is the original line drawing
# (public/brand/fred_logo.png, the file the v3 card drew) traced to vector paths
# with potrace; the words are glyph outlines read from the Inter font files, so
# no renderer substitutes a font. The SVGs are written beside this script.
#
# Not run by the build: the PNGs are committed. To rebuild (a new card needs a
# new filename, because WhatsApp and LinkedIn cache an image by its URL):
#   python3 -m venv /tmp/ogenv && /tmp/ogenv/bin/pip install cairosvg potracer fonttools pillow numpy
#   /tmp/ogenv/bin/python web/scripts/og/build_og_v7.py

from __future__ import annotations

import io
from pathlib import Path

import cairosvg
import numpy as np
import potrace
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image

HERE = Path(__file__).resolve().parent
WEB = HERE.parent.parent
LOGO = WEB / "public" / "brand" / "fred_logo.png"
OUT = WEB / "public" / "static"
FONT_DIR = Path("/usr/share/fonts/opentype/inter")

WHITE = "#FFFFFF"
ROBOT_GREY = "#73787B"  # the original drawing's stroke colour (115, 120, 123)
FRED_BLUE = "#156082"
TEXT_GREY = "#4A5058"
TRACE_SCALE = 4  # trace a 2000px version so curves follow the strokes, not the pixel staircase


def robot_path() -> tuple[str, tuple[float, float, float, float]]:
    """The original drawing as one SVG path in the logo's 500px units, and its ink box."""
    alpha = Image.open(LOGO).split()[3]
    size = alpha.size[0] * TRACE_SCALE
    big = np.array(alpha.resize((size, size), Image.LANCZOS)) > 127
    # potracer traces the False pixels, so hand it the background as True.
    curves = potrace.Bitmap(~big).trace(turdsize=8, alphamax=1.0, opticurve=True, opttolerance=0.2)
    k = 1.0 / TRACE_SCALE
    parts: list[str] = []
    xs: list[float] = []
    ys: list[float] = []

    def pt(p) -> str:
        xs.append(p.x * k)
        ys.append(p.y * k)
        return f"{p.x * k:.2f},{p.y * k:.2f}"

    for curve in curves:
        parts.append(f"M{pt(curve.start_point)}")
        for seg in curve.segments:
            if seg.is_corner:
                parts.append(f"L{pt(seg.c)}L{pt(seg.end_point)}")
            else:
                parts.append(f"C{pt(seg.c1)} {pt(seg.c2)} {pt(seg.end_point)}")
        parts.append("Z")
    return "".join(parts), (min(xs), min(ys), max(xs), max(ys))


def text_path(text: str, font_file: str, size: float, x: float, baseline: float) -> tuple[str, float]:
    """Glyph outlines for `text` at `size` px, left edge at x; returns (path, advance width)."""
    font = TTFont(FONT_DIR / font_file)
    upm = font["head"].unitsPerEm
    glyphs = font.getGlyphSet()
    cmap = font.getBestCmap()
    s = size / upm
    pen = SVGPathPen(glyphs)
    cursor = 0.0
    for ch in text:
        name = cmap[ord(ch)]
        glyphs[name].draw(TransformPen(pen, (s, 0, 0, -s, x + cursor * s, baseline)))
        cursor += glyphs[name].width
    return pen.getCommands(), cursor * s


def robot_group(d: str, box, scale: float, cx: float, cy: float) -> str:
    x0, y0, x1, y1 = box
    tx = cx - (x0 + x1) / 2 * scale
    ty = cy - (y0 + y1) / 2 * scale
    return (
        f'<path transform="translate({tx:.2f} {ty:.2f}) scale({scale:.5f})" '
        f'fill="{ROBOT_GREY}" fill-rule="evenodd" d="{d}"/>'
    )


def render(svg: str, svg_name: str, png_name: str, w: int, h: int) -> None:
    (HERE / svg_name).write_text(svg)
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=w, output_height=h)
    im = Image.open(io.BytesIO(png)).convert("RGB")  # white background, no alpha
    assert im.size == (w, h), im.size
    im.save(OUT / png_name, optimize=True)
    print(f"wrote {png_name} {w}x{h} {(OUT / png_name).stat().st_size} bytes")


def main() -> None:
    d, box = robot_path()
    bw, bh = box[2] - box[0], box[3] - box[1]

    # WhatsApp: the robot alone, its taller side 80% of the 600px frame, centred.
    s = 0.8 * 600 / max(bw, bh)
    wa = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="600" viewBox="0 0 600 600">'
        f'<rect width="600" height="600" fill="{WHITE}"/>'
        f"{robot_group(d, box, s, 300, 300)}</svg>"
    )
    render(wa, "og-whatsapp-v7.svg", "og-whatsapp-v7.png", 600, 600)

    # LinkedIn: robot large in the left third, one text block on the right.
    W, H = 1200, 627
    s = 400 / bw  # 400px wide, about 433px tall
    robot = robot_group(d, box, s, 225, H / 2)
    left = 495
    fred_size, tag_size = 190, 48
    lines = ["Monthly AI forecasts", "of humanitarian impact"]
    # Block: Fred cap height (~0.73em) + gap + two tagline lines.
    cap = 0.727 * fred_size
    gap = 56
    line_h = 62
    block_h = cap + gap + tag_size * 0.73 + line_h
    top = (H - block_h) / 2
    fred_d, _ = text_path("Fred", "Inter-Bold.otf", fred_size, left - 8, top + cap)
    tag = ""
    for i, line in enumerate(lines):
        p, _ = text_path(line, "Inter-SemiBold.otf", tag_size, left, top + cap + gap + tag_size * 0.73 + i * line_h)
        tag += p
    li = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
        f'<rect width="{W}" height="{H}" fill="{WHITE}"/>{robot}'
        f'<path fill="{FRED_BLUE}" d="{fred_d}"/><path fill="{TEXT_GREY}" d="{tag}"/></svg>'
    )
    render(li, "og-linkedin-v7.svg", "og-linkedin-v7.png", W, H)


if __name__ == "__main__":
    main()
