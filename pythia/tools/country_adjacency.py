# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Country land borders, derived from the vendored Natural Earth boundaries
(Dec 2026, prompt 8 Part B).

Source: Natural Earth 1:50m Admin-0 countries (public domain,
https://www.naturalearthdata.com/), the slimmed copy the PA machine ships in
``resolver/hazard_resolution/data/``. Two countries share a land border when
their polygons, each widened by ``TOUCH_DEG`` (0.01 degree, about a kilometre,
to absorb digitising gaps), intersect and their boundaries run together for at
least ``MIN_SHARED_DEG`` of length, so a corner where two countries nearly
meet is not a border. Natural Earth gives no maritime neighbours, so none are
listed.

The pairs are written to ``resolver/data/country_adjacency.csv``
(``python -m pythia.tools.country_adjacency --write``) and read from there, so
the scorer needs no geometry library. Overseas territories count with their
country (France borders Brazil and Suriname through French Guiana), as in
Natural Earth's country layer.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Set, Tuple

TOUCH_DEG = 0.01
MIN_SHARED_DEG = 0.02
#: Pairs the geometry joins that are not land borders. Namibia and Zimbabwe
#: come within 150 m of each other at Kazungula and share no border.
NOT_BORDERS = frozenset({("NAM", "ZWE")})
SOURCE = "Natural Earth 1:50m Admin-0 countries (public domain), polygons touching"
ADJACENCY_PATH = Path(__file__).resolve().parents[2] / "resolver" / "data" / "country_adjacency.csv"


def build_pairs() -> List[Tuple[str, str, float]]:
    """[(iso3_a, iso3_b, shared boundary length in degrees)], a < b."""
    from shapely.strtree import STRtree

    from resolver.hazard_resolution.geometry import load_country_geometries

    c = load_country_geometries()
    isos = sorted(c)
    geoms = [c[i].geom for i in isos]
    tree = STRtree(geoms)
    out: List[Tuple[str, str, float]] = []
    for i, g in enumerate(geoms):
        gb = g.buffer(TOUCH_DEG)
        for j in tree.query(gb):
            if j <= i:
                continue
            h = geoms[j]
            if gb.intersection(h.buffer(TOUCH_DEG)).is_empty:
                continue
            shared = g.boundary.buffer(2 * TOUCH_DEG).intersection(h.boundary).length
            a, b = isos[i], isos[int(j)]
            if shared < MIN_SHARED_DEG or (a, b) in NOT_BORDERS:
                continue
            out.append((a, b, round(float(shared), 3)))
    return sorted(out)


def write(path: Path = ADJACENCY_PATH) -> int:
    pairs = build_pairs()
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["iso3_a", "iso3_b", "shared_boundary_deg", "source"])
        for a, b, s in pairs:
            w.writerow([a, b, s, SOURCE])
    return len(pairs)


def load(path: Path = ADJACENCY_PATH) -> Dict[str, Set[str]]:
    """{iso3: set of land neighbours}. Empty when the file is missing."""
    out: Dict[str, Set[str]] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            a, b = row["iso3_a"].upper(), row["iso3_b"].upper()
            out.setdefault(a, set()).add(b)
            out.setdefault(b, set()).add(a)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="rebuild resolver/data/country_adjacency.csv")
    args = ap.parse_args(argv)
    if args.write:
        print(f"wrote {write()} pairs to {ADJACENCY_PATH}")
    else:
        adj = load()
        print(f"{len(adj)} countries with at least one land neighbour")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
