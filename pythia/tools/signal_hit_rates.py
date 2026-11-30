# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""What a CrisisWatch tag has meant for conflict deaths (Dec 2026, batch 2 Part E).

Members cite CrisisWatch about 44 times a round with no measurable effect,
and nothing tells them what a tag has been worth. This counts it.

Each stored edition (``crisiswatch_entries``: one row per country and edition
month E, the month the edition DESCRIBES; ICG publishes it in the first days
of E+1) gives each country-month its tags:

* ``arrow:deteriorated``, ``arrow:improved``, ``listed:no_arrow`` (listed,
  no arrow), ``alert:conflict_risk``, ``alert:resolution_opportunity``;
* ``untagged``: no arrow either way and no alert, whether listed or not, for
  every ACLED country in a month an edition exists for.

The outcome is the ACLED bucket move (all event types, complete months, a
quiet live month at zero) from month E to E+1, E+2 and E+3. Information
available at the time: the tag is known early in E+1 and the ACLED count for
E on the 11th of E+1, so a forecast made on the 13th of E+1 can use both;
its first target month is E+2. E+1 is reported too and labelled as the month
in progress when the tag became known.

Table ``signal_hit_rates``: per tag, start size band (``COUNT_SIZE_BANDS``:
zero, 1-<25, 25-<500, 500+) and months ahead: n, shares up / down /
unchanged with 90% Wilson intervals, the same shares for untagged
country-months in the same band and months ahead, and the difference in the
share moving up with a 90% interval (Newcombe's hybrid score
interval). No prompt reads it in this batch.

CLI: ``python -m pythia.tools.signal_hit_rates --db-url ...``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from collections import defaultdict
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

TABLE = "signal_hit_rates"
HORIZONS = (1, 2, 3)
Z90 = 1.645
TAGS = ("arrow:deteriorated", "arrow:improved", "listed:no_arrow",
        "alert:conflict_risk", "alert:resolution_opportunity")
UNTAGGED = "untagged"
BAND_LABELS = ("zero", "1-<25", "25-<500", "500+")


def wilson(k: int, n: int, z: float = Z90) -> Tuple[float, float]:
    from pythia.tools.rc_transition import wilson_interval

    return wilson_interval(k, n, z)


def diff_interval(k1: int, n1: int, k2: int, n2: int, z: float = Z90) -> Tuple[float, float, float]:
    """``k1/n1 - k2/n2`` with Newcombe's hybrid score interval (built from the
    two Wilson intervals), which stays honest at 0 of n where a normal
    approximation collapses to a point (pure)."""
    if not n1 or not n2:
        return float("nan"), float("nan"), float("nan")
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, z)
    l2, u2 = wilson(k2, n2, z)
    d = p1 - p2
    return (d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
            d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def tags_for(arrow: Optional[str], alert: Optional[str]) -> List[str]:
    a = str(arrow or "").strip().lower()
    al = str(alert or "").strip().lower()
    out: List[str] = []
    if a in ("deteriorated", "improved"):
        out.append(f"arrow:{a}")
    else:
        out.append("listed:no_arrow")
    if al in ("conflict_risk", "resolution_opportunity"):
        out.append(f"alert:{al}")
    if a not in ("deteriorated", "improved") and al not in ("conflict_risk", "resolution_opportunity"):
        out.append(UNTAGGED)
    return out


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def compute(con) -> Dict[str, Any]:
    """Rows and a summary of the archive depth (pure on the DB)."""
    from pythia.tools import base_rate_spd as brs

    if not _table_exists(con, "crisiswatch_entries") or not _table_exists(con, "acled_monthly_fatalities"):
        return {"rows": [], "n_editions": 0, "reason": "crisiswatch_entries or ACLED missing"}
    ent = con.execute(
        "SELECT upper(iso3), year, month, arrow, alert_type FROM crisiswatch_entries "
        "WHERE iso3 IS NOT NULL"
    ).fetchall()
    editions = sorted({f"{y:04d}-{m:02d}" for _i, y, m, _a, _al in ent})
    if not editions:
        return {"rows": [], "n_editions": 0, "reason": "no editions"}
    by_iso, live = brs._acled_series_all(con, editions[0], brs._add_months(editions[-1], 3))
    tagged: Dict[Tuple[str, str], List[str]] = {}
    for iso, y, m, arrow, alert in ent:
        tagged[(str(iso), f"{y:04d}-{m:02d}")] = tags_for(arrow, alert)

    def value(iso: str, ym: str) -> Optional[float]:
        v = by_iso.get(iso, {}).get(ym)
        if v is not None:
            return float(v)
        return 0.0 if (ym in live and iso in by_iso) else None

    # counts[(tag, band, k)] = [n, up, down, same]
    counts: Dict[Tuple[str, int, int], List[int]] = defaultdict(lambda: [0, 0, 0, 0])
    country_months = 0
    for e in editions:
        for iso in by_iso:
            start = value(iso, e)
            if start is None:
                continue
            band = brs.count_size_band(start)
            sb = brs._bucket_index_for_value(start, "FATALITIES")
            if band is None or sb is None:
                continue
            tags = tagged.get((iso, e)) or [UNTAGGED]
            country_months += 1
            for k in HORIZONS:
                later = value(iso, brs._add_months(e, k))
                if later is None:
                    continue
                ob = brs._bucket_index_for_value(later, "FATALITIES")
                if ob is None:
                    continue
                for t in tags:
                    c = counts[(t, band, k)]
                    c[0] += 1
                    c[1] += int(ob > sb)
                    c[2] += int(ob < sb)
                    c[3] += int(ob == sb)
    rows: List[Dict[str, Any]] = []
    for (tag, band, k), (n, up, down, same) in sorted(counts.items()):
        if tag == UNTAGGED:
            un, uu, ud = n, up, down
        else:
            un, uu, ud, _us = counts.get((UNTAGGED, band, k), [0, 0, 0, 0])
        up_lo, up_hi = wilson(up, n)
        dn_lo, dn_hi = wilson(down, n)
        d_up, d_lo, d_hi = diff_interval(up, n, uu, un) if tag != UNTAGGED else (None, None, None)
        d_dn, dd_lo, dd_hi = diff_interval(down, n, ud, un) if tag != UNTAGGED else (None, None, None)
        rows.append({
            "tag": tag, "band": BAND_LABELS[band], "months_ahead": k,
            "month_in_progress_when_known": k == 1,
            "n": n, "share_up": up / n if n else None, "up_lo": up_lo, "up_hi": up_hi,
            "share_down": down / n if n else None, "down_lo": dn_lo, "down_hi": dn_hi,
            "share_same": same / n if n else None,
            "untagged_n": un, "untagged_up": uu / un if un else None,
            "untagged_down": ud / un if un else None,
            "diff_up": d_up, "diff_up_lo": d_lo, "diff_up_hi": d_hi,
            "diff_down": d_dn, "diff_down_lo": dd_lo, "diff_down_hi": dd_hi,
        })
    return {"rows": rows, "n_editions": len(editions), "first_edition": editions[0],
            "last_edition": editions[-1], "editions": editions,
            "n_country_months": country_months}


def ensure_table(con) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            tag TEXT, band TEXT, months_ahead INTEGER, month_in_progress_when_known BOOLEAN,
            n INTEGER, share_up DOUBLE, up_lo DOUBLE, up_hi DOUBLE,
            share_down DOUBLE, down_lo DOUBLE, down_hi DOUBLE, share_same DOUBLE,
            untagged_n INTEGER, untagged_up DOUBLE, untagged_down DOUBLE,
            diff_up DOUBLE, diff_up_lo DOUBLE, diff_up_hi DOUBLE,
            diff_down DOUBLE, diff_down_lo DOUBLE, diff_down_hi DOUBLE,
            n_editions INTEGER, first_edition TEXT, last_edition TEXT,
            as_of_month TEXT, computed_at TIMESTAMP)""")


def write(con, as_of_month: Optional[str] = None) -> Dict[str, Any]:
    ensure_table(con)
    as_of = as_of_month or date.today().strftime("%Y-%m")
    res = compute(con)
    con.execute(f"DELETE FROM {TABLE} WHERE as_of_month = ?", [as_of])
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    cols = ["tag", "band", "months_ahead", "month_in_progress_when_known", "n", "share_up",
            "up_lo", "up_hi", "share_down", "down_lo", "down_hi", "share_same", "untagged_n",
            "untagged_up", "untagged_down", "diff_up", "diff_up_lo", "diff_up_hi", "diff_down",
            "diff_down_lo", "diff_down_hi"]
    for r in res["rows"]:
        con.execute(
            f"INSERT INTO {TABLE} VALUES ({', '.join(['?'] * (len(cols) + 5))})",
            [r[c] for c in cols] + [res["n_editions"], res.get("first_edition"),
                                    res.get("last_edition"), as_of, now],
        )
    return {k: v for k, v in res.items() if k != "rows"} | {"n_rows": len(res["rows"]),
                                                            "as_of_month": as_of}


def render(res: Dict[str, Any]) -> str:
    lines = [f"CrisisWatch editions held: {res.get('n_editions')} "
             f"({res.get('first_edition')} to {res.get('last_edition')}); "
             f"country-months: {res.get('n_country_months')}", "",
             "| tag | band | months ahead | n | up | 90% | untagged up | diff | 90% |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in res.get("rows", []):
        if r["tag"] == UNTAGGED or not r["n"]:
            continue
        lines.append(
            f"| {r['tag']} | {r['band']} | {r['months_ahead']} | {r['n']} | {r['share_up']:.2f} | "
            f"[{r['up_lo']:.2f}, {r['up_hi']:.2f}] | "
            f"{(r['untagged_up'] or 0):.2f} | {r['diff_up']:+.2f} | [{r['diff_up_lo']:+.2f}, {r['diff_up_hi']:+.2f}] |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db-url", default=os.getenv("PYTHIA_DB_URL", ""))
    ap.add_argument("--as-of-month", default=None)
    ap.add_argument("--read-only", action="store_true", help="compute and print; write nothing")
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    path = args.db_url[len("duckdb:///"):] if args.db_url.startswith("duckdb:///") else args.db_url
    con = duckdb.connect(path, read_only=args.read_only)
    try:
        if args.read_only:
            res = compute(con)
            report = {k: v for k, v in res.items() if k != "rows"}
            print(render(res))
        else:
            report = write(con, args.as_of_month)
            print(render(compute(con)))
    except Exception as exc:  # noqa: BLE001
        LOG.warning("signal_hit_rates failed: %s", exc)
        report = {"error": str(exc)}
    finally:
        con.close()
    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
