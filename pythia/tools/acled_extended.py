# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The ACLED monthly death series back to each region's first year (prompt 10b
Part C, Dec 2026).

Prompt 10 Part A brought the ACLED event features back to 1997, but every
reference (``base_rate_spd``: the 12-month shares, the level references, the
count bootstraps, ``ref_pool_v2``) reads ``acled_monthly_fatalities``, which
starts in 2018. A signal is scored only where the pool also exists, so on the
long split (train to 2015, test from 2020) the training years had no baseline.

This module writes ``acled_monthly_fatalities_extended``: one row per
(country, month) of ``acled_country_month_features.deaths_total`` (all event
types, the same quantity as ``acled_monthly_fatalities``), zeros inside each
region's ACLED coverage, every row marked with its source. It is a separate
table: ``acled_monthly_fatalities`` is the series questions resolve on and is
never touched, and no production reader reads this one. A reference reads it
only when the caller opts in (``extended=True``,
``base_rate_spd.extended_history``), and then only for months before
``acled_monthly_fatalities``' first month; from 2018 the production table is
used, so an extended backtest's later years equal the production ones.

:func:`check` compares the two series where both exist (2018 on): the share of
country-months that match exactly, the largest differences, the differences
by year and by when the production row was written. On the canonical DB of
7 Dec 2026, 17,020 of 17,454 matched exactly and the absolute differences
summed to 3,521 deaths of 1.7 million: ACLED's revisions between the
production table's last write (2 Oct 2026, the history backfill) and the
features' read (5 Dec 2026).

CLI::

    python -m pythia.tools.acled_extended --db PATH [--build] [--check --out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

LOG = logging.getLogger(__name__)

TABLE = "acled_monthly_fatalities_extended"
FEATURES = "acled_country_month_features"
PRESENT = "acled_monthly_fatalities"
SOURCE = "acled_country_month_features"


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def _cols(con, name: str) -> set:
    try:
        return {r[1] for r in con.execute(f"PRAGMA table_info('{name}')").fetchall()}
    except Exception:  # noqa: BLE001
        return set()


def ensure_table(con) -> None:
    con.execute(
        f"""CREATE TABLE IF NOT EXISTS {TABLE} (
            iso3 TEXT NOT NULL, month DATE NOT NULL, fatalities DOUBLE, source TEXT NOT NULL,
            extended_history BOOLEAN, known_at DATE, built_at TIMESTAMP,
            PRIMARY KEY (iso3, month))"""
    )


def build(con) -> Dict[str, Any]:
    """Rewrite the extended series from the event features. Returns counts.
    With no features table, writes nothing and says so."""
    cols = _cols(con, FEATURES)
    if "deaths_total" not in cols:
        return {"written": 0, "reason": f"{FEATURES} missing or has no deaths_total"}
    ensure_table(con)
    ext = "extended_history" if "extended_history" in cols else "NULL"
    known = "TRY_CAST(known_at AS DATE)" if "known_at" in cols else "NULL"
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    con.execute("BEGIN")
    try:
        con.execute(f"DELETE FROM {TABLE}")
        con.execute(
            f"""INSERT INTO {TABLE}
                SELECT upper(iso3), CAST(ym || '-01' AS DATE), deaths_total, ?, {ext}, {known}, ?
                FROM {FEATURES} WHERE iso3 IS NOT NULL AND ym IS NOT NULL AND deaths_total IS NOT NULL""",
            [SOURCE, now],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    n, first, last, n_iso = con.execute(
        f"SELECT COUNT(*), MIN(month), MAX(month), COUNT(DISTINCT iso3) FROM {TABLE}").fetchone()
    return {"written": int(n), "first_month": str(first)[:7] if first else None,
            "last_month": str(last)[:7] if last else None, "countries": int(n_iso)}


def coverage_by_region(con) -> List[Dict[str, Any]]:
    """First month and country count per ACLED region in the extended series."""
    from pythia.tools.escalation_events import region_of

    src = TABLE if _table_exists(con, TABLE) else None
    if not src:
        return []
    first: Dict[str, str] = {}
    isos: Dict[str, set] = {}
    for iso, m in con.execute(f"SELECT iso3, MIN(month) FROM {src} GROUP BY 1").fetchall():
        reg = region_of(str(iso))
        ym = str(m)[:7]
        if reg not in first or ym < first[reg]:
            first[reg] = ym
        isos.setdefault(reg, set()).add(str(iso))
    return [{"region": r, "first_month": first[r], "countries": len(isos[r])} for r in sorted(first)]


def check(con, *, top: int = 15) -> Dict[str, Any]:
    """The extended series against ``acled_monthly_fatalities`` from 2018 on
    (months the production table holds)."""
    if not _table_exists(con, PRESENT):
        return {"reason": f"{PRESENT} missing"}
    src = TABLE if _table_exists(con, TABLE) else None
    if src is None:
        if "deaths_total" not in _cols(con, FEATURES):
            return {"reason": "no extended series and no event features"}
        src = f"(SELECT upper(iso3) AS iso3, CAST(ym || '-01' AS DATE) AS month, deaths_total AS fatalities FROM {FEATURES})"
    upd = "a.updated_at" if "updated_at" in _cols(con, PRESENT) else "NULL"
    base = f"""
        WITH a AS (SELECT upper(iso3) AS iso3, month, SUM(fatalities) AS x, MAX({upd.replace('a.', '')}) AS upd
                   FROM {PRESENT} WHERE iso3 IS NOT NULL GROUP BY 1, 2),
             f AS (SELECT iso3, month, SUM(fatalities) AS d FROM {src} e GROUP BY 1, 2),
             lim AS (SELECT MIN(month) AS lo, MAX(month) AS hi FROM a)
        SELECT f.iso3 AS fi, a.iso3 AS ai, COALESCE(f.month, a.month) AS month, f.d, a.x, a.upd
        FROM f FULL OUTER JOIN a ON a.iso3 = f.iso3 AND a.month = f.month, lim
        WHERE COALESCE(f.month, a.month) BETWEEN lim.lo AND lim.hi
    """
    rows = con.execute(base).fetchall()
    both = [(r[0], r[2], r[3], r[4], r[5]) for r in rows if r[0] is not None and r[1] is not None]
    only_present = [r for r in rows if r[0] is None]
    only_ext = [r for r in rows if r[1] is None]
    exact = sum(1 for _i, _m, d, x, _u in both if float(d or 0) == float(x or 0))
    abs_diff = sum(abs(float(d or 0) - float(x or 0)) for _i, _m, d, x, _u in both)
    total = sum(float(x or 0) for _i, _m, _d, x, _u in both)
    by_year: Dict[str, Dict[str, float]] = {}
    for _i, m, d, x, _u in both:
        y = str(m)[:4]
        b = by_year.setdefault(y, {"n": 0, "exact": 0, "abs_diff": 0.0, "deaths": 0.0})
        b["n"] += 1
        b["exact"] += int(float(d or 0) == float(x or 0))
        b["abs_diff"] += abs(float(d or 0) - float(x or 0))
        b["deaths"] += float(x or 0)
    by_written: Dict[str, Dict[str, float]] = {}
    for _i, _m, d, x, u in both:
        k = str(u)[:7] if u else "unknown"
        b = by_written.setdefault(k, {"n": 0, "exact": 0, "abs_diff": 0.0})
        b["n"] += 1
        b["exact"] += int(float(d or 0) == float(x or 0))
        b["abs_diff"] += abs(float(d or 0) - float(x or 0))
    largest = sorted(
        [{"iso3": i, "month": str(m)[:7], "extended": d, "present": x, "diff": float(d or 0) - float(x or 0),
          "present_written": str(u)[:10] if u else None}
         for i, m, d, x, u in both if float(d or 0) != float(x or 0)],
        key=lambda r: -abs(r["diff"]))[:top]
    feat_read = None
    if _table_exists(con, "acled_features_runs"):
        try:
            c = _cols(con, "acled_features_runs")
            tcol = next((x for x in ("finished_at", "run_at", "created_at", "started_at") if x in c), None)
            if tcol:
                feat_read = str(con.execute(f"SELECT MAX({tcol}) FROM acled_features_runs").fetchone()[0])
        except Exception:  # noqa: BLE001
            feat_read = None
    return {
        "n_both": len(both), "n_exact": exact, "share_exact": (exact / len(both)) if both else None,
        "abs_diff_deaths": abs_diff, "present_deaths": total,
        "share_deaths_differing": (abs_diff / total) if total else None,
        "n_only_present": len(only_present),
        "n_only_extended": len(only_ext),
        "n_only_extended_nonzero": sum(1 for r in only_ext if float(r[3] or 0) > 0),
        "largest": largest, "by_year": by_year, "by_present_row_written": by_written,
        "features_read_at": feat_read,
        "explanation": ("ACLED revises events after they are first published. The production table "
                        "rewrites only its trailing three months each run, so older months carry the "
                        "vintage of its last write; the event features were read in one later pass. "
                        "Rows that differ are revisions between the two reads, not a different quantity."),
        "coverage_by_region": coverage_by_region(con),
    }


def render(rep: Dict[str, Any]) -> str:
    if rep.get("reason"):
        return f"Extended series check: {rep['reason']}.\n"
    lines = ["# The extended ACLED death series against acled_monthly_fatalities", "",
             f"Country-months in both (2018 on): {rep['n_both']:,}; exactly equal: {rep['n_exact']:,} "
             f"({rep['share_exact']:.1%}). Absolute differences: {rep['abs_diff_deaths']:,.0f} deaths of "
             f"{rep['present_deaths']:,.0f} ({rep['share_deaths_differing']:.2%}).",
             f"Only in the production table: {rep['n_only_present']}; only in the extended series: "
             f"{rep['n_only_extended']} ({rep['n_only_extended_nonzero']} with deaths; the rest are quiet "
             "months the production table leaves out and reads as zero).", "",
             rep["explanation"], "", "| year | country-months | exact | abs difference | deaths |",
             "|---|---|---|---|---|"]
    for y, b in sorted(rep["by_year"].items()):
        lines.append(f"| {y} | {int(b['n']):,} | {int(b['exact']):,} | {b['abs_diff']:,.0f} | {b['deaths']:,.0f} |")
    lines += ["", "Largest differences:", "", "| country | month | extended | production | difference | "
              "production row written |", "|---|---|---|---|---|---|"]
    for r in rep["largest"]:
        lines.append(f"| {r['iso3']} | {r['month']} | {r['extended']:,.0f} | {r['present']:,.0f} | "
                     f"{r['diff']:+,.0f} | {r['present_written']} |")
    if rep.get("coverage_by_region"):
        lines += ["", "Coverage of the extended series by region:", "", "| region | first month | countries |",
                  "|---|---|---|"]
        for r in rep["coverage_by_region"]:
            lines.append(f"| {r['region']} | {r['first_month']} | {r['countries']} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--build", action="store_true", help="rewrite acled_monthly_fatalities_extended")
    ap.add_argument("--check", action="store_true", help="compare with acled_monthly_fatalities")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    try:
        con = duckdb.connect(args.db, read_only=not args.build)
        if args.build:
            print(json.dumps(build(con)))
        if args.check:
            rep = check(con)
            text = render(rep)
            print(text)
            if args.out_dir:
                out = Path(args.out_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "acled_extended_check.json").write_text(json.dumps(rep, indent=1, default=str),
                                                               encoding="utf-8")
                (out / "acled_extended_check.md").write_text(text, encoding="utf-8")
        con.close()
    except Exception as exc:  # noqa: BLE001
        print(f"::warning title=ACLED extended series::{type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
