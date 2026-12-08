# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Was the conflict switch decided on counts the forecasts could see? (prompt 12 Part F, Dec 2026)

The published ACE/FATALITIES forecast switched to the anchored pool on a
backfill that rebuilt each past run's reference pool from TODAY's
``acled_monthly_fatalities``. That table keeps one row per country-month and
overwrites it: its ``updated_at`` is the last write, so it cannot say what a
month read on an earlier date. ACLED revises its counts.

What survives of the values as they stood:

* the stored SPD prompts (``llm_calls.prompt_text``), which state the level
  month's count as the forecasters read it ("Last month (YYYY-MM): N"), with
  the call's own timestamp. On runs that read the month in progress (1 August
  and 1 September 2026, the partial-month fault) that month is not the pool's
  level month and the value is a part-month, so it is not used;
* the canonical DB snapshots in Drive (``Fred_archive/db_snapshots``), one per
  forecast chain from 16 September 2026, each holding the whole table as it
  stood a few days after that run. They are read by passing ``--snapshot``
  (``conflict_asof_audit.yml`` downloads them with rclone); the sandbox the
  first audit ran in could not reach Drive's file content.

``as_of_values`` turns these into ``{(iso3, ym): [(date, value)]}``;
``patched_series`` makes ``base_rate_spd._acled_series_all`` return, for a
pool built for a forecast on date D, the newest value seen on or before D
where one survives, and today's value otherwise. ``run`` rebuilds the
conflict anchored backfill both ways and reports the gain against the old
primary (BayesMC on Track 1, ``track2_flash`` on Track 2), all months and
breaks, beside how many pool inputs the as-of values changed.

From 13 December 2026 the ingest keeps every month's first stored value and
date (``acled_monthly_first_seen``), so later audits are exact.

Read only. Never changes production.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

_LAST_MONTH_RE = re.compile(r"Fatalities \(ACLED\)[^\n]*\n\s*Last month \((\d{4}-\d{2})\): ([\d,]+)")
#: Runs that read the month in progress as "last month" (input_partial_month).
PARTIAL_MONTH_RUNS = ("fc_1785557077", "fc_1788237725")


def values_from_prompts(con) -> Dict[Tuple[str, str], List[Tuple[date, float]]]:
    """The level month's count each stored ACE/FATALITIES SPD prompt showed."""
    rows = con.execute(
        """SELECT run_id, question_id, MIN(timestamp), any_value(prompt_text) FROM llm_calls
           WHERE phase IN ('spd_v2', 'track2_spd') AND question_id LIKE '%\\_ACE\\_FATALITIES\\_%' ESCAPE '\\'
             AND prompt_text LIKE '%THIS QUESTION''S SERIES%' GROUP BY 1, 2"""
    ).fetchall()
    out: Dict[Tuple[str, str], List[Tuple[date, float]]] = {}
    for run, qid, ts, text in rows:
        if str(run) in PARTIAL_MONTH_RUNS:
            continue
        m = _LAST_MONTH_RE.search(text or "")
        if not m or ts is None:
            continue
        key = (str(qid)[:3].upper(), m.group(1))
        out.setdefault(key, []).append((ts.date(), float(m.group(2).replace(",", ""))))
    return out


def values_from_snapshot(path: str, taken: date) -> Dict[Tuple[str, str], List[Tuple[date, float]]]:
    """Every complete-month count in a snapshot DB, dated by the snapshot."""
    import duckdb

    con = duckdb.connect(path, read_only=True)
    try:
        from pythia.tools.base_rate_spd import acled_complete_month_clause

        rows = con.execute(
            f"""SELECT upper(iso3), substr(CAST(month AS VARCHAR), 1, 7), SUM(fatalities)
                FROM acled_monthly_fatalities WHERE iso3 IS NOT NULL AND {acled_complete_month_clause(con)}
                GROUP BY 1, 2"""
        ).fetchall()
    finally:
        con.close()
    return {(i, ym): [(taken, float(v or 0))] for i, ym, v in rows}


def merge(*sources: Mapping[Tuple[str, str], List[Tuple[date, float]]]) -> Dict[Tuple[str, str], List[Tuple[date, float]]]:
    out: Dict[Tuple[str, str], List[Tuple[date, float]]] = {}
    for src in sources:
        for k, v in src.items():
            out.setdefault(k, []).extend(v)
    for v in out.values():
        v.sort()
    return out


_CTX: Dict[str, Any] = {"known": None}


@contextlib.contextmanager
def patched_series(asof: Mapping[Tuple[str, str], List[Tuple[date, float]]]) -> Iterator[Dict[str, int]]:
    """Inside the block the reference pools read the as-of values. Yields a
    counter of how many (country, month) inputs were replaced."""
    from pythia.tools import base_rate_spd as brs

    orig_series = brs._acled_series_all
    orig_pools = {n: getattr(brs, n) for n in ("reference_pool_spds", "reference_pool_v2_spds",
                                                "conflictology_spds", "level_transition_spds")}
    stats = {"replaced": 0, "changed": 0}

    def series(con, first_ym, last_ym):
        by_iso, live = orig_series(con, first_ym, last_ym)
        known = _CTX["known"]
        if known is None:
            return by_iso, live
        for (iso3, ym), seen in asof.items():
            if not (first_ym <= ym <= last_ym):
                continue
            vals = [v for d, v in seen if d <= known]
            if not vals:
                continue
            stats["replaced"] += 1
            cur = by_iso.get(iso3, {}).get(ym)
            if cur is None or cur != vals[-1]:
                stats["changed"] += 1
            by_iso.setdefault(iso3, {})[ym] = vals[-1]
            live.add(ym)
        return by_iso, live

    def wrap(fn):
        def inner(con, iso3, as_of, *a, **kw):
            known = kw.get("known_at") if "known_at" in kw else (a[1] if len(a) > 1 else None)
            prev = _CTX["known"]
            if known is not None:
                _CTX["known"] = known.date() if isinstance(known, datetime) else (
                    known if isinstance(known, date) else date.fromisoformat(str(known)[:10]))
            try:
                return fn(con, iso3, as_of, *a, **kw)
            finally:
                _CTX["known"] = prev
        return inner

    brs._acled_series_all = series
    for n, fn in orig_pools.items():
        setattr(brs, n, wrap(fn))
    try:
        yield stats
    finally:
        brs._acled_series_all = orig_series
        for n, fn in orig_pools.items():
            setattr(brs, n, fn)


def revision_summary(con, asof: Mapping[Tuple[str, str], List[Tuple[date, float]]]) -> Dict[str, Any]:
    """How the values seen differ from today's, and how often the bucket moved."""
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    now = {(str(i).upper(), str(m)[:7]): float(f or 0) for i, m, f in con.execute(
        "SELECT iso3, month, fatalities FROM acled_monthly_fatalities").fetchall()}
    n = same = up = down = moved = 0
    for k, seen in asof.items():
        for _d, v in seen:
            t = now.get(k, 0.0)
            n += 1
            same += int(t == v)
            up += int(t > v)
            down += int(t < v)
            moved += int(_bucket_index_for_value(t, "FATALITIES") != _bucket_index_for_value(v, "FATALITIES"))
    return {"values": n, "same_today": same, "higher_today": up, "lower_today": down, "bucket_moved": moved}


def run(con, asof: Mapping[Tuple[str, str], List[Tuple[date, float]]], pools: Sequence[str] = ("v1", "v2")) -> Dict[str, Any]:
    from pythia.tools import anchored_pool as ap

    out: Dict[str, Any] = {"revisions": revision_summary(con, asof)}
    for label in ("today", "as_of"):
        pairs: List[Any] = []
        if label == "today":
            ap.backfill(con, dry_run=True, pools=pools, collect=pairs)
            stats = None
        else:
            with patched_series(asof) as stats:
                ap.backfill(con, dry_run=True, pools=pools, collect=pairs)
        rep = ap.backfill_report(con, pairs)
        out[label] = {"report": rep, "inputs_replaced": dict(stats) if stats else None}
    return out


def _gain_lines(rep: Mapping[str, Any]) -> List[str]:
    lines = []
    for track, t in ((rep.get("report") or {}).get("tracks") or {}).items():
        lines.append(f"Track {track}: " + json.dumps(t, default=str)[:1500])
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap_ = argparse.ArgumentParser(description="Conflict switch, rebuilt on counts as of each forecast date")
    ap_.add_argument("--db", required=True)
    ap_.add_argument("--snapshot", action="append", default=[],
                     help="PATH=YYYY-MM-DD: a canonical DB snapshot and the day it was taken")
    ap_.add_argument("--out-dir", required=True)
    args = ap_.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    import duckdb

    con = duckdb.connect(args.db[len("duckdb:///"):] if args.db.startswith("duckdb:///") else args.db,
                          read_only=True)
    sources = [values_from_prompts(con)]
    for spec in args.snapshot:
        path, _, d = spec.partition("=")
        try:
            sources.append(values_from_snapshot(path, date.fromisoformat(d)))
        except Exception as exc:  # noqa: BLE001
            print(f"::warning title=Conflict as-of audit::snapshot {path} unreadable: {exc}")
    asof = merge(*sources)
    rep = run(con, asof)
    rep["sources"] = {"prompts": len(sources[0]), "snapshots": [s.partition("=")[2] for s in args.snapshot]}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "conflict_asof_audit.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep["revisions"]))
    for label in ("today", "as_of"):
        print(label, rep[label]["inputs_replaced"])
        for line in _gain_lines(rep[label]):
            print("  ", line)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
