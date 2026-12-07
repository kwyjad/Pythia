# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""A nowcast of the ACLED month in progress (Dec 2026, conflict batch 2 Part B).

On the 13th the level the references read is the last complete month, about
six weeks old. ACLED already holds part of the current month. This module
treats that part as a SECOND reading of the level, with honest uncertainty,
and never as a month.

What the data allows (checked 2026-11-30 against the canonical DB of 27 Nov):
the database holds ACLED as monthly totals only (``acled_monthly_fatalities``,
complete months; the month in progress is dropped at write). Neither event
dates nor ACLED's ``timestamp`` are stored, so what was known on a past date
cannot be rebuilt and the completeness of a partial month cannot yet be
learned from history. ACLED's ``timestamp`` is the time an event was last
EDITED, not first uploaded, so even when pulled it would rebuild past
knowledge only approximately (a revised event looks newer than it was).
From now on every Resolver Update stores:

* ``acled_partial_month_snapshots``: per country, the month in progress's
  partial count on the ingest date, with the newest event date the all-country
  fetch held; one ``acled_partial_snapshot_runs`` row per ingest says a
  snapshot exists (a country with no row that day had none so far);
* ``acled_daily_fatalities``: deaths per country and event day over the
  fetch window, with the first and last ingest that saw the day.

Once complete months follow their snapshots, the completeness of a partial
month is MEASURED (final count over partial count at the same coverage);
until then it is assumed, and the row says so.

``acled_nowcast`` (``build``): per country and snapshot, the partial count,
the days covered (to the newest event the fetch held), the estimated
completeness of those days, and a predictive distribution for the month's
count: the partial count scaled for reporting completeness plus a negative
binomial for the days not yet covered, with mean the last complete month's
rate over those days. With few days covered the remainder dominates, so the
distribution is wide. Simulated with a fixed seed, mapped to FATALITIES
buckets.

``nowcast_pool_spds``: the reference pool recomputed with the nowcast month
as the newest level (12-month shares with the nowcast vector as the newest
month; transition moves from each bucket the nowcast allows, weighted by its
probability), mixed with the plain reference pool by the share of the month
covered. Scored as ``__ext_nowcast_pool``. A forecast with no snapshot dated
on or before it gets no row.

No reader of ``acled_monthly_fatalities`` reads these tables: a partial count
is never a complete month (``tests`` pin it).
"""

from __future__ import annotations

import argparse
import calendar
import json
import logging
import math
import os
from datetime import date, datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

SNAPSHOT_TABLE = "acled_partial_month_snapshots"
SNAPSHOT_RUNS_TABLE = "acled_partial_snapshot_runs"
DAILY_TABLE = "acled_daily_fatalities"
NOWCAST_TABLE = "acled_nowcast"
NOWCAST_MODEL_SOURCE = "nowcast_pool:ref_pool+acled_partial_month"

#: Reporting completeness of the covered days when nothing is measured yet:
#: ACLED adds late reports for days already released, so a partial count
#: understates even its own days. 0.85 is an assumption, stated on the row;
#: it is replaced by the measured share once ``MIN_MEASURED_CASES`` complete
#: months follow their snapshots.
DEFAULT_REPORTING_COMPLETENESS = 0.85
MIN_MEASURED_CASES = 30
#: Negative binomial size for the uncovered remainder, from the country's
#: last 12 complete months by moments, clipped. A small size is a wide
#: distribution; with no history the default is wide on purpose.
NB_SIZE_DEFAULT = 1.0
NB_SIZE_BOUNDS = (0.3, 20.0)
SIMULATIONS = 4000
SEED = 20261130


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def ensure_tables(con) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {SNAPSHOT_TABLE} (
            iso3 TEXT, month DATE, snapshot_date DATE, fatalities BIGINT,
            latest_event_date DATE, written_at TIMESTAMP,
            PRIMARY KEY (iso3, month, snapshot_date))""")
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {SNAPSHOT_RUNS_TABLE} (
            month DATE, snapshot_date DATE, latest_event_date DATE,
            n_countries INTEGER, written_at TIMESTAMP,
            PRIMARY KEY (month, snapshot_date))""")
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {DAILY_TABLE} (
            iso3 TEXT, event_date DATE, fatalities BIGINT,
            first_seen_on DATE, last_seen_on DATE,
            PRIMARY KEY (iso3, event_date))""")
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {NOWCAST_TABLE} (
            iso3 TEXT, month DATE, snapshot_date DATE,
            partial_count BIGINT, days_covered INTEGER, days_in_month INTEGER,
            share_covered DOUBLE, reporting_completeness DOUBLE,
            completeness_source TEXT, prior_level_month TEXT, prior_level_value DOUBLE,
            nb_size DOUBLE, mean_full DOUBLE, q10 DOUBLE, q50 DOUBLE, q90 DOUBLE,
            probs_json TEXT, built_at TIMESTAMP,
            PRIMARY KEY (iso3, month, snapshot_date))""")


# ---------------------------------------------------------------------------
# Writing at ingest
# ---------------------------------------------------------------------------

def store_snapshot(
    con,
    partial_rows: Iterable[Tuple[str, Any, int]],
    *,
    month: Any,
    snapshot_date: Any,
    latest_event_date: Any,
    daily_rows: Iterable[Tuple[str, Any, int]] = (),
) -> Dict[str, int]:
    """Store one ingest's partial month and daily counts. Idempotent per day.

    ``partial_rows``: (iso3, month, fatalities) for the month in progress;
    ``daily_rows``: (iso3, event_date, fatalities). Call only after an
    ALL-COUNTRY fetch: a missing country is read as zero so far.
    """
    ensure_tables(con)
    snap = _to_date(snapshot_date)
    mon = _to_date(month).replace(day=1)
    latest = _to_date(latest_event_date) if latest_event_date is not None else None
    now = _utcnow()
    con.execute(f"DELETE FROM {SNAPSHOT_TABLE} WHERE month = ? AND snapshot_date = ?", [mon, snap])
    n = 0
    for iso, _m, v in partial_rows:
        if not iso:
            continue
        con.execute(
            f"INSERT INTO {SNAPSHOT_TABLE} VALUES (?, ?, ?, ?, ?, ?)",
            [str(iso).upper(), mon, snap, int(v or 0), latest, now],
        )
        n += 1
    con.execute(f"DELETE FROM {SNAPSHOT_RUNS_TABLE} WHERE month = ? AND snapshot_date = ?", [mon, snap])
    con.execute(f"INSERT INTO {SNAPSHOT_RUNS_TABLE} VALUES (?, ?, ?, ?, ?)", [mon, snap, latest, n, now])
    nd = 0
    for iso, d, v in daily_rows:
        if not iso or d is None:
            continue
        dd = _to_date(d)
        con.execute(
            f"""
            INSERT INTO {DAILY_TABLE} VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (iso3, event_date) DO UPDATE SET
                fatalities = excluded.fatalities,
                last_seen_on = excluded.last_seen_on,
                first_seen_on = LEAST({DAILY_TABLE}.first_seen_on, excluded.first_seen_on)
            """,
            [str(iso).upper(), dd, int(v or 0), snap, snap],
        )
        nd += 1
    return {"partial_rows": n, "daily_rows": nd}


def _to_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        import pandas as pd  # noqa: PLC0415

        ts = pd.Timestamp(value)
        return ts.date()
    except Exception:  # noqa: BLE001
        s = str(value)[:10]
        return date(int(s[:4]), int(s[5:7]), int(s[8:10]) if len(s) >= 10 else 1)


# ---------------------------------------------------------------------------
# The model (pure)
# ---------------------------------------------------------------------------

def nb_size_from_history(values: Sequence[float]) -> float:
    """Moments estimate of the negative binomial size, clipped; default wide."""
    vals = [float(v) for v in values if v is not None]
    if len(vals) < 4:
        return NB_SIZE_DEFAULT
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    if m <= 0 or var <= m:
        return NB_SIZE_BOUNDS[1]
    r = m * m / (var - m)
    return min(max(r, NB_SIZE_BOUNDS[0]), NB_SIZE_BOUNDS[1])


def predictive_counts(
    partial: float,
    share_covered: float,
    reporting_completeness: float,
    prior_monthly_rate: float,
    nb_size: float,
    *,
    n: int = SIMULATIONS,
    seed: int = SEED,
) -> List[float]:
    """Simulated full-month counts (pure, fixed seed).

    Covered part: the partial count scaled up for late reports
    (``partial / reporting_completeness``). Uncovered part: negative binomial
    with mean ``prior_monthly_rate x (1 - share_covered)`` and size
    ``nb_size`` (scaled with the uncovered share, so a short remainder is not
    as dispersed as a whole month).
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    share = min(max(float(share_covered), 0.0), 1.0)
    g = min(max(float(reporting_completeness), 0.05), 1.0)
    covered = max(float(partial), 0.0) / g
    mean_rest = max(float(prior_monthly_rate), 0.0) * (1.0 - share)
    if mean_rest <= 0:
        rest = np.zeros(n)
    else:
        size = max(float(nb_size) * max(1.0 - share, 0.05), 0.05)
        p = size / (size + mean_rest)
        rest = rng.negative_binomial(size, p, size=n).astype(float)
    # Late reports for the covered days are uncertain too: Poisson around
    # the scaled-up figure, never below what is already counted.
    extra_mean = covered - float(partial)
    extra = rng.poisson(max(extra_mean, 0.0), size=n).astype(float) if extra_mean > 0 else np.zeros(n)
    return list(float(partial) + extra + rest)


def counts_to_bucket_probs(counts: Sequence[float], floor: float) -> List[float]:
    from pythia.buckets import n_buckets_for
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    k = n_buckets_for("FATALITIES")
    hist = [0.0] * k
    for c in counts:
        j = _bucket_index_for_value(float(round(c)), "FATALITIES")
        if j is not None:
            hist[j] += 1.0
    total = sum(hist) or 1.0
    probs = [max(h / total, floor) for h in hist]
    z = sum(probs)
    return [p / z for p in probs]


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    i = min(max(int(round(q * (len(sorted_vals) - 1))), 0), len(sorted_vals) - 1)
    return float(sorted_vals[i])


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def measured_reporting_completeness(con) -> Tuple[Optional[float], int]:
    """Share of a month's final count that its snapshots held, over the days
    they covered, measured where the complete month now exists.

    Day-of-month coverage is divided out with the snapshot's own share of
    days, so what is left is the late-report part. None below
    ``MIN_MEASURED_CASES`` country-months with deaths."""
    if not _table_exists(con, SNAPSHOT_TABLE):
        return None, 0
    from pythia.tools.base_rate_spd import acled_complete_month_clause

    complete = acled_complete_month_clause(con)
    if complete != "TRUE":
        complete = "f.updated_at >= CAST(f.month AS DATE) + INTERVAL 1 MONTH"
    rows = con.execute(
        f"""
        SELECT s.fatalities, f.fatalities, s.month, s.latest_event_date
        FROM {SNAPSHOT_TABLE} s
        JOIN acled_monthly_fatalities f
          ON upper(f.iso3) = s.iso3 AND f.month = s.month AND {complete}
        WHERE f.fatalities > 0 AND s.latest_event_date IS NOT NULL
        """
    ).fetchall()
    ratios: List[float] = []
    for part, final, mon, latest in rows:
        days = calendar.monthrange(mon.year, mon.month)[1]
        share = _share_covered(mon, latest, days)
        if share <= 0.1 or final <= 0:
            continue
        ratios.append(min(float(part) / (float(final) * share), 1.5))
    if len(ratios) < MIN_MEASURED_CASES:
        return None, len(ratios)
    ratios.sort()
    return min(max(_quantile(ratios, 0.5), 0.3), 1.0), len(ratios)


def _share_covered(month: date, latest_event: Optional[date], days_in_month: int) -> float:
    if latest_event is None:
        return 0.0
    if latest_event < month:
        return 0.0
    if (latest_event.year, latest_event.month) != (month.year, month.month):
        return 1.0
    return latest_event.day / float(days_in_month)


def build(con, *, snapshot_date: Optional[str] = None) -> Dict[str, Any]:
    """Write ``acled_nowcast`` rows for one snapshot (the newest by default).
    Idempotent. Never raises on missing data; returns a report."""
    from pythia.tools import base_rate_spd as brs

    ensure_tables(con)
    run = con.execute(
        f"SELECT month, snapshot_date, latest_event_date FROM {SNAPSHOT_RUNS_TABLE} "
        + ("WHERE snapshot_date = ? " if snapshot_date else "")
        + "ORDER BY snapshot_date DESC, month DESC LIMIT 1",
        [snapshot_date] if snapshot_date else [],
    ).fetchone()
    if not run:
        return {"status": "no_snapshot"}
    mon, snap, latest = run
    days = calendar.monthrange(mon.year, mon.month)[1]
    share = _share_covered(mon, latest, days)
    measured, n_measured = measured_reporting_completeness(con)
    g = measured if measured is not None else DEFAULT_REPORTING_COMPLETENESS
    g_source = (f"measured:{n_measured}_country_months" if measured is not None
                else f"assumed:{DEFAULT_REPORTING_COMPLETENESS} ({n_measured} measured cases, need {MIN_MEASURED_CASES})")
    partial = {str(i).upper(): int(v or 0) for i, v in con.execute(
        f"SELECT iso3, fatalities FROM {SNAPSHOT_TABLE} WHERE month = ? AND snapshot_date = ?",
        [mon, snap]).fetchall()}
    ym = mon.strftime("%Y-%m")
    prev_ym = brs._add_months(ym, -1)
    first = brs._add_months(ym, -13)
    by_iso, live = brs._acled_series_all(con, first, prev_ym)
    universe = set(by_iso) | set(partial)
    con.execute(f"DELETE FROM {NOWCAST_TABLE} WHERE month = ? AND snapshot_date = ?", [mon, snap])
    now = _utcnow()
    n = 0
    # The method the backtest chose (prompt 10 Part C): v2 where it beat v1.
    v2 = None
    try:
        from pythia.tools import nowcast_backtest as nb

        chosen = nb.latest_fit(con)
        if chosen and chosen.get("method") == "v2" and chosen.get("fit"):
            try:
                from pythia.tools import early_signals  # noqa: F401  registers predictors
            except Exception:  # noqa: BLE001
                pass
            v2 = (nb, chosen["fit"], nb.extra_features(con) if chosen["fit"].get("names") else {})
    except Exception as exc:  # noqa: BLE001
        LOG.warning("acled_nowcast: chosen method unreadable, using v1 (%s)", exc)
    for iso in sorted(universe):
        hist_months = brs._window_months(ym, 12)
        series = brs._filled(by_iso.get(iso, {}), hist_months, live)
        if not series and iso not in partial:
            continue
        level_ym = max(series) if series else None
        level_v = float(series[level_ym]) if level_ym else 0.0
        size = nb_size_from_history(list(series.values()))
        seed = SEED + (sum(ord(c) for c in iso))
        if v2 is not None and share > 0:
            last3 = [float(series[m]) for m in sorted(series)[-3:]] or [level_v]
            row = {"iso3": iso, "ym": ym, "partial": float(partial.get(iso, 0)), "level": level_v,
                   "mean3": sum(last3) / len(last3), "share": share}
            sims = v2[0].v2_counts(row, v2[1], v2[2], seed)
        else:
            sims = predictive_counts(partial.get(iso, 0), share, g, level_v, size, seed=seed)
        sims_sorted = sorted(sims)
        probs = counts_to_bucket_probs(sims, brs.LEVEL_VOLATILITY_FLOOR)
        con.execute(
            f"INSERT INTO {NOWCAST_TABLE} VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [iso, mon, snap, int(partial.get(iso, 0)), int(round(share * days)), days,
             share, g, g_source, level_ym, level_v, size, sum(sims) / len(sims),
             _quantile(sims_sorted, 0.1), _quantile(sims_sorted, 0.5),
             _quantile(sims_sorted, 0.9), json.dumps([round(p, 6) for p in probs]), now],
        )
        n += 1
    return {"status": "ok", "month": ym, "snapshot_date": str(snap), "share_covered": share,
            "reporting_completeness": g, "completeness_source": g_source, "rows": n,
            "method": "v2" if v2 is not None and share > 0 else "v1"}


# ---------------------------------------------------------------------------
# The reference
# ---------------------------------------------------------------------------

def load_nowcast(con, iso3: str, month_ym: str, known_at: Any) -> Optional[Dict[str, Any]]:
    """The newest nowcast of (country, month) dated on or before ``known_at``."""
    if not _table_exists(con, NOWCAST_TABLE):
        return None
    when = _to_date(known_at)
    row = con.execute(
        f"""
        SELECT share_covered, probs_json, snapshot_date, partial_count, mean_full
        FROM {NOWCAST_TABLE}
        WHERE iso3 = ? AND strftime(month, '%Y-%m') = ? AND snapshot_date <= ?
        ORDER BY snapshot_date DESC LIMIT 1
        """,
        [str(iso3).upper(), month_ym, when],
    ).fetchone()
    if not row:
        return None
    share, probs, snap, part, mean_full = row
    return {"share_covered": float(share or 0.0), "probs": json.loads(probs),
            "snapshot_date": str(snap), "partial_count": part, "mean_full": mean_full}


def pool_with_level_distribution(
    con,
    iso3: str,
    as_of: Any,
    level_ym: str,
    level_probs: Sequence[float],
    horizons: Sequence[int] = (1, 2, 3, 4, 5, 6),
    known_at: Any = None,
) -> Dict[int, List[float]]:
    """The reference pool with ``level_ym`` as the newest level, read as a
    distribution over buckets rather than one count (pure on the DB).

    12-month shares: the 11 complete months before ``level_ym`` plus the
    level distribution as the newest month. Transition: per bucket b with
    probability q_b, the moves from b over the gap (own pairs, pooled with the
    same activity band below ``LEVEL_VOLATILITY_MIN_PAIRS``), mixed by q_b.
    Pooled at ``REFERENCE_POOL_WEIGHT_CONFLICTOLOGY``.
    """
    from pythia.tools import base_rate_spd as brs

    k = len(level_probs)
    state, _why = brs._acled_level(con, iso3, as_of, known_at)
    if state is None:
        return {}
    iso, by_iso, live = state["iso"], state["by_iso"], state["live"]
    window_ym = state["window_ym"]
    hist = brs._window_months(level_ym, 11)
    series = brs._filled(by_iso[iso], hist, live)
    counts = [0.0] * k
    for v in series.values():
        j = brs._bucket_index_for_value(v, "FATALITIES")
        if j is not None:
            counts[j] += 1.0
    for j, q in enumerate(level_probs):
        counts[j] += float(q)
    total = sum(counts)
    c12 = [max(c / total, brs.LEVEL_VOLATILITY_FLOOR) for c in counts]
    z = sum(c12)
    c12 = [x / z for x in c12]
    move_window = brs._window_months(level_ym, brs.CONFLICT_WINDOW_MONTHS)
    own = brs._filled(by_iso[iso], move_window, live)
    median_bucket = brs._bucket_index_for_value(brs._median(list(own.values()) or [0.0]), "FATALITIES")
    band: Optional[List[Dict[str, float]]] = None
    out: Dict[int, List[float]] = {}
    for h in horizons:
        target = brs._add_months(window_ym, int(h) - 1)
        gap = brs._month_diff(level_ym, target)
        if gap < 1:
            continue
        mixed = [0.0] * k
        mass = 0.0
        for b, q in enumerate(level_probs):
            if q < 1e-4:
                continue
            moves = brs._bucket_moves(own, gap, b)
            if len(moves) < brs.LEVEL_VOLATILITY_MIN_PAIRS:
                if band is None:
                    band = []
                    for other, obs in by_iso.items():
                        if other == iso:
                            continue
                        s2 = brs._filled(obs, move_window, live)
                        if s2 and brs._bucket_index_for_value(
                            brs._median(list(s2.values())), "FATALITIES") == median_bucket:
                            band.append(s2)
                for s2 in band:
                    moves.extend(brs._bucket_moves(s2, gap, b))
            if not moves:
                continue
            for d in moves:
                j = min(max(b + d, 0), k - 1)
                mixed[j] += q / len(moves)
            mass += q
        if mass <= 0:
            tr = c12
        else:
            tr = [max(x / mass, brs.LEVEL_VOLATILITY_FLOOR) for x in mixed]
            z = sum(tr)
            tr = [x / z for x in tr]
        out[int(h)] = brs.pool_vectors(c12, tr, brs.REFERENCE_POOL_WEIGHT_CONFLICTOLOGY)
    return out


def nowcast_pool_spds(
    con,
    iso3: str,
    as_of: Any,
    horizons: Sequence[int] = (1, 2, 3, 4, 5, 6),
    known_at: Any = None,
) -> Tuple[Dict[int, List[float]], str, Dict[str, Any]]:
    """``share x pool_with_nowcast_level + (1 - share) x reference pool``.

    The nowcast month is the month in progress on ``known_at`` (it must lie
    before the window). Empty with a reason when no nowcast is dated on or
    before ``known_at``: a forecast with no partial reading gets no row.
    """
    from pythia.tools import base_rate_spd as brs

    when = _to_date(known_at) if known_at is not None else date.today()
    month_ym = when.strftime("%Y-%m")
    window_ym = brs._as_of_ym(as_of)
    if month_ym >= window_ym:
        return {}, brs.NO_BASE_RATE_SOURCE, {"reason": "nowcast month is inside the window"}
    nc = load_nowcast(con, iso3, month_ym, when)
    if not nc:
        return {}, brs.NO_BASE_RATE_SOURCE, {"reason": "no nowcast dated on or before the forecast"}
    ref, _src, ref_detail = brs.reference_pool_spds(con, iso3, as_of, horizons, when)
    if not ref:
        return {}, brs.NO_BASE_RATE_SOURCE, ref_detail
    with_now = pool_with_level_distribution(con, iso3, as_of, month_ym, nc["probs"], horizons, when)
    w = min(max(nc["share_covered"], 0.0), 1.0)
    out: Dict[int, List[float]] = {}
    for h, r in ref.items():
        n = with_now.get(h)
        out[h] = brs.pool_vectors(n, r, w) if n and len(n) == len(r) else list(r)
    return out, NOWCAST_MODEL_SOURCE, {
        "score_family": "spd", "method": "ref_pool_with_nowcast_level",
        "nowcast_month": month_ym, "share_covered": w,
        "snapshot_date": nc["snapshot_date"], "partial_count": nc["partial_count"],
        "level_month": ref_detail.get("conflictology", {}).get("level_month"),
        "level_value": ref_detail.get("conflictology", {}).get("level_value"),
        "known_at": when.isoformat(), "horizons": {},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["build"])
    ap.add_argument("--db-url", default=os.getenv("PYTHIA_DB_URL", ""))
    ap.add_argument("--snapshot-date", default=None)
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    from resolver.db import duckdb_io

    con = duckdb_io.get_db(args.db_url or duckdb_io.DEFAULT_DB_URL)
    try:
        report = build(con, snapshot_date=args.snapshot_date)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("acled_nowcast build failed: %s", exc)
        report = {"status": "error", "error": str(exc)}
    finally:
        duckdb_io.close_db(con)
    print(json.dumps(report, indent=2, default=str))
    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
