# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The regime-change flag as a number (Dec 2026, conflict batch 2 Part C).

An "up" flag on an ACE/FATALITIES question has been followed by an upward
bucket move in about 11 to 17% of resolved cases. This module fits what the
flag has been worth and applies exactly that, as a scored reference.

Samples: resolved, non-test ACE/FATALITIES questions (scored class, exact
outcomes), one per (question, horizon 1..3). The flag is the one the
question's HS run of record set (``questions.hs_run_id`` -> ``hs_triage``),
or for ``source='shadow'`` the RC shadow arm's assessment of the same run
(``hs_rc_shadow``, ``is_replay`` rows left out, status ok). The START bucket
is the level month the forecaster could read on its forecast date
(``base_rate_spd._acled_level``); the MOVE is the outcome bucket minus the
start bucket.

Unconditional: for each sample, the bucket-move distribution from its start
bucket over the same gap, across every country's last 36 complete ACLED
months before the forecast (the level-transition recipe pooled across all
countries). A cell's unconditional distribution is the mean of its samples'.

Cell = (source, RC level, direction, horizon); level 0 is "no flag". The raw
move distribution is shrunk toward the cell's unconditional one with a prior
worth ``PRIOR_QUESTIONS`` (30) questions. The table ``rc_transition`` keeps n,
raw and shrunk shares (down, same, up), the unconditional shares, and the
difference in the share moving up from the unconditional with a 90% interval
resampling questions; ``separates`` says whether that interval clears zero.

The reference ``__ext_rc_conditional`` (and ``__ext_rc_conditional_shadow``)
is the reference pool tilted by the shrunk-over-unconditional ratio for the
question's flag cell, ``p'_b ∝ p_b x ratio(b - start)``, at horizons 1..3,
and the reference pool unchanged at 4..6 or with no flag. The tilt for a
question is fitted only on questions whose outcome months were known
(``ACLED_SETTLE_DAYS`` after month end) before that question's forecast date,
so the reference never sees its own outcome.

Movement (Dec 2026, pre-13 December follow-up, Part E): batch 2 found the
flag does not predict DIRECTION. ``rc_movement`` asks whether it predicts that
anything moves: per RC level, the share of resolved questions whose count left
its start bucket (one or more buckets, and two or more, either direction) at
any of months 1 to 3, against unflagged questions in the same activity band
(``base_rate_spd.COUNT_SIZE_BANDS``). Shares carry Wilson intervals, the
difference Newcombe's; the all-bands row standardises the unflagged share to
the flagged questions' band mix (the MOVER combination of the band intervals).
Below ``MIN_SEPARATION_N`` questions on either side a cell is reported and
never called. Routing is not changed by any of it.

CLI: ``python -m pythia.tools.rc_transition fit --db-url ...`` writes the
tables and prints the report. Read-only on everything else.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

TABLE = "rc_transition"
PRIOR_QUESTIONS = 30.0
#: Below this many samples a cell's interval is reported and never called a
#: separation: one question that moved up says nothing about a flag.
MIN_SEPARATION_N = 10
#: Pooled rows: every flagged level together, horizons 1-3 together, stored
#: with ``rc_level = -1`` and ``horizon = 0``.
POOLED = -1
HORIZONS = (1, 2, 3)
RATIO_BOUNDS = (0.25, 4.0)
MIN_UNCONDITIONAL = 1e-3
SOURCES = ("production", "shadow")
MODEL_NAME = {"production": "__ext_rc_conditional", "shadow": "__ext_rc_conditional_shadow"}


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def _has_col(con, table: str, col: str) -> bool:
    try:
        return any(str(r[1]).lower() == col for r in con.execute(f"PRAGMA table_info('{table}')").fetchall())
    except Exception:  # noqa: BLE001
        return False


@dataclass
class Sample:
    question_id: str
    iso3: str
    horizon: int
    level: int
    direction: str
    start_bucket: int
    outcome_bucket: int
    gap: int
    forecast_date: date
    known_by: date
    uncond: Dict[int, float]

    @property
    def move(self) -> int:
        return self.outcome_bucket - self.start_bucket

    @property
    def flagged(self) -> bool:
        return self.level >= 1


def cell_key(level: int, direction: str) -> Tuple[int, str]:
    """Level 0 is one cell ("no flag") whatever direction it carries."""
    if int(level or 0) <= 0:
        return 0, "none"
    return int(level), str(direction or "unclear").lower()


# ---------------------------------------------------------------------------
# Pure arithmetic
# ---------------------------------------------------------------------------

def move_distribution(moves: Sequence[int]) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for d in moves:
        out[int(d)] = out.get(int(d), 0.0) + 1.0
    n = float(len(moves)) or 1.0
    return {d: c / n for d, c in out.items()}


def mean_distribution(dists: Sequence[Dict[int, float]]) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for dist in dists:
        for d, p in dist.items():
            out[d] = out.get(d, 0.0) + p / len(dists)
    return out


def shrink(raw: Dict[int, float], uncond: Dict[int, float], n: int,
           prior: float = PRIOR_QUESTIONS) -> Dict[int, float]:
    keys = set(raw) | set(uncond)
    return {d: (n * raw.get(d, 0.0) + prior * uncond.get(d, 0.0)) / (n + prior) for d in keys}


def tilt_ratios(shrunk: Dict[int, float], uncond: Dict[int, float]) -> Dict[int, float]:
    lo, hi = RATIO_BOUNDS
    return {d: min(max(shrunk.get(d, 0.0) / max(uncond.get(d, 0.0), MIN_UNCONDITIONAL), lo), hi)
            for d in set(shrunk) | set(uncond)}


def tilt_vector(vec: Sequence[float], start_bucket: int, ratios: Dict[int, float],
                floor: float) -> List[float]:
    """``p'_b ∝ p_b x ratio(b - start)``, floored and renormalised (pure)."""
    out = [float(p) * ratios.get(b - int(start_bucket), 1.0) for b, p in enumerate(vec)]
    out = [max(x, floor) for x in out]
    z = sum(out)
    return [x / z for x in out]


def shares(dist: Dict[int, float]) -> Tuple[float, float, float]:
    down = sum(p for d, p in dist.items() if d < 0)
    same = dist.get(0, 0.0)
    up = sum(p for d, p in dist.items() if d > 0)
    return down, same, up


def wilson_interval(k: int, n: int, z: float = 1.645) -> Tuple[float, float]:
    """90% Wilson score interval for a share (pure)."""
    import math

    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(centre - half, 0.0), min(centre + half, 1.0)


def separation_interval(samples: Sequence[Sample]) -> Tuple[float, float, float]:
    """Share moving up minus the mean unconditional share up, with a 90%
    interval: the Wilson interval of the observed share minus the expected
    share. Each sample is one question in its cell, so the count is binomial.
    A bootstrap was tried first and called 0 ups in 13 a separation, because
    resampling a column of zeros has no spread."""
    n = len(samples)
    if not n:
        return 0.0, float("nan"), float("nan")
    k = sum(1 for s in samples if s.move > 0)
    expected = sum(shares(s.uncond)[2] for s in samples) / n
    lo, hi = wilson_interval(k, n)
    return k / n - expected, lo - expected, hi - expected


# ---------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------

def _unconditional(con, cache: Dict, level_ym: str, start_bucket: int, gap: int) -> Dict[int, float]:
    from pythia.tools import base_rate_spd as brs

    key = (level_ym, int(start_bucket), int(gap))
    if key in cache:
        return cache[key]
    sk = ("series", level_ym)
    if sk not in cache:
        first = brs._add_months(level_ym, -(brs.CONFLICT_WINDOW_MONTHS + 1))
        by_iso, live = brs._acled_series_all(con, first, level_ym)
        window = brs._window_months(brs._add_months(level_ym, 1), brs.CONFLICT_WINDOW_MONTHS)
        cache[sk] = [brs._filled(obs, window, live) for obs in by_iso.values()]
    moves: List[int] = []
    for s in cache[sk]:
        moves.extend(brs._bucket_moves(s, gap, int(start_bucket)))
    cache[key] = move_distribution(moves) if moves else {0: 1.0}
    return cache[key]


def _flags(con, source: str) -> Dict[Tuple[str, str], Tuple[int, str]]:
    """{(hs_run_id, iso3): (level, direction)} for ACE."""
    out: Dict[Tuple[str, str], Tuple[int, str]] = {}
    if source == "production":
        if not _table_exists(con, "hs_triage"):
            return out
        rows = con.execute(
            "SELECT run_id, upper(iso3), regime_change_level, regime_change_direction "
            "FROM hs_triage WHERE upper(hazard_code) = 'ACE'"
        ).fetchall()
    else:
        if not _table_exists(con, "hs_rc_shadow"):
            return out
        replay = " AND NOT COALESCE(is_replay, FALSE)" if _has_col(con, "hs_rc_shadow", "is_replay") else ""
        rows = con.execute(
            "SELECT hs_run_id, upper(iso3), level, direction FROM hs_rc_shadow "
            f"WHERE upper(hazard_code) = 'ACE' AND lower(COALESCE(status, 'ok')) = 'ok'{replay}"
        ).fetchall()
    for run, iso, lvl, dirn in rows:
        if run is None or iso is None:
            continue
        out[(str(run), str(iso))] = (int(lvl or 0), str(dirn or "unclear").lower())
    return out


def load_samples(con, source: str = "production") -> List[Sample]:
    from pythia.tools import base_rate_spd as brs
    from pythia.tools.score_baselines import _forecast_time

    if not _table_exists(con, "questions") or not _table_exists(con, "resolutions"):
        return []
    flags = _flags(con, source)
    if not flags:
        return []
    from pythia.tools.scoring_class import exact_outcome_clause, scored_only_clause

    test = " AND NOT COALESCE(q.is_test, FALSE)" if _has_col(con, "questions", "is_test") else ""
    rows = con.execute(
        f"""
        SELECT q.question_id, upper(q.iso3), q.hs_run_id, CAST(q.window_start_date AS VARCHAR),
               r.horizon_m, r.value
        FROM questions q JOIN resolutions r ON r.question_id = q.question_id
        WHERE upper(q.hazard_code) = 'ACE' AND upper(q.metric) = 'FATALITIES'
          AND r.horizon_m BETWEEN 1 AND 3 AND r.value IS NOT NULL{test}
          {scored_only_clause(con, 'r')}{exact_outcome_clause(con, 'r')}
        """
    ).fetchall()
    cache: Dict = {}
    fdates: Dict[str, Optional[date]] = {}
    out: List[Sample] = []
    for qid, iso, run, window, h, value in rows:
        flag = flags.get((str(run), str(iso)))
        if flag is None:
            continue
        window_ym = str(window)[:7]
        if qid not in fdates:
            ft = _forecast_time(con, qid)
            fdates[qid] = (ft.date() if isinstance(ft, datetime) else ft) if ft else None
        fdate = fdates[qid] or date(int(window_ym[:4]), int(window_ym[5:7]), 1) - timedelta(days=18)
        state, _why = brs._acled_level(con, iso, window_ym, fdate)
        if state is None:
            continue
        lvl_v = state["by_iso"][state["iso"]].get(state["level_ym"], 0.0)
        sb = brs._bucket_index_for_value(lvl_v, "FATALITIES")
        ob = brs._bucket_index_for_value(float(value), "FATALITIES")
        if sb is None or ob is None:
            continue
        target = brs._add_months(window_ym, int(h) - 1)
        gap = brs._month_diff(state["level_ym"], target)
        nxt = brs._add_months(target, 1)
        known_by = date(int(nxt[:4]), int(nxt[5:7]), 1) + timedelta(days=brs.ACLED_SETTLE_DAYS)
        out.append(Sample(
            question_id=str(qid), iso3=str(iso), horizon=int(h), level=flag[0], direction=flag[1],
            start_bucket=sb, outcome_bucket=ob, gap=gap, forecast_date=fdate, known_by=known_by,
            uncond=_unconditional(con, cache, state["level_ym"], sb, gap),
        ))
    return out


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

def fit_cells(samples: Sequence[Sample]) -> Dict[Tuple[int, str, int], Dict[str, Any]]:
    """{(level, direction, horizon): {n, raw, shrunk, uncond, ratios, ...}} (pure)."""
    cells: Dict[Tuple[int, str, int], List[Sample]] = {}
    for s in samples:
        lvl, dirn = cell_key(s.level, s.direction)
        cells.setdefault((lvl, dirn, s.horizon), []).append(s)
    out: Dict[Tuple[int, str, int], Dict[str, Any]] = {}
    for key, ss in cells.items():
        n_q = len({s.question_id for s in ss})
        raw = move_distribution([s.move for s in ss])
        unc = mean_distribution([s.uncond for s in ss])
        shr = shrink(raw, unc, n_q)
        point, lo, hi = separation_interval(ss)
        out[key] = {
            "n_questions": n_q, "raw": raw, "uncond": unc, "shrunk": shr,
            "ratios": tilt_ratios(shr, unc),
            "up_minus_uncond": point, "lo90": lo, "hi90": hi,
            "separates": bool(len(ss) >= MIN_SEPARATION_N and lo == lo and hi == hi
                              and (lo > 0 or hi < 0)),
        }
    # Pooled: each direction over every flagged level and horizons 1-3, and
    # "no flag" over horizons 1-3. Never used to tilt; reported only.
    groups: Dict[Tuple[int, str, int], List[Sample]] = {}
    for s in samples:
        lvl, dirn = cell_key(s.level, s.direction)
        groups.setdefault((POOLED if lvl else 0, dirn, 0), []).append(s)
    for key, ss in groups.items():
        point, lo, hi = separation_interval(ss)
        raw = move_distribution([s.move for s in ss])
        unc = mean_distribution([s.uncond for s in ss])
        n_q = len({s.question_id for s in ss})
        out[key] = {
            "n_questions": n_q, "raw": raw, "uncond": unc, "shrunk": shrink(raw, unc, n_q),
            "ratios": {}, "up_minus_uncond": point, "lo90": lo, "hi90": hi,
            "separates": bool(len(ss) >= MIN_SEPARATION_N and (lo > 0 or hi < 0)),
            "pooled": True,
        }
    return out


# ---------------------------------------------------------------------------
# Movement: does the flag predict that anything moves? (Part E)
# ---------------------------------------------------------------------------

MOVEMENT_TABLE = "rc_movement"
ALL_BANDS = -1


def _band_of_bucket(b: int) -> int:
    from pythia.tools.base_rate_spd import COUNT_SIZE_BANDS

    for i, members in enumerate(COUNT_SIZE_BANDS):
        if int(b) in members:
            return i
    return len(COUNT_SIZE_BANDS) - 1


def question_moves(samples: Sequence[Sample]) -> Dict[str, Dict[str, Any]]:
    """Per question: its flag level, start band, and whether its count moved
    one or more / two or more buckets (either way) at any resolved month 1-3."""
    out: Dict[str, Dict[str, Any]] = {}
    for s in samples:
        q = out.setdefault(s.question_id, {"level": cell_key(s.level, s.direction)[0],
                                           "band": _band_of_bucket(s.start_bucket),
                                           "moved1": False, "moved2": False})
        if abs(s.move) >= 1:
            q["moved1"] = True
        if abs(s.move) >= 2:
            q["moved2"] = True
    return out


def _diff(k1: int, n1: int, k0: int, n0: int) -> Tuple[float, float, float]:
    from pythia.tools.signal_hit_rates import diff_interval

    return diff_interval(k1, n1, k0, n0)


def movement_cells(samples: Sequence[Sample]) -> List[Dict[str, Any]]:
    """Rows per (level, band) and per level over all bands (pure)."""
    import math

    qs = question_moves(samples)
    levels = sorted({q["level"] for q in qs.values() if q["level"] > 0})
    rows: List[Dict[str, Any]] = []
    for lvl in levels + [POOLED]:
        flagged = [q for q in qs.values() if (q["level"] > 0 if lvl == POOLED else q["level"] == lvl)]
        if not flagged:
            continue
        bands = sorted({q["band"] for q in flagged})
        for what in ("moved1", "moved2"):
            parts = []
            for b in bands:
                f = [q for q in flagged if q["band"] == b]
                u = [q for q in qs.values() if q["level"] == 0 and q["band"] == b]
                k1, n1 = sum(1 for q in f if q[what]), len(f)
                k0, n0 = sum(1 for q in u if q[what]), len(u)
                d, lo, hi = _diff(k1, n1, k0, n0) if n0 else (float("nan"),) * 3
                row = {"rc_level": lvl, "band": b, "moved": what, "n_flagged": n1, "k_flagged": k1,
                       "n_unflagged": n0, "k_unflagged": k0,
                       "share_flagged": k1 / n1 if n1 else None,
                       "share_unflagged": k0 / n0 if n0 else None,
                       "diff": d, "lo90": lo, "hi90": hi}
                row["called"] = bool(n1 >= MIN_SEPARATION_N and n0 >= MIN_SEPARATION_N)
                row["separates"] = bool(row["called"] and lo == lo and (lo > 0 or hi < 0))
                rows.append(row)
                parts.append(row)
            # All bands: unflagged standardised to the flagged band mix.
            usable = [r for r in parts if r["n_unflagged"]]
            w = sum(r["n_flagged"] for r in usable)
            if not w:
                continue
            d = sum(r["n_flagged"] * r["diff"] for r in usable) / w
            lo = d - math.sqrt(sum(((r["n_flagged"] / w) * (r["diff"] - r["lo90"])) ** 2 for r in usable))
            hi = d + math.sqrt(sum(((r["n_flagged"] / w) * (r["hi90"] - r["diff"])) ** 2 for r in usable))
            n1 = sum(r["n_flagged"] for r in usable)
            n0 = sum(r["n_unflagged"] for r in usable)
            k1 = sum(r["k_flagged"] for r in usable)
            exp0 = sum(r["n_flagged"] * (r["share_unflagged"] or 0.0) for r in usable) / w
            row = {"rc_level": lvl, "band": ALL_BANDS, "moved": what, "n_flagged": n1, "k_flagged": k1,
                   "n_unflagged": n0, "k_unflagged": sum(r["k_unflagged"] for r in usable),
                   "share_flagged": k1 / n1 if n1 else None, "share_unflagged": exp0,
                   "diff": d, "lo90": lo, "hi90": hi,
                   "called": bool(n1 >= MIN_SEPARATION_N and n0 >= MIN_SEPARATION_N)}
            row["separates"] = bool(row["called"] and (lo > 0 or hi < 0))
            rows.append(row)
    return rows


def movement_sentence(rows: Sequence[Dict[str, Any]]) -> str:
    """One sentence answering: does the flag predict that anything moves?"""
    pooled = {r["moved"]: r for r in rows if r["rc_level"] == POOLED and r["band"] == ALL_BANDS}
    r1 = pooled.get("moved1")
    if not r1:
        return "No flagged ACE/FATALITIES question with a resolved month 1-3 and an unflagged comparison yet."
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    pp = lambda x: f"{100 * x:+.1f}"  # noqa: E731
    head = (f"Flagged questions moved at least one bucket within months 1-3 in {pct(r1['share_flagged'])} of "
            f"{r1['n_flagged']} cases against {pct(r1['share_unflagged'])} for unflagged questions in the same "
            f"activity bands, {pp(r1['diff'])} points [{pp(r1['lo90'])}, {pp(r1['hi90'])}]")
    r2 = pooled.get("moved2")
    if r2:
        head += (f" (two or more buckets: {pct(r2['share_flagged'])} against {pct(r2['share_unflagged'])}, "
                 f"{pp(r2['diff'])} [{pp(r2['lo90'])}, {pp(r2['hi90'])}])")
    if not r1["called"]:
        verdict = "too few questions to call"
    elif r1["separates"] and r1["lo90"] > 0:
        verdict = "the flag predicts movement"
    elif r1["separates"]:
        verdict = "flagged questions move less"
    else:
        verdict = "the flag does not separate movement from no movement"
    return f"{head}: {verdict}."


def ensure_movement_table(con) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {MOVEMENT_TABLE} (
            source TEXT, rc_level INTEGER, band INTEGER, moved TEXT,
            n_flagged INTEGER, k_flagged INTEGER, n_unflagged INTEGER, k_unflagged INTEGER,
            share_flagged DOUBLE, share_unflagged DOUBLE,
            diff DOUBLE, diff_lo90 DOUBLE, diff_hi90 DOUBLE,
            called BOOLEAN, separates BOOLEAN, as_of_month TEXT, fitted_at TIMESTAMP)""")


def ensure_table(con) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            source TEXT, rc_level INTEGER, direction TEXT, horizon INTEGER,
            n_questions INTEGER,
            raw_down DOUBLE, raw_same DOUBLE, raw_up DOUBLE,
            shrunk_down DOUBLE, shrunk_same DOUBLE, shrunk_up DOUBLE,
            uncond_down DOUBLE, uncond_same DOUBLE, uncond_up DOUBLE,
            up_minus_uncond DOUBLE, up_minus_uncond_lo90 DOUBLE, up_minus_uncond_hi90 DOUBLE,
            separates BOOLEAN, ratios_json TEXT, prior_questions DOUBLE,
            as_of_month TEXT, fitted_at TIMESTAMP)""")


def fit(con, as_of_month: Optional[str] = None) -> Dict[str, Any]:
    ensure_table(con)
    as_of = as_of_month or date.today().strftime("%Y-%m")
    con.execute(f"DELETE FROM {TABLE} WHERE as_of_month = ?", [as_of])
    report: Dict[str, Any] = {"as_of_month": as_of, "sources": {}}
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for source in SOURCES:
        try:
            samples = load_samples(con, source)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("rc_transition: %s samples unreadable: %s", source, exc)
            report["sources"][source] = {"error": str(exc)}
            continue
        cells = fit_cells(samples)
        rows = []
        for (lvl, dirn, h), c in sorted(cells.items()):
            rd, rs, ru = shares(c["raw"])
            sd, ss_, su = shares(c["shrunk"])
            ud, us, uu = shares(c["uncond"])
            con.execute(
                f"INSERT INTO {TABLE} VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [source, lvl, dirn, h, c["n_questions"], rd, rs, ru, sd, ss_, su, ud, us, uu,
                 c["up_minus_uncond"], c["lo90"], c["hi90"], c["separates"],
                 json.dumps({str(k): round(v, 4) for k, v in sorted(c["ratios"].items())}),
                 PRIOR_QUESTIONS, as_of, now],
            )
            rows.append({"level": lvl, "direction": dirn, "horizon": h, "n": c["n_questions"],
                         "raw_up": round(ru, 3), "shrunk_up": round(su, 3), "uncond_up": round(uu, 3),
                         "up_minus_uncond": round(c["up_minus_uncond"], 3),
                         "lo90": round(c["lo90"], 3) if c["lo90"] == c["lo90"] else None,
                         "hi90": round(c["hi90"], 3) if c["hi90"] == c["hi90"] else None,
                         "separates": c["separates"]})
        report["sources"][source] = {"n_samples": len(samples),
                                     "n_questions": len({s.question_id for s in samples}),
                                     "cells": rows}
        try:
            mrows = movement_cells(samples)
            ensure_movement_table(con)
            con.execute(f"DELETE FROM {MOVEMENT_TABLE} WHERE as_of_month = ? AND source = ?", [as_of, source])
            nan = lambda x: None if x is None or x != x else float(x)  # noqa: E731
            for r in mrows:
                con.execute(
                    f"INSERT INTO {MOVEMENT_TABLE} VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [source, r["rc_level"], r["band"], r["moved"], r["n_flagged"], r["k_flagged"],
                     r["n_unflagged"], r["k_unflagged"], nan(r["share_flagged"]), nan(r["share_unflagged"]),
                     nan(r["diff"]), nan(r["lo90"]), nan(r["hi90"]), r["called"], r["separates"], as_of, now],
                )
            report["sources"][source]["movement"] = {
                "sentence": movement_sentence(mrows),
                "rows": [{k: (round(v, 4) if isinstance(v, float) and v == v else v) for k, v in r.items()}
                         for r in mrows],
            }
        except Exception as exc:  # noqa: BLE001
            LOG.warning("rc_transition: movement failed for %s: %s", source, exc)
            report["sources"][source]["movement"] = {"error": str(exc)}
    return report


# ---------------------------------------------------------------------------
# The reference
# ---------------------------------------------------------------------------

class RcConditional:
    """Lazily loads the samples once per source and gives a question its
    tilted reference pool, fitted only on outcomes known before its forecast."""

    def __init__(self, con, source: str = "production"):
        self.con = con
        self.source = source
        self._samples: Optional[List[Sample]] = None
        self._fit_cache: Dict[date, Dict] = {}
        self._flags = None

    def samples(self) -> List[Sample]:
        if self._samples is None:
            try:
                self._samples = load_samples(self.con, self.source)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("rc_conditional: no samples (%s)", exc)
                self._samples = []
        return self._samples

    def flag_for(self, hs_run_id: str, iso3: str) -> Optional[Tuple[int, str]]:
        if self._flags is None:
            self._flags = _flags(self.con, self.source)
        return self._flags.get((str(hs_run_id), str(iso3).upper()))

    def spds(self, *, question_id: str, hs_run_id: str, iso3: str, window_ym: str,
             known_at: Any) -> Tuple[Dict[int, List[float]], Dict[str, Any]]:
        from pythia.tools import base_rate_spd as brs

        flag = self.flag_for(hs_run_id, iso3)
        if flag is None:
            return {}, {"reason": f"no {self.source} RC flag for the question's run"}
        when = brs._as_date(known_at)
        ref, _src, ref_detail = brs.reference_pool_spds(self.con, iso3, window_ym, known_at=when)
        if not ref:
            return {}, ref_detail
        lvl, dirn = cell_key(*flag)
        detail: Dict[str, Any] = {"rc_level": lvl, "direction": dirn, "known_at": when.isoformat(),
                                  "level_month": ref_detail.get("conflictology", {}).get("level_month"),
                                  "level_value": ref_detail.get("conflictology", {}).get("level_value"),
                                  "horizons": {}}
        if lvl == 0:
            return ref, {**detail, "tilt": "none (no flag)"}
        if when not in self._fit_cache:
            train = [s for s in self.samples() if s.known_by < when and s.question_id != question_id]
            self._fit_cache[when] = fit_cells(train)
        cells = self._fit_cache[when]
        state, _why = brs._acled_level(self.con, iso3, window_ym, when)
        if state is None:
            return ref, {**detail, "tilt": "none (no level)"}
        sb = brs._bucket_index_for_value(
            state["by_iso"][state["iso"]].get(state["level_ym"], 0.0), "FATALITIES")
        out = dict(ref)
        for h in HORIZONS:
            c = cells.get((lvl, dirn, h))
            if not c or h not in ref or sb is None:
                continue
            out[h] = tilt_vector(ref[h], sb, c["ratios"], brs.LEVEL_VOLATILITY_FLOOR)
            detail["horizons"][str(h)] = {"n_pairs": c["n_questions"], "gap_months": None}
        return out, detail


def _connect(db_url: str):
    import duckdb

    path = db_url[len("duckdb:///"):] if db_url.startswith("duckdb:///") else db_url
    return duckdb.connect(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["fit"])
    ap.add_argument("--db-url", default=os.getenv("PYTHIA_DB_URL", ""))
    ap.add_argument("--as-of-month", default=None)
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    con = _connect(args.db_url)
    try:
        report = fit(con, args.as_of_month)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("rc_transition fit failed: %s", exc)
        report = {"error": str(exc)}
    finally:
        con.close()
    print(json.dumps(report, indent=2, default=str))
    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
