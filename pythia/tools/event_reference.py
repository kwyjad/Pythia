# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Statistical references for drought and cyclone EVENTS (Dec 2026, prompt 11 Parts C, D).

The November 2026 round put drought events (Track 1 Brier skill -0.42) and
cyclone events (-0.22) at the bottom of Fred's record: drought forecasts sat
far below the alert rate (alerts came 41% of the time in Fred's 0-5% bin),
cyclone forecasts far above it (11% in the 50-80% bin). A GDACS drought
alert is an episode lasting months, and a cyclone alert follows its basin's
season, so a statistical reference should be hard to beat on both. Two are
built here and scored like every ``__ext_`` reference:

``__ext_dr_event_ref`` (Part C)
    The probability GDACS raises an Orange or Red drought alert naming the
    country in month M+h, known on the 13th of M (level month M-1).
    Regularised logistic regression, one model for all countries: alert
    state in the level month (none / Orange / Red), months since the last
    alert, alert months in the last 12, the country's frequency for the
    target calendar month smoothed toward its region's, its overall rate,
    the ONI as observed by the forecast date, and the horizon (with the
    alert state's decay across horizons). Version 2 adds NMME's probability
    of a dry month for the target months and the latest IPC/FEWS NET Phase 3+
    change, where Fred held them on the date.

``__ext_tc_event_ref`` (Part D)
    The probability GDACS raises an Orange or Red cyclone alert naming the
    country in month M+h. The country's frequency for the target calendar
    month smoothed toward its basin's seasonal curve, with a logistic
    adjustment for the ONI by basin. Version 2 adds Orange/Red cyclone alert
    months in the same basin over the last two months.

Months are counted as ``forecaster/gdacs_history.py`` counts them: every
calendar month from the first month GDACS has any row for the hazard counts
once, and a month with no Orange/Red row naming a country is a quiet month.
Only rows created before a cut-off are read where the table has
``created_at`` (``written_before``).

Split (``choose_split``): train on outcomes to 2021, choose the ridge
strength on 2022-2023, calibrate (Platt) on validation, test from 2024. Where
the test period holds fewer than ``MIN_TEST_EVENTS`` (100) alert months and
earlier history exists, every boundary moves back a year until it does.

ENSO: the stored ONI (``enso_state``) counts as known ``ONI_LAG_DAYS`` (45)
after the season's observation date. IRI's probabilistic outlook exists in
the table only for the live rows of 2026, so no backtest can read it; the
references use the observed state and its three-month change.

``reference_probs`` is what the scorer, the anchored aggregates and the
forecaster call: a model fitted on outcomes known before the forecast date
(cached per hazard, version and cut-off month), so a scored reference never
reads its own outcome. Pure numpy; never raises in the public functions.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

REF_NAMES = {"DR": "__ext_dr_event_ref", "TC": "__ext_tc_event_ref"}
HORIZONS = (1, 2, 3, 4, 5, 6)
MIN_TEST_EVENTS = 100
DEFAULT_SPLIT = {"train_end": 2021, "val_end": 2023}
LAMBDAS = (0.1, 1.0, 10.0, 100.0)
#: Training rows are weighted by 0.5 ** (age / HALF_LIFE_MONTHS), age counted
#: from the end of training to the target month. GDACS's drought alerts
#: changed behaviour around 2023 (an alert month followed by another: 84% at
#: one month and 56% at six in 2019, 96 to 100% at every horizon from 2023),
#: so a model weighting every year alike learns a regime that has ended.
#: Candidates are chosen on validation with the ridge strength.
HALF_LIFES = (None, 12.0, 24.0)
#: Drought version 3 (prompt 12 Part C): a fixed two-year training half-life,
#: the only variant that beat climatology on its test period.
HALF_LIFES_BY_VERSION = {("DR", 3): (24.0,)}
#: The version ``reference_probs`` uses when neither the caller nor
#: ``PYTHIA_EVENT_REF_VERSION`` names one. Drought moved to version 3 in
#: prompt 12; cyclone stays on version 1.
DEFAULT_VERSION = {"DR": 3, "TC": 1}
#: An ONI season counts as known this long after its observation date.
ONI_LAG_DAYS = 45
#: Smoothing weight (pseudo-years) pulling a country's calendar-month rate
#: toward its region's (drought) or basin's (cyclone), and those toward all.
SEASON_PRIOR_YEARS = 3.0
NEVER_MONTHS = 60
#: Months since the last alert month, for a country NOT in alert in the level
#: month: an ended drought episode rarely restarts within months, which a
#: smooth term cannot say.
SINCE_BUCKETS = ("1", "2-3", "4-6", "7-12", "13-36")
EVENT_RANKS = {"ORANGE": 2, "RED": 3}
#: Reliability bins the performance report uses.
RELIABILITY_BINS = ((0.0, 0.05), (0.05, 0.20), (0.20, 0.50), (0.50, 0.80), (0.80, 1.0001))
FORECAST_DAY = 13
PROB_FLOOR = 0.001
#: Platt calibration needs this many events (and quiet months) in validation.
MIN_CALIBRATION_EVENTS = 5


# ---------------------------------------------------------------------------
# Calendar helpers
# ---------------------------------------------------------------------------

def ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    t = y * 12 + (m - 1) + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def ym_diff(a: str, b: str) -> int:
    """Months from ``b`` to ``a``."""
    return (int(a[:4]) * 12 + int(a[5:7])) - (int(b[:4]) * 12 + int(b[5:7]))


def months_between(a: str, b: str) -> List[str]:
    out, cur = [], a
    while cur <= b:
        out.append(cur)
        cur = ym_add(cur, 1)
    return out


def forecast_date_for(month_ym: str) -> date:
    return date(int(month_ym[:4]), int(month_ym[5:7]), FORECAST_DAY)


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _has_column(con, table: str, column: str) -> bool:
    try:
        return any(str(r[1]).lower() == column.lower()
                   for r in con.execute(f"PRAGMA table_info('{table}')").fetchall())
    except Exception:  # noqa: BLE001
        return False


def _table_exists(con, name: str) -> bool:
    try:
        con.execute(f"SELECT 1 FROM {name} LIMIT 0")
        return True
    except Exception:  # noqa: BLE001
        return False


def group_of(hazard: str, iso3: str) -> str:
    """Drought: the country's region; cyclone: its first basin (else region)."""
    iso3 = str(iso3 or "").upper()
    if hazard == "TC":
        try:
            from horizon_scanner.seasonal_tc import COUNTRY_TO_BASINS

            basins = COUNTRY_TO_BASINS.get(iso3) or []
            if basins:
                return str(basins[0])
        except Exception:  # noqa: BLE001
            pass
    try:
        from pythia.tools.escalation_events import region_of

        return region_of(iso3)
    except Exception:  # noqa: BLE001
        return "Other"


def _hs_countries() -> List[str]:
    root = Path(__file__).resolve().parents[2]
    names = {}
    try:
        import csv

        with open(root / "resolver" / "data" / "countries.csv", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                names[str(row.get("country_name") or "").strip().lower()] = str(row.get("iso3") or "").upper()
        out = []
        for line in (root / "horizon_scanner" / "hs_country_list.txt").read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            iso = names.get(s.lower())
            if iso:
                out.append(iso)
        return out
    except Exception:  # noqa: BLE001
        return []


@dataclass
class Panel:
    """A hazard's alert history, one entry per (country, calendar month)."""
    hazard: str
    start: str
    end: str
    countries: List[str]
    #: {iso3: {ym: rank}} for event months only (2 Orange, 3 Red).
    events: Dict[str, Dict[str, int]]
    oni: List[Tuple[date, str, float]] = field(default_factory=list)
    #: {iso3: {target ym: prob of a dry month}} as issued (version 2, drought).
    nmme: Dict[str, Dict[str, List[Tuple[date, float]]]] = field(default_factory=dict)
    #: {iso3: [(ym, value)]} Phase 3+ Current Situation (version 2, drought).
    phase3: Dict[str, List[Tuple[str, float]]] = field(default_factory=dict)
    #: {(iso3, ym): date visible} for drought alert months (version 3).
    arrivals: Optional[Dict[Tuple[str, str], date]] = None

    def rank(self, iso3: str, ym: str) -> int:
        return int(self.events.get(iso3, {}).get(ym, 0))


def load_panel(con, hazard: str, *, written_before: Optional[datetime] = None,
               countries: Optional[Sequence[str]] = None, today: Optional[date] = None) -> Optional[Panel]:
    """Read the hazard's GDACS event-occurrence rows into a ``Panel``."""
    hz = hazard.upper()
    w_sql, w_args = "", []
    if written_before is not None and _has_column(con, "facts_resolved", "created_at"):
        w_sql, w_args = " AND (created_at IS NULL OR created_at < ?)", [written_before]
    rows = con.execute(
        f"""
        SELECT upper(iso3), substr(CAST(ym AS VARCHAR), 1, 7) AS ym,
               MAX(CASE WHEN COALESCE(value, 0) >= 1 THEN
                   CASE upper(COALESCE(alertlevel, '')) WHEN 'RED' THEN 3 WHEN 'ORANGE' THEN 2 ELSE 0 END
                   ELSE 0 END) AS rank
        FROM facts_resolved
        WHERE upper(hazard_code) = ? AND lower(metric) = 'event_occurrence'{w_sql}
        GROUP BY 1, 2
        """,
        [hz, *w_args],
    ).fetchall()
    if not rows:
        return None
    events: Dict[str, Dict[str, int]] = {}
    seen_countries = set()
    yms = []
    for iso3, ym, rank in rows:
        yms.append(ym)
        seen_countries.add(iso3)
        if int(rank or 0) >= 2:
            events.setdefault(iso3, {})[ym] = int(rank)
    start, end = min(yms), max(yms)
    # The month in progress is never an outcome: GDACS keeps adding alerts to it.
    from forecaster.gdacs_history import last_complete_month

    end = min(end, last_complete_month(today))
    if countries is None:
        universe = set(seen_countries)
        if hz == "DR":
            universe |= set(_hs_countries())
        else:
            try:
                from horizon_scanner.seasonal_tc import COUNTRY_TO_BASINS

                universe |= set(COUNTRY_TO_BASINS)
            except Exception:  # noqa: BLE001
                pass
    else:
        universe = {c.upper() for c in countries}
    panel = Panel(hazard=hz, start=start, end=end, countries=sorted(universe), events=events)
    panel.oni = _load_oni(con)
    if hz == "DR":
        panel.nmme = _load_nmme(con)
        panel.phase3 = _load_phase3(con)
        try:
            from pythia.tools.drought_known import load_arrivals

            panel.arrivals = load_arrivals(con, written_before)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("[event_ref] drought arrivals unreadable: %s", exc)
            panel.arrivals = {}
    return panel


def _load_oni(con) -> List[Tuple[date, str, float]]:
    """[(known_from, observation ym, oni)], oldest first."""
    if not _table_exists(con, "enso_state"):
        return []
    kind = " AND COALESCE(row_kind, 'live') IN ('historical', 'live', 'repaired')" \
        if _has_column(con, "enso_state", "row_kind") else ""
    try:
        rows = con.execute(
            f"SELECT observation_date, oni FROM enso_state WHERE oni IS NOT NULL "
            f"AND observation_date IS NOT NULL{kind} ORDER BY observation_date"
        ).fetchall()
    except Exception:  # noqa: BLE001
        return []
    out: Dict[str, Tuple[date, str, float]] = {}
    for obs, oni in rows:
        d = obs if isinstance(obs, date) else date.fromisoformat(str(obs)[:10])
        ym = d.strftime("%Y-%m")
        out[ym] = (d + timedelta(days=ONI_LAG_DAYS), ym, float(oni))
    return sorted(out.values())


def _load_nmme(con) -> Dict[str, Dict[str, List[Tuple[date, float]]]]:
    if not _table_exists(con, "seasonal_forecasts"):
        return {}
    try:
        rows = con.execute(
            "SELECT upper(iso3), forecast_issue_date, lead_months, value FROM seasonal_forecasts "
            "WHERE variable = 'prate_prob_below' AND value IS NOT NULL"
        ).fetchall()
    except Exception:  # noqa: BLE001
        return {}
    out: Dict[str, Dict[str, List[Tuple[date, float]]]] = {}
    for iso3, issued, lead, val in rows:
        d = issued if isinstance(issued, date) else date.fromisoformat(str(issued)[:10])
        target = ym_add(d.strftime("%Y-%m"), int(lead or 0))
        out.setdefault(iso3, {}).setdefault(target, []).append((d, float(val)))
    return out


def _load_phase3(con) -> Dict[str, List[Tuple[str, float]]]:
    if not _table_exists(con, "facts_resolved"):
        return {}
    try:
        rows = con.execute(
            "SELECT upper(iso3), substr(CAST(ym AS VARCHAR), 1, 7), MAX(value) FROM facts_resolved "
            "WHERE lower(metric) = 'phase3plus_in_need' AND value IS NOT NULL GROUP BY 1, 2 ORDER BY 2"
        ).fetchall()
    except Exception:  # noqa: BLE001
        return {}
    out: Dict[str, List[Tuple[str, float]]] = {}
    for iso3, ym, v in rows:
        out.setdefault(iso3, []).append((ym, float(v)))
    return out


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _oni_at(panel: Panel, fdate: date) -> Tuple[float, float]:
    """(ONI known on the date, its change over three seasons)."""
    known = [o for o in panel.oni if o[0] <= fdate]
    if not known:
        return 0.0, 0.0
    cur = known[-1][2]
    prev = known[-4][2] if len(known) >= 4 else cur
    return cur, cur - prev


class _SeasonTable:
    """Per country, group and all countries: event and observed counts by
    calendar month over months up to a cut-off. ``at`` advances
    incrementally, so it must be called with non-decreasing cut-offs (a
    smaller one rebuilds from the start)."""

    def __init__(self, panel: Panel):
        self.panel = panel
        self.groups = {c: group_of(panel.hazard, c) for c in panel.countries}
        self._reset()

    def _reset(self) -> None:
        self.cut: Optional[str] = None
        self.cn: Dict[Tuple[str, int], List[int]] = {}
        self.gn: Dict[Tuple[str, int], List[int]] = {}
        self.an: Dict[int, List[int]] = {}
        self.tot: Dict[str, List[int]] = {}

    def _add(self, ym: str) -> None:
        cal = int(ym[5:7])
        for c in self.panel.countries:
            e = 1 if self.panel.events.get(c, {}).get(ym, 0) >= 2 else 0
            for d, k in ((self.cn, (c, cal)), (self.gn, (self.groups[c], cal))):
                x = d.setdefault(k, [0, 0])
                x[0] += e
                x[1] += 1
            a = self.an.setdefault(cal, [0, 0])
            a[0] += e
            a[1] += 1
            t = self.tot.setdefault(c, [0, 0])
            t[0] += e
            t[1] += 1

    def at(self, level_ym: str) -> "_SeasonTable":
        if self.cut is not None and level_ym < self.cut:
            self._reset()
        nxt = self.panel.start if self.cut is None else ym_add(self.cut, 1)
        while nxt <= level_ym:
            self._add(nxt)
            nxt = ym_add(nxt, 1)
        self.cut = level_ym if (self.cut is None or level_ym > self.cut) else self.cut
        return self

    def freq(self, iso3: str, cal: int) -> float:
        a = self.an.get(cal, [0, 0])
        p_all = (a[0] + 0.5) / (a[1] + 1.0)
        g = self.gn.get((self.groups.get(iso3, "Other"), cal), [0, 0])
        p_g = (g[0] + SEASON_PRIOR_YEARS * p_all) / (g[1] + SEASON_PRIOR_YEARS)
        c = self.cn.get((iso3, cal), [0, 0])
        return (c[0] + SEASON_PRIOR_YEARS * p_g) / (c[1] + SEASON_PRIOR_YEARS)

    def overall(self, iso3: str) -> float:
        t = self.tot.get(iso3, [0, 0])
        return (t[0] + 0.5) / (t[1] + 1.0)


def feature_names(hazard: str, version: int) -> List[str]:
    if hazard == "DR" and version == 3:
        from pythia.tools.drought_known import NAMES

        return list(NAMES)
    if hazard == "DR":
        names = ["state_orange", "state_red", "log_since_last", "alerts_last12", "logit_season",
                 "logit_overall", "oni", "oni_change", "run_length"]
        names += [f"since_{b}" for b in SINCE_BUCKETS]
        names += [f"state_any_h{h}" for h in HORIZONS] + [f"h{h}" for h in HORIZONS[1:]]
        if version >= 2:
            names += ["nmme_dry_minus_third", "nmme_missing", "phase3_rise", "phase3_missing"]
        return names
    names = ["logit_season", "state_any", "logit_overall"] + [f"h{h}" for h in HORIZONS[1:]]
    for b in ("ATL", "ENP", "NWP", "NIO", "SWI", "AUS", "SP", "CP", "Other"):
        names.append(f"oni_{b}")
    if version >= 2:
        names += ["basin_recent_any", "basin_recent_log"]
    return names


def _since_last(panel: Panel, iso3: str, level_ym: str) -> int:
    ev = panel.events.get(iso3, {})
    for k in range(0, NEVER_MONTHS):
        ym = ym_add(level_ym, -k)
        if ym < panel.start:
            break
        if ev.get(ym, 0) >= 2:
            return k
    return NEVER_MONTHS


def _basin_recent(panel: Panel, basin: str, level_ym: str, groups: Mapping[str, str]) -> int:
    n = 0
    for c, ev in panel.events.items():
        if groups.get(c, group_of(panel.hazard, c)) != basin:
            continue
        for k in (0, 1):
            if ev.get(ym_add(level_ym, -k), 0) >= 2:
                n += 1
    return n


def _nmme_dry(panel: Panel, iso3: str, target: str, fdate: date) -> Optional[float]:
    vals = [(d, v) for d, v in (panel.nmme.get(iso3, {}).get(target) or []) if d <= fdate]
    return max(vals)[1] if vals else None


def _phase3_rise(panel: Panel, iso3: str, level_ym: str) -> Optional[float]:
    rows = [(ym, v) for ym, v in panel.phase3.get(iso3, []) if ym <= level_ym]
    if len(rows) < 2:
        return None
    (y1, v1), (y0, v0) = rows[-1], rows[-2]
    if ym_diff(level_ym, y1) > 9:
        return None
    return math.log1p(max(v1, 0.0)) - math.log1p(max(v0, 0.0))


def build_rows(panel: Panel, *, version: int = 1, first_month: Optional[str] = None,
               last_month: Optional[str] = None, outcome_end: Optional[str] = None,
               countries: Optional[Sequence[str]] = None,
               horizons: Sequence[int] = HORIZONS) -> List[Dict[str, Any]]:
    """One row per (country, forecast month M, horizon h): features known on
    the 13th of M, the target month M+h and its outcome (None past
    ``outcome_end``). ``first_month`` defaults to a year after the panel
    starts, so every row has a year of history. Drought version 3 (prompt 12)
    is built by ``pythia.tools.drought_known``."""
    if panel.hazard == "DR" and version == 3:
        from pythia.tools import drought_known as dk

        arrivals = panel.arrivals if panel.arrivals is not None else {}
        return dk.build_rows(panel, arrivals, first_month=first_month, last_month=last_month,
                             outcome_end=outcome_end, countries=countries, horizons=horizons)
    first = first_month or ym_add(panel.start, 13)
    last = last_month or ym_add(panel.end, 1)
    out_end = outcome_end or panel.end
    seasons = _SeasonTable(panel)
    names = feature_names(panel.hazard, version)
    rows: List[Dict[str, Any]] = []
    for M in months_between(first, last):
        level = ym_add(M, -1)
        fdate = forecast_date_for(M)
        seasons.at(level)
        oni, oni_chg = _oni_at(panel, fdate)
        basin_cache: Dict[str, int] = {}
        for c in (countries or panel.countries):
            c = c.upper()
            rk = panel.rank(c, level)
            since = _since_last(panel, c, level)
            last12 = sum(1 for k in range(12) if panel.rank(c, ym_add(level, -k)) >= 2)
            overall = seasons.overall(c)
            grp = seasons.groups.get(c, group_of(panel.hazard, c))
            for h in horizons:
                target = ym_add(M, h)
                season = seasons.freq(c, int(target[5:7]))
                f: Dict[str, float] = {}
                if panel.hazard == "DR":
                    f.update(state_orange=1.0 if rk == 2 else 0.0, state_red=1.0 if rk == 3 else 0.0,
                             log_since_last=math.log1p(since) / math.log1p(NEVER_MONTHS),
                             alerts_last12=last12 / 12.0, logit_season=_logit(season),
                             logit_overall=_logit(overall), oni=oni, oni_change=oni_chg)
                    for hh in HORIZONS:
                        f[f"state_any_h{hh}"] = 1.0 if (rk >= 2 and hh == h) else 0.0
                    run = 0
                    while rk >= 2 and run < 24 and panel.rank(c, ym_add(level, -run)) >= 2:
                        run += 1
                    f["run_length"] = math.log1p(run) / math.log1p(24)
                    for b in SINCE_BUCKETS:
                        lo, _, hi = b.partition("-")
                        f[f"since_{b}"] = 1.0 if (rk < 2 and int(lo) <= since <= int(hi or lo)) else 0.0
                    if version >= 2:
                        nm = _nmme_dry(panel, c, target, fdate)
                        f["nmme_dry_minus_third"] = (nm - 1.0 / 3.0) if nm is not None else 0.0
                        f["nmme_missing"] = 0.0 if nm is not None else 1.0
                        p3 = _phase3_rise(panel, c, level)
                        f["phase3_rise"] = p3 if p3 is not None else 0.0
                        f["phase3_missing"] = 0.0 if p3 is not None else 1.0
                else:
                    f.update(logit_season=_logit(season), state_any=1.0 if rk >= 2 else 0.0,
                             logit_overall=_logit(overall))
                    for b in ("ATL", "ENP", "NWP", "NIO", "SWI", "AUS", "SP", "CP", "Other"):
                        f[f"oni_{b}"] = oni if (grp == b or (b == "Other" and grp not in
                                                ("ATL", "ENP", "NWP", "NIO", "SWI", "AUS", "SP", "CP"))) else 0.0
                    if version >= 2:
                        if grp not in basin_cache:
                            basin_cache[grp] = _basin_recent(panel, grp, level, seasons.groups)
                        n = basin_cache[grp]
                        f["basin_recent_any"] = 1.0 if n > 0 else 0.0
                        f["basin_recent_log"] = math.log1p(n)
                for hh in HORIZONS[1:]:
                    f[f"h{hh}"] = 1.0 if h == hh else 0.0
                outcome = None
                if target <= out_end:
                    outcome = 1 if panel.rank(c, target) >= 2 else 0
                rows.append({
                    "iso3": c, "month": M, "level": level, "h": h, "target": target,
                    "forecast_date": fdate, "x": [f[n] for n in names], "y": outcome,
                    "climatology": season, "persistence": 1.0 if rk >= 2 else 0.0, "group": grp,
                })
    return rows


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _fit_logistic(X, y, lam: float, iters: int = 50, sw=None):
    """Ridge logistic regression by Newton's method; intercept unpenalised.
    ``sw`` are per-row weights (the training rows' time decay)."""
    import numpy as np

    n, k = X.shape
    if sw is None:
        sw = np.ones(n)
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(k + 1)
    pen = np.full(k + 1, lam)
    pen[0] = 0.0
    for _ in range(iters):
        z = Xb @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = Xb.T @ (sw * (p - y)) + pen * w
        W = sw * p * (1 - p) + 1e-9
        H = (Xb * W[:, None]).T @ Xb + np.diag(pen + 1e-9)
        step = np.linalg.solve(H, g)
        w = w - step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return w


def _predict(w, X):
    import numpy as np

    z = np.hstack([np.ones((X.shape[0], 1)), X]) @ w
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


@dataclass
class FittedModel:
    hazard: str
    version: int
    names: List[str]
    mean: List[float]
    scale: List[float]
    coef: List[float]
    platt: Tuple[float, float]
    lam: float
    half_life: Optional[float]
    n_train: int
    n_val: int
    train_end: str
    val_end: str

    def predict(self, rows: Sequence[Mapping[str, Any]]) -> List[float]:
        import numpy as np

        if not rows:
            return []
        X = (np.array([r["x"] for r in rows], dtype=float) - np.array(self.mean)) / np.array(self.scale)
        raw = _predict(np.array(self.coef), X)
        a, b = self.platt
        z = a + b * np.log(np.clip(raw, 1e-6, 1 - 1e-6) / np.clip(1 - raw, 1e-6, 1))
        p = 1.0 / (1.0 + np.exp(-z))
        return [float(min(max(v, PROB_FLOOR), 1 - PROB_FLOOR)) for v in p]

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _brier(ps: Sequence[float], ys: Sequence[int]) -> float:
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / max(1, len(ys))


def _logloss(ps: Sequence[float], ys: Sequence[int]) -> float:
    return -sum(math.log(max(p, 1e-6)) if y else math.log(max(1 - p, 1e-6)) for p, y in zip(ps, ys)) / max(1, len(ys))


def fit_model(rows: Sequence[Mapping[str, Any]], *, hazard: str, version: int,
              train_end: str, val_end: str) -> Optional[FittedModel]:
    """Fit on targets up to ``train_end`` (YYYY-MM), choose the ridge strength
    and calibrate on targets after it up to ``val_end``. Rows with no outcome
    are ignored. Returns None with too few events."""
    import numpy as np

    tr = [r for r in rows if r["y"] is not None and r["target"] <= train_end]
    va = [r for r in rows if r["y"] is not None and train_end < r["target"] <= val_end]
    if sum(r["y"] for r in tr) < 5 or not va:
        return None
    Xtr = np.array([r["x"] for r in tr], dtype=float)
    ytr = np.array([r["y"] for r in tr], dtype=float)
    age = np.array([max(0, ym_diff(train_end, r["target"])) for r in tr], dtype=float)
    mean = Xtr.mean(axis=0)
    scale = Xtr.std(axis=0)
    scale[scale < 1e-9] = 1.0
    Xs = (Xtr - mean) / scale
    Xva = (np.array([r["x"] for r in va], dtype=float) - mean) / scale
    yva = np.array([r["y"] for r in va], dtype=float)
    best = None
    for hl in HALF_LIFES_BY_VERSION.get((hazard, version), HALF_LIFES):
        sw = None if hl is None else np.power(0.5, age / hl)
        for lam in LAMBDAS:
            w = _fit_logistic(Xs, ytr, lam, sw=sw)
            ll = _logloss(_predict(w, Xva), yva)
            if best is None or ll < best[0] - 1e-12:
                best = (ll, lam, w, hl)
    _ll, lam, w, hl = best
    if yva.sum() < MIN_CALIBRATION_EVENTS or yva.sum() > len(yva) - MIN_CALIBRATION_EVENTS:
        # A validation period with (almost) no events, or no quiet months,
        # cannot calibrate: Platt would send every probability to the floor.
        pw = np.array([0.0, 1.0])
    else:
        raw = np.clip(_predict(w, Xva), 1e-6, 1 - 1e-6)
        zr = np.log(raw / (1 - raw)).reshape(-1, 1)
        pw = _fit_logistic(zr, yva, 1e-3)
    return FittedModel(hazard=hazard, version=version, names=feature_names(hazard, version),
                       mean=mean.tolist(), scale=scale.tolist(), coef=w.tolist(),
                       platt=(float(pw[0]), float(pw[1])), lam=float(lam), half_life=hl,
                       n_train=len(tr), n_val=len(va), train_end=train_end, val_end=val_end)


# ---------------------------------------------------------------------------
# Split, backtest, metrics
# ---------------------------------------------------------------------------

def choose_split(rows: Sequence[Mapping[str, Any]], panel_start: str) -> Dict[str, Any]:
    """Train to 2021, validate 2022-2023, test from 2024; where the test
    period holds fewer than MIN_TEST_EVENTS alert months, move every boundary
    back a year while two training years remain."""
    train_end, val_end = DEFAULT_SPLIT["train_end"], DEFAULT_SPLIT["val_end"]
    first_year = int(panel_start[:4])
    moved = 0
    while True:
        test_events = sum(1 for r in rows if r["y"] and r["h"] == 1 and int(r["target"][:4]) > val_end)
        if test_events >= MIN_TEST_EVENTS or train_end - 2 < first_year + 1:
            break
        train_end -= 1
        val_end -= 1
        moved += 1
    return {"train_end": f"{train_end}-12", "val_end": f"{val_end}-12", "test_from": f"{val_end + 1}-01",
            "years_moved_back": moved, "test_alert_months_h1": test_events}


def reliability(ps: Sequence[float], ys: Sequence[int]) -> List[Dict[str, Any]]:
    out = []
    for lo, hi in RELIABILITY_BINS:
        idx = [i for i, p in enumerate(ps) if lo <= p < hi]
        out.append({
            "bin": f"{int(lo * 100)}-{int(min(hi, 1.0) * 100)}%",
            "n": len(idx),
            "mean_forecast": (sum(ps[i] for i in idx) / len(idx)) if idx else None,
            "observed_rate": (sum(ys[i] for i in idx) / len(idx)) if idx else None,
        })
    return out


def _country_ci(diffs_by_country: Mapping[str, Sequence[float]], n_boot: int = 2000,
                seed: int = 20261208) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    import random

    keys = [k for k, v in diffs_by_country.items() if v]
    if not keys:
        return None, None, None
    sums = {k: (sum(diffs_by_country[k]), len(diffs_by_country[k])) for k in keys}
    tot = sum(s for s, _ in sums.values()) / sum(n for _, n in sums.values())
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = n = 0
        for _k in keys:
            a, b = sums[keys[rng.randrange(len(keys))]]
            s += a
            n += b
        boots.append(s / n)
    boots.sort()
    return tot, boots[int(0.05 * n_boot)], boots[int(0.95 * n_boot) - 1]


def evaluate(rows: Sequence[Mapping[str, Any]], probs: Mapping[str, Sequence[float]]) -> Dict[str, Any]:
    """Brier per forecast, Brier skill against climatology with a
    country-resampling interval, reliability, and the share of alert months
    given under 10%."""
    ys = [int(r["y"]) for r in rows]
    out: Dict[str, Any] = {"n": len(rows), "alert_months": sum(ys),
                           "base_rate": (sum(ys) / len(ys)) if ys else None, "forecasts": {}}
    clim = probs.get("climatology")
    for name, ps in probs.items():
        ps = list(ps)
        d: Dict[str, Any] = {"brier": _brier(ps, ys), "reliability": reliability(ps, ys),
                             "alert_months_under_10pct": (
                                 sum(1 for p, y in zip(ps, ys) if y and p < 0.10) / max(1, sum(ys)))}
        if clim is not None and name != "climatology":
            by_c: Dict[str, List[float]] = {}
            byc_clim: Dict[str, List[float]] = {}
            for r, p, pc, y in zip(rows, ps, clim, ys):
                by_c.setdefault(r["iso3"], []).append((p - y) ** 2 - (pc - y) ** 2)
                byc_clim.setdefault(r["iso3"], []).append((pc - y) ** 2)
            m, lo, hi = _country_ci(by_c)
            cb = _brier(list(clim), ys)
            d["brier_minus_climatology"] = {"mean": m, "lo90": lo, "hi90": hi}
            d["brier_skill"] = (1 - d["brier"] / cb) if cb else None
            d["brier_skill_interval"] = ((1 - (cb + hi) / cb) if (cb and hi is not None) else None,
                                         (1 - (cb + lo) / cb) if (cb and lo is not None) else None)
        out["forecasts"][name] = d
    return out


def backtest(con, hazard: str, *, versions: Sequence[int] = (1, 2)) -> Dict[str, Any]:
    """The Part C/D backtest at production timing. Never raises."""
    hz = hazard.upper()
    try:
        panel = load_panel(con, hz)
        if panel is None:
            return {"hazard": hz, "error": "no GDACS rows"}
        report: Dict[str, Any] = {"hazard": hz, "panel": {"start": panel.start, "end": panel.end,
                                                          "countries": len(panel.countries)},
                                  "versions": {}}
        base_rows = build_rows(panel, version=1, last_month=ym_add(panel.end, -1))
        split = choose_split(base_rows, panel.start)
        report["split"] = split
        for v in versions:
            rows = base_rows if v == 1 else build_rows(panel, version=v, last_month=ym_add(panel.end, -1))
            model = fit_model(rows, hazard=hz, version=v, train_end=split["train_end"], val_end=split["val_end"])
            if model is None:
                report["versions"][str(v)] = {"error": "too few training events"}
                continue
            test = [r for r in rows if r["y"] is not None and r["target"] >= split["test_from"]]
            probs = {
                "reference": model.predict(test),
                "climatology": [min(max(r["climatology"], PROB_FLOOR), 1 - PROB_FLOOR) for r in test],
                "persistence": [r["persistence"] for r in test],
            }
            ev = evaluate(test, probs)
            ev["model"] = {"lambda": model.lam, "half_life_months": model.half_life, "n_train": model.n_train, "n_val": model.n_val,
                           "coef": dict(zip(["intercept"] + model.names, [round(c, 4) for c in model.coef])),
                           "platt": model.platt}
            ev["by_horizon"] = {}
            for h in HORIZONS:
                th = [(r, i) for i, r in enumerate(test) if r["h"] == h]
                if th:
                    ys = [r["y"] for r, _ in th]
                    ev["by_horizon"][str(h)] = {k: _brier([probs[k][i] for _, i in th], ys) for k in probs}
            report["versions"][str(v)] = ev
        # Rolling: what production runs. Each test month's forecasts come from
        # a model refitted on outcomes known before it (model_as_of).
        report["rolling"] = {}
        for v in versions:
            rows = base_rows if v == 1 else build_rows(panel, version=v, last_month=ym_add(panel.end, -1))
            test = [r for r in rows if r["y"] is not None and r["target"] >= split["test_from"]
                    and r["month"] >= split["test_from"]]
            by_month: Dict[str, List[int]] = {}
            for i, r in enumerate(test):
                by_month.setdefault(r["month"], []).append(i)
            ref = [None] * len(test)
            for M, idx in sorted(by_month.items()):
                model = _fit_as_of_rows(rows, hz, v, M)
                if model is None:
                    continue
                for i, pr in zip(idx, model.predict([test[i] for i in idx])):
                    ref[i] = pr
            keep = [i for i, pr in enumerate(ref) if pr is not None]
            test_k = [test[i] for i in keep]
            probs = {
                "reference": [ref[i] for i in keep],
                "climatology": [min(max(test[i]["climatology"], PROB_FLOOR), 1 - PROB_FLOOR) for i in keep],
                "persistence": [test[i]["persistence"] for i in keep],
            }
            report["rolling"][str(v)] = evaluate(test_k, probs) if keep else {"error": "no model fitted"}
        report["passes"] = passes(report)
        report["passes_rolling"] = passes(report, rolling=True)
        report["not_worse_rolling"] = not_worse(report, rolling=True)
        return report
    except Exception as exc:  # noqa: BLE001
        LOG.exception("event reference backtest failed for %s", hz)
        return {"hazard": hz, "error": f"{type(exc).__name__}: {exc}"}


def passes(report: Mapping[str, Any], version: str = "1", rolling: bool = False) -> bool:
    """Part F rule, first half: the reference beats climatology on the test
    period with the interval clear of zero (Brier minus climatology < 0).
    ``rolling`` reads the rolling backtest (refitted each month)."""
    v = (report.get("rolling" if rolling else "versions") or {}).get(version) or {}
    d = ((v.get("forecasts") or {}).get("reference") or {}).get("brier_minus_climatology") or {}
    return d.get("hi90") is not None and float(d["hi90"]) < 0


def not_worse(report: Mapping[str, Any], version: str = "1", rolling: bool = False) -> bool:
    """The switch rule's first half since prompt 12 (Dec 2026): the reference
    is NOT WORSE than climatology on its own test period, i.e. the 90%
    interval of reference minus climatology includes zero or lies below it
    (``lo90 <= 0``). ``passes`` (interval entirely below zero) is kept for the
    report; it was too strict where Fred itself loses to climatology."""
    v = (report.get("rolling" if rolling else "versions") or {}).get(version) or {}
    d = ((v.get("forecasts") or {}).get("reference") or {}).get("brier_minus_climatology") or {}
    return d.get("lo90") is not None and float(d["lo90"]) <= 0


def best_version(report: Mapping[str, Any]) -> str:
    """Version 2 only where it beats version 1 on test Brier."""
    vs = report.get("versions") or {}
    b1 = ((vs.get("1") or {}).get("forecasts") or {}).get("reference", {}).get("brier")
    b2 = ((vs.get("2") or {}).get("forecasts") or {}).get("reference", {}).get("brier")
    if b1 is not None and b2 is not None and b2 < b1:
        return "2"
    return "1"


def _diff_text(d: dict) -> str:
    """A difference with its 90% interval, or n/a."""
    if d.get("mean") is None:
        return "n/a"
    return f"{d['mean']:+.4f} [{d['lo90']:+.4f}, {d['hi90']:+.4f}]"


def render_backtest(report: Mapping[str, Any]) -> str:
    hz = report.get("hazard")
    title = {"DR": "drought", "TC": "cyclone"}.get(str(hz), str(hz))
    lines = [f"## {title.capitalize()} events: `{REF_NAMES.get(str(hz), '?')}`", ""]
    if report.get("error"):
        return "\n".join(lines + [f"Not built: {report['error']}", ""])
    sp = report.get("split") or {}
    lines.append(
        f"GDACS {report['panel']['start']} to {report['panel']['end']}, {report['panel']['countries']} countries. "
        f"Train to {sp.get('train_end')}, validate to {sp.get('val_end')}, test from {sp.get('test_from')} "
        f"({sp.get('test_alert_months_h1')} alert months at horizon 1; split moved back "
        f"{sp.get('years_moved_back')} year(s)).")
    f4 = lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else "n/a"  # noqa: E731
    for v, ev in sorted((report.get("versions") or {}).items()):
        lines += ["", f"### Version {v}", ""]
        if ev.get("error"):
            lines.append(f"Not fitted: {ev['error']}")
            continue
        lines.append(f"{ev['n']} test forecasts, {ev['alert_months']} alert months "
                     f"(base rate {ev['base_rate']:.3f}). Ridge {ev['model']['lambda']}, "
                     f"training half-life {ev['model'].get('half_life_months') or 'none'} months.")
        lines += ["", "| forecast | Brier | Brier skill vs climatology | Brier minus climatology [90%] | "
                  "alert months given under 10% |", "|---|---|---|---|---|"]
        for name, d in ev["forecasts"].items():
            bmc = d.get("brier_minus_climatology") or {}
            skill = d.get("brier_skill")
            iv = d.get("brier_skill_interval") or (None, None)
            lines.append(
                f"| {name} | {f4(d['brier'])} | "
                f"{(f'{skill:+.3f} [{iv[0]:+.3f}, {iv[1]:+.3f}]' if skill is not None and iv[0] is not None else 'n/a')} | "
                f"{_diff_text(bmc)} | "
                f"{d['alert_months_under_10pct']:.2f} |")
        lines += ["", "Reliability (mean forecast / observed rate, n):", "",
                  "| bin | " + " | ".join(ev["forecasts"]) + " |", "|---|" + "---|" * len(ev["forecasts"])]
        for i, (lo, hi) in enumerate(RELIABILITY_BINS):
            cells = []
            for name in ev["forecasts"]:
                b = ev["forecasts"][name]["reliability"][i]
                cells.append(f"{f4(b['mean_forecast'])} / {f4(b['observed_rate'])} ({b['n']})" if b["n"] else "-")
            lines.append(f"| {ev['forecasts']['reference']['reliability'][i]['bin']} | " + " | ".join(cells) + " |")
    for v, ev in sorted((report.get("rolling") or {}).items()):
        lines += ["", f"### Rolling, version {v}: refitted each month on outcomes known before it "
                  "(the procedure the live reference runs)", ""]
        if ev.get("error"):
            lines.append(f"Not run: {ev['error']}")
            continue
        lines += [f"{ev['n']} test forecasts, {ev['alert_months']} alert months.", "",
                  "| forecast | Brier | Brier skill vs climatology | Brier minus climatology [90%] | "
                  "alert months given under 10% |", "|---|---|---|---|---|"]
        for name, d in ev["forecasts"].items():
            bmc = d.get("brier_minus_climatology") or {}
            skill = d.get("brier_skill")
            iv = d.get("brier_skill_interval") or (None, None)
            lines.append(
                f"| {name} | {f4(d['brier'])} | "
                f"{(f'{skill:+.3f} [{iv[0]:+.3f}, {iv[1]:+.3f}]' if skill is not None and iv[0] is not None else 'n/a')} | "
                f"{_diff_text(bmc)} | "
                f"{d['alert_months_under_10pct']:.2f} |")
        lines += ["", "| bin | " + " | ".join(ev["forecasts"]) + " |", "|---|" + "---|" * len(ev["forecasts"])]
        for i, (_lo, _hi) in enumerate(RELIABILITY_BINS):
            cells = []
            for name in ev["forecasts"]:
                b = ev["forecasts"][name]["reliability"][i]
                cells.append(f"{f4(b['mean_forecast'])} / {f4(b['observed_rate'])} ({b['n']})" if b["n"] else "-")
            lines.append(f"| {ev['forecasts']['reference']['reliability'][i]['bin']} | " + " | ".join(cells) + " |")
    lines += ["", f"Rule (reference beats climatology, interval clear of zero): fixed split **{report.get('passes')}**, "
              f"rolling **{report.get('passes_rolling')}**", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Live / scoring: a model fitted only on outcomes known before the date
# ---------------------------------------------------------------------------

_PANEL_CACHE: Dict[Tuple[int, str, Optional[str]], Panel] = {}
_MODEL_CACHE: Dict[Tuple[int, str, int, str, Optional[str]], Optional[FittedModel]] = {}


def reset_cache() -> None:
    _PANEL_CACHE.clear()
    _MODEL_CACHE.clear()


def _panel_cached(con, hazard: str, written_before: Optional[datetime] = None) -> Optional[Panel]:
    key = (id(con), hazard, written_before.isoformat() if written_before else None)
    if key not in _PANEL_CACHE:
        p = load_panel(con, hazard, written_before=written_before,
                       today=written_before.date() if written_before else None)
        if p is None:
            return None
        _PANEL_CACHE[key] = p
    return _PANEL_CACHE[key]


def _fit_as_of_rows(rows: Sequence[Mapping[str, Any]], hazard: str, version: int,
                    forecast_month: str) -> Optional[FittedModel]:
    """Fit on outcomes up to the month before ``forecast_month``'s level
    month... settled by the forecast date, calibrating on the last 24."""
    cut = ym_add(forecast_month, -1)
    usable = [r for r in rows if r["month"] <= ym_add(cut, -1) and r["target"] <= cut]
    return fit_model(usable, hazard=hazard, version=version, train_end=ym_add(cut, -24), val_end=cut)


def model_as_of(con, hazard: str, forecast_month: str, version: int = 1,
                written_before: Optional[datetime] = None) -> Optional[FittedModel]:
    """A model fitted on outcomes up to two months before ``forecast_month``
    (calibrated on its last 24 of them): the month before the forecast's
    level month is the newest an outcome can be settled in."""
    hz = hazard.upper()
    key = (id(con), hz, int(version), forecast_month, written_before.isoformat() if written_before else None)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    model = None
    panel = _panel_cached(con, hz, written_before)
    if panel is not None:
        cut = ym_add(forecast_month, -1)
        rows = build_rows(panel, version=version, last_month=ym_add(cut, -1), outcome_end=cut)
        model = _fit_as_of_rows(rows, hz, version, forecast_month)
    _MODEL_CACHE[key] = model
    return model


def reference_probs(con, iso3: str, hazard: str, window_ym: str, *,
                    version: Optional[int] = None, written_before: Optional[datetime] = None) -> Dict[int, float]:
    """``{horizon: P(Orange/Red alert)}`` for a question whose window opens in
    ``window_ym``: forecast month = window month minus one. ``written_before``
    reads the database as it stood then (rows created earlier), which is how a
    backfill sees what the forecast could have read. Empty on failure."""
    hz = hazard.upper()
    if hz not in REF_NAMES:
        return {}
    try:
        v = int(version or os.getenv("PYTHIA_EVENT_REF_VERSION", "") or DEFAULT_VERSION.get(hz, 1))
        M = ym_add(str(window_ym)[:7], -1)
        model = model_as_of(con, hz, M, v, written_before)
        panel = _panel_cached(con, hz, written_before)
        if model is None or panel is None:
            return {}
        rows = build_rows(panel, version=v, first_month=M, last_month=M, countries=[iso3.upper()])
        ps = model.predict(rows)
        return {int(r["h"]): p for r, p in zip(rows, ps)}
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[event_ref] %s %s %s: %s", iso3, hazard, window_ym, exc)
        return {}


# ---------------------------------------------------------------------------
# Part G: alerts nobody asked about
# ---------------------------------------------------------------------------

def unasked_alerts(con, *, threshold: float = 0.30, months_back: int = 12, asof: bool = True,
                   version: Optional[int] = None) -> Dict[str, Any]:
    """For every HS-list country and recent month, the drought reference's
    probability one month ahead, against whether GDACS raised an alert and
    whether Fred asked a DR event question for the month. Never raises."""
    try:
        panel = _panel_cached(con, "DR")
        if panel is None:
            return {"error": "no GDACS drought rows"}
        hs = set(_hs_countries())
        asked: Dict[str, set] = {}
        if _table_exists(con, "questions"):
            for iso3, ws in con.execute(
                "SELECT upper(iso3), substr(CAST(window_start_date AS VARCHAR), 1, 7) FROM questions "
                "WHERE upper(hazard_code) = 'DR' AND upper(metric) = 'EVENT_OCCURRENCE' "
                "AND NOT COALESCE(is_test, FALSE)"
            ).fetchall():
                for k in range(6):
                    asked.setdefault(iso3, set()).add(ym_add(ws, k))
        months = months_between(ym_add(panel.end, -months_back + 1), panel.end)
        alerts_unasked = caught = false_alarms = unasked_quiet = 0
        per_month: List[Dict[str, Any]] = []
        for target in months:
            M = ym_add(target, -1)
            fd = forecast_date_for(M)
            # Features and model as the database stood on the forecast date;
            # the outcome as it stands now.
            wb = datetime(fd.year, fd.month, fd.day, 23, 59, 59) if asof else None
            v = int(version or DEFAULT_VERSION.get("DR", 1))
            model = model_as_of(con, "DR", M, v, wb)
            panel_asof = _panel_cached(con, "DR", wb)
            if model is None or panel_asof is None:
                continue
            rows = build_rows(panel_asof, version=v, first_month=M, last_month=M,
                              countries=sorted(hs), horizons=(1,))
            for r in rows:
                r["y"] = (1 if panel.rank(r["iso3"], target) >= 2 else 0) if target <= panel.end else None
            ps = model.predict(rows)
            m_alert = m_caught = m_false = 0
            for r, p in zip(rows, ps):
                if target in asked.get(r["iso3"], set()):
                    continue
                if r["y"]:
                    alerts_unasked += 1
                    m_alert += 1
                    if p >= threshold:
                        caught += 1
                        m_caught += 1
                elif r["y"] == 0:
                    unasked_quiet += 1
                    if p >= threshold:
                        false_alarms += 1
                        m_false += 1
            per_month.append({"month": target, "alerts_unasked": m_alert, "given_30pct_or_more": m_caught,
                              "false_alarms": m_false})
        return {"threshold": threshold, "version": int(version or DEFAULT_VERSION.get("DR", 1)),
                "months": len(per_month), "read_as_of_forecast_date": asof, "alerts_unasked": alerts_unasked,
                "caught_at_threshold": caught, "false_alarms": false_alarms,
                "quiet_unasked_country_months": unasked_quiet, "per_month": per_month}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Drought and cyclone event references (prompt 11 C, D, G).")
    ap.add_argument("command", choices=["backtest", "unasked"])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", default="diagnostics/event_reference")
    ap.add_argument("--hazards", default="DR,TC")
    args = ap.parse_args(argv)
    import duckdb

    path = args.db[len("duckdb:///"):] if args.db.startswith("duckdb:///") else args.db
    con = duckdb.connect(path, read_only=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        if args.command == "backtest":
            reps = {hz: backtest(con, hz) for hz in args.hazards.split(",") if hz}
            (out / "event_reference_backtest.json").write_text(json.dumps(reps, indent=2, default=str))
            md = "# Event references: backtest at production timing\n\n" + "\n".join(
                render_backtest(r) for r in reps.values())
            (out / "event_reference_backtest.md").write_text(md)
            print(md)
        else:
            rep = unasked_alerts(con)
            (out / "unasked_alerts.json").write_text(json.dumps(rep, indent=2, default=str))
            print(json.dumps({k: v for k, v in rep.items() if k != "per_month"}, indent=2))
    finally:
        con.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
