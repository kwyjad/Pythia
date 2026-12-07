# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""New escalation signals as monthly country features, read as of the
forecast date (Dec 2026, prompt 8).

Each group adds keys to the rows of ``escalation_signals.build_frame`` (one
row per country and forecast month M, a forecast made on the 13th of M) and
returns ``{signal: label}`` for the scorer. Every value is one Fred could have
known on the 13th of M: a stored row is used only when its ``known_at`` is on
or before that day.

Groups:

* ``acled`` (Part A): ``acled_country_month_features`` for the level month
  (M-1), each level and its one- and three-month changes, signal names
  ``acled:<column>``.
* ``neighbours`` (Part B): over the land neighbours in
  ``resolver/data/country_adjacency.csv``, deaths in the level month summed
  and as the maximum (from ``acled_monthly_fatalities``); battles and new
  actors summed and as the maximum (from the Part A table, where it holds the
  month); the number of neighbours with an onset or major escalation whose
  first event month falls in the six months up to the level month; and
  violent events and deaths in neighbours within 250 km of the border
  (``acled_border_month``).
* ``stress`` (Part E): the change in IPC Phase 3+ population, a GDACS
  Orange or Red drought alert in the last three months, FEWS NET's projected
  deterioration (the issue date of a projection is not stored, so a projection
  about month T is assumed known from the 1st of T-3; optimistic), and a WFP
  market-monitor alert (HDX Signals) in the last three months. Fred holds no food price index; the market-monitor alert is
  the nearest thing it holds.
* ``cf_history`` (Part C): conflictforecast.org's per-period history
  (``cf_forecast_history``), the newest period known by the forecast day and
  its change from the period before, signal names ``cfh:*``.
* ``triggers`` (Part D): a scheduled trigger within the next 1, 2 or 3
  months, and days to the next, from ``conflict_triggers`` rows known by the
  forecast date, overall and per trigger type.
"""

from __future__ import annotations

import logging
import math
from datetime import date
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from pythia.tools import escalation_events as ee

LOG = logging.getLogger(__name__)

#: Part A columns scored. Levels plus their one- and three-month changes.
ACLED_SCORED = (
    "events_violent", "deaths_violent", "events_battles", "events_erv", "events_vac",
    "events_riots", "events_protests", "events_sd", "civ_target_share", "admin1_violent",
    "admin1_battles", "actors_violent", "actors_new", "sd_mobilisation", "territory_change",
)
TRIGGER_TYPES = ("election", "referendum", "constitutional_deadline", "ceasefire_expiry",
                 "mandate_end", "transition_of_power")
STRESS_LOOKBACK = 3
#: Months before a projected month that a FEWS NET projection is taken as known.
PROJECTION_ASSUMED_LEAD = 3


def forecast_day(month: str) -> date:
    return date(int(month[:4]), int(month[5:7]), ee.FORECAST_DAY)


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_name = ?", [name]).fetchone())
    except Exception:  # noqa: BLE001
        return False


def _as_date(v) -> Optional[date]:
    from datetime import datetime

    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        s = str(v)[:10]
        return date(int(s[:4]), int(s[5:7]), int(s[8:10]))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------

def acled_group(con, frame: List[Dict[str, Any]]) -> Dict[str, str]:
    if not _table_exists(con, "acled_country_month_features"):
        return {}
    cols = {r[1] for r in con.execute("PRAGMA table_info('acled_country_month_features')").fetchall()}
    want = [c for base in ACLED_SCORED for c in (base, f"{base}_d1", f"{base}_d3") if c in cols]
    if not want:
        return {}
    rows = con.execute(
        f"SELECT iso3, ym, known_at, {', '.join(want)} FROM acled_country_month_features").fetchall()
    store: Dict[Tuple[str, str], Tuple[Optional[date], Tuple]] = {
        (str(r[0]).upper(), str(r[1])): (_as_date(r[2]), r[3:]) for r in rows}
    labels = {f"acled:{c}": f"ACLED {c.replace('_', ' ')} (level month)" for c in want}
    for d in frame:
        level = ee.ym_add(d["month"], -1)
        hit = store.get((d["iso3"], level))
        if not hit or hit[0] is None or hit[0] > forecast_day(d["month"]):
            continue
        for c, v in zip(want, hit[1]):
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                d[f"acled:{c}"] = float(v)
    return labels


# ---------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------

def neighbour_event_months(rows: Sequence[ee.Row]) -> Dict[str, Set[str]]:
    """{iso3: first event months of onsets and major escalations}."""
    out: Dict[str, Set[str]] = {}
    for kind in (ee.ONSET, ee.ESCALATION):
        for (iso, _k, first) in ee.episodes(rows, kind):
            out.setdefault(iso, set()).add(first)
    return out


def neighbours_group(con, frame: List[Dict[str, Any]], rows: Optional[Sequence[ee.Row]] = None,
                     adjacency: Optional[Mapping[str, Set[str]]] = None) -> Dict[str, str]:
    from pythia.tools import country_adjacency

    adj = adjacency if adjacency is not None else country_adjacency.load()
    if not adj:
        return {}
    series = ee.load_series(con)
    rows = rows if rows is not None else ee.build_rows(con, series=series)
    events = neighbour_event_months(rows)
    acled_tab: Dict[Tuple[str, str], Tuple[Optional[float], Optional[float]]] = {}
    if _table_exists(con, "acled_country_month_features"):
        for iso, ym, b, a in con.execute(
                "SELECT iso3, ym, events_battles, actors_new FROM acled_country_month_features").fetchall():
            acled_tab[(str(iso).upper(), str(ym))] = (b, a)
    border: Dict[Tuple[str, str], Tuple[float, float]] = {}
    if _table_exists(con, "acled_border_month"):
        for iso, ym, e, dth in con.execute("SELECT iso3, ym, events, deaths FROM acled_border_month").fetchall():
            border[(str(iso).upper(), str(ym))] = (float(e or 0), float(dth or 0))
        border_months = {k[1] for k in border}
    else:
        border_months = set()
    labels = {
        "nbr:deaths_sum": "neighbours: deaths in the level month, summed",
        "nbr:deaths_max": "neighbours: deaths in the level month, largest",
        "nbr:events_6m": "neighbours with an onset or major escalation in the last 6 months",
    }
    have_acled = bool(acled_tab)
    if have_acled:
        labels.update({
            "nbr:battles_sum": "neighbours: battles in the level month, summed",
            "nbr:battles_max": "neighbours: battles in the level month, largest",
            "nbr:actors_new_sum": "neighbours: new armed actors, summed",
            "nbr:actors_new_max": "neighbours: new armed actors, largest",
        })
    if border:
        labels.update({
            "nbr:border_events": "violent events in neighbours within 250 km of the border",
            "nbr:border_deaths": "deaths in neighbours within 250 km of the border",
        })
    for d in frame:
        ns = sorted(adj.get(d["iso3"], ()))
        if not ns:
            continue
        level = ee.ym_add(d["month"], -1)
        deaths = [series.value(n, level) for n in ns]
        deaths = [v for v in deaths if v is not None]
        if deaths:
            d["nbr:deaths_sum"] = float(sum(deaths))
            d["nbr:deaths_max"] = float(max(deaths))
        lo = ee.ym_add(level, -5)
        d["nbr:events_6m"] = float(sum(1 for n in ns if any(lo <= e <= level for e in events.get(n, ()))))
        if have_acled:
            b = [acled_tab[(n, level)][0] for n in ns if (n, level) in acled_tab and acled_tab[(n, level)][0] is not None]
            a = [acled_tab[(n, level)][1] for n in ns if (n, level) in acled_tab and acled_tab[(n, level)][1] is not None]
            if b:
                d["nbr:battles_sum"], d["nbr:battles_max"] = float(sum(b)), float(max(b))
            if a:
                d["nbr:actors_new_sum"], d["nbr:actors_new_max"] = float(sum(a)), float(max(a))
        if level in border_months:
            e, dth = border.get((d["iso3"], level), (0.0, 0.0))
            d["nbr:border_events"], d["nbr:border_deaths"] = e, dth
    return labels


# ---------------------------------------------------------------------------
# Part E
# ---------------------------------------------------------------------------

def _p3_series(con) -> Dict[str, List[Tuple[str, date, float]]]:
    """{iso3: [(month, known date, Phase 3+ population)]}, FEWS NET first.
    A row is known from its publication date, else 60 days after its month."""
    if not _table_exists(con, "facts_resolved"):
        return {}
    rows = con.execute(
        """SELECT upper(iso3), ym, publisher, value, publication_date FROM facts_resolved
           WHERE lower(metric) = 'phase3plus_in_need' AND value IS NOT NULL""").fetchall()
    best: Dict[Tuple[str, str], Tuple[int, date, float]] = {}
    for iso, ym, pub, v, pdt in rows:
        rank = 0 if str(pub or "").upper().startswith("FEWS") else 1
        kd = _as_date(pdt) or _month_end_plus(str(ym), 60)
        cur = best.get((iso, str(ym)))
        if cur is None or rank < cur[0]:
            best[(iso, str(ym))] = (rank, kd, float(v))
    out: Dict[str, List[Tuple[str, date, float]]] = {}
    for (iso, ym), (_r, kd, v) in best.items():
        out.setdefault(iso, []).append((ym, kd, v))
    for v in out.values():
        v.sort()
    return out


def _month_end_plus(ym: str, days: int) -> date:
    from datetime import timedelta

    nxt = ee.ym_add(ym, 1)
    return date(int(nxt[:4]), int(nxt[5:7]), 1) + timedelta(days=days - 1)


def stress_group(con, frame: List[Dict[str, Any]]) -> Dict[str, str]:
    labels: Dict[str, str] = {}
    p3 = _p3_series(con)
    proj: Dict[str, List[Tuple[str, date, float]]] = {}
    gd: Dict[str, Set[str]] = {}
    wfp: Dict[str, List[date]] = {}
    if _table_exists(con, "facts_resolved"):
        for iso, ym, v, pdt in con.execute(
                """SELECT upper(iso3), ym, value, publication_date FROM facts_resolved
                   WHERE lower(metric) = 'phase3plus_projection' AND value IS NOT NULL
                     AND upper(publisher) LIKE 'FEWS%'""").fetchall():
            # The stored publication date of a projection is the projected
            # month's end (the date repair caps it at the period), not the day
            # FEWS NET issued it, and the issue date is not kept. FEWS NET's
            # outlooks cover the next eight months and are refreshed every
            # four, so a projection about month T is taken as known from the
            # 1st of T-3: an assumption, which makes this signal's backtest
            # optimistic (the docs say so).
            assumed = ee.ym_add(str(ym), -PROJECTION_ASSUMED_LEAD)
            proj.setdefault(iso, []).append((str(ym), date(int(assumed[:4]), int(assumed[5:7]), 1), float(v)))
        for iso, ym in con.execute(
                """SELECT DISTINCT upper(iso3), ym FROM facts_resolved
                   WHERE upper(hazard_code) = 'DR' AND lower(metric) = 'event_occurrence'
                     AND value >= 1 AND upper(COALESCE(alertlevel, '')) IN ('ORANGE', 'RED')""").fetchall():
            gd.setdefault(iso, set()).add(str(ym))
    if _table_exists(con, "hdx_signals"):
        for iso, sd in con.execute(
                "SELECT upper(iso3), signal_date FROM hdx_signals WHERE indicator = 'wfp_market_monitor'").fetchall():
            dt = _as_date(sd)
            if dt:
                wfp.setdefault(iso, []).append(dt)
    if p3:
        labels["stress:p3_change"] = "IPC Phase 3+ population, latest known minus the one before"
        labels["stress:p3_log_change"] = "IPC Phase 3+ population, log change between the last two known"
    if proj:
        labels["stress:fews_projected_deterioration"] = "FEWS NET projection for M+1..M+3 against the latest current situation (log ratio)"
    if gd:
        labels["stress:gdacs_drought_3m"] = "GDACS Orange or Red drought alert in the last 3 months"
        gd_first = min(min(v) for v in gd.values())
    if wfp:
        labels["stress:wfp_market_alert_3m"] = "WFP market-monitor alert (HDX Signals) in the last 3 months"
        wfp_first = min(min(v) for v in wfp.values())
    for d in frame:
        f = forecast_day(d["month"])
        iso = d["iso3"]
        level = ee.ym_add(d["month"], -1)
        known = [t for t in p3.get(iso, ()) if t[1] <= f]
        cur_val = None
        if len(known) >= 2:
            known.sort(key=lambda t: t[0])
            (_m1, _k1, v1), (_m2, _k2, v2) = known[-2], known[-1]
            d["stress:p3_change"] = v2 - v1
            d["stress:p3_log_change"] = math.log1p(v2) - math.log1p(v1)
            cur_val = v2
        elif known:
            cur_val = known[-1][2]
        if proj and cur_val is not None:
            targets = {ee.ym_add(d["month"], h) for h in (1, 2, 3)}
            pv = [v for (ym, kd, v) in proj.get(iso, ()) if kd <= f and ym in targets]
            if pv:
                d["stress:fews_projected_deterioration"] = math.log1p(max(pv)) - math.log1p(cur_val)
        if gd and level >= gd_first:
            months = {ee.ym_add(level, -k) for k in range(STRESS_LOOKBACK)}
            d["stress:gdacs_drought_3m"] = float(bool(gd.get(iso, set()) & months))
        if wfp and f >= wfp_first:
            from datetime import timedelta

            d["stress:wfp_market_alert_3m"] = float(any(f - timedelta(days=92) <= x <= f for x in wfp.get(iso, ())))
    return labels


# ---------------------------------------------------------------------------
# Part D
# ---------------------------------------------------------------------------

def triggers_group(con, frame: List[Dict[str, Any]]) -> Dict[str, str]:
    if not _table_exists(con, "conflict_triggers"):
        return {}
    rows = con.execute(
        """SELECT upper(iso3), event_type, scheduled_date, date_first_known FROM conflict_triggers
           WHERE scheduled_date IS NOT NULL AND date_first_known IS NOT NULL
             AND COALESCE(quote_verified, TRUE)""").fetchall()
    if not rows:
        return {}
    by_iso: Dict[str, List[Tuple[str, date, date]]] = {}
    for iso, typ, sd, fk in rows:
        s, k = _as_date(sd), _as_date(fk)
        if s and k:
            by_iso.setdefault(iso, []).append((str(typ), s, k))
    first_known = min(k for v in by_iso.values() for _t, _s, k in v)
    labels = {f"trig:within_{h}m": f"a scheduled trigger in the next {h} month(s)" for h in (1, 2, 3)}
    labels["trig:days_to_next_inv"] = "1 / (1 + months to the next scheduled trigger)"
    present_types = sorted({t for v in by_iso.values() for t, _s, _k in v})
    for t in present_types:
        labels[f"trig:{t}_within_3m"] = f"a scheduled {t.replace('_', ' ')} in the next 3 months"
    for d in frame:
        f = forecast_day(d["month"])
        if f < first_known:
            continue
        ahead = [(t, s) for (t, s, k) in by_iso.get(d["iso3"], ()) if k <= f and s >= f]
        for h in (1, 2, 3):
            d[f"trig:within_{h}m"] = float(any((s - f).days <= 31 * h for _t, s in ahead))
        nxt = min(((s - f).days for _t, s in ahead), default=None)
        d["trig:days_to_next_inv"] = 0.0 if nxt is None else 1.0 / (1.0 + nxt / 30.4)
        for t in present_types:
            d[f"trig:{t}_within_3m"] = float(any(tt == t and (s - f).days <= 93 for tt, s in ahead))
    return labels


# ---------------------------------------------------------------------------
# Part C
# ---------------------------------------------------------------------------

CF_METRICS = {"cf_armed_conflict_risk_3m": "risk_3m", "cf_armed_conflict_risk_12m": "risk_12m",
              "cf_violence_intensity_3m": "intensity_3m"}


def cf_history_group(con, frame: List[Dict[str, Any]]) -> Dict[str, str]:
    """conflictforecast.org's per-period history (``cf_forecast_history``):
    the newest period known by the forecast day, and its change from the
    period before. ``cfh_backfilled`` marks rows the first import restated."""
    if not _table_exists(con, "cf_forecast_history"):
        return {}
    rows = con.execute("SELECT upper(iso3), metric, period, value, known_at FROM cf_forecast_history "
                       "WHERE value IS NOT NULL").fetchall()
    by: Dict[Tuple[str, str], List[Tuple[str, date, float]]] = {}
    from pythia.tools.cf_history import known_at as cf_known_at

    for iso, metric, per, v, _stored_known in rows:
        # Recomputed from the period with today's lag rule, never read from
        # the stored column: rows imported before the lag was measured carry
        # an earlier date.
        if metric in CF_METRICS:
            by.setdefault((iso, metric), []).append((str(per), cf_known_at(str(per)), float(v)))
    for v in by.values():
        v.sort()
    labels: Dict[str, str] = {}
    for metric, key in CF_METRICS.items():
        if any(k[1] == metric for k in by):
            labels[f"cfh:{key}"] = f"conflictforecast.org {key.replace('_', ' ')}, newest period known (history)"
            labels[f"cfh:{key}_change"] = f"conflictforecast.org {key.replace('_', ' ')}, change from the period before"
    for d in frame:
        f = forecast_day(d["month"])
        for metric, key in CF_METRICS.items():
            seq = [t for t in by.get((d["iso3"], metric), ()) if t[1] <= f]
            if not seq:
                continue
            # stale beyond three months: not held
            if ee.ym_add(seq[-1][0], 3) < ee.ym_add(d["month"], -1):
                continue
            d[f"cfh:{key}"] = seq[-1][2]
            if len(seq) > 1:
                d[f"cfh:{key}_change"] = seq[-1][2] - seq[-2][2]
    return labels


# ---------------------------------------------------------------------------
# Prompt 9 Part B: precursors coded from CrisisWatch by a model
# ---------------------------------------------------------------------------

def precursors_group(con, frame: List[Dict[str, Any]]) -> Dict[str, str]:
    """``cw:<item>`` (1 when a VERIFIED yes stands for the level month, 0 when
    the month was coded and it does not) and ``cw:count``, from
    ``escalation_precursors`` (pythia/tools/escalation_precursors.py), read
    only where ``known_at`` is on or before the forecast day. Months not
    coded carry no value, never zero."""
    if not _table_exists(con, "escalation_precursors"):
        return {}
    from pythia.tools.escalation_precursors import CHECKLIST

    rows = con.execute("SELECT upper(iso3), month, item, verified, known_at FROM escalation_precursors").fetchall()
    coded: Dict[Tuple[str, str], Tuple[Optional[date], Dict[str, int]]] = {}
    for iso, ym, item, ver, known in rows:
        k = (str(iso), str(ym))
        kd, items = coded.get(k, (_as_date(known), {}))
        items[str(item)] = max(items.get(str(item), 0), int(bool(ver)))
        coded[k] = (kd, items)
    labels = {f"cw:{k}": f"precursor coded from CrisisWatch: {v}" for k, v in CHECKLIST.items()}
    labels["cw:count"] = "precursors coded from CrisisWatch, count"
    for d in frame:
        hit = coded.get((d["iso3"], ee.ym_add(d["month"], -1)))
        if not hit or hit[0] is None or hit[0] > forecast_day(d["month"]):
            continue
        for k in CHECKLIST:
            d[f"cw:{k}"] = float(hit[1].get(k, 0))
        d["cw:count"] = float(sum(hit[1].get(k, 0) for k in CHECKLIST))
    return labels


def early_group(con, frame: List[Dict[str, Any]]) -> Dict[str, str]:
    """Prompt 10 Part B: ReliefWeb flash updates and sitreps, IOM emergency
    tracking, fires in the conflict cells (``pythia.tools.early_signals``)."""
    from pythia.tools import early_signals

    return early_signals.early_group(con, frame)


GROUPS: Dict[str, Callable[..., Dict[str, str]]] = {
    "acled": acled_group,
    "neighbours": neighbours_group,
    "stress": stress_group,
    "triggers": triggers_group,
    "cf_history": cf_history_group,
    "precursors": precursors_group,
    "early": early_group,
}


def add_all(con, frame: List[Dict[str, Any]], rows: Optional[Sequence[ee.Row]] = None,
            groups: Sequence[str] = tuple(GROUPS)) -> Dict[str, str]:
    """Add every group's features to ``frame``; return ``{signal: label}``.
    A group that fails is logged and skipped."""
    labels: Dict[str, str] = {}
    for g in groups:
        try:
            fn = GROUPS[g]
            out = fn(con, frame, rows) if g == "neighbours" else fn(con, frame)
            labels.update(out)
            LOG.info("[escalation-features] %s: %d signals", g, len(out))
        except Exception as exc:  # noqa: BLE001
            LOG.warning("[escalation-features] %s failed: %r", g, exc)
    return labels
