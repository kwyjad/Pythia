# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""ACLED events summarised by country and month (Dec 2026, prompt 8 Part A).

Fred stored only monthly death totals. The shape of violence (new armed
groups, new kinds of event, spread across regions, attacks on civilians,
strategic moves) changes before the count does, and ACLED records it event by
event. This module reads events through ``ACLEDClient.fetch_events`` with the
fields below, summarises them in memory, and stores DERIVED monthly features
only. No event row is ever written: ACLED's terms let users store and share
derived aggregates with attribution and not the event data itself, and Fred
already stores and publishes ``acled_monthly_fatalities`` on the same basis.

Tables (all created here):

* ``acled_country_month_features`` one row per country and complete month:
  events and deaths by event type, share of violent events that target
  civilians, distinct admin1 regions with violence and with battles, distinct
  actors in violent events and those unseen in the country for 24 months,
  strategic-development sub-types that signal mobilisation or territorial
  change, the month-on-month and three-month changes of each (``*_d1``,
  ``*_d3``), and ``known_at`` (the day after which Fred could have read it:
  ``ACLED_SETTLE_DAYS`` into the next month). A country-month inside ACLED's
  coverage with no event carries zeros. In the published release.
* ``acled_actor_months`` (iso3, actor hash, month): which actors were active,
  as a 16-hex SHA-1 of the actor name, kept so "new actors" can be counted
  month by month. Not in the published release.
* ``acled_week_features`` violent events, battles and deaths per ISO week of
  the month in progress, as read at each ingest: an input to the nowcast.
  Never read as a month. Not in the published release.
* ``acled_border_month`` per country and month, violent events and deaths in
  NEIGHBOURING countries located within ``BORDER_KM`` (250 km) of the
  country, from each event's coordinates against the vendored Natural Earth
  boundaries widened by 250 km in degrees (latitude-corrected; approximate at
  high latitude). Admin1 alone cannot place an event against a border, so the
  coordinates are used. In the published release.

ACLED revises its event data and keeps no vintages, so a backtest on these
features reads today's version of each month: it is optimistic.

CLI::

    python -m resolver.ingestion.acled_features --db <duckdb>             # trailing 3 complete months + month in progress
    python -m resolver.ingestion.acled_features --db <duckdb> --since 2018-01   # backfill, one year at a time, resumable
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd

LOG = logging.getLogger(__name__)

FIELDS = ["event_date", "iso3", "country", "event_type", "sub_event_type", "actor1", "actor2",
          "admin1", "fatalities", "civilian_targeting", "latitude", "longitude"]
BORDER_KM = 250.0
NEW_ACTOR_LOOKBACK = 24
SETTLE_DAYS = 11          # pythia.tools.base_rate_spd.ACLED_SETTLE_DAYS

TYPES = {
    "Battles": "battles",
    "Explosions/Remote violence": "erv",
    "Violence against civilians": "vac",
    "Riots": "riots",
    "Protests": "protests",
    "Strategic developments": "sd",
}
VIOLENT = ("battles", "erv", "vac")
#: Strategic-development sub-types that signal mobilisation.
SD_MOBILISATION = ("Change to group/activity", "Headquarters or base established")
#: Sub-types that record a change of territorial control.
TERRITORY = ("Non-violent transfer of territory", "Government regains territory",
             "Non-state actor overtakes territory")
#: Actor strings that name a crowd or the unidentified, not an armed group.
GENERIC_ACTORS = ("Protesters", "Rioters", "Civilians", "Unidentified")

LEVEL_COLUMNS = (
    ["events_total", "deaths_total", "events_violent", "deaths_violent"]
    + [f"events_{k}" for k in TYPES.values()] + [f"deaths_{k}" for k in VIOLENT]
    + ["events_civ_targeted", "civ_target_share", "admin1_violent", "admin1_battles",
       "actors_violent", "actors_new", "sd_mobilisation", "territory_change"]
)
#: Counts of the month's events dated on or before ``NOWCAST_DAY`` (prompt 10
#: Part C): what a nowcast on the 13th could have counted, in today's data.
#: Appended after the scored columns so an older table only gains columns.
NOWCAST_DAY = 12
PARTIAL_COLUMNS = ["deaths_to_day12", "events_violent_to_day12"]
LEVEL_COLUMNS = LEVEL_COLUMNS + PARTIAL_COLUMNS
CHANGE_BASE = [c for c in LEVEL_COLUMNS if c not in ("civ_target_share", *PARTIAL_COLUMNS)] + ["civ_target_share"]
#: Months before this are the extended history (prompt 10 Part A): stored and
#: marked ``extended_history``, read only by a caller that asks for it.
PRESENT_COVERAGE_START = "2018-01"
#: Conflict cells for the fire signal (prompt 10 Part B): violent events
#: binned to a grid of this many degrees.
CELL_DEG = 0.5

FEATURES_TABLE = "acled_country_month_features"


def actor_hash(name: str) -> str:
    return hashlib.sha1(name.strip().lower().encode("utf-8")).hexdigest()[:16]


def _ym(ts) -> str:
    return f"{ts.year:04d}-{ts.month:02d}"


def _ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    i = y * 12 + (m - 1) + k
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def known_at(ym: str) -> date:
    nxt = _ym_add(ym, 1)
    return date(int(nxt[:4]), int(nxt[5:7]), SETTLE_DAYS)


def _is_generic(actor: str) -> bool:
    return any(actor.startswith(g) for g in GENERIC_ACTORS)


def _actors(row) -> List[str]:
    out = []
    for col in ("actor1", "actor2"):
        v = row.get(col)
        if isinstance(v, str) and v.strip() and not _is_generic(v.strip()):
            out.append(v.strip())
    return out


def normalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Columns the summariser reads, typed; rows with no date or country dropped."""
    f = frame.copy()
    for c in FIELDS:
        if c not in f.columns:
            f[c] = pd.NA
    f["event_date"] = pd.to_datetime(f["event_date"], errors="coerce")
    f["iso3"] = f["iso3"].astype("string").str.strip().str.upper()
    f["fatalities"] = pd.to_numeric(f["fatalities"], errors="coerce").fillna(0)
    f["latitude"] = pd.to_numeric(f["latitude"], errors="coerce")
    f["longitude"] = pd.to_numeric(f["longitude"], errors="coerce")
    f = f.dropna(subset=["event_date", "iso3"])
    f = f[f["iso3"].str.len() == 3]
    f["ym"] = f["event_date"].dt.strftime("%Y-%m")
    f["kind"] = f["event_type"].map(TYPES)
    return f


def summarise(frame: pd.DataFrame) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, str]]]:
    """(level rows per country-month, actor-month triples) from normalised events.

    ``actors_new`` is filled later from the actor history, so it is None here.
    """
    rows: List[Dict[str, Any]] = []
    actor_months: Set[Tuple[str, str, str]] = set()
    has_civ = "civilian_targeting" in frame.columns and frame["civilian_targeting"].notna().any()
    for (iso, ym), g in frame.groupby(["iso3", "ym"], sort=True):
        d: Dict[str, Any] = {"iso3": iso, "ym": ym}
        d["events_total"] = int(len(g))
        d["deaths_total"] = float(g["fatalities"].sum())
        for k in TYPES.values():
            d[f"events_{k}"] = int((g["kind"] == k).sum())
        for k in VIOLENT:
            d[f"deaths_{k}"] = float(g.loc[g["kind"] == k, "fatalities"].sum())
        viol = g[g["kind"].isin(VIOLENT)]
        d["events_violent"] = int(len(viol))
        d["deaths_violent"] = float(viol["fatalities"].sum())
        if has_civ:
            civ = viol["civilian_targeting"].astype("string").fillna("").str.strip().ne("")
            d["events_civ_targeted"] = int(civ.sum())
            d["civ_target_share"] = (float(civ.sum()) / len(viol)) if len(viol) else None
        else:
            d["events_civ_targeted"] = None
            d["civ_target_share"] = None
        d["admin1_violent"] = int(viol["admin1"].dropna().astype(str).str.strip().replace("", pd.NA).dropna().nunique())
        bat = g[g["kind"] == "battles"]
        d["admin1_battles"] = int(bat["admin1"].dropna().astype(str).str.strip().replace("", pd.NA).dropna().nunique())
        names: Set[str] = set()
        for rec in viol[["actor1", "actor2"]].to_dict("records"):
            names.update(_actors(rec))
        d["actors_violent"] = len(names)
        for n in names:
            actor_months.add((iso, actor_hash(n), ym))
        d["actors_new"] = None
        sub = g["sub_event_type"].astype("string").fillna("")
        d["sd_mobilisation"] = int(((g["kind"] == "sd") & sub.isin(SD_MOBILISATION)).sum())
        d["territory_change"] = int(sub.isin(TERRITORY).sum())
        early = g["event_date"].dt.day <= NOWCAST_DAY
        d["deaths_to_day12"] = float(g.loc[early, "fatalities"].sum())
        d["events_violent_to_day12"] = int((early & g["kind"].isin(VIOLENT)).sum())
        rows.append(d)
    return rows, sorted(actor_months)


def cell_id(lat: float, lon: float, deg: float = CELL_DEG) -> str:
    """The grid cell a point falls in, named by its south-west corner."""
    return f"{math.floor(float(lat) / deg) * deg:.1f},{math.floor(float(lon) / deg) * deg:.1f}"


def conflict_cells(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    """Per country-month, the grid cells holding violent events (a derived
    aggregate: a cell and a count, never an event)."""
    if frame.empty or "latitude" not in frame.columns or "longitude" not in frame.columns:
        return []
    viol = frame[frame["kind"].isin(VIOLENT)]
    lat = pd.to_numeric(viol["latitude"], errors="coerce")
    lon = pd.to_numeric(viol["longitude"], errors="coerce")
    viol = viol.assign(_lat=lat, _lon=lon).dropna(subset=["_lat", "_lon"])
    if viol.empty:
        return []
    viol = viol.assign(cell=[cell_id(a, b) for a, b in zip(viol["_lat"], viol["_lon"])])
    out = []
    for (iso, ym, cell), g in viol.groupby(["iso3", "ym", "cell"]):
        out.append({"iso3": iso, "ym": ym, "cell": cell, "events": int(len(g))})
    return out


def week_rows(frame: pd.DataFrame, month: str, ingest: date) -> List[Dict[str, Any]]:
    """Weekly counts for the month in progress (weeks starting Monday)."""
    f = frame[frame["ym"] == month]
    if f.empty:
        return []
    f = f.assign(week_start=(f["event_date"] - pd.to_timedelta(f["event_date"].dt.weekday, unit="D")).dt.date)
    out = []
    for (iso, wk), g in f.groupby(["iso3", "week_start"]):
        viol = g[g["kind"].isin(VIOLENT)]
        out.append({"iso3": iso, "week_start": wk, "month": month, "events_violent": int(len(viol)),
                    "events_battles": int((g["kind"] == "battles").sum()),
                    "deaths": float(g["fatalities"].sum()), "ingest_date": ingest})
    return out


# ---------------------------------------------------------------------------
# Neighbours near the border
# ---------------------------------------------------------------------------

class BorderZones:
    """Each country's polygon widened by ``BORDER_KM``, for point tests."""

    def __init__(self, adjacency: Mapping[str, Set[str]], geometries=None):
        from shapely.prepared import prep

        if geometries is None:
            from resolver.hazard_resolution.geometry import load_country_geometries

            geometries = load_country_geometries()
        self.adjacency = adjacency
        self.zones = {}
        for iso, c in geometries.items():
            if iso not in adjacency:
                continue
            lat = (c.bounds[1] + c.bounds[3]) / 2.0
            # degrees of latitude per 250 km, widened by 1/cos(lat) for longitude
            deg = BORDER_KM / 111.0 / max(math.cos(math.radians(lat)), 0.3)
            self.zones[iso] = prep(c.geom.buffer(deg))

    def near(self, src_iso: str, lat: float, lon: float) -> List[str]:
        """Neighbours of ``src_iso`` whose 250 km zone contains the point."""
        from shapely.geometry import Point

        p = Point(lon, lat)
        return [n for n in self.adjacency.get(src_iso, ()) if n in self.zones and self.zones[n].contains(p)]


def border_rows(frame: pd.DataFrame, zones: Optional[BorderZones]) -> List[Dict[str, Any]]:
    if zones is None:
        return []
    acc: Dict[Tuple[str, str], List[float]] = {}
    viol = frame[frame["kind"].isin(VIOLENT) & frame["latitude"].notna() & frame["longitude"].notna()]
    for iso, ym, lat, lon, fat in viol[["iso3", "ym", "latitude", "longitude", "fatalities"]].itertuples(index=False):
        for n in zones.near(iso, float(lat), float(lon)):
            a = acc.setdefault((n, ym), [0.0, 0.0])
            a[0] += 1
            a[1] += float(fat)
    return [{"iso3": k[0], "ym": k[1], "events": int(v[0]), "deaths": v[1]} for k, v in sorted(acc.items())]


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def ensure_tables(con) -> None:
    cols = ", ".join(f"{c} DOUBLE" for c in LEVEL_COLUMNS)
    con.execute(f"CREATE TABLE IF NOT EXISTS acled_features_levels (iso3 VARCHAR, ym VARCHAR, {cols}, "
                "PRIMARY KEY (iso3, ym))")
    con.execute("CREATE TABLE IF NOT EXISTS acled_actor_months (iso3 VARCHAR, actor VARCHAR, ym VARCHAR, "
                "PRIMARY KEY (iso3, actor, ym))")
    con.execute("CREATE TABLE IF NOT EXISTS acled_week_features (iso3 VARCHAR, week_start DATE, month VARCHAR, "
                "events_violent INTEGER, events_battles INTEGER, deaths DOUBLE, ingest_date DATE, "
                "PRIMARY KEY (iso3, week_start, ingest_date))")
    con.execute("CREATE TABLE IF NOT EXISTS acled_border_month (iso3 VARCHAR, ym VARCHAR, events INTEGER, "
                "deaths DOUBLE, PRIMARY KEY (iso3, ym))")
    con.execute("CREATE TABLE IF NOT EXISTS acled_features_runs (run_at TIMESTAMP, first_month VARCHAR, "
                "last_month VARCHAR, events_read BIGINT, countries INTEGER, fields_missing VARCHAR, note VARCHAR)")
    con.execute("CREATE TABLE IF NOT EXISTS acled_conflict_cells (iso3 VARCHAR, ym VARCHAR, cell VARCHAR, "
                "events INTEGER, PRIMARY KEY (iso3, ym, cell))")
    have = {r[1] for r in con.execute("PRAGMA table_info('acled_features_levels')").fetchall()}
    for c in PARTIAL_COLUMNS:
        if c not in have:
            con.execute(f"ALTER TABLE acled_features_levels ADD COLUMN {c} DOUBLE")


def store_month_block(con, months: Sequence[str], levels: Sequence[Mapping[str, Any]],
                      actor_months: Sequence[Tuple[str, str, str]],
                      border: Sequence[Mapping[str, Any]],
                      cells: Sequence[Mapping[str, Any]] = ()) -> None:
    """Replace every stored row of ``months`` with this read (a refetched month
    replaces its earlier version; ACLED revises)."""
    ensure_tables(con)
    if not months:
        return
    ph = ",".join("?" for _ in months)
    for t in ("acled_features_levels", "acled_actor_months", "acled_border_month", "acled_conflict_cells"):
        con.execute(f"DELETE FROM {t} WHERE ym IN ({ph})", list(months))
    if levels:
        df = pd.DataFrame(levels).reindex(columns=["iso3", "ym", *LEVEL_COLUMNS])
        con.register("_lv", df)
        names = ", ".join(["iso3", "ym", *LEVEL_COLUMNS])
        con.execute(f"INSERT INTO acled_features_levels ({names}) SELECT {names} FROM _lv")
        con.unregister("_lv")
    if actor_months:
        df = pd.DataFrame(actor_months, columns=["iso3", "actor", "ym"])
        con.register("_am", df)
        con.execute("INSERT INTO acled_actor_months SELECT * FROM _am")
        con.unregister("_am")
    if border:
        df = pd.DataFrame(border).reindex(columns=["iso3", "ym", "events", "deaths"])
        con.register("_bm", df)
        con.execute("INSERT INTO acled_border_month SELECT * FROM _bm")
        con.unregister("_bm")
    if cells:
        df = pd.DataFrame(cells).reindex(columns=["iso3", "ym", "cell", "events"])
        con.register("_cc", df)
        con.execute("INSERT INTO acled_conflict_cells SELECT * FROM _cc")
        con.unregister("_cc")


def store_weeks(con, rows: Sequence[Mapping[str, Any]]) -> None:
    ensure_tables(con)
    if not rows:
        return
    df = pd.DataFrame(rows).reindex(columns=["iso3", "week_start", "month", "events_violent",
                                             "events_battles", "deaths", "ingest_date"])
    con.register("_wk", df)
    con.execute("INSERT OR REPLACE INTO acled_week_features SELECT * FROM _wk")
    con.unregister("_wk")


def rebuild_features(con) -> int:
    """Write ``acled_country_month_features`` from the stored levels: zero rows
    filled inside coverage, new actors counted, changes derived, ``known_at``
    stamped. The whole table is rebuilt (a few tens of thousands of rows)."""
    ensure_tables(con)
    lv = con.execute("SELECT * FROM acled_features_levels").df()
    if lv.empty:
        con.execute(f"CREATE OR REPLACE TABLE {FEATURES_TABLE} AS SELECT * FROM acled_features_levels WHERE FALSE")
        return 0
    from pythia.tools.escalation_events import region_of

    last = lv["ym"].max()
    countries = sorted(lv["iso3"].unique())
    region_start: Dict[str, str] = {}
    for iso, ym in lv.groupby("iso3")["ym"].min().items():
        r = region_of(iso)
        region_start[r] = min(region_start.get(r, ym), ym)
    grid = [(iso, ym) for iso in countries
            for ym in _months(region_start[region_of(iso)], last)]
    full = pd.DataFrame(grid, columns=["iso3", "ym"]).merge(lv, on=["iso3", "ym"], how="left")
    zero_cols = [c for c in LEVEL_COLUMNS
                 if c not in ("civ_target_share", "actors_new", "events_civ_targeted", *PARTIAL_COLUMNS)]
    full[zero_cols] = full[zero_cols].fillna(0.0)
    # day-12 counts: zero only in months read since the columns existed; a
    # month read before them is unknown, never a quiet fortnight.
    part_months = set(lv.loc[lv["deaths_to_day12"].notna(), "ym"]) if "deaths_to_day12" in lv else set()
    pm = full["ym"].isin(part_months)
    for c in PARTIAL_COLUMNS:
        if c in full:
            full.loc[pm & full[c].isna(), c] = 0.0
    # civilian targeting: zero events targeted where the field was read that month
    civ_months = set(lv.loc[lv["events_civ_targeted"].notna(), "ym"])
    m = full["ym"].isin(civ_months) & full["events_civ_targeted"].isna()
    full.loc[m, "events_civ_targeted"] = 0.0
    # new actors
    am = con.execute("SELECT iso3, actor, ym FROM acled_actor_months").df()
    first_month = lv["ym"].min()
    new_counts: Dict[Tuple[str, str], int] = {}
    if not am.empty:
        for (iso, actor), g in am.groupby(["iso3", "actor"]):
            seen = sorted(g["ym"])
            prev = None
            for ym in seen:
                if prev is None or _gap(prev, ym) > NEW_ACTOR_LOOKBACK:
                    new_counts[(iso, ym)] = new_counts.get((iso, ym), 0) + 1
                prev = ym
    full["actors_new"] = [
        (float(new_counts.get((iso, ym), 0)) if _gap(region_start[region_of(iso)], ym) >= NEW_ACTOR_LOOKBACK
         and _gap(first_month, ym) >= NEW_ACTOR_LOOKBACK else None)
        for iso, ym in zip(full["iso3"], full["ym"])
    ]
    full = full.sort_values(["iso3", "ym"]).reset_index(drop=True)
    g = full.groupby("iso3")
    for c in CHANGE_BASE:
        full[f"{c}_d1"] = full[c] - g[c].shift(1)
        full[f"{c}_d3"] = full[c] - g[c].shift(3)
    full["known_at"] = [known_at(ym) for ym in full["ym"]]
    full["extended_history"] = full["ym"] < PRESENT_COVERAGE_START
    con.register("_full", full)
    con.execute(f"CREATE OR REPLACE TABLE {FEATURES_TABLE} AS SELECT * FROM _full")
    con.unregister("_full")
    return int(len(full))


def _months(a: str, b: str) -> List[str]:
    out, ym = [], a
    while ym <= b:
        out.append(ym)
        ym = _ym_add(ym, 1)
    return out


def _gap(a: str, b: str) -> int:
    return (int(b[:4]) * 12 + int(b[5:7])) - (int(a[:4]) * 12 + int(a[5:7]))


# ---------------------------------------------------------------------------
# Fetch and run
# ---------------------------------------------------------------------------

def _client():
    from resolver.ingestion.acled_client import ACLEDClient

    return ACLEDClient()


def ingest_window(con, start: date, end: date, *, today: Optional[date] = None, client=None,
                  zones: Optional[BorderZones] = None) -> Dict[str, Any]:
    """Fetch events from ``start`` to ``end``, summarise, store. Months that are
    complete (ended before ``today``'s month) are stored as months; the month
    in progress becomes weekly counts only."""
    today = today or datetime.now(timezone.utc).date()
    client = client or _client()
    raw = client.fetch_events(start, end, fields=FIELDS)
    raw_cols = set(map(str, raw.columns))
    missing = [c for c in FIELDS if c not in raw_cols or raw[c].isna().all()] if len(raw) else []
    frame = normalise(raw)
    cur = f"{today.year:04d}-{today.month:02d}"
    complete = frame[frame["ym"] < cur]
    levels, am = summarise(complete)
    months = _months(f"{start.year:04d}-{start.month:02d}", min(_ym_add(cur, -1), f"{end.year:04d}-{end.month:02d}"))
    border = border_rows(complete, zones)
    store_month_block(con, months, levels, am, border, conflict_cells(complete))
    weeks = week_rows(frame, cur, today)
    store_weeks(con, weeks)
    info = {"first_month": months[0] if months else None, "last_month": months[-1] if months else None,
            "events_read": int(len(raw)), "countries": int(frame["iso3"].nunique()) if len(frame) else 0,
            "fields_missing": missing, "week_rows": len(weeks), "border_rows": len(border)}
    con.execute("INSERT INTO acled_features_runs VALUES (?, ?, ?, ?, ?, ?, ?)",
                [datetime.now(timezone.utc).replace(tzinfo=None), info["first_month"], info["last_month"],
                 info["events_read"], info["countries"], ",".join(missing), None])
    LOG.info("[acled-features] %s", info)
    return info


def stored_months(con) -> Set[str]:
    """Months stored under the current columns. A month read before the day-12
    counts and conflict cells existed (prompt 10) is not stored for this
    purpose, so a backfill re-reads it without ``force`` and a run cut short
    resumes where it stopped."""
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info('acled_features_levels')").fetchall()}
        cond = " WHERE deaths_to_day12 IS NOT NULL" if "deaths_to_day12" in cols else " WHERE FALSE"
        return {r[0] for r in con.execute(f"SELECT DISTINCT ym FROM acled_features_levels{cond}").fetchall()}
    except Exception:  # noqa: BLE001
        return set()


def run(con, *, since: Optional[str] = None, today: Optional[date] = None, force: bool = False,
        client=None, zones: Optional[BorderZones] = None, deadline: Optional[float] = None) -> Dict[str, Any]:
    """Backfill from ``since`` one year at a time (skipping years already
    stored, unless ``force``), or refresh the trailing three complete months
    and the month in progress."""
    import time

    today = today or datetime.now(timezone.utc).date()
    cur = f"{today.year:04d}-{today.month:02d}"
    windows: List[Tuple[date, date]] = []
    if since:
        have = stored_months(con)
        y0, y1 = int(since[:4]), today.year
        for y in range(y0, y1 + 1):
            ms = [m for m in _months(f"{y}-01", f"{y}-12") if since <= m < cur]
            if not ms or (not force and all(m in have for m in ms)):
                continue
            s = date(int(ms[0][:4]), int(ms[0][5:7]), 1)
            e = min(date(y, 12, 31), today)
            windows.append((s, e))
    else:
        s = _ym_add(cur, -3)
        windows.append((date(int(s[:4]), int(s[5:7]), 1), today))
    done, results = [], []
    for s, e in windows:
        if deadline is not None and time.time() > deadline:
            LOG.warning("[acled-features] wall clock reached; %d window(s) left for the next run",
                        len(windows) - len(done))
            break
        try:
            results.append(ingest_window(con, s, e, today=today, client=client, zones=zones))
        except Exception as exc:  # noqa: BLE001 - one refused year costs only itself
            LOG.warning("[acled-features] window %s..%s not read: %r", s, e, exc)
            results.append({"first_month": f"{s.year:04d}-{s.month:02d}", "error": repr(exc)[:500],
                            "events_read": 0})
        done.append((s.isoformat(), e.isoformat()))
    n = rebuild_features(con)
    by_year = {str(r.get("first_month") or "")[:4]: {"events_read": r.get("events_read", 0),
                                                     "error": r.get("error")} for r in results}
    return {"windows_done": done, "windows_left": len(windows) - len(done), "feature_rows": n,
            "by_year": by_year, "years_refused": sorted(y for y, v in by_year.items() if v.get("error")),
            "results": results}


def main(argv: Optional[Sequence[str]] = None) -> int:
    from resolver.common.logs import env_log_level

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--since", help="backfill from this month (YYYY-MM)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-border", action="store_true", help="skip the 250 km border features")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--summary-out")
    args = ap.parse_args(argv)
    logging.basicConfig(level=env_log_level())
    import time

    import duckdb

    from pythia.tools import country_adjacency

    path = args.db.replace("duckdb:///", "")
    con = duckdb.connect(path)
    zones = None
    if not args.no_border:
        try:
            zones = BorderZones(country_adjacency.load())
        except Exception as exc:  # noqa: BLE001
            LOG.warning("[acled-features] border zones unavailable: %r", exc)
    deadline = time.time() + args.max_minutes * 60 if args.max_minutes else None
    try:
        out = run(con, since=args.since, force=args.force, zones=zones, deadline=deadline)
    except Exception as exc:  # noqa: BLE001
        print(f"::error title=ACLED features::{exc!r}")
        return 1
    finally:
        con.close()
    text = json.dumps(out, indent=1, default=str)
    if args.summary_out:
        Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_out).write_text(text, encoding="utf-8")
    print(text[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
