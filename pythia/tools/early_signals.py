# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Sources that may run ahead of ACLED's count (Dec 2026, prompt 10 Part B).

Each source becomes a monthly country feature, read only where it was known
by the 13th of the forecast month, and is scored two ways: as a nowcast input
(:mod:`pythia.tools.nowcast_backtest`) and as an escalation signal, alone and
beside the reference pool (:mod:`pythia.tools.escalation_signals`, group
``early``). Nothing here reaches a prompt or a published forecast.

**ReliefWeb (sources 1 and 2).** Per country and day, counts of:

* ``rw_ocha_conflict``: OCHA situation reports whose title or body mentions
  fighting, clashes, attacks, armed groups, shelling, airstrikes or violence;
* ``rw_ocha_flash``: those of them titled as a flash update;
* ``rw_iom_ett``: IOM reports titled as emergency or event tracking or a DTM
  flash report (the Displacement Tracking Matrix's sudden-displacement
  products). DTM's API serves IDP stock by round, not these reports, so they
  are counted where IOM posts them, on ReliefWeb.

Counts and dates only: no title, body or URL is stored. A report counts on
its ``date.created`` (the day ReliefWeb published it), which is when Fred
could have read it. ReliefWeb's archive reaches the 1990s, so these features
backtest over the whole ACLED history. People displaced inside the IOM
reports are NOT read: that needs the figure-extraction model, a cost the
prompt did not settle; only the count of reports is a feature.

**FIRMS (source 3).** NASA's active-fire detections (MODIS by default,
``FIRMS_SOURCE``; standard processing ``_SP`` for the archive, ``_NRT`` for the
last two months), counted per 0.5-degree cell and month inside each country's
CONFLICT CELLS: the cells holding ACLED violent events in the six months up to
the level month (``acled_conflict_cells``). Admin1 polygons are not vendored,
so a grid of event cells stands in for "admin1 regions with violent events";
the prompt's intent (fires where the fighting is, not farm burning elsewhere)
is kept, the unit differs, and the docs say so. The anomaly is log((count in
the level month + 1) / (mean count in the same cells and calendar month in
earlier years + 1)), which removes seasonal burning; it needs two earlier
years. The FIRMS API needs a free MAP_KEY (``FIRMS_MAP_KEY``); without it the
fetch is skipped with a warning.

**Features (group ``early``), for forecast month M (known on the 13th):**
level-month counts and the last 7 and 14 days before the 13th, each beside
the country's own 12-month daily average (as a ratio), and the FIRMS anomaly.
**Nowcast predictors**, about month M itself: the ReliefWeb counts of days 1
to 12 of M against the country's 12-month average.

Tables (all excluded from the release): ``early_signal_daily`` (source, iso3,
day, n), ``early_signal_fetch_log`` (what each fetch covered), and
``firms_cell_month`` (source, cell, ym, n).

CLI::

    python -m pythia.tools.early_signals fetch --db <duckdb> [--since 2015-01] [--sources reliefweb,firms]
    python -m pythia.tools.early_signals report --db <duckdb> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

LOG = logging.getLogger(__name__)

DAILY_TABLE = "early_signal_daily"
FETCH_LOG_TABLE = "early_signal_fetch_log"
FIRMS_TABLE = "firms_cell_month"
RW_SOURCES = ("rw_ocha_conflict", "rw_ocha_flash", "rw_iom_ett")
RW_API = "https://api.reliefweb.int/v2/reports"
RW_PAGE = 1000
RW_CONFLICT_TERMS = ("fighting", "clashes", "attack", "attacks", "armed", "shelling", "airstrike",
                     "airstrikes", "violence", "insecurity", "hostilities")
RW_IOM_TITLE_TERMS = ('"emergency tracking"', '"event tracking"', "ETT", '"flash report"', '"DTM flash"')
FIRMS_API = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
#: The FIRMS area API accepts a day range of 1 to 5 per request and answers
#: HTTP 400 "Invalid day range. Expects [1..5]." to anything longer: at 10,
#: the first backfill (15 Dec 2026) read none of 36,085 country-months.
FIRMS_DAYS_PER_CALL = 5
FIRMS_NRT_DAYS = 60
CELL_DEG = 0.5
CONFLICT_LOOKBACK = 6
AVG_DAYS = 365
FORECAST_DAY = 13
REQUEST_PAUSE_SEC = 0.5
#: Pause between FIRMS requests. FIRMS allows 5,000 transactions per 10
#: minutes; at 0.15 s plus the request's own latency a run stays under half
#: of that, and a backfill of some 235,000 requests takes about half as long
#: as at the ReliefWeb pause.
FIRMS_PAUSE_SEC = 0.15
#: FIRMS counts one request as one transaction and allows 5,000 in a
#: 10-minute window; a refused request counts too, so a fetcher that keeps
#: asking after the limit never sees the window reset. The second backfill
#: (15 Dec 2026) read 838 country-months, about 5,000 requests, and then
#: 15,836 refusals. The pacer keeps a run below this many requests in any
#: window of FIRMS_WINDOW_SEC, and a refusal is waited out, never repeated.
FIRMS_TX_PER_WINDOW = 4000
FIRMS_WINDOW_SEC = 600.0
#: FIRMS weighs a request by more than one transaction (the third backfill,
#: 15 Dec 2026, was refused after about 740 five-day requests at a time), so
#: the pacer also asks FIRMS's own count every FIRMS_STATUS_EVERY requests and
#: waits while it is within FIRMS_STATUS_MARGIN of the limit.
FIRMS_STATUS_API = "https://firms.modaps.eosdis.nasa.gov/mapserver/mapkey_status/"
FIRMS_STATUS_EVERY = 20
FIRMS_STATUS_MARGIN = 600
FIRMS_STATUS_WAIT_SEC = 60.0
#: Wait after a refusal, then ask the same country-month again; this many
#: refusals in a row with no request served stop the run, named.
FIRMS_REFUSAL_WAIT_SEC = 660.0
FIRMS_MAX_REFUSALS = 3
#: Countries read: any with this many ACLED deaths in a year (the conflict
#: countries; the rest have no conflict to anticipate).
MIN_YEARLY_DEATHS = 25

LABELS = {
    "early:rw_ocha_conflict_level": "OCHA conflict situation reports in the level month (vs own 12-month rate)",
    "early:rw_ocha_conflict_14d": "OCHA conflict situation reports, 14 days before the 13th (vs own rate)",
    "early:rw_ocha_conflict_7d": "OCHA conflict situation reports, 7 days before the 13th (vs own rate)",
    "early:rw_ocha_flash_14d": "OCHA flash updates mentioning conflict, 14 days before the 13th",
    "early:rw_iom_ett_level": "IOM emergency-tracking reports in the level month (vs own rate)",
    "early:rw_iom_ett_14d": "IOM emergency-tracking reports, 14 days before the 13th",
    "early:firms_anomaly": "Fire detections in the conflict cells, level month against the same month in earlier years",
}


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute("SELECT 1 FROM information_schema.tables WHERE table_name = ?",
                                [name]).fetchone())
    except Exception:  # noqa: BLE001
        return False


def _ym(d: date) -> str:
    return f"{d.year:04d}-{d.month:02d}"


def _ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    t = y * 12 + m - 1 + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def _first(ym: str) -> date:
    return date(int(ym[:4]), int(ym[5:7]), 1)


def _last(ym: str) -> date:
    return _first(_ym_add(ym, 1)) - timedelta(days=1)


def ensure_tables(con) -> None:
    con.execute(f"CREATE TABLE IF NOT EXISTS {DAILY_TABLE} (source VARCHAR, iso3 VARCHAR, day DATE, "
                "n INTEGER, PRIMARY KEY (source, iso3, day))")
    con.execute(f"CREATE TABLE IF NOT EXISTS {FETCH_LOG_TABLE} (source VARCHAR, iso3 VARCHAR, "
                "first_day DATE, last_day DATE, n_items INTEGER, ok BOOLEAN, error VARCHAR, fetched_at TIMESTAMP)")
    con.execute(f"CREATE TABLE IF NOT EXISTS {FIRMS_TABLE} (source VARCHAR, cell VARCHAR, ym VARCHAR, "
                "n INTEGER, PRIMARY KEY (source, cell, ym))")


def conflict_countries(con) -> List[str]:
    """ISO3s with at least ``MIN_YEARLY_DEATHS`` ACLED deaths in some year.

    Chosen knowing the whole record, so every country that later had an
    onset is in it by construction: the BIASED set of prompt 10's test. Kept
    only to reproduce that figure beside the clean one (prompt 13)."""
    if not _table_exists(con, "acled_monthly_fatalities"):
        return []
    return sorted({str(r[0]) for r in con.execute(
        "SELECT upper(iso3) FROM acled_monthly_fatalities WHERE iso3 IS NOT NULL "
        "GROUP BY upper(iso3), year(month) HAVING SUM(fatalities) >= ?", [MIN_YEARLY_DEATHS]
    ).fetchall()})


def covered_countries(con) -> List[str]:
    """The CLEAN country set (prompt 13 Part C): every country ACLED can
    cover, chosen with no knowledge of outcomes: the region map's countries
    (``escalation_events.REGION_OF``) plus any country with an ACLED row. A
    country counts for a forecast month only where its region's coverage had
    started (the scorer applies that); fetching the whole set is what keeps
    the selection outcome-free."""
    from pythia.tools import escalation_events as ee

    out = set(ee.REGION_OF)
    if _table_exists(con, "acled_monthly_fatalities"):
        out |= {str(r[0]) for r in con.execute(
            "SELECT DISTINCT upper(iso3) FROM acled_monthly_fatalities WHERE iso3 IS NOT NULL").fetchall()}
    return sorted(x for x in out if x and len(x) == 3)


def _log_fetch(con, source: str, iso3: str, a: date, b: date, n: int, ok: bool, error: str = "") -> None:
    con.execute(f"INSERT INTO {FETCH_LOG_TABLE} VALUES (?,?,?,?,?,?,?,?)",
                [source, iso3, a, b, n, ok, error[:500] or None,
                 datetime.now(timezone.utc).replace(tzinfo=None)])


def store_daily(con, source: str, iso3: str, a: date, b: date, days: Mapping[date, int]) -> None:
    """Replace the days ``a``..``b`` of (source, iso3) with these counts
    (a day with no report is not stored; the fetch log says it was read)."""
    con.execute(f"DELETE FROM {DAILY_TABLE} WHERE source = ? AND iso3 = ? AND day BETWEEN ? AND ?",
                [source, iso3, a, b])
    for d, n in sorted(days.items()):
        con.execute(f"INSERT INTO {DAILY_TABLE} VALUES (?,?,?,?)", [source, iso3, d, int(n)])


# ---------------------------------------------------------------------------
# ReliefWeb
# ---------------------------------------------------------------------------
PostFn = Callable[[str, dict, dict, float], dict]


def _rw_payload(iso3: str, a: date, b: date, kind: str, offset: int) -> dict:
    conds = [
        {"field": "primary_country.iso3", "value": iso3.lower()},
        {"field": "date.created", "value": {"from": f"{a.isoformat()}T00:00:00+00:00",
                                            "to": f"{b.isoformat()}T23:59:59+00:00"}},
    ]
    if kind == "ocha":
        conds.append({"field": "source.shortname", "value": "OCHA"})
        conds.append({"field": "format.name", "value": "Situation Report"})
        query = {"value": " OR ".join(RW_CONFLICT_TERMS), "fields": ["title", "body"], "operator": "OR"}
    else:
        conds.append({"field": "source.shortname", "value": "IOM"})
        query = {"value": " OR ".join(RW_IOM_TITLE_TERMS), "fields": ["title"], "operator": "OR"}
    return {"filter": {"operator": "AND", "conditions": conds}, "query": query,
            "fields": {"include": ["date.created", "title"]}, "limit": RW_PAGE, "offset": offset,
            "sort": ["date.created:asc"]}


def _rw_items(resp: Mapping[str, Any]) -> Tuple[List[Tuple[date, str]], int]:
    """(day, title) per report, and the total the API says matches. A response
    without ``data`` raises: a changed shape must not read as no reports."""
    if not isinstance(resp, Mapping) or "data" not in resp:
        raise ValueError(f"ReliefWeb response has no 'data' (keys: {sorted(resp)[:10] if isinstance(resp, Mapping) else type(resp).__name__})")
    out = []
    for it in resp.get("data") or []:
        f = (it or {}).get("fields") or {}
        created = ((f.get("date") or {}).get("created") or "")[:10]
        if len(created) == 10:
            out.append((date.fromisoformat(created), str(f.get("title") or "")))
    return out, int(resp.get("totalCount") or resp.get("count") or len(out))


def fetch_reliefweb(con, iso3: str, a: date, b: date, *, post: Optional[PostFn] = None,
                    pause: float = REQUEST_PAUSE_SEC) -> Dict[str, int]:
    """Count the three ReliefWeb sources for one country over ``a``..``b``."""
    from resolver.hazard_resolution.reliefweb_sweep import appname, default_post

    post = post or default_post
    params = {"appname": appname()}
    counts: Dict[str, Dict[date, int]] = {s: {} for s in RW_SOURCES}
    totals: Dict[str, int] = {}
    for kind in ("ocha", "iom"):
        offset, got = 0, []
        try:
            while True:
                resp = post(RW_API, _rw_payload(iso3, a, b, kind, offset), params, 60.0)
                items, total = _rw_items(resp)
                got.extend(items)
                offset += RW_PAGE
                if not items or offset >= total:
                    break
                time.sleep(pause)
        except Exception as exc:  # noqa: BLE001
            srcs = ("rw_ocha_conflict", "rw_ocha_flash") if kind == "ocha" else ("rw_iom_ett",)
            for s in srcs:
                _log_fetch(con, s, iso3, a, b, 0, False, repr(exc))
            LOG.warning("[early-signals] ReliefWeb %s %s not read: %r", kind, iso3, exc)
            continue
        for d, title in got:
            if kind == "ocha":
                counts["rw_ocha_conflict"][d] = counts["rw_ocha_conflict"].get(d, 0) + 1
                if "flash" in title.lower():
                    counts["rw_ocha_flash"][d] = counts["rw_ocha_flash"].get(d, 0) + 1
            else:
                counts["rw_iom_ett"][d] = counts["rw_iom_ett"].get(d, 0) + 1
        srcs = ("rw_ocha_conflict", "rw_ocha_flash") if kind == "ocha" else ("rw_iom_ett",)
        for s in srcs:
            store_daily(con, s, iso3, a, b, counts[s])
            _log_fetch(con, s, iso3, a, b, sum(counts[s].values()), True)
            totals[s] = sum(counts[s].values())
        time.sleep(pause)
    return totals


# ---------------------------------------------------------------------------
# FIRMS
# ---------------------------------------------------------------------------
GetFn = Callable[[str, float], Tuple[int, str]]


def _default_get(url: str, timeout: float) -> Tuple[int, str]:
    import requests

    r = requests.get(url, timeout=timeout, headers={"User-Agent": "Pythia/1.0 (conflict early signals)",
                                                    "Accept": "text/csv"})
    return r.status_code, r.text


def cell_of(lat: float, lon: float) -> str:
    from resolver.ingestion.acled_features import cell_id

    return cell_id(lat, lon, CELL_DEG)


def conflict_cells_for(con, iso3: str, level_ym: str) -> Set[str]:
    """Cells with ACLED violent events in the six months up to the level month."""
    if not _table_exists(con, "acled_conflict_cells"):
        return set()
    lo = _ym_add(level_ym, -(CONFLICT_LOOKBACK - 1))
    return {str(r[0]) for r in con.execute(
        "SELECT DISTINCT cell FROM acled_conflict_cells WHERE iso3 = ? AND ym BETWEEN ? AND ?",
        [iso3, lo, level_ym]).fetchall()}


def _bbox(cells: Iterable[str]) -> Optional[Tuple[float, float, float, float]]:
    pts = [tuple(map(float, c.split(","))) for c in cells]
    if not pts:
        return None
    lats, lons = [p[0] for p in pts], [p[1] for p in pts]
    return (min(lons), min(lats), max(lons) + CELL_DEG, max(lats) + CELL_DEG)


def parse_firms_csv(text: str) -> List[Tuple[float, float, date]]:
    """(lat, lon, day) per detection. A body that is not the FIRMS CSV raises,
    naming what came back: an invalid key answers a sentence, not a header."""
    head = text.lstrip()[:200].lower()
    if "latitude" not in head or "acq_date" not in head:
        raise ValueError(f"not a FIRMS CSV: {text.strip()[:160]!r}")
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            out.append((float(row["latitude"]), float(row["longitude"]), date.fromisoformat(row["acq_date"][:10])))
        except (KeyError, ValueError, TypeError):
            continue
    return out


class FirmsRefused(RuntimeError):
    """FIRMS refused the key: the transaction limit, or "Invalid MAP_KEY.",
    which it also answers while a key is over its limit. Not a failed month:
    the month is left unread and asked again once the window has passed."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def _refusal_kind(status: int, body: str) -> Optional[str]:
    text = (body or "").lower()
    if "transaction limit" in text:
        return "transaction_limit"
    if "invalid map_key" in text:
        return "invalid_map_key"
    if status == 429:
        return "transaction_limit"
    return None


def _now() -> float:
    return time.monotonic()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def firms_key_status(key: str, get: Optional[GetFn] = None) -> Optional[Tuple[int, int]]:
    """(current_transactions, transaction_limit) from FIRMS, or None when the
    answer cannot be read."""
    get = get or _default_get
    try:
        status, body = get(f"{FIRMS_STATUS_API}?MAP_KEY={key}", 30.0)
        if status != 200:
            return None
        data = json.loads(body)
        cur, lim = data.get("current_transactions"), data.get("transaction_limit")
        if cur is None or lim is None:
            return None
        return int(cur), int(lim)
    except Exception:  # noqa: BLE001
        return None


class FirmsPacer:
    """Keeps requests below `limit` in any `window` seconds and, given a key,
    keeps FIRMS's own transaction count clear of its limit."""

    def __init__(self, limit: int = FIRMS_TX_PER_WINDOW, window: float = FIRMS_WINDOW_SEC,
                 key: str = "", get: Optional[GetFn] = None, every: int = FIRMS_STATUS_EVERY):
        self.limit, self.window = int(limit), float(window)
        self.sent: List[float] = []
        self.waited_sec = 0.0
        self.key, self.get, self.every = key, get, max(1, int(every))
        self.n = 0
        self.status_checks = 0
        self.status_unreadable = 0

    def _check_status(self) -> None:
        for _ in range(int(self.window // FIRMS_STATUS_WAIT_SEC) + 2):
            st = firms_key_status(self.key, self.get)
            self.status_checks += 1
            if st is None:
                self.status_unreadable += 1
                return
            cur, lim = st
            if cur < lim - FIRMS_STATUS_MARGIN:
                return
            _sleep(FIRMS_STATUS_WAIT_SEC)
            self.waited_sec += FIRMS_STATUS_WAIT_SEC

    def before_request(self) -> None:
        if self.key and self.n % self.every == 0:
            self._check_status()
        self.n += 1
        now = _now()
        self.sent = [t for t in self.sent if now - t < self.window]
        if len(self.sent) >= self.limit:
            wait = self.window - (now - self.sent[0]) + 0.5
            if wait > 0:
                _sleep(wait)
                self.waited_sec += wait
            now = _now()
            self.sent = [t for t in self.sent if now - t < self.window]
        self.sent.append(_now())


def fetch_firms_month(con, iso3: str, ym: str, *, key: str, source: str = "MODIS",
                      get: Optional[GetFn] = None, today: Optional[date] = None,
                      pause: float = FIRMS_PAUSE_SEC, pacer: Optional[FirmsPacer] = None) -> Optional[int]:
    """Fire detections of one month in the country's conflict cells (the cells
    of the six months up to that month), stored per cell. None when the
    country has no conflict cells or the read failed (logged). A refusal of
    the key raises FirmsRefused and logs nothing, so the month stays unread."""
    get = get or _default_get
    today = today or datetime.now(timezone.utc).date()
    cells = conflict_cells_for(con, iso3, ym)
    box = _bbox(cells)
    if box is None:
        return None
    a, b = _first(ym), min(_last(ym), today)
    product = f"{source}_NRT" if (today - b).days <= FIRMS_NRT_DAYS else f"{source}_SP"
    per_cell: Dict[str, int] = {}
    day = a
    try:
        while day <= b:
            n_days = min(FIRMS_DAYS_PER_CALL, (b - day).days + 1)
            url = (f"{FIRMS_API}/{key}/{product}/{box[0]:.2f},{box[1]:.2f},{box[2]:.2f},{box[3]:.2f}/"
                   f"{n_days}/{day.isoformat()}")
            if pacer is not None:
                pacer.before_request()
            status, body = get(url, 60.0)
            if status != 200:
                kind = _refusal_kind(status, body)
                if kind:
                    text = body.strip()[:160].replace(key, "<key>") if key else body.strip()[:160]
                    raise FirmsRefused(kind, f"HTTP {status}: {text!r}")
                raise RuntimeError(f"HTTP {status}: {body.strip()[:160]!r}")
            for lat, lon, d in parse_firms_csv(body):
                c = cell_of(lat, lon)
                if c in cells and a <= d <= b:
                    per_cell[c] = per_cell.get(c, 0) + 1
            day += timedelta(days=n_days)
            _sleep(pause)
    except FirmsRefused:
        raise
    except Exception as exc:  # noqa: BLE001
        msg = repr(exc).replace(key, "<key>") if key else repr(exc)
        try:
            from pythia.secret_scrub import scrub_text

            msg = scrub_text(msg)
        except Exception:  # noqa: BLE001
            pass
        _log_fetch(con, f"firms_{source.lower()}", iso3, a, b, 0, False, msg)
        LOG.warning("[early-signals] FIRMS %s %s not read: %s", iso3, ym, msg)
        return None
    src = f"firms_{source.lower()}"
    ph = ",".join("?" * len(cells))
    con.execute(f"DELETE FROM {FIRMS_TABLE} WHERE source = ? AND ym = ? AND cell IN ({ph})",
                [src, ym, *sorted(cells)])
    for c in sorted(cells):
        con.execute(f"INSERT INTO {FIRMS_TABLE} VALUES (?,?,?,?)", [src, c, ym, int(per_cell.get(c, 0))])
    _log_fetch(con, src, iso3, a, b, sum(per_cell.values()), True)
    return sum(per_cell.values())


# ---------------------------------------------------------------------------
# fetch orchestration
# ---------------------------------------------------------------------------
def _done(con, source: str, iso3: str, a: date, b: date) -> bool:
    return bool(con.execute(
        f"SELECT 1 FROM {FETCH_LOG_TABLE} WHERE source = ? AND iso3 = ? AND ok AND first_day <= ? "
        "AND last_day >= ? LIMIT 1", [source, iso3, a, b]).fetchone())


#: ReliefWeb allows about 1,000 calls a day per app name; one fetch run stays
#: under this many, and the next run resumes (prompt 13).
DEFAULT_MAX_CALLS = 800
#: Prompt 13 Part D: the archive each FIRMS sensor family reaches back to.
FIRMS_FIRST_MONTH = {"MODIS": "2000-11", "VIIRS_SNPP": "2012-01"}


def _any_ok(con, source: str, iso3: str) -> bool:
    return bool(con.execute(f"SELECT 1 FROM {FETCH_LOG_TABLE} WHERE source = ? AND iso3 = ? AND ok LIMIT 1",
                            [source, iso3]).fetchone())


def fetch(con, *, since: Optional[str] = None, sources: Sequence[str] = ("reliefweb", "firms"),
          today: Optional[date] = None, countries: Optional[Sequence[str]] = None,
          deadline: Optional[float] = None, post: Optional[PostFn] = None,
          get: Optional[GetFn] = None, country_set: str = "covered",
          max_calls: Optional[int] = DEFAULT_MAX_CALLS,
          firms_sources: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Read ``since`` (a backfill, skipping what the fetch log holds) or the
    trailing two months, for the country set.

    ``country_set`` ``covered`` (default since prompt 13) is every country
    ACLED can cover (:func:`covered_countries`), chosen without outcomes;
    ``conflict`` is the old set (25+ ACLED deaths in some year), kept for
    reproduction. A backfill reads a country never read before over its whole
    span in one paged query per kind (two calls for most countries), and a
    country already read a year at a time, so the backfill fits ReliefWeb's
    daily limit; ``max_calls`` stops the run cleanly and the next run resumes,
    newly covered countries first."""
    ensure_tables(con)
    today = today or datetime.now(timezone.utc).date()
    cur = _ym(today)
    if countries is None:
        countries = covered_countries(con) if country_set == "covered" else conflict_countries(con)
    countries = list(countries)
    start = since or _ym_add(cur, -2)
    report: Dict[str, Any] = {"countries": len(countries), "country_set": country_set, "since": start,
                              "reliefweb": {}, "firms": {}, "stopped_by": None, "calls": 0,
                              "countries_read_whole_span": 0}
    calls = {"n": 0}

    def _counting_post(url, payload, params, timeout):
        calls["n"] += 1
        if post is not None:
            return post(url, payload, params, timeout)
        from resolver.hazard_resolution.reliefweb_sweep import default_post

        return default_post(url, payload, params, timeout)

    if "reliefweb" in sources:
        years = range(int(start[:4]), today.year + 1)
        yday = today - timedelta(days=1)
        # Countries never read first, so a budget-capped backfill widens the
        # set before it deepens it.
        order = sorted(countries, key=lambda iso: (_any_ok(con, RW_SOURCES[0], iso), iso))
        for iso in order:
            if deadline and time.time() > deadline:
                report["stopped_by"] = "deadline"
                break
            if max_calls and calls["n"] >= max_calls:
                report["stopped_by"] = f"max_calls ({max_calls})"
                break
            if since and not _any_ok(con, RW_SOURCES[0], iso):
                a = _first(start)
                if a <= yday:
                    tot = fetch_reliefweb(con, iso, a, yday, post=_counting_post)
                    report["countries_read_whole_span"] += 1
                    for s_, n in tot.items():
                        report["reliefweb"][s_] = report["reliefweb"].get(s_, 0) + n
                continue
            for y in years:
                a = max(_first(start), date(y, 1, 1))
                b = min(date(y, 12, 31), yday)
                if a > b:
                    continue
                if since and y < today.year and all(_done(con, s_, iso, a, b) for s_ in RW_SOURCES):
                    continue
                if since and all(_covered_by_log(con, s_, iso, a, b) for s_ in RW_SOURCES):
                    continue
                if (deadline and time.time() > deadline) or (max_calls and calls["n"] >= max_calls):
                    report["stopped_by"] = "deadline" if deadline and time.time() > deadline \
                        else f"max_calls ({max_calls})"
                    break
                tot = fetch_reliefweb(con, iso, a, b, post=_counting_post)
                for s_, n in tot.items():
                    report["reliefweb"][s_] = report["reliefweb"].get(s_, 0) + n
            if report["stopped_by"]:
                break
        report["calls"] = calls["n"]
    if "firms" in sources and not report["stopped_by"]:
        key = os.getenv("FIRMS_MAP_KEY", "").strip()
        srcs = list(firms_sources or [os.getenv("FIRMS_SOURCE", "MODIS").strip() or "MODIS"])
        if not key:
            print("::warning title=FIRMS::FIRMS_MAP_KEY is not set; the fire signal is not fetched. "
                  "Add a free MAP_KEY from https://firms.modaps.eosdis.nasa.gov/api/map_key/ as the "
                  "repository secret FIRMS_MAP_KEY.")
            report["firms"] = {"skipped": "no FIRMS_MAP_KEY"}
        else:
            report["firms"] = {}
            for src in srcs:
                first = start
                if since:
                    # A backfill reaches no further back than the sensor's archive.
                    first = max(start, FIRMS_FIRST_MONTH.get(src.upper(), start))
                months = []
                ym = first
                while ym < cur:
                    months.append(ym)
                    ym = _ym_add(ym, 1)
                n_read = n_failed = n_no_cells = 0
                pacer = FirmsPacer(key=key, get=get)
                refusals: Dict[str, int] = {}
                consecutive = 0
                # Newest months first: a budget-capped backfill reaches the
                # scored years before the early ones.
                for ym in reversed(months):
                    for iso in countries:
                        if deadline and time.time() > deadline:
                            report["stopped_by"] = "deadline"
                            break
                        if since and _done(con, f"firms_{src.lower()}", iso, _first(ym), _last(ym)):
                            continue
                        if not conflict_cells_for(con, iso, ym):
                            n_no_cells += 1
                            continue
                        while True:
                            try:
                                r = fetch_firms_month(con, iso, ym, key=key, source=src, get=get,
                                                      today=today, pacer=pacer)
                                consecutive = 0
                                break
                            except FirmsRefused as exc:
                                refusals[exc.kind] = refusals.get(exc.kind, 0) + 1
                                consecutive += 1
                                if consecutive >= FIRMS_MAX_REFUSALS:
                                    report["stopped_by"] = f"firms_refused ({exc.kind})"
                                    LOG.warning("[early-signals] FIRMS refused %d times in a row (%s); "
                                                "stopping, %s %s and later months stay unread",
                                                consecutive, exc.kind, iso, ym)
                                    break
                                wait = FIRMS_REFUSAL_WAIT_SEC
                                if deadline:
                                    left = deadline - time.time()
                                    if left <= wait:
                                        report["stopped_by"] = "deadline"
                                        break
                                LOG.warning("[early-signals] FIRMS refused (%s) at %s %s; waiting %.0f s",
                                            exc.kind, iso, ym, wait)
                                _sleep(wait)
                                pacer.sent = []
                                pacer.waited_sec += wait
                        if report["stopped_by"]:
                            break
                        if r is None:
                            n_failed += 1
                        else:
                            n_read += 1
                    if report["stopped_by"]:
                        break
                report["firms"][src] = {"first_month": first, "months_read": n_read, "months_not_read": n_failed,
                                        "country_months_without_conflict_cells": n_no_cells,
                                        "refusals": refusals, "waited_sec": round(pacer.waited_sec),
                                        "status_checks": pacer.status_checks,
                                        "status_unreadable": pacer.status_unreadable}
                if report["stopped_by"]:
                    break
    return report


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def load_daily(con) -> Dict[Tuple[str, str], Dict[date, int]]:
    if not _table_exists(con, DAILY_TABLE):
        return {}
    out: Dict[Tuple[str, str], Dict[date, int]] = {}
    for s, iso, d, n in con.execute(f"SELECT source, upper(iso3), day, n FROM {DAILY_TABLE}").fetchall():
        out.setdefault((str(s), str(iso)), {})[d] = int(n)
    return out


def read_spans(con) -> Dict[Tuple[str, str], List[Tuple[date, date]]]:
    """What each (source, country) fetch covered: a day outside is unknown."""
    if not _table_exists(con, FETCH_LOG_TABLE):
        return {}
    out: Dict[Tuple[str, str], List[Tuple[date, date]]] = {}
    for s, iso, a, b in con.execute(f"SELECT source, upper(iso3), first_day, last_day FROM {FETCH_LOG_TABLE} "
                                    "WHERE ok").fetchall():
        out.setdefault((str(s), str(iso)), []).append((a, b))
    return out


def _covered(spans: Sequence[Tuple[date, date]], a: date, b: date) -> bool:
    """True when the spans, joined where they touch or overlap, cover a..b.

    The fetch log stores one span per calendar year, so a window that crosses
    1 January is covered by two spans together and by neither alone. Testing
    each span on its own left every window but those starting on 1 January
    unread (Dec 2026: the early signals reached 11 months of a 12-year record).
    """
    reach = a
    for x, y in sorted(spans):
        if x > reach:
            return False  # a gap: sorted by start, nothing later can fill it
        if y >= reach:
            reach = y + timedelta(days=1)
        if reach > b:
            return True
    return reach > b


def _covered_by_log(con, source: str, iso3: str, a: date, b: date) -> bool:
    """True when the fetch log's ok spans, joined, cover a..b (a country read
    over its whole span needs no year-by-year read)."""
    spans = [(x, y) for x, y in con.execute(
        f"SELECT first_day, last_day FROM {FETCH_LOG_TABLE} WHERE source = ? AND iso3 = ? AND ok",
        [source, iso3]).fetchall()]
    return _covered(spans, a, b)


def window_count(days: Mapping[date, int], a: date, b: date) -> int:
    return sum(n for d, n in days.items() if a <= d <= b)


def rate_ratio(days: Mapping[date, int], a: date, b: date, spans) -> Optional[float]:
    """Count in a..b against the country's own daily rate over the year before
    ``a``, as log((count + 1) / (expected + 1)). None when the year before was
    not read."""
    ya, yb = a - timedelta(days=AVG_DAYS), a - timedelta(days=1)
    if not _covered(spans, ya, yb) or not _covered(spans, a, b):
        return None
    expected = window_count(days, ya, yb) * ((b - a).days + 1) / AVG_DAYS
    return math.log((window_count(days, a, b) + 1.0) / (expected + 1.0))


def firms_anomaly(con_cache: Mapping[str, Any], iso3: str, level_ym: str) -> Optional[float]:
    cells = con_cache["cells"](iso3, level_ym)
    if not cells:
        return None
    by = con_cache["firms"]
    cur = [by.get((c, level_ym)) for c in cells]
    if any(v is None for v in cur):
        return None
    past = []
    for k in range(1, 11):
        ym = _ym_add(level_ym, -12 * k)
        vals = [by.get((c, ym)) for c in cells]
        if all(v is not None for v in vals):
            past.append(sum(vals))
    if len(past) < 2:
        return None
    return math.log((sum(cur) + 1.0) / (sum(past) / len(past) + 1.0))


def _firms_cache(con) -> Dict[str, Any]:
    firms: Dict[Tuple[str, str], int] = {}
    if _table_exists(con, FIRMS_TABLE):
        src = f"firms_{os.getenv('FIRMS_SOURCE', 'MODIS').strip().lower() or 'modis'}"
        for c, ym, n in con.execute(f"SELECT cell, ym, n FROM {FIRMS_TABLE} WHERE source = ?", [src]).fetchall():
            firms[(str(c), str(ym))] = int(n)
    memo: Dict[Tuple[str, str], Set[str]] = {}

    def cells(iso: str, ym: str) -> Set[str]:
        if (iso, ym) not in memo:
            memo[(iso, ym)] = conflict_cells_for(con, iso, ym)
        return memo[(iso, ym)]

    return {"firms": firms, "cells": cells}


def early_group(con, frame: List[Dict[str, Any]]) -> Dict[str, str]:
    """Group ``early`` for :mod:`escalation_features`: values known on the 13th."""
    daily = load_daily(con)
    spans = read_spans(con)
    fc = _firms_cache(con)
    labels: Dict[str, str] = {}
    have_rw = bool(spans)
    have_firms = bool(fc["firms"])
    for d in frame:
        iso, m = d["iso3"], d["month"]
        f = date(int(m[:4]), int(m[5:7]), FORECAST_DAY)
        level = _ym_add(m, -1)
        if have_rw:
            for s, wins in (("rw_ocha_conflict", ("level", "14d", "7d")), ("rw_ocha_flash", ("14d",)),
                            ("rw_iom_ett", ("level", "14d"))):
                dd = daily.get((s, iso), {})
                sp = spans.get((s, iso), [])
                for w in wins:
                    if w == "level":
                        a, b = _first(level), _last(level)
                    else:
                        k = 14 if w == "14d" else 7
                        a, b = f - timedelta(days=k), f - timedelta(days=1)
                    v = rate_ratio(dd, a, b, sp)
                    if v is not None:
                        name = f"early:{s}_{w}"
                        d[name] = v
                        labels[name] = LABELS.get(name, name)
        if have_firms:
            v = firms_anomaly(fc, iso, level)
            if v is not None:
                d["early:firms_anomaly"] = v
                labels["early:firms_anomaly"] = LABELS["early:firms_anomaly"]
    return labels


def nowcast_predictor(source: str) -> Callable[[Any], Dict[Tuple[str, str], float]]:
    """For the nowcast of month M on its 13th: the source's days 1-12 of M
    against the country's own rate."""
    def load(con) -> Dict[Tuple[str, str], float]:
        daily = load_daily(con)
        spans = read_spans(con)
        out: Dict[Tuple[str, str], float] = {}
        for (s, iso), dd in daily.items():
            if s != source:
                continue
            months = {_ym(d) for d in dd}
            for ym in months:
                a = _first(ym)
                v = rate_ratio(dd, a, a + timedelta(days=11), spans.get((s, iso), []))
                if v is not None:
                    out[(iso, ym)] = v
        return out
    return load


NOWCAST_SOURCES = ("rw_ocha_conflict", "rw_iom_ett")


def nowcast_predictors() -> List[Tuple[str, Callable[[Any], Dict[Tuple[str, str], float]]]]:
    """The predictors this module offers the nowcast backtest, by name."""
    return [(f"early:{s}_d1_12", nowcast_predictor(s)) for s in NOWCAST_SOURCES]


def _register() -> None:
    try:
        from pythia.tools import nowcast_backtest as nb

        for name, loader in nowcast_predictors():
            nb.register_predictor(name, loader)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[early-signals] nowcast predictors not registered: %r", exc)


_register()


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def coverage_report(con) -> Dict[str, Any]:
    """Per source: history depth, rows, countries, reads that failed. The lag
    from event to availability is the source's own: a ReliefWeb report counts
    on its publication day, FIRMS near-real-time detections within about
    three hours, the archive months later."""
    out: Dict[str, Any] = {}
    if _table_exists(con, FETCH_LOG_TABLE):
        for s, a, b, n, ok_n, bad_n, iso_n in con.execute(
                f"SELECT source, MIN(first_day), MAX(last_day), SUM(n_items), "
                f"SUM(CASE WHEN ok THEN 1 ELSE 0 END), SUM(CASE WHEN ok THEN 0 ELSE 1 END), "
                f"COUNT(DISTINCT iso3) FROM {FETCH_LOG_TABLE} GROUP BY source").fetchall():
            out[str(s)] = {"first_day": str(a), "last_day": str(b), "items": int(n or 0),
                           "reads_ok": int(ok_n or 0), "reads_failed": int(bad_n or 0), "countries": int(iso_n or 0)}
    lags = {"rw_ocha_conflict": "publication day", "rw_ocha_flash": "publication day",
            "rw_iom_ett": "publication day", "firms_modis": "about 3 hours (NRT); archive later"}
    for s, v in out.items():
        v["lag"] = lags.get(s, "unknown")
        v["backtest_possible"] = v["first_day"] < "2020-01-01"
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("fetch", "report"))
    ap.add_argument("--db", required=True)
    ap.add_argument("--since")
    ap.add_argument("--sources", default="reliefweb,firms")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--country-set", choices=("covered", "conflict"), default="covered",
                    help="covered: every country ACLED can cover (prompt 13); conflict: the old biased set")
    ap.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS,
                    help="ReliefWeb calls one run may make (the API allows about 1,000 a day)")
    ap.add_argument("--firms-sources", default="",
                    help="comma list of FIRMS sensor families, e.g. MODIS,VIIRS_SNPP (default FIRMS_SOURCE)")
    ap.add_argument("--out-dir")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    con = duckdb.connect(args.db.replace("duckdb:///", ""), read_only=args.command == "report")
    try:
        if args.command == "fetch":
            deadline = time.time() + args.max_minutes * 60 if args.max_minutes else None
            out = fetch(con, since=args.since, sources=[s.strip() for s in args.sources.split(",") if s.strip()],
                        deadline=deadline, country_set=args.country_set, max_calls=args.max_calls,
                        firms_sources=[x.strip() for x in args.firms_sources.split(",") if x.strip()] or None)
        else:
            out = coverage_report(con)
    finally:
        con.close()
    text = json.dumps(out, indent=1, default=str)
    if args.out_dir:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        Path(args.out_dir, f"early_signals_{args.command}.json").write_text(text, encoding="utf-8")
    print(text[:4000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
