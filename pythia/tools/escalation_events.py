# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Conflict onset and major escalation, defined once (Dec 2026, prompt 7 Part A).

The regime-change flag and the uncertainty routing were meant to catch
conflict onset and major escalation, and nothing had been scored against those
events. This module is the one definition every scorer reads
(``escalation_signals``, ``ace_routing``'s recheck, and later work).

Per country and forecast month M (a forecast made on the 13th of M; the level
month is M-1, the last complete ACLED month; the targets are M+1 .. M+3):

* **Onset.** Each of the ``ONSET_QUIET_MONTHS`` (12) complete months up to and
  including the level month is below ``ONSET_QUIET_BELOW`` (5) deaths, and at
  least one target month reaches ``ONSET_REACH`` (25) or more.
* **Major escalation.** The bucket of the median count over the
  ``ESCALATION_BASE_MONTHS`` (6) months up to the level month is b, with b at
  5-24 or above (``ESCALATION_MIN_BASE_BUCKET``, index 2). A target month
  "qualifies" when it sits at bucket b+2 or higher; where b+2 does not exist
  (b is 500-999 or 1000+) it qualifies at ``ESCALATION_TOP_MULTIPLE`` (3) times
  the 6-month median count. An escalation is ``ESCALATION_CONSECUTIVE`` (2)
  consecutive qualifying target months.
* **Spike.** At least one qualifying target month, no escalation, and no
  qualifying month followed by another (the month after M+3 is read where it
  is known; a qualifying M+3 whose next month is unknown is undetermined, not
  a spike). Tracked apart; a spike is not an escalation.

"The median bucket" is the bucket of the median count (``numpy.median`` of six
values, the mean of the middle two), so the 3x rule and the bucket rule read
the same number.

Coverage: ACLED reached regions in different years, and a missing month means
a quiet month only where the source covered the country. A country's months
count from its REGION's first month in ``acled_monthly_fatalities`` (the
earliest month any country of the region has a complete row); before that the
month is unknown and a row needing it is not at risk. Region map:
``REGION_OF`` (ACLED-style regions, fine enough that each region's coverage
started together).

An event is an EPISODE: (country, kind, first event month E). Up to three
forecast months can see one episode; recall counts episodes, precision counts
forecast rows.

Read-only. CLI: ``python -m pythia.tools.escalation_events --db <duckdb>
--out-dir <dir>`` writes ``escalation_event_counts.csv`` and ``.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

LOG = logging.getLogger(__name__)

# --- the definitions (named so a looser variant is one argument away) -------
ONSET_QUIET_MONTHS = 12
ONSET_QUIET_BELOW = 5.0
ONSET_REACH = 25.0
ESCALATION_BASE_MONTHS = 6
ESCALATION_MIN_BASE_BUCKET = 2          # the 5-24 bucket
ESCALATION_BUCKET_JUMP = 2
ESCALATION_CONSECUTIVE = 2
ESCALATION_TOP_MULTIPLE = 3.0
TARGET_HORIZONS = (1, 2, 3)
FORECAST_DAY = 13
#: The looser onset variant Part B proposes when strict onsets are scarce.
LOOSE_ONSET_QUIET_BELOW = 25.0
LOOSE_ONSET_REACH = 100.0
#: First event months of one country and kind this close belong to one episode.
EPISODE_GAP_MONTHS = 3
#: Onset variants reported beside the strict one when strict onsets are scarce:
#: (quiet below, reach). The first is the prompt's example; it is stricter on
#: reach, so it finds FEWER onsets; the others are looser.
ONSET_VARIANTS = ((LOOSE_ONSET_QUIET_BELOW, LOOSE_ONSET_REACH), (10.0, 25.0), (5.0, 10.0))
#: Test period starts here (event first month).
TEST_START = "2024-01"
MIN_TEST_EVENTS = 60

ONSET = "onset"
ESCALATION = "escalation"
SPIKE = "spike"
COMBINED = "combined"

_REGIONS = {
    "Northern Africa": "DZA EGY LBY MAR TUN SDN ESH",
    "Western Africa": "BEN BFA CIV CPV GHA GIN GMB GNB LBR MLI MRT NER NGA SEN SLE TGO SHN",
    "Middle Africa": "AGO CAF CMR COD COG GAB GNQ STP TCD",
    "Eastern Africa": "BDI COM DJI ERI ETH KEN MDG MOZ MUS MWI MYT REU RWA SOM SSD SYC TZA UGA ZMB ZWE",
    "Southern Africa": "BWA LSO NAM SWZ ZAF",
    "Middle East": "ARE BHR IRN IRQ ISR JOR KWT LBN OMN PSE QAT SAU SYR TUR YEM",
    "South Asia": "AFG BGD BTN IND LKA MDV NPL PAK",
    "Southeast Asia": "BRN IDN KHM LAO MMR MYS PHL SGP THA TLS VNM",
    "East Asia": "CHN HKG JPN KOR MAC MNG PRK TWN",
    "Caucasus and Central Asia": "ARM AZE GEO KAZ KGZ TJK TKM UZB",
    "Eastern Europe and the Balkans": "ALB BGR BIH BLR CYP GRC HRV MDA MKD MNE ROU RUS SRB UKR RKS XKX",
    "Western and Central Europe": ("ALA AND AUT BEL CHE CZE DEU DNK ESP EST FIN FRA FRO GBR GGY GIB GRL IMN IRL "
                                   "ISL ITA JEY LIE LTU LUX LVA MCO MLT NLD NOR POL PRT SJM SMR SVK SVN SWE VAT"),
    "North America": "USA CAN BMU SPM",
    "Central America and Mexico": "MEX GTM BLZ HND SLV NIC CRI PAN",
    "South America": "ARG BOL BRA CHL COL ECU GUY PER PRY SUR URY VEN GUF FLK",
    "Caribbean": ("ABW AIA ANT ATG BES BHS BLM BRB CUB CUW CYM DMA DOM GLP GRD HTI JAM KNA LCA MAF MSR MTQ "
                  "PRI SXM TCA TTO VCT VGB VIR"),
    "Oceania": ("ASM AUS CCK COK CXR FJI FSM GUM KIR MHL MNP NCL NFK NIU NRU NZL PCN PLW PNG PYF SLB TKL "
                "TON TUV UMI VUT WLF WSM"),
}
REGION_OF: Dict[str, str] = {iso: reg for reg, s in _REGIONS.items() for iso in s.split()}
OTHER_REGION = "Other"


def region_of(iso3: str) -> str:
    return REGION_OF.get(str(iso3).upper(), OTHER_REGION)


def ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    i = y * 12 + (m - 1) + k
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def months_between(start: str, end: str) -> List[str]:
    out, ym = [], start
    while ym <= end:
        out.append(ym)
        ym = ym_add(ym, 1)
    return out


def _lower_bounds() -> List[float]:
    from pythia.buckets import get_bucket_specs

    return [float(s.lower or 0.0) for s in get_bucket_specs("FATALITIES")]


def bucket_of(value: float) -> int:
    lows = _lower_bounds()
    b = 0
    for i, lo in enumerate(lows):
        if float(value) >= lo:
            b = i
    return b


def escalation_threshold(median_count: float) -> Tuple[int, float]:
    """(b, the count a target month must reach to qualify)."""
    lows = _lower_bounds()
    b = bucket_of(median_count)
    target = b + ESCALATION_BUCKET_JUMP
    if target < len(lows):
        return b, lows[target]
    return b, ESCALATION_TOP_MULTIPLE * float(median_count)


@dataclass
class Series:
    """Complete-month ACLED deaths per country with coverage-aware gaps."""

    by_iso: Dict[str, Dict[str, float]]
    coverage_start: Dict[str, str]
    region_start: Dict[str, str]
    last_month: str

    def value(self, iso3: str, ym: str) -> Optional[float]:
        start = self.coverage_start.get(iso3)
        if start is None or ym < start or ym > self.last_month:
            return None
        return float(self.by_iso.get(iso3, {}).get(ym, 0.0))

    def values(self, iso3: str, months: Iterable[str]) -> Optional[List[float]]:
        out = []
        for ym in months:
            v = self.value(iso3, ym)
            if v is None:
                return None
            out.append(v)
        return out


#: Read the extended history (prompt 10 Part A) when a caller sets this, or
#: passes ``extended=True``. Off by default: no production reader changes.
EXTENDED_HISTORY = False


def set_history(extended: bool) -> None:
    """Make every later :func:`load_series` read (or not) the extended history."""
    global EXTENDED_HISTORY
    EXTENDED_HISTORY = bool(extended)


def extended_rows(con, before: Optional[str]) -> List[Tuple[str, str, float]]:
    """(iso3, ym, deaths) for months before ``before`` from the ACLED event
    features (all event types, the same quantity as ``acled_monthly_fatalities``;
    rows inside the region's coverage, zeros filled), marked
    ``extended_history``. Empty when the table or the marker is absent."""
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info('acled_country_month_features')").fetchall()}
    except Exception:  # noqa: BLE001
        return []
    if "deaths_total" not in cols:
        return []
    cond = "extended_history" if "extended_history" in cols else "TRUE"
    params: List[Any] = []
    extra = ""
    if before:
        extra = " AND ym < ?"
        params.append(before)
    try:
        return [(str(i).upper(), str(ym), float(v or 0.0)) for i, ym, v in con.execute(
            f"SELECT iso3, ym, deaths_total FROM acled_country_month_features WHERE {cond}{extra}",
            params).fetchall()]
    except Exception:  # noqa: BLE001
        return []


def load_series(con, extended: Optional[bool] = None) -> Series:
    """Every complete ACLED month, and where each country's coverage starts.

    With ``extended`` (default :data:`EXTENDED_HISTORY`) the months before
    ``acled_monthly_fatalities``' first month come from the event features'
    extended history, so a region's coverage starts where ACLED's did."""
    from pythia.tools.base_rate_spd import acled_complete_month_clause

    complete = acled_complete_month_clause(con)
    rows = con.execute(
        f"""SELECT upper(iso3), substr(CAST(month AS VARCHAR), 1, 7), SUM(fatalities)
            FROM acled_monthly_fatalities WHERE iso3 IS NOT NULL AND {complete}
            GROUP BY 1, 2"""
    ).fetchall()
    by_iso: Dict[str, Dict[str, float]] = {}
    for iso, ym, v in rows:
        by_iso.setdefault(str(iso), {})[str(ym)] = float(v or 0.0)
    if EXTENDED_HISTORY if extended is None else extended:
        first = min((ym for d in by_iso.values() for ym in d), default=None)
        for iso, ym, v in extended_rows(con, first):
            by_iso.setdefault(iso, {}).setdefault(ym, v)
    region_start: Dict[str, str] = {}
    for iso, d in by_iso.items():
        reg = region_of(iso)
        first = min(d)
        if reg not in region_start or first < region_start[reg]:
            region_start[reg] = first
    cov: Dict[str, str] = {}
    for iso, d in by_iso.items():
        reg = region_of(iso)
        # An unmapped country counts from its own first row.
        cov[iso] = min(d) if reg == OTHER_REGION else region_start[reg]
    last = max((ym for d in by_iso.values() for ym in d), default="0000-00")
    return Series(by_iso=by_iso, coverage_start=cov, region_start=region_start, last_month=last)


@dataclass
class Row:
    """One country and forecast month, classified."""

    iso3: str
    month: str                    # forecast month M
    region: str
    onset_at_risk: bool = False
    onset: bool = False
    onset_first: Optional[str] = None
    esc_at_risk: bool = False
    base_bucket: Optional[int] = None
    base_median: Optional[float] = None
    esc_threshold: Optional[float] = None
    escalation: bool = False
    escalation_first: Optional[str] = None
    spike: Optional[bool] = False
    spike_first: Optional[str] = None
    targets: List[float] = field(default_factory=list)
    level_value: Optional[float] = None       # the level month, M-1 (prompt 10 move targets)

    def at_risk(self, kind: str) -> bool:
        if kind == ONSET:
            return self.onset_at_risk
        if kind == ESCALATION:
            return self.esc_at_risk
        return self.onset_at_risk or self.esc_at_risk

    def event(self, kind: str) -> bool:
        if kind == ONSET:
            return self.onset
        if kind == ESCALATION:
            return self.escalation
        return self.onset or self.escalation

    def first(self, kind: str) -> Optional[str]:
        if kind == ONSET:
            return self.onset_first
        if kind == ESCALATION:
            return self.escalation_first
        if kind == SPIKE:
            return self.spike_first
        return self.onset_first if self.onset else self.escalation_first

    def episode(self, kind: str) -> Optional[Tuple[str, str, str]]:
        """(iso3, kind, first event month) or None."""
        if kind == COMBINED:
            k = ONSET if self.onset else ESCALATION if self.escalation else None
            return (self.iso3, k, self.first(k)) if k else None
        if kind == SPIKE:
            return (self.iso3, SPIKE, self.spike_first) if self.spike else None
        return (self.iso3, kind, self.first(kind)) if self.event(kind) else None


def classify(series: Series, iso3: str, month: str, *,
             quiet_below: float = ONSET_QUIET_BELOW, reach: float = ONSET_REACH) -> Optional[Row]:
    """The row for (country, forecast month M), or None when the three target
    months are not all known."""
    targets_m = [ym_add(month, h) for h in TARGET_HORIZONS]
    targets = series.values(iso3, targets_m)
    if targets is None:
        return None
    row = Row(iso3=iso3, month=month, region=region_of(iso3), targets=targets)
    level = ym_add(month, -1)
    row.level_value = series.value(iso3, level)
    quiet = series.values(iso3, [ym_add(level, -k) for k in range(ONSET_QUIET_MONTHS - 1, -1, -1)])
    if quiet is not None and all(v < quiet_below for v in quiet):
        row.onset_at_risk = True
        for ym, v in zip(targets_m, targets):
            if v >= reach:
                row.onset, row.onset_first = True, ym
                break
    base = series.values(iso3, [ym_add(level, -k) for k in range(ESCALATION_BASE_MONTHS - 1, -1, -1)])
    if base is not None:
        med = float(np.median(base))
        b, thr = escalation_threshold(med)
        row.base_bucket, row.base_median = b, med
        if b >= ESCALATION_MIN_BASE_BUCKET:
            row.esc_at_risk = True
            row.esc_threshold = thr
            q = [v >= thr for v in targets]
            for i in range(len(q) - ESCALATION_CONSECUTIVE + 1):
                if all(q[i:i + ESCALATION_CONSECUTIVE]):
                    row.escalation, row.escalation_first = True, targets_m[i]
                    break
            if not row.escalation and any(q):
                nxt = series.value(iso3, ym_add(month, TARGET_HORIZONS[-1] + 1))
                last_q = max(i for i, x in enumerate(q) if x)
                if last_q == len(q) - 1 and nxt is None:
                    row.spike = None          # undetermined
                elif last_q == len(q) - 1 and nxt >= thr:
                    row.spike = False         # an escalation running past the window
                else:
                    row.spike = True
                    row.spike_first = targets_m[q.index(True)]
    return row


def forecast_months(series: Series, first: Optional[str] = None) -> List[str]:
    """Forecast months whose three targets lie inside the series."""
    start = first or ym_add(min(series.region_start.values()), ONSET_QUIET_MONTHS)
    return months_between(start, ym_add(series.last_month, -TARGET_HORIZONS[-1]))


def build_rows(con=None, *, series: Optional[Series] = None, first: Optional[str] = None,
               quiet_below: float = ONSET_QUIET_BELOW, reach: float = ONSET_REACH) -> List[Row]:
    series = series or load_series(con)
    out: List[Row] = []
    for m in forecast_months(series, first):
        for iso in sorted(series.by_iso):
            r = classify(series, iso, m, quiet_below=quiet_below, reach=reach)
            if r is not None:
                out.append(r)
    return out


def episodes(rows: Iterable[Row], kind: str) -> Dict[Tuple[str, str, str], List[Row]]:
    """{episode: the forecast rows that see it}.

    Consecutive forecast months see the same escalation with first event
    months one apart (the 6-month base lags the escalation), so first event
    months of one country and kind no more than ``EPISODE_GAP_MONTHS`` after
    the previous one belong to the same episode, keyed by its earliest month."""
    firsts: Dict[Tuple[str, str], List[Tuple[str, Row]]] = {}
    for r in rows:
        ep = r.episode(kind)
        if ep and ep[2]:
            firsts.setdefault((ep[0], ep[1]), []).append((ep[2], r))
    out: Dict[Tuple[str, str, str], List[Row]] = {}
    for (iso, k), items in firsts.items():
        items.sort(key=lambda t: (t[0], t[1].month))
        key, last = None, None
        for first, r in items:
            if key is None or _gap(last, first) > EPISODE_GAP_MONTHS:
                key = (iso, k, first)
            out.setdefault(key, []).append(r)
            last = first
    return out


def _gap(a: str, b: str) -> int:
    return (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])


# ---------------------------------------------------------------------------
# Part B: counts
# ---------------------------------------------------------------------------

def counts_table(rows: Sequence[Row]) -> List[Dict[str, Any]]:
    """Per (year, region): country-months at risk for onset and escalation
    (by forecast month), and episodes by the year of the first event month."""
    tab: Dict[Tuple[str, str], Dict[str, int]] = {}

    def cell(y: str, reg: str) -> Dict[str, int]:
        return tab.setdefault((y, reg), {"onset_at_risk": 0, "escalation_at_risk": 0,
                                         "onsets": 0, "escalations": 0, "spikes": 0})

    for r in rows:
        c = cell(r.month[:4], r.region)
        c["onset_at_risk"] += int(r.onset_at_risk)
        c["escalation_at_risk"] += int(r.esc_at_risk)
    for kind, key in ((ONSET, "onsets"), (ESCALATION, "escalations"), (SPIKE, "spikes")):
        for (iso, _k, first), rs in episodes(rows, kind).items():
            cell(first[:4], rs[0].region)[key] += 1
    return [{"year": y, "region": reg, **c} for (y, reg), c in sorted(tab.items())]


def production_question_windows(con) -> Dict[str, List[str]]:
    """{iso3: [window start months]} of non-test ACE/FATALITIES questions."""
    try:
        rows = con.execute(
            "SELECT upper(iso3), substr(CAST(window_start_date AS VARCHAR), 1, 7) FROM questions "
            "WHERE upper(hazard_code) = 'ACE' AND upper(metric) = 'FATALITIES' "
            "AND NOT COALESCE(is_test, FALSE) AND window_start_date IS NOT NULL").fetchall()
    except Exception:  # noqa: BLE001
        return {}
    out: Dict[str, List[str]] = {}
    for iso, w in rows:
        out.setdefault(str(iso), []).append(str(w))
    return out


def asked(windows: Mapping[str, Sequence[str]], iso3: str, ym: str) -> bool:
    """Whether a production question's six-month window covered (iso3, ym)."""
    return any(w <= ym <= ym_add(w, 5) for w in windows.get(iso3, ()))


def fred_era(con, rows: Sequence[Row]) -> Dict[str, Any]:
    """Episodes since the first production window, split by whether the
    country had an ACE/FATALITIES question covering the first event month."""
    windows = production_question_windows(con)
    if not windows:
        return {"available": False, "reason": "no production ACE/FATALITIES question"}
    start = min(w for ws in windows.values() for w in ws)
    out: Dict[str, Any] = {"available": True, "era_start": start, "by_kind": {}}
    for kind in (ONSET, ESCALATION, SPIKE):
        eps = [ep for ep in episodes(rows, kind) if ep[2] >= start]
        yes = [ep for ep in eps if asked(windows, ep[0], ep[2])]
        out["by_kind"][kind] = {
            "episodes": len(eps), "asked": len(yes), "not_asked": len(eps) - len(yes),
            "asked_list": [f"{e[0]} {e[2]}" for e in sorted(yes)],
            "not_asked_list": [f"{e[0]} {e[2]}" for e in sorted(set(eps) - set(yes))],
        }
    return out


def summary(con, rows: Optional[Sequence[Row]] = None, series: Optional[Series] = None) -> Dict[str, Any]:
    series = series or load_series(con)
    rows = list(rows) if rows is not None else build_rows(series=series)
    totals = {k: len(episodes(rows, k)) for k in (ONSET, ESCALATION, SPIKE)}
    test = {k: sum(1 for ep in episodes(rows, k) if ep[2] >= TEST_START) for k in (ONSET, ESCALATION, SPIKE)}
    out: Dict[str, Any] = {
        "definition": {
            "onset_quiet_months": ONSET_QUIET_MONTHS, "onset_quiet_below": ONSET_QUIET_BELOW,
            "onset_reach": ONSET_REACH, "escalation_base_months": ESCALATION_BASE_MONTHS,
            "escalation_min_base_bucket": ESCALATION_MIN_BASE_BUCKET,
            "escalation_bucket_jump": ESCALATION_BUCKET_JUMP,
            "escalation_consecutive": ESCALATION_CONSECUTIVE,
            "escalation_top_multiple": ESCALATION_TOP_MULTIPLE, "target_horizons": list(TARGET_HORIZONS),
        },
        "series": {"last_month": series.last_month,
                   "region_first_month": dict(sorted(series.region_start.items()))},
        "forecast_months": [rows[0].month, rows[-1].month] if rows else None,
        "rows": len(rows),
        "at_risk": {"onset": sum(r.onset_at_risk for r in rows),
                    "escalation": sum(r.esc_at_risk for r in rows)},
        "episodes": totals, "episodes_test_period": test, "test_start": TEST_START,
        "reaches_min_test_events": {k: test[k] >= MIN_TEST_EVENTS for k in (ONSET, ESCALATION)},
        "table": counts_table(rows),
    }
    if min(test[ONSET], test[ESCALATION]) < MIN_TEST_EVENTS:
        variants = []
        for qb, rc in ONSET_VARIANTS:
            loose = build_rows(series=series, quiet_below=qb, reach=rc)
            eps = episodes(loose, ONSET)
            variants.append({"kind": ONSET, "quiet_below": qb, "reach": rc, "episodes": len(eps),
                             "episodes_test_period": sum(1 for ep in eps if ep[2] >= TEST_START),
                             "at_risk": sum(r.onset_at_risk for r in loose)})
        # Escalation, looser: one qualifying month is enough (escalations + spikes).
        any_q = {ep for k in (ESCALATION, SPIKE) for ep in episodes(rows, k)}
        variants.append({"kind": "escalation_or_spike", "episodes": len(any_q),
                         "episodes_test_period": sum(1 for ep in any_q if ep[2] >= TEST_START)})
        out["variants"] = variants
    if con is not None:
        out["fred_era"] = fred_era(con, rows)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    con = duckdb.connect(args.db, read_only=True)
    rep = summary(con)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "escalation_event_counts.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    with (out / "escalation_event_counts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rep["table"][0]) if rep["table"] else ["year"])
        w.writeheader()
        w.writerows(rep["table"])
    print(json.dumps({k: v for k, v in rep.items() if k != "table"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
