# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""When a GDACS alert month reaches Fred, and why it is late (prompt 12 Part A, Dec 2026).

Prompt 11 found GDACS drought alerts reaching ``facts_resolved`` weeks after
the month they describe. This module splits that delay into its two parts,
from what the database already holds.

How the GDACS connector writes a row. Every fetch (weekly, plus the monthly
Resolver Update) writes one row per (country, month) an episode overlaps,
with ``publication_date`` set to the episode's END date (``todate``), and
``publication_date`` is part of the row's key. So each fetch that sees a
longer episode writes new rows, and the rows keep their ``created_at``. For
an alert month (country, hazard, M) three dates follow:

* ``first_stored`` (C): the earliest ``created_at`` of a row saying Orange or
  Red for it;
* ``episode_end_at_first_sight`` (T): that row's episode end date;
* ``previous_fetch`` (P): the last GDACS fetch before C (fetch times are the
  distinct ``created_at`` batches of GDACS rows).

GDACS published the alert for that country and month at some time in
``(P, C]``: the previous fetch read the same API over the same window and did
not see it. Hence

* ingestion delay (GDACS had it, Fred had not yet fetched it) <= ``C - P``;
* source delay (from month end to GDACS publishing it) >= ``P - E`` and
  <= ``C - E``, where E is the month's last day;
* the month was first published inside an episode ending more than a month
  after it (``T - E > 31`` days) means GDACS placed the alert backward: the
  episode or the country was added after the month had ended.

Only months whose end falls after the first live fetch (the history before
was bulk-loaded on 2026-07-09) can be measured.

For flood and cyclone the PA machine's raw cache (``haz_raw_gdacs``) also
keeps GDACS's own ``datemodified`` (``published_at``) beside the event's
start and end, used as a cross-check where present.

``completeness_curve`` gives, for months observed long enough, the share of
the month's eventual alert months stored by d days after its end; ``days_to``
reads off the first day a share is reached. That is how long after a month
ends its alerts are complete in practice, and it is what the provisional
marker in the prompt and the outcome finality rule read.

Read only. CLI:
``python -m pythia.tools.gdacs_arrival --db PATH --out-dir DIR``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
from dataclasses import dataclass, asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

HAZARDS = ("DR", "FL", "TC")
#: The day the history before was bulk-loaded; months ending before the first
#: live fetch after it cannot be measured.
BULK_LOAD_END = datetime(2026, 7, 10)
#: A fetch is a batch of GDACS rows written within this many minutes.
FETCH_GAP_MINUTES = 30
BACKWARD_DAYS = 31
FORECAST_DAY = 13
#: Days observed after month end before a month counts in the completeness curve.
MIN_OBSERVED_DAYS = 90
COMPLETENESS_TARGETS = (0.90, 0.95, 0.99)


def _month_end(ym: str) -> date:
    y, m = int(ym[:4]), int(ym[5:7])
    nxt = date(y + (m == 12), (m % 12) + 1, 1)
    return nxt - timedelta(days=1)


def _forecast_day_after(ym: str) -> date:
    e = _month_end(ym)
    nxt = e + timedelta(days=1)
    return date(nxt.year, nxt.month, FORECAST_DAY)


def _as_date(v: Any) -> Optional[date]:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def fetch_times(con, hazards: Sequence[str] = HAZARDS) -> List[datetime]:
    """The GDACS fetches, one per batch of rows written together."""
    marks = ",".join(f"'{h}'" for h in hazards)
    rows = con.execute(
        f"""SELECT DISTINCT created_at FROM facts_resolved
            WHERE publisher ILIKE '%gdacs%' AND upper(hazard_code) IN ({marks})
              AND created_at IS NOT NULL ORDER BY 1"""
    ).fetchall()
    out: List[datetime] = []
    for (ts,) in rows:
        if not out or (ts - out[-1]).total_seconds() > FETCH_GAP_MINUTES * 60:
            out.append(ts)
    return out


@dataclass
class AlertArrival:
    hazard: str
    iso3: str
    ym: str
    alert_level: str
    first_stored: str
    episode_end_at_first_sight: Optional[str]
    previous_fetch: Optional[str]
    days_after_month_end: int
    ingestion_delay_max_days: Optional[float]
    source_delay_min_days: Optional[int]
    backward: bool
    known_by_forecast_day: bool


def alert_arrivals(con, hazard: str, *, first_month: str = "2026-07",
                   fetches: Optional[Sequence[datetime]] = None) -> List[AlertArrival]:
    """One record per alert month (Orange or Red) from ``first_month`` on."""
    hz = hazard.upper()
    fetches = list(fetches if fetches is not None else fetch_times(con))
    rows = con.execute(
        """
        WITH alert AS (
            SELECT upper(iso3) AS iso3, substr(CAST(ym AS VARCHAR), 1, 7) AS ym, created_at,
                   publication_date, upper(COALESCE(alertlevel, '')) AS lvl
            FROM facts_resolved
            WHERE publisher ILIKE '%gdacs%' AND upper(hazard_code) = ?
              AND lower(metric) = 'event_occurrence' AND COALESCE(value, 0) >= 1
              AND created_at IS NOT NULL
        )
        SELECT iso3, ym, arg_min(created_at, created_at), arg_min(publication_date, created_at),
               max(lvl)
        FROM alert WHERE ym >= ? GROUP BY 1, 2 ORDER BY 2, 1
        """,
        [hz, first_month],
    ).fetchall()
    out: List[AlertArrival] = []
    for iso3, ym, first, pub, lvl in rows:
        end = _month_end(ym)
        if datetime.combine(end, datetime.min.time()) < BULK_LOAD_END:
            continue
        prev = max((f for f in fetches if f < first - timedelta(minutes=FETCH_GAP_MINUTES)), default=None)
        t = _as_date(pub)
        out.append(AlertArrival(
            hazard=hz, iso3=iso3, ym=ym, alert_level=lvl or "",
            first_stored=first.isoformat(sep=" ", timespec="minutes"),
            episode_end_at_first_sight=t.isoformat() if t else None,
            previous_fetch=prev.isoformat(sep=" ", timespec="minutes") if prev else None,
            days_after_month_end=(first.date() - end).days,
            ingestion_delay_max_days=(round((first - prev).total_seconds() / 86400, 1) if prev else None),
            source_delay_min_days=((prev.date() - end).days if prev else None),
            backward=bool(t and (t - end).days > BACKWARD_DAYS),
            known_by_forecast_day=first.date() <= _forecast_day_after(ym),
        ))
    return out


def _q(vals: Sequence[float], p: float) -> Optional[float]:
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)


def summarise(arrivals: Sequence[AlertArrival], today: date) -> Dict[str, Any]:
    """Per month and overall: how late, how much of it is ours, how much GDACS's."""
    by_month: Dict[str, List[AlertArrival]] = {}
    for a in arrivals:
        by_month.setdefault(a.ym, []).append(a)
    months = []
    for ym, rows in sorted(by_month.items()):
        late = [r for r in rows if not r.known_by_forecast_day]
        months.append({
            "ym": ym, "alert_months": len(rows),
            "stored_after_forecast_day": len(late),
            "share_late": round(len(late) / len(rows), 3),
            "late_backward": sum(1 for r in late if r.backward),
            "late_ingestion_max_le_8d": sum(1 for r in late if (r.ingestion_delay_max_days or 99) <= 8),
            "observed_days": (today - _month_end(ym)).days,
        })
    late_all = [a for a in arrivals if not a.known_by_forecast_day]
    return {
        "alert_months": len(arrivals),
        "stored_after_forecast_day": len(late_all),
        "days_after_month_end": {"median": _q([a.days_after_month_end for a in arrivals], 0.5),
                                 "p75": _q([a.days_after_month_end for a in arrivals], 0.75),
                                 "p90": _q([a.days_after_month_end for a in arrivals], 0.9)},
        "late": {
            "n": len(late_all),
            "ingestion_delay_max_days": {"median": _q([a.ingestion_delay_max_days for a in late_all], 0.5),
                                         "p90": _q([a.ingestion_delay_max_days for a in late_all], 0.9),
                                         "max": _q([a.ingestion_delay_max_days for a in late_all], 1.0)},
            "source_delay_min_days": {"median": _q([a.source_delay_min_days for a in late_all], 0.5),
                                      "p90": _q([a.source_delay_min_days for a in late_all], 0.9)},
            "backward_share": (round(sum(a.backward for a in late_all) / len(late_all), 3) if late_all else None),
        },
        "by_month": months,
    }


def completeness_curve(arrivals: Sequence[AlertArrival], today: date,
                       max_days: int = 120) -> Dict[str, Any]:
    """Share of each month's alert months stored by d days after month end,
    over months observed at least MIN_OBSERVED_DAYS."""
    eligible = [a for a in arrivals if (today - _month_end(a.ym)).days >= MIN_OBSERVED_DAYS]
    if not eligible:
        return {"months": [], "curve": [], "days_to": {}}
    n = len(eligible)
    curve = []
    for d in range(-31, max_days + 1):
        curve.append((d, sum(1 for a in eligible if a.days_after_month_end <= d) / n))
    days_to = {}
    for tgt in COMPLETENESS_TARGETS:
        hit = next((d for d, s in curve if s >= tgt), None)
        days_to[f"{int(tgt * 100)}%"] = hit
    return {"months": sorted({a.ym for a in eligible}), "n": n,
            "share_by_forecast_day": round(sum(a.known_by_forecast_day for a in eligible) / n, 3),
            "curve": [(d, round(s, 3)) for d, s in curve if d in (0, 7, 13, 21, 30, 45, 60, 75, 90, 120)],
            "days_to": days_to}


def raw_cache_crosscheck(con, hazard: str) -> Dict[str, Any]:
    """Flood and cyclone only: from the machine's raw cache, the days between
    an event's end and GDACS's last-modified date, and between that date and
    Fred reading it. The cache keeps the newest revision, so this measures how
    long GDACS goes on revising an event, not first publication."""
    try:
        rows = con.execute(
            """SELECT json_extract_string(payload_json, '$.start_date'),
                      json_extract_string(payload_json, '$.end_date'),
                      json_extract_string(payload_json, '$.published_at'),
                      retrieved_at
               FROM haz_raw_gdacs WHERE hazard = ?""",
            [hazard.upper()],
        ).fetchall()
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    mod_after_end, read_after_mod = [], []
    for s, e, p, r in rows:
        e_d, p_d = _as_date(e), _as_date(p)
        if e_d and p_d:
            mod_after_end.append((p_d - e_d).days)
        if p_d and r is not None:
            read_after_mod.append((_as_date(r) - p_d).days)
    if not rows:
        return {"available": False, "reason": "no rows"}
    return {"available": True, "events": len(rows),
            "modified_days_after_end": {"median": _q(mod_after_end, 0.5), "p90": _q(mod_after_end, 0.9)},
            "read_days_after_modified": {"median": _q(read_after_mod, 0.5), "p90": _q(read_after_mod, 0.9)}}


def report(con, *, today: Optional[date] = None, first_month: str = "2026-07") -> Dict[str, Any]:
    today = today or date.today()
    fetches = fetch_times(con)
    gaps = [(b - a).total_seconds() / 86400 for a, b in zip(fetches, fetches[1:]) if a >= BULK_LOAD_END]
    out: Dict[str, Any] = {"today": today.isoformat(), "fetches": len(fetches),
                           "fetch_gap_days": {"median": _q(gaps, 0.5), "max": _q(gaps, 1.0)},
                           "hazards": {}}
    for hz in HAZARDS:
        arr = alert_arrivals(con, hz, first_month=first_month, fetches=fetches)
        d = summarise(arr, today)
        d["completeness"] = completeness_curve(arr, today)
        if hz in ("FL", "TC"):
            d["raw_cache"] = raw_cache_crosscheck(con, hz)
        out["hazards"][hz] = d
        out["hazards"][hz]["_rows"] = [asdict(a) for a in arr]
    return out


def render(rep: Mapping[str, Any]) -> str:
    lines = ["# When GDACS alert months reach Fred (prompt 12 Part A)", "",
             f"Read {rep['today']}; {rep['fetches']} GDACS fetches, median gap "
             f"{rep['fetch_gap_days']['median']} days, largest {rep['fetch_gap_days']['max']}.", "",
             "| hazard | alert months | stored after the 13th | median days after month end | "
             "late: ingestion delay at most (median, p90) | late: source delay at least (median) | "
             "late: placed backward |",
             "|---|---|---|---|---|---|---|"]
    for hz, d in rep["hazards"].items():
        lt = d["late"]
        lines.append(
            f"| {hz} | {d['alert_months']} | {d['stored_after_forecast_day']} | "
            f"{d['days_after_month_end']['median']} | {lt['ingestion_delay_max_days']['median']}, "
            f"{lt['ingestion_delay_max_days']['p90']} | {lt['source_delay_min_days']['median']} | "
            f"{lt['backward_share']} |")
    for hz, d in rep["hazards"].items():
        lines += ["", f"## {hz}", "", "| month | alert months | stored after the 13th | of which placed backward | "
                  "of which fetched within 8 days of GDACS | days observed |", "|---|---|---|---|---|---|"]
        for m in d["by_month"]:
            lines.append(f"| {m['ym']} | {m['alert_months']} | {m['stored_after_forecast_day']} "
                         f"({m['share_late']:.0%}) | {m['late_backward']} | {m['late_ingestion_max_le_8d']} | "
                         f"{m['observed_days']} |")
        c = d["completeness"]
        if c.get("months"):
            lines += ["", f"Completeness over months observed {MIN_OBSERVED_DAYS}+ days ({', '.join(c['months'])}, "
                      f"{c['n']} alert months): {c['share_by_forecast_day']:.0%} stored by the 13th of the next "
                      f"month; days after month end to reach " +
                      ", ".join(f"{k}: {v}" for k, v in c["days_to"].items()) + "."]
        if d.get("raw_cache", {}).get("available"):
            rc = d["raw_cache"]
            lines.append(f"Raw cache ({rc['events']} events): GDACS last modified a median "
                         f"{rc['modified_days_after_end']['median']} days after the event ended "
                         f"(p90 {rc['modified_days_after_end']['p90']}).")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--today", default=None)
    args = ap.parse_args(argv)
    import duckdb

    con = duckdb.connect(args.db[len("duckdb:///"):] if args.db.startswith("duckdb:///") else args.db,
                          read_only=True)
    today = date.fromisoformat(args.today) if args.today else None
    rep = report(con, today=today)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = {hz: rep["hazards"][hz].pop("_rows") for hz in rep["hazards"]}
    (out / "gdacs_arrival.json").write_text(json.dumps(rep, indent=2, default=str))
    (out / "gdacs_arrival_rows.json").write_text(json.dumps(rows, default=str))
    (out / "gdacs_arrival.md").write_text(render(rep))
    print(render(rep))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# Part B steps 4 and 5: outcomes that changed, and the November miss rescored
# ---------------------------------------------------------------------------

def outcome_as_of(con, hazard: str, iso3: str, ym: str, written_before: Optional[datetime] = None) -> int:
    """1 when an Orange/Red GDACS row for (country, hazard, month) existed
    (created before ``written_before`` when given), else 0."""
    sql = ("SELECT COUNT(*) FROM facts_resolved WHERE publisher ILIKE '%gdacs%' AND upper(hazard_code) = ? "
           "AND upper(iso3) = ? AND substr(CAST(ym AS VARCHAR), 1, 7) = ? AND lower(metric) = 'event_occurrence' "
           "AND COALESCE(value, 0) >= 1")
    args: List[Any] = [hazard.upper(), iso3.upper(), ym]
    if written_before is not None:
        sql += " AND created_at < ?"
        args.append(written_before)
    return 1 if con.execute(sql, args).fetchone()[0] else 0


def outcome_changes(con, *, scored_on: datetime, today: Optional[date] = None) -> Dict[str, Any]:
    """Every production EVENT_OCCURRENCE (question, horizon) with a stored
    resolution or a ``first`` vintage: the outcome as the database held it on
    ``scored_on`` (a scoring round), as stored now, and as the alerts now held
    say. A change is listed with the question it affects."""
    today = today or date.today()
    from pythia.tools.compute_resolutions import event_outcome_final

    rows = con.execute(
        """
        SELECT q.question_id, q.iso3, upper(q.hazard_code), r.horizon_m, r.observed_month, r.value,
               (SELECT v.value FROM resolution_vintages v WHERE v.question_id = r.question_id
                AND v.horizon_m = r.horizon_m AND v.vintage = 'first') AS first_value
        FROM resolutions r JOIN questions q USING (question_id)
        WHERE upper(q.metric) = 'EVENT_OCCURRENCE' AND NOT COALESCE(q.is_test, FALSE)
        """
    ).fetchall()
    out: Dict[str, Any] = {"scored_on": scored_on.isoformat(), "by_hazard": {}, "changed": []}
    for qid, iso3, hz, h, ym, stored, first in rows:
        ym = str(ym)[:7]
        then = outcome_as_of(con, hz, iso3, ym, scored_on)
        now = outcome_as_of(con, hz, iso3, ym)
        d = out["by_hazard"].setdefault(hz, {"n": 0, "changed_since_scoring": 0, "no_to_yes": 0,
                                             "not_final_now": 0, "stored_differs_from_now": 0})
        d["n"] += 1
        final = event_outcome_final(hz, ym, today)
        d["not_final_now"] += int(not final)
        if stored is not None and int(float(stored) >= 1) != now:
            d["stored_differs_from_now"] += 1
        if then != now:
            d["changed_since_scoring"] += 1
            d["no_to_yes"] += int(now == 1)
            out["changed"].append({"question_id": qid, "horizon_m": int(h), "iso3": iso3, "hazard": hz,
                                   "month": ym, "outcome_at_scoring": then, "outcome_now": now,
                                   "first_vintage": first, "final_now": final})
    return out


def rescore_drought_miss(con, *, scored_on: datetime, today: Optional[date] = None) -> Dict[str, Any]:
    """The November drought-event miss with outcomes as complete as they are
    now. The forecast probability is recovered from the stored Brier and the
    stored outcome (p = outcome - +/- sqrt(brier)); primary = BayesMC, else the
    mean, else track2_flash; climatology = ``__ext_climatology``. Reported on
    the outcomes as of the scoring round and as now, over all months and over
    months final today."""
    today = today or date.today()
    from pythia.tools.compute_resolutions import event_outcome_final

    rows = con.execute(
        """
        SELECT s.question_id, s.horizon_m, s.model_name, s.value, r.value, r.observed_month, q.iso3, q.track
        FROM scores s JOIN resolutions r USING (question_id, horizon_m) JOIN questions q USING (question_id)
        WHERE upper(q.hazard_code) = 'DR' AND upper(q.metric) = 'EVENT_OCCURRENCE' AND s.score_type = 'brier'
          AND NOT COALESCE(q.is_test, FALSE) AND NOT COALESCE(s.is_test, FALSE)
          AND s.model_name IN ('ensemble_bayesmc_v2', 'ensemble_mean_v2', 'track2_flash', '__ext_climatology')
        """
    ).fetchall()
    pref = {"ensemble_bayesmc_v2": 0, "ensemble_mean_v2": 1, "track2_flash": 2}
    prim: Dict[Tuple, Tuple[int, float]] = {}
    clim: Dict[Tuple, float] = {}
    meta: Dict[Tuple, Tuple[str, str, Any]] = {}
    for qid, h, model, b, y_stored, ym, iso3, track in rows:
        y = 1 if float(y_stored) >= 1 else 0
        p = (1.0 - math.sqrt(max(b, 0.0))) if y == 1 else math.sqrt(max(b, 0.0))
        k = (qid, int(h))
        meta[k] = (iso3, str(ym)[:7], track)
        if model == "__ext_climatology":
            clim[k] = p
        elif k not in prim or pref[model] < prim[k][0]:
            prim[k] = (pref[model], p)
    items = []
    for k, (_r, p) in prim.items():
        if k not in clim:
            continue
        iso3, ym, track = meta[k]
        then = outcome_as_of(con, "DR", iso3, ym, scored_on)
        now = outcome_as_of(con, "DR", iso3, ym)
        items.append({"k": k, "p": p, "c": clim[k], "then": then, "now": now, "track": track,
                      "final": event_outcome_final("DR", ym, today)})

    def summ(sel, ycol):
        if not sel:
            return {"n": 0}
        n = len(sel)
        bp = sum((x["p"] - x[ycol]) ** 2 for x in sel) / n
        bc = sum((x["c"] - x[ycol]) ** 2 for x in sel) / n
        low = [x for x in sel if x["p"] < 0.05]
        return {"n": n, "alert_rate": round(sum(x[ycol] for x in sel) / n, 3), "brier_primary": round(bp, 4),
                "brier_climatology": round(bc, 4), "skill_vs_climatology": round(1 - bp / bc, 3) if bc else None,
                "n_under_5pct": len(low),
                "alert_rate_under_5pct": round(sum(x[ycol] for x in low) / len(low), 3) if low else None}

    out: Dict[str, Any] = {"scored_on": scored_on.isoformat()}
    for label, sel in (("all", items), ("track1", [x for x in items if str(x["track"]) == "1"]),
                       ("track2", [x for x in items if str(x["track"]) == "2"])):
        out[label] = {"outcomes_at_scoring": summ(sel, "then"), "outcomes_now": summ(sel, "now"),
                      "final_months_now": summ([x for x in sel if x["final"]], "now")}
    return out


def miss_anatomy(con, *, scored_on: datetime, today: Optional[date] = None) -> Dict[str, Any]:
    """For each scored drought event (question, horizon) whose primary
    forecast was under 5% and which alerted: was the country in alert in the
    level month (the month before the forecast) as the database held it on
    the forecast date (the 13th), and as it holds it now? Splits the miss into
    "the alert was there to see", "it arrived after the forecast" and "a new
    onset"."""
    rows = con.execute(
        """
        SELECT s.question_id, s.horizon_m, s.model_name, s.value, r.value, q.iso3,
               CAST(q.window_start_date AS VARCHAR), q.track
        FROM scores s JOIN resolutions r USING (question_id, horizon_m) JOIN questions q USING (question_id)
        WHERE upper(q.hazard_code) = 'DR' AND upper(q.metric) = 'EVENT_OCCURRENCE' AND s.score_type = 'brier'
          AND NOT COALESCE(q.is_test, FALSE) AND NOT COALESCE(s.is_test, FALSE)
          AND s.model_name IN ('ensemble_bayesmc_v2', 'ensemble_mean_v2', 'track2_flash')
        """
    ).fetchall()
    pref = {"ensemble_bayesmc_v2": 0, "ensemble_mean_v2": 1, "track2_flash": 2}
    best: Dict[Tuple, Tuple] = {}
    for qid, h, model, b, y, iso3, ws, track in rows:
        k = (qid, int(h))
        if k not in best or pref[model] < best[k][0]:
            best[k] = (pref[model], b, y, iso3, ws, track)
    cls: Dict[str, int] = {}
    total = 0
    for (qid, h), (_r, b, y, iso3, ws, track) in best.items():
        y = 1 if float(y) >= 1 else 0
        p = (1.0 - math.sqrt(max(b, 0.0))) if y == 1 else math.sqrt(max(b, 0.0))
        if not (p < 0.05 and y == 1):
            continue
        total += 1
        w = date.fromisoformat(ws[:10])
        fmonth = date(w.year - (w.month == 1), (w.month - 2) % 12 + 1, 1)
        level = f"{(fmonth.year - (fmonth.month == 1)):04d}-{((fmonth.month - 2) % 12) + 1:02d}"
        fdate = datetime(fmonth.year, fmonth.month, FORECAST_DAY)
        asof = outcome_as_of(con, "DR", iso3, level, fdate)
        now = outcome_as_of(con, "DR", iso3, level)
        key = ("alert in the level month, visible on the forecast date" if asof else
               "alert in the level month, stored after the forecast" if now else
               "no alert in the level month (onset)")
        cls[key] = cls.get(key, 0) + 1
    return {"misses_under_5pct_that_alerted": total, "by_level_month_state": cls}
