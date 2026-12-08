# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The drought event reference on what is known on the 13th (prompt 12 Part C, Dec 2026).

Prompt 11's ``__ext_dr_event_ref`` (version 1) leans on the alert state of
the LEVEL month (the month before the forecast). Part A
(``pythia/tools/gdacs_arrival.py``) found that GDACS publishes drought
alerts backward: of the July and August 2026 drought alert months, 57% were
stored by the 13th of the next month and 95% by day 107. So the level month's
state is often unknown on the forecast date, and a reference trained and
tested on today's database reads alerts no forecast could have seen.

Version 3 uses only features known on the 13th of the forecast month M:

* ``lc_state_*``: the alert state of the LAST COMPLETE month (the newest
  month that ended at least ``PROVISIONAL_DAYS`` = 107 days before the
  forecast date), as visible then;
* ``visible_level``: an alert for the level month already published by the
  13th, and ``visible_provisional``: alert months already visible among the
  provisional months (the ones after the last complete month);
* ``log_since_visible``: months since the last visible alert;
* ``alerts_last12``: visible alert months in the 12 months to the last
  complete month;
* the country's calendar-month frequency (smoothed toward its region) and its
  overall rate up to the last complete month, the ONI and its change, the
  horizon, and the visible state's decay across horizons.

**When an alert counts as visible.** An alert month first stored after the
July 2026 bulk load is visible from its own ``created_at``. One loaded in
the bulk load has no arrival date, so its arrival is APPROXIMATED: the
month's end plus a delay drawn from the measured distribution
(``DELAY_QUANTILES``, July and August 2026, 144 alert months), the draw fixed
per (country, month) by a hash so every run agrees. This is the "as-of rule
approximated by Part A's measured delays"; it assumes GDACS's 2026 backward
placement applied before, which the documentation does not say either way.

Training variants (Part C.3): all history, a two-year training half-life,
and a training window from 2023 only (GDACS alerts have rarely ended since
2023). Tests: (a) the long history under the approximated rule, test from
2025 (validation 2024, so the 2023-only variant has two years); (b) live, as
of each forecast date, on the months Fred's own arrival dates cover
(forecasts from August 2026).

Read only; never raises in ``backtest``.
"""

from __future__ import annotations

import hashlib
import logging
import math
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pythia.tools import event_reference as er

LOG = logging.getLogger(__name__)

VERSION = 3
#: Days after month end by which 95% of drought alert months had reached
#: Fred (gdacs_arrival, Dec 2026); mirrors forecaster.gdacs_history.
PROVISIONAL_DAYS = 107
BULK_LOAD_END = datetime(2026, 7, 10)
#: Days after month end at which a drought alert month first reached Fred,
#: quantiles 0, 5, ..., 100% of the July and August 2026 alert months (144).
#: Negative: stored while the month was still running.
DELAY_QUANTILES = (-22, -22, -22, -22, -22, -12, -12, -12, -12, -12, -8, 9, 23, 28, 34, 46, 59, 65, 76,
                   107, 107)
NAMES = (["lc_state_orange", "lc_state_red", "visible_level", "visible_provisional", "log_since_visible",
          "alerts_last12", "logit_season", "logit_overall", "oni", "oni_change"]
         + [f"visible_any_h{h}" for h in er.HORIZONS] + [f"h{h}" for h in er.HORIZONS[1:]])


def _month_end(ym: str) -> date:
    nxt = er.ym_add(ym, 1)
    return date(int(nxt[:4]), int(nxt[5:7]), 1) - timedelta(days=1)


def _approx_delay(iso3: str, ym: str) -> int:
    h = int(hashlib.sha1(f"{iso3}|{ym}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    pos = h * (len(DELAY_QUANTILES) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(DELAY_QUANTILES) - 1)
    return int(round(DELAY_QUANTILES[lo] + (DELAY_QUANTILES[hi] - DELAY_QUANTILES[lo]) * (pos - lo)))


def load_arrivals(con, written_before: Optional[datetime] = None) -> Dict[Tuple[str, str], date]:
    """``{(iso3, ym): date the alert month became visible}`` for every drought
    alert month: its own first ``created_at`` when stored after the bulk load,
    else the approximated arrival."""
    sql = ("SELECT upper(iso3), substr(CAST(ym AS VARCHAR), 1, 7), MIN(created_at) FROM facts_resolved "
           "WHERE upper(hazard_code) = 'DR' AND lower(metric) = 'event_occurrence' AND COALESCE(value, 0) >= 1 "
           "AND upper(COALESCE(alertlevel, '')) IN ('ORANGE', 'RED')")
    args: List[Any] = []
    if written_before is not None:
        sql += " AND (created_at IS NULL OR created_at < ?)"
        args.append(written_before)
    out: Dict[Tuple[str, str], date] = {}
    for iso3, ym, first in con.execute(sql + " GROUP BY 1, 2", args).fetchall():
        if first is not None and first >= BULK_LOAD_END:
            out[(iso3, ym)] = first.date()
        else:
            approx = _month_end(ym) + timedelta(days=_approx_delay(iso3, ym))
            # The day Fred stored it bounds the arrival from above.
            out[(iso3, ym)] = min(approx, first.date()) if first is not None else approx
    return out


def _last_complete(fdate: date) -> str:
    ym = f"{fdate.year:04d}-{fdate.month:02d}"
    cur = er.ym_add(ym, -1)
    while (fdate - _month_end(cur)).days < PROVISIONAL_DAYS:
        cur = er.ym_add(cur, -1)
    return cur


def build_rows(panel: "er.Panel", arrivals: Mapping[Tuple[str, str], date], *,
               first_month: Optional[str] = None, last_month: Optional[str] = None,
               outcome_end: Optional[str] = None, countries: Optional[Sequence[str]] = None,
               horizons: Sequence[int] = er.HORIZONS) -> List[Dict[str, Any]]:
    """Rows in ``event_reference.build_rows``' shape, with version 3's
    features; ``persistence`` is the last complete month's visible state."""
    first = first_month or er.ym_add(panel.start, 13)
    last = last_month or er.ym_add(panel.end, 1)
    out_end = outcome_end or panel.end
    seasons = er._SeasonTable(panel)
    rows: List[Dict[str, Any]] = []

    def vis(c: str, ym: str, fdate: date) -> int:
        rk = panel.rank(c, ym)
        if rk < 2:
            return 0
        a = arrivals.get((c, ym))
        return rk if (a is not None and a <= fdate) else 0

    for M in er.months_between(first, last):
        level = er.ym_add(M, -1)
        fdate = er.forecast_date_for(M)
        lc = _last_complete(fdate)
        if lc < panel.start:
            continue
        seasons.at(lc)
        oni, oni_chg = er._oni_at(panel, fdate)
        prov = [ym for ym in er.months_between(er.ym_add(lc, 1), level)]
        for c in (countries or panel.countries):
            c = c.upper()
            lc_rk = vis(c, lc, fdate)
            v_level = 1.0 if vis(c, level, fdate) >= 2 else 0.0
            v_prov = sum(1 for ym in prov if vis(c, ym, fdate) >= 2)
            since = er.NEVER_MONTHS
            for k in range(0, er.NEVER_MONTHS):
                ym = er.ym_add(level, -k)
                if ym < panel.start:
                    break
                if vis(c, ym, fdate) >= 2:
                    since = k
                    break
            last12 = sum(1 for k in range(12) if vis(c, er.ym_add(lc, -k), fdate) >= 2)
            any_vis = 1.0 if (lc_rk >= 2 or v_prov > 0) else 0.0
            for h in horizons:
                target = er.ym_add(M, h)
                season = seasons.freq(c, int(target[5:7]))
                f = {
                    "lc_state_orange": 1.0 if lc_rk == 2 else 0.0,
                    "lc_state_red": 1.0 if lc_rk == 3 else 0.0,
                    "visible_level": v_level,
                    "visible_provisional": v_prov / max(1, len(prov)),
                    "log_since_visible": math.log1p(since) / math.log1p(er.NEVER_MONTHS),
                    "alerts_last12": last12 / 12.0,
                    "logit_season": er._logit(season),
                    "logit_overall": er._logit(seasons.overall(c)),
                    "oni": oni, "oni_change": oni_chg,
                }
                for hh in er.HORIZONS:
                    f[f"visible_any_h{hh}"] = any_vis if hh == h else 0.0
                for hh in er.HORIZONS[1:]:
                    f[f"h{hh}"] = 1.0 if h == hh else 0.0
                outcome = None
                if target <= out_end:
                    outcome = 1 if panel.rank(c, target) >= 2 else 0
                rows.append({
                    "iso3": c, "month": M, "level": level, "h": h, "target": target, "forecast_date": fdate,
                    "x": [f[n] for n in NAMES], "y": outcome, "climatology": season,
                    "persistence": 1.0 if lc_rk >= 2 else 0.0, "group": seasons.groups.get(c, "Other"),
                })
    return rows


def _fit(rows, *, train_from: Optional[str], train_end: str, val_end: str, half_life: Optional[float]):
    """``event_reference.fit_model`` with version 3's names, an optional
    training window start and one fixed half-life."""
    saved = dict(er.HALF_LIFES_BY_VERSION)
    sel = [r for r in rows if train_from is None or r["target"] >= train_from or r["target"] > train_end]
    try:
        er.HALF_LIFES_BY_VERSION[("DR", VERSION)] = (half_life,)
        return er.fit_model(sel, hazard="DR", version=VERSION, train_end=train_end, val_end=val_end)
    finally:
        er.HALF_LIFES_BY_VERSION.clear()
        er.HALF_LIFES_BY_VERSION.update(saved)


VARIANTS = {
    "v3_all_history": {"train_from": None, "half_life": None},
    "v3_half_life_24": {"train_from": None, "half_life": 24.0},
    "v3_from_2023": {"train_from": "2023-01", "half_life": None},
}


def _v1_rows_as_of(panel, arrivals, **kw) -> List[Dict[str, Any]]:
    """Version 1's features with the level month's state read as visible:
    what the old reference would have said on the 13th."""
    rows = er.build_rows(panel, version=1, **kw)
    for r in rows:
        fdate = r["forecast_date"]
        rk = panel.rank(r["iso3"], r["level"])
        a = arrivals.get((r["iso3"], r["level"]))
        if rk >= 2 and not (a is not None and a <= fdate):
            names = er.feature_names("DR", 1)
            x = list(r["x"])
            for n in ("state_orange", "state_red") + tuple(f"state_any_h{h}" for h in er.HORIZONS):
                x[names.index(n)] = 0.0
            r["x"] = x
            r["persistence"] = 0.0
    return rows


def backtest(con, *, test_from: str = "2025-01", val_from: str = "2024-01",
             live_first: str = "2026-08") -> Dict[str, Any]:
    """Part C.4. Never raises."""
    try:
        panel = er.load_panel(con, "DR")
        if panel is None:
            return {"error": "no GDACS drought rows"}
        arrivals = panel.arrivals if panel.arrivals is not None else load_arrivals(con)
        train_end = er.ym_add(val_from, -1)
        val_end = er.ym_add(test_from, -1)
        rows = build_rows(panel, arrivals, last_month=er.ym_add(panel.end, -1))
        v1_asof = _v1_rows_as_of(panel, arrivals, last_month=er.ym_add(panel.end, -1))
        v1_today = er.build_rows(panel, version=1, last_month=er.ym_add(panel.end, -1))
        report: Dict[str, Any] = {"panel": {"start": panel.start, "end": panel.end, "countries": len(panel.countries)},
                                  "test_from": test_from, "validation": f"{val_from} to {val_end}",
                                  "delay_quantiles": list(DELAY_QUANTILES), "history": {}, "live": {}}
        models = {}
        for name, v in VARIANTS.items():
            models[name] = _fit(rows, train_from=v["train_from"], train_end=train_end, val_end=val_end,
                                half_life=v["half_life"])
        m_v1 = er.fit_model(v1_asof, hazard="DR", version=1, train_end=train_end, val_end=val_end)

        def _eval(sel_rows, sel_v1):
            probs = {"climatology": [min(max(r["climatology"], er.PROB_FLOOR), 1 - er.PROB_FLOOR) for r in sel_rows],
                     "persistence_last_complete": [r["persistence"] for r in sel_rows]}
            for name, m in models.items():
                if m is not None:
                    probs[name] = m.predict(sel_rows)
            if m_v1 is not None and len(sel_v1) == len(sel_rows):
                # Only the level month's state is read as visible; its other
                # features (run length, months since, last 12) read today's data.
                probs["v1_level_state_as_visible"] = m_v1.predict(sel_v1)
            return er.evaluate(sel_rows, probs)

        def _sel(rs, lo, hi=None):
            return [r for r in rs if r["y"] is not None and r["target"] >= lo and r["month"] >= lo
                    and (hi is None or r["month"] <= hi)]

        hist = _sel(rows, test_from, er.ym_add(live_first, -1))
        hist_v1 = _sel(v1_asof, test_from, er.ym_add(live_first, -1))
        report["history"] = _eval(hist, hist_v1)
        report["history"]["v1_with_today_level_state_brier"] = er._brier(
            m_v1.predict(_sel(v1_today, test_from, er.ym_add(live_first, -1))) if m_v1 else [],
            [r["y"] for r in _sel(v1_today, test_from, er.ym_add(live_first, -1))])
        live = _sel(rows, live_first)
        live_v1 = _sel(v1_asof, live_first)
        report["live"] = _eval(live, live_v1) if live else {"n": 0}
        report["live_months"] = sorted({r["month"] for r in live})
        report["models"] = {n: ({"lambda": m.lam, "half_life": m.half_life, "n_train": m.n_train,
                                 "coef": dict(zip(["intercept"] + list(NAMES), [round(c, 3) for c in m.coef]))}
                                if m else None) for n, m in models.items()}
        report["recent_continuation"] = _continuation_by_year(panel)
        return report
    except Exception as exc:  # noqa: BLE001
        LOG.exception("drought_known backtest failed")
        return {"error": f"{type(exc).__name__}: {exc}"}


#: The variant production uses (``event_reference.HALF_LIFES_BY_VERSION``).
PRODUCTION_VARIANT = "v3_half_life_24"


def _diff(rep: Mapping[str, Any]) -> Mapping[str, Any]:
    return ((((rep or {}).get("history") or {}).get("forecasts") or {}).get(PRODUCTION_VARIANT) or {}).get(
        "brier_minus_climatology") or {}


def not_worse(rep: Mapping[str, Any]) -> bool:
    """Switch rule, first half (prompt 12): the production variant is not
    worse than climatology on its history test period."""
    d = _diff(rep)
    return d.get("lo90") is not None and float(d["lo90"]) <= 0


def beats(rep: Mapping[str, Any]) -> bool:
    d = _diff(rep)
    return d.get("hi90") is not None and float(d["hi90"]) < 0


def _continuation_by_year(panel) -> Dict[str, Optional[float]]:
    """Share of alert months followed by an alert month, by year (C.3)."""
    out: Dict[str, Optional[float]] = {}
    for y in range(int(panel.start[:4]), int(panel.end[:4]) + 1):
        n = k = 0
        for c, ev in panel.events.items():
            for ym, rk in ev.items():
                if ym[:4] == str(y) and rk >= 2 and er.ym_add(ym, 1) <= panel.end:
                    n += 1
                    k += 1 if panel.rank(c, er.ym_add(ym, 1)) >= 2 else 0
        out[str(y)] = round(k / n, 3) if n else None
    return out


def render(rep: Mapping[str, Any]) -> str:
    lines = ["## Drought events on what is known on the 13th (prompt 12 Part C)", ""]
    if rep.get("error"):
        return "\n".join(lines + [f"Not built: {rep['error']}", ""])
    for part, title in (("history", f"History, test from {rep['test_from']}, arrival approximated by the measured "
                                     "delays"), ("live", "Live, as of each forecast date (Fred's own arrival dates), "
                                                         f"forecast months {', '.join(rep.get('live_months') or [])}")):
        ev = rep.get(part) or {}
        lines += [f"### {title}", ""]
        if not ev.get("forecasts"):
            lines += ["No rows.", ""]
            continue
        lines.append(f"{ev['n']} forecasts, {ev['alert_months']} alert months (rate {ev['base_rate']:.3f}).")
        lines += ["", "| forecast | Brier | minus climatology [90%] | skill | alert months under 10% |",
                  "|---|---|---|---|---|"]
        for name, d in ev["forecasts"].items():
            bmc = d.get("brier_minus_climatology") or {}
            sk = d.get("brier_skill")
            lines.append(f"| {name} | {d['brier']:.4f} | {er._diff_text(bmc)} | "
                         f"{'n/a' if sk is None else f'{sk:+.3f}'} | {d['alert_months_under_10pct']:.2f} |")
        lines += ["", "Reliability (mean forecast / observed, n):", "",
                  "| bin | " + " | ".join(ev["forecasts"]) + " |", "|---|" + "---|" * len(ev["forecasts"])]
        for i, (lo, hi) in enumerate(er.RELIABILITY_BINS):
            cells = []
            for name in ev["forecasts"]:
                b = ev["forecasts"][name]["reliability"][i]
                cells.append("-" if not b["n"] else f"{b['mean_forecast']:.2f}/{b['observed_rate']:.2f} ({b['n']})")
            lines.append(f"| {int(lo * 100)}-{int(min(hi, 1) * 100)}% | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("Share of drought alert months followed by another, by year: "
                 + ", ".join(f"{y} {v}" for y, v in (rep.get("recent_continuation") or {}).items() if v is not None))
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import json
    from pathlib import Path

    import duckdb

    ap = argparse.ArgumentParser(description="Drought event reference on what is known on the 13th")
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    con = duckdb.connect(args.db[len("duckdb:///"):] if args.db.startswith("duckdb:///") else args.db,
                          read_only=True)
    rep = backtest(con)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "drought_known.json").write_text(json.dumps(rep, indent=2, default=str))
    (out / "drought_known.md").write_text(render(rep))
    print(render(rep))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
