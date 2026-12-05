# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Follow-up of the escalation layer (Dec 2026, prompt 9 Part E).

``build_outcomes`` rewrites ``escalation_outcomes``: one row per country,
forecast month and event the screen scored whose three target months are now
known, with the outcome (``escalation_events``), the screen's probability,
the pool through the same pipeline, and each judge's probability. The
register's promotion rules read it (``experiment_followup`` measure
``paired_sql``), so they are evaluated every scoring round.

``round_section`` is what the scored bundle and ``monthly_report_inputs.json``
carry: the onsets and major escalations whose first event month is new this
round, what the screen ranked each country in the forecast month before the
event, whether it was on the watch list, and every episode of the last twelve
months the screen ranked outside its top ``MISS_RANK`` (20) or never scored.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from pythia.tools import escalation_events as ee

LOG = logging.getLogger(__name__)

MISS_RANK = 20
WATCH_SIZE = 10
LOOKBACK_MONTHS = 12

DDL = """CREATE TABLE IF NOT EXISTS escalation_outcomes (
    iso3 TEXT NOT NULL, month TEXT NOT NULL, event TEXT NOT NULL, outcome INTEGER,
    first_event_month TEXT, screen_probability DOUBLE, pool_calibrated DOUBLE, pool_probability DOUBLE,
    screen_rank INTEGER, screen_rank_any INTEGER, judge_probability DOUBLE, judge_second_probability DOUBLE,
    model_version TEXT, updated_at TIMESTAMP,
    PRIMARY KEY (iso3, month, event))"""


def _has(con, table: str) -> bool:
    try:
        return bool(con.execute("SELECT 1 FROM information_schema.tables WHERE table_name = ?", [table]).fetchone())
    except Exception:  # noqa: BLE001
        return False


def _screen_rows(con) -> List[Dict[str, Any]]:
    """The newest model version's row per (iso3, month, event)."""
    if not _has(con, "escalation_screen"):
        return []
    rows = con.execute(
        """SELECT iso3, month, event, probability, pool_calibrated, pool_probability, rank, rank_any, model_version
           FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY iso3, month, event ORDER BY created_at DESC) rn
                 FROM escalation_screen) WHERE rn = 1""").fetchall()
    cols = ("iso3", "month", "event", "probability", "pool_calibrated", "pool_probability", "rank",
            "rank_any", "model_version")
    return [dict(zip(cols, r)) for r in rows]


def _judges(con) -> Dict[tuple, Dict[str, Optional[float]]]:
    if not _has(con, "escalation_judgements"):
        return {}
    out: Dict[tuple, Dict[str, Optional[float]]] = {}
    for iso, m, ev, role, p in con.execute(
            "SELECT iso3, month, event, role, probability FROM escalation_judgements "
            "WHERE NOT COALESCE(is_test, FALSE)").fetchall():
        out.setdefault((iso, m, ev), {})[role] = p
    return out


def build_outcomes(con, series: Optional[ee.Series] = None) -> Dict[str, Any]:
    """Rewrite ``escalation_outcomes`` from the screen's stored rows. Never raises."""
    try:
        con.execute(DDL)
        rows = _screen_rows(con)
        if not rows:
            return {"rows": 0, "reason": "no escalation_screen rows"}
        series = series or ee.load_series(con)
        judges = _judges(con)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        con.execute("DELETE FROM escalation_outcomes")
        n = 0
        for r in rows:
            c = ee.classify(series, str(r["iso3"]), str(r["month"]))
            if c is None:
                continue
            out = int(c.event(r["event"]))
            j = judges.get((r["iso3"], r["month"], r["event"]), {})
            con.execute("INSERT INTO escalation_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        [r["iso3"], r["month"], r["event"], out, c.first(r["event"]) if out else None,
                         r["probability"], r["pool_calibrated"], r["pool_probability"], r["rank"], r["rank_any"],
                         j.get("escalation_judge"), j.get("escalation_judge_second"), r["model_version"], now])
            n += 1
        return {"rows": n}
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[escalation-followup] outcomes not built: %r", exc)
        return {"rows": 0, "error": repr(exc)}


def round_section(con, *, round_month: Optional[str] = None, series: Optional[ee.Series] = None,
                  watch_published: Optional[bool] = None) -> Dict[str, Any]:
    """Events this round and the screen's misses. ``round_month`` defaults to
    the newest complete ACLED month: an episode is "this round" when its first
    event month is that month."""
    try:
        series = series or ee.load_series(con)
    except Exception as exc:  # noqa: BLE001
        return {"stub": True, "reason": f"ACLED series unavailable: {exc!r}"}
    last = round_month or series.last_month
    first = ee.ym_add(last, -(LOOKBACK_MONTHS - 1))
    rows = ee.build_rows(series=series, first=ee.ym_add(first, -3))
    screen = {(r["iso3"], r["month"], r["event"]): r for r in _screen_rows(con)}
    if watch_published is None:
        try:
            from pythia import escalation_flags

            watch_published = escalation_flags.active("watch", con)
        except Exception:  # noqa: BLE001
            watch_published = False
    events: List[Dict[str, Any]] = []
    for kind in (ee.ONSET, ee.ESCALATION):
        for (iso, _k, fem) in sorted(ee.episodes(rows, kind)):
            if fem < first or fem > last:
                continue
            before = ee.ym_add(fem, -1)
            s = screen.get((iso, before, kind))
            ranks = [screen[(iso, ee.ym_add(fem, -h), kind)].get("rank") for h in (1, 2, 3)
                     if (iso, ee.ym_add(fem, -h), kind) in screen]
            best = min((x for x in ranks if x is not None), default=None)
            events.append({
                "iso3": iso, "event": kind, "first_event_month": fem, "this_round": fem == last,
                "screen_month_before": before,
                "screen_probability_before": None if s is None else s.get("probability"),
                "screen_rank_before": None if s is None else s.get("rank"),
                "screen_rank_any_before": None if s is None else s.get("rank_any"),
                "best_rank_in_three_months_before": best,
                "on_watch_list": bool(s is not None and (s.get("rank_any") or 10 ** 6) <= WATCH_SIZE),
                "watch_list_published": bool(watch_published),
                "missed": best is None or best > MISS_RANK,
                "miss_reason": ("no screen row (the screen scores from 2026-12)" if best is None
                                else f"ranked {best}, outside the top {MISS_RANK}" if best > MISS_RANK else None),
            })
    return {"round_month": last, "window": [first, last], "miss_rank": MISS_RANK, "watch_size": WATCH_SIZE,
            "events_this_round": [e for e in events if e["this_round"]],
            "events_last_12_months": events,
            "misses": [e for e in events if e["missed"]],
            "n_events": len(events), "n_missed": sum(1 for e in events if e["missed"])}


def write_bundle_files(con, out_dir) -> Dict[str, Any]:
    """``escalation/round.json``, ``escalation/events.csv`` and
    ``escalation/misses.csv`` into a bundle staging directory. Reads only;
    ``escalation_outcomes`` is rebuilt by the calibration workflow's own step
    (``python -m pythia.tools.escalation_followup outcomes``)."""
    import csv
    from pathlib import Path

    sec = round_section(con)
    d = Path(out_dir) / "escalation"
    d.mkdir(parents=True, exist_ok=True)
    (d / "round.json").write_text(json.dumps(sec, indent=1, default=str), encoding="utf-8")
    cols = ["iso3", "event", "first_event_month", "this_round", "screen_month_before",
            "screen_probability_before", "screen_rank_before", "screen_rank_any_before",
            "best_rank_in_three_months_before", "on_watch_list", "watch_list_published", "missed", "miss_reason"]
    for name, key in (("events.csv", "events_last_12_months"), ("misses.csv", "misses")):
        with (d / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for e in sec.get(key) or []:
                w.writerow({k: e.get(k) for k in cols})
    return sec


# ---------------------------------------------------------------------------
# The Interpreter's escalation watch list (Part D4)
# ---------------------------------------------------------------------------

def _hit_rate(backtest: Mapping[str, Any], kind: str, p: float) -> Optional[Dict[str, Any]]:
    """How often, on the backtest's test period, rows the screen scored at
    about this level were followed by the event (the reliability bin holding
    ``p``)."""
    bins = (((backtest.get("events") or {}).get(kind) or {}).get("test") or {}).get("reliability") or []
    for b in bins:
        lo, hi = (float(x) for x in str(b.get("bin")).split("-"))
        if lo <= p < hi or (hi >= 1 and p >= lo):
            return {"bin": b.get("bin"), "n": b.get("n"), "observed": b.get("observed")}
    return None


def watch_list(con, *, size: int = WATCH_SIZE, month: Optional[str] = None,
               require_active: bool = True) -> Dict[str, Any]:
    """The countries with the highest screen probability this month, each with
    its probability, the main reasons, how often alerts at that level were
    followed by the event on test data, and, where the judge ran, its reading
    labelled as a model's. ``active`` is False (and ``entries`` empty) unless
    ``PYTHIA_ESCALATION_WATCH`` is on and the newest screen model passed."""
    from pythia import escalation_flags
    from pythia.tools import escalation_screen as sc
    from pythia.tools import escalation_signals as es

    if require_active and not escalation_flags.active("watch", con):
        return {"active": False, "entries": [],
                "reason": ("flag off" if escalation_flags.flag("watch") != "on"
                           else "the newest screen model did not pass its backtest")}
    rows = sc.latest(con, month)
    if not rows:
        return {"active": True, "entries": [], "reason": "no screen scores"}
    try:
        bt = json.loads((con.execute("SELECT backtest_json FROM escalation_screen_models WHERE model_version = ?",
                                     [rows[0]["model_version"]]).fetchone() or ["{}"])[0] or "{}")
    except Exception:  # noqa: BLE001
        bt = {}
    judges = _judges(con)
    entries = []
    for r in sorted(rows, key=lambda r: -float(r["probability"]))[:size]:
        j = judges.get((r["iso3"], r["month"], r["event"]), {})
        entries.append({
            "iso3": r["iso3"], "event": r["event"], "month": r["month"],
            "targets": [ee.ym_add(r["month"], h) for h in ee.TARGET_HORIZONS],
            "probability": float(r["probability"]),
            "reasons": [("the reference pool's own probability" if t.get("feature") == "pool"
                         else es.label_of(str(t.get("feature")))) for t in (r.get("top_features") or [])],
            "hit_rate_at_level": _hit_rate(bt, r["event"], float(r["probability"])),
            "model_reading": ({"label": "a language model's reading, not the screen's",
                               "probabilities": {k: v for k, v in j.items() if v is not None}}
                              if any(v is not None for v in j.values()) else None),
        })
    return {"active": True, "month": rows[0]["month"], "model_version": rows[0]["model_version"],
            "entries": entries}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Rebuild escalation_outcomes and print the round section.")
    ap.add_argument("command", choices=("outcomes",))
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    try:
        import duckdb

        con = duckdb.connect(args.db)
        rep = {"outcomes": build_outcomes(con), "round": round_section(con)}
    except Exception as exc:  # noqa: BLE001
        rep = {"error": repr(exc)}
        print(f"::warning title=Escalation follow-up::{exc!r}")
    text = json.dumps(rep, indent=1, default=str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
