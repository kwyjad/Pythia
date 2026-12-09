# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The early sources tested on a country set chosen without hindsight
(prompt 13 Part C).

Prompt 10b found that OCHA flash updates and IOM emergency tracking reports
caught 97% of 20 onsets at 15 alerts a month, against 61% for the reference
pool. That test fetched the ReliefWeb counts only for countries with 25 or more
ACLED deaths in some year of the record (``early_signals.conflict_countries``),
so every onset country was in the set by construction and countries that
never had fighting were not: the selection used the outcome.

Here the counts are read for every country ACLED can cover
(``early_signals.covered_countries``) and a row counts for a forecast month
only where its region's ACLED coverage had started (``escalation_events``). A
report counts on its ReliefWeb publication day and only windows ending before
the 13th of the forecast month are read, as in ``early_signals``.

Each source is scored two ways: as a change from the country's own past rate
(``log((count + 1) / (expected + 1))``, the ``early`` group's feature) and as a
raw presence flag (any report in the window). Every signal is scored with
prompt 7's machinery (:func:`escalation_signals.evaluate`): recall and
precision at 10, 15 and 20 alerts a month, Brier skill against the pool
recalibrated the same way, and lead time, for onset, major escalation, one-
bucket breaks and two-bucket rises. The biased figure (values kept only for
the old set's countries) is reported beside the clean one.

Many quiet countries never get a flash update, so the report gives, per source,
the share of covered months with any report, per country.

The clean test is judged only when at least :data:`MIN_FETCH_COVERAGE` of the
at-risk country-months have a reading (the backfill has reached them); below
that it says how far the fetch has got and calls nothing.

Read-only. CLI::

    python -m pythia.tools.early_signals_clean --db <duckdb> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

LOG = logging.getLogger(__name__)

#: Share of at-risk rows that must carry a reading before the clean test is judged.
MIN_FETCH_COVERAGE = 0.95
#: (source, window) pairs scored; the windows end before the 13th.
WINDOWS = (("rw_ocha_conflict", "level"), ("rw_ocha_conflict", "14d"), ("rw_ocha_conflict", "7d"),
           ("rw_ocha_flash", "14d"), ("rw_ocha_flash", "level"),
           ("rw_iom_ett", "level"), ("rw_iom_ett", "14d"))
KINDS = ("onset", "escalation", "break", "up2")
HEADLINE_K = 15


def _window(month: str, w: str) -> Tuple[date, date]:
    from pythia.tools import early_signals as es_

    f = date(int(month[:4]), int(month[5:7]), es_.FORECAST_DAY)
    if w == "level":
        lv = es_._ym_add(month, -1)
        return es_._first(lv), es_._last(lv)
    k = 14 if w == "14d" else 7
    return f - timedelta(days=k), f - timedelta(days=1)


def add_signals(frame: List[Dict[str, Any]], daily: Mapping[Tuple[str, str], Mapping[date, int]],
                spans: Mapping[Tuple[str, str], Sequence[Tuple[date, date]]]) -> List[str]:
    """Stamp ``clean:<source>_<window>`` (rate ratio) and ``clean:<source>_<window>_any``
    (presence) on each row whose windows the fetch log covers. Returns the
    signal names (pure apart from the frame)."""
    from pythia.tools import early_signals as es_

    names: List[str] = []
    for s, w in WINDOWS:
        rate, flag = f"clean:{s}_{w}", f"clean:{s}_{w}_any"
        names += [rate, flag]
        for d in frame:
            key = (s, d["iso3"])
            sp = spans.get(key) or []
            a, b = _window(d["month"], w)
            if not es_._covered(sp, a, b):
                continue
            dd = daily.get(key) or {}
            d[flag] = 1.0 if es_.window_count(dd, a, b) > 0 else 0.0
            v = es_.rate_ratio(dd, a, b, sp)
            if v is not None:
                d[rate] = v
    return names


def biased_copy(frame: Sequence[Mapping[str, Any]], names: Sequence[str], keep: Set[str]) -> List[Dict[str, Any]]:
    """The frame as prompt 10b saw it: a signal has a value only for the old
    set's countries (pure)."""
    out = []
    for d in frame:
        e = dict(d)
        if d["iso3"] not in keep:
            for n in names:
                e.pop(n, None)
        out.append(e)
    return out


def base_rates(frame: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Per source (level-month presence flag), the share of covered months
    with any report, per country: how many countries never have one, and the
    distribution of the share (pure)."""
    out: Dict[str, Any] = {}
    for s, w in WINDOWS:
        if w != "level":
            continue
        flag = f"clean:{s}_level_any"
        by: Dict[str, List[float]] = {}
        for d in frame:
            if flag in d:
                by.setdefault(d["iso3"], []).append(d[flag])
        shares = sorted(sum(v) / len(v) for v in by.values() if v)
        if not shares:
            out[s] = {"countries": 0}
            continue
        out[s] = {"countries": len(shares),
                  "countries_never": sum(1 for x in shares if x == 0),
                  "share_never": sum(1 for x in shares if x == 0) / len(shares),
                  "median_share_of_months": shares[len(shares) // 2],
                  "p90_share_of_months": shares[min(len(shares) - 1, int(0.9 * len(shares)))],
                  "months_with_any_overall": sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values())}
    return out


def fetch_coverage(frame: Sequence[Mapping[str, Any]], kind: str) -> Dict[str, Any]:
    """Share of at-risk rows (since the source's first reading) carrying a
    level-month reading of the OCHA source: how far the clean backfill has got."""
    from pythia.tools import escalation_signals as esg

    flag = "clean:rw_ocha_conflict_level_any"
    first = min((d["month"] for d in frame if flag in d), default=None)
    rows = [d for d in frame if esg.at_risk(d, kind) and first and d["month"] >= first]
    have = sum(1 for d in rows if flag in d)
    countries = {d["iso3"] for d in rows}
    have_c = {d["iso3"] for d in rows if flag in d}
    return {"first_month": first, "at_risk_rows": len(rows), "rows_with_reading": have,
            "share": (have / len(rows)) if rows else 0.0,
            "countries": len(countries), "countries_with_reading": len(have_c)}


def _slim(r: Mapping[str, Any]) -> Dict[str, Any]:
    keep = ("signal", "kind", "population", "months", "first_month", "last_month", "at_risk_rows",
            "event_rows", "episodes", f"sig_recall@{HEADLINE_K}", f"pool_recall@{HEADLINE_K}",
            "sig_recall@10", "sig_recall@20", "pool_recall@10", "pool_recall@20",
            f"sig_precision@{HEADLINE_K}", f"pool_precision@{HEADLINE_K}",
            f"recall@{HEADLINE_K}_minus_pool", "recall_lo90", "recall_hi90", "lead_months_mean", "verdict")
    out = {k: r.get(k) for k in keep}
    b = r.get("brier") or {}
    out["brier_skill_vs_pool"] = b.get("skill_vs_pool")
    out["brier_lo90"], out["brier_hi90"] = b.get("lo90"), b.get("hi90")
    a = r.get("added") or {}
    out["added_skill"], out["added_lo90"], out["added_hi90"] = a.get("skill"), a.get("lo90"), a.get("hi90")
    return out


def score(frame: Sequence[Mapping[str, Any]], names: Sequence[str]) -> List[Dict[str, Any]]:
    from pythia.tools import escalation_signals as esg

    out = []
    for kind in KINDS:
        for sig in names:
            out.append(_slim(esg.evaluate(frame, sig, kind, "all")))
    return out


def verdict(clean: Sequence[Mapping[str, Any]], coverage: Mapping[str, Any]) -> str:
    """One sentence: do these sources catch onsets the pool misses, on a set
    chosen without hindsight?"""
    if coverage.get("share", 0.0) < MIN_FETCH_COVERAGE:
        return (f"Not yet judged: the clean backfill has reached {coverage.get('share', 0):.0%} of at-risk "
                f"country-months ({coverage.get('countries_with_reading')} of {coverage.get('countries')} "
                f"countries); the test is judged from {MIN_FETCH_COVERAGE:.0%}.")
    ons = [r for r in clean if r["kind"] == "onset" and r.get("recall_lo90") is not None
           and (r.get("episodes") or 0) >= 10]
    if not ons:
        return "Cannot be judged: no source has ten onset episodes in the months it covers."
    best = max(ons, key=lambda r: r["recall_lo90"])
    if best["recall_lo90"] > 0:
        return (f"Yes: on a country set chosen without hindsight, {best['signal']} catches more onsets than the "
                f"pool at {HEADLINE_K} alerts a month ({best[f'recall@{HEADLINE_K}_minus_pool']:+.0%} recall, "
                f"90% [{best['recall_lo90']:+.0%}, {best['recall_hi90']:+.0%}], {best['episodes']} episodes).")
    top = max(ons, key=lambda r: r.get(f"recall@{HEADLINE_K}_minus_pool") or -9)
    return (f"No: on a country set chosen without hindsight no source catches more onsets than the pool with the "
            f"interval clear of zero (best {top['signal']}, {top[f'recall@{HEADLINE_K}_minus_pool']:+.0%} recall, "
            f"90% [{top['recall_lo90']:+.0%}, {top['recall_hi90']:+.0%}], {top['episodes']} episodes).")


def run(con, *, split: str = "long", extended: bool = True) -> Dict[str, Any]:
    from pythia.tools import base_rate_spd as brs
    from pythia.tools import early_signals as es_
    from pythia.tools import escalation_events as ee
    from pythia.tools import escalation_signals as esg

    esg.set_targets("moves")
    ee.set_history(extended)
    brs.set_extended_history(extended)
    esg.set_split(split)
    rows = ee.build_rows(con)
    frame = esg.build_frame(con, rows, progress=True, with_features=False)
    daily = es_.load_daily(con)
    spans = es_.read_spans(con)
    names = add_signals(frame, daily, spans)
    old = set(es_.conflict_countries(con))
    covered = set(es_.covered_countries(con))
    biased = biased_copy(frame, names, old)
    cov = fetch_coverage(frame, "onset")
    clean_res = score(frame, names)
    biased_res = score(biased, names)
    return {"split": split, "extended_history": extended, "rows": len(frame),
            "country_sets": {"old_conflict_set": len(old), "covered_set": len(covered)},
            "fetch_coverage": cov, "base_rates": base_rates(frame),
            "clean": clean_res, "biased": biased_res, "verdict": verdict(clean_res, cov)}


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def render(rep: Mapping[str, Any]) -> str:
    cov = rep["fetch_coverage"]
    lines = ["# Early sources on a country set chosen without hindsight", "",
             f"Split: {rep['split']}; extended history: {rep['extended_history']}; {rep['rows']} country-months.",
             f"Country sets: old (25+ ACLED deaths in some year) {rep['country_sets']['old_conflict_set']}; "
             f"clean (every country ACLED can cover) {rep['country_sets']['covered_set']}.",
             f"Fetch coverage of at-risk onset rows from {cov['first_month']}: {cov['rows_with_reading']} of "
             f"{cov['at_risk_rows']} ({cov['share']:.0%}), {cov['countries_with_reading']} of {cov['countries']} "
             "countries.", "", f"**Verdict.** {rep['verdict']}", "",
             "## Share of covered months with any report, per country (level month)", "",
             "| source | countries | never any | median share | 90th pct share | all months |",
             "|---|---|---|---|---|---|"]
    for s, b in rep["base_rates"].items():
        if not b.get("countries"):
            lines.append(f"| {s} | 0 | | | | |")
            continue
        lines.append(f"| {s} | {b['countries']} | {b['countries_never']} ({b['share_never']:.0%}) | "
                     f"{b['median_share_of_months']:.0%} | {b['p90_share_of_months']:.0%} | "
                     f"{b['months_with_any_overall']:.0%} |")
    by_b = {(r["kind"], r["signal"]): r for r in rep["biased"]}
    for kind in KINDS:
        lines += ["", f"## {kind}", "",
                  f"| signal | episodes (clean) | recall@{HEADLINE_K} clean | pool | minus pool [90%] | "
                  f"biased recall | biased pool | biased minus pool | Brier skill vs pool | lead (months) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rep["clean"]:
            if r["kind"] != kind:
                continue
            b = by_b.get((kind, r["signal"])) or {}
            d = r.get(f"recall@{HEADLINE_K}_minus_pool")
            ci = (f"{d:+.0%} [{r['recall_lo90']:+.0%}, {r['recall_hi90']:+.0%}]"
                  if d is not None and r.get("recall_lo90") is not None else "n/a")
            bd = b.get(f"recall@{HEADLINE_K}_minus_pool")
            bs = r.get("brier_skill_vs_pool")
            lines.append(f"| {r['signal']} | {r.get('episodes')} | {_pct(r.get(f'sig_recall@{HEADLINE_K}'))} | "
                         f"{_pct(r.get(f'pool_recall@{HEADLINE_K}'))} | {ci} | "
                         f"{_pct(b.get(f'sig_recall@{HEADLINE_K}'))} | {_pct(b.get(f'pool_recall@{HEADLINE_K}'))} | "
                         f"{'n/a' if bd is None else f'{bd:+.0%}'} | "
                         f"{'n/a' if bs is None else f'{bs:+.3f}'} | "
                         f"{'n/a' if r.get('lead_months_mean') is None else round(r['lead_months_mean'], 1)} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="long")
    ap.add_argument("--history", choices=("present", "extended"), default="extended")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    con = duckdb.connect(args.db.replace("duckdb:///", ""), read_only=True)
    try:
        rep = run(con, split=args.split, extended=args.history == "extended")
    finally:
        con.close()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "early_signals_clean.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    text = render(rep)
    (out / "early_signals_clean.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
