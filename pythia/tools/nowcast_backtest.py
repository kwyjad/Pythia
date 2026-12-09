# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""A backtest of the ACLED nowcast at the 13th, and a second version that can
use early signals (Dec 2026, prompt 10 Part C).

**What is backtested.** On the 13th of month M the forecaster holds M-1 as its
level and ACLED holds part of M. The event features store, per country and
month, the deaths in events dated on or before day 12 (``deaths_to_day12``,
``resolver.ingestion.acled_features``). From those, for every country-month:

* ``persistence``: the level month's count, M-1, as the whole of M;
* ``v1``: the live nowcast's method (:func:`pythia.tools.acled_nowcast.predictive_counts`):
  the day-12 count plus a negative binomial for the rest of the month at the
  level month's rate, with the dispersion from the country's last 12 months;
* ``v2``: a regression of log1p(final) on log1p(day-12 count scaled to the
  month), log1p(level), log1p(the mean of the last three months) and any early
  signal present (:data:`EXTRA_PREDICTORS`, from Part B), fitted on the train
  months and simulated with its residual spread.

Each is scored on the months after ``TRAIN_END`` against the month's final
count (``deaths_total`` in the event features, all event types, the quantity
``acled_monthly_fatalities`` holds): absolute error in log1p of the median,
RPS of the bucket vector, probability on the final bucket, split by whether the
final count stayed in the level month's bucket.

**Optimism.** ACLED revises and keeps no vintages, so the day-12 count here is
today's count of events dated by the 12th; on the 13th itself fewer had been
reported. ``v1`` is scored with reporting completeness 1.0 (what this data
holds) and at the live assumption (0.85) beside it. Where partial-month
snapshots now meet complete months
(:func:`acled_nowcast.measured_reporting_completeness`), the measured share and
its count are reported; until 30 such country-months exist the size of the
optimism is not known and the report says so.

**The choice (prompt 13).** The method (v1 or v2) with the lower test RPS on
ALL months, provided it is not worse than the other on break months with the
paired 90% interval (country resamples) clear of zero. If it is, both are
reported and the all-months choice is kept only if its break loss is smaller
than its all-months gain, both counted over the whole test set (the break loss
weighted by the break months' share, i.e. its part of the all-months mean, so
the two are on one scale); otherwise the other method is chosen. Per
country-month the break loss is usually the larger number, since breaks are
the hard months; that reading is reported beside it. Until prompt 13 the rule chose on break months
alone, which picked v2: four times worse than v1 on the stays, four fifths of
months, and worse on all months. The choice is written to
``acled_nowcast_fit`` with v2's coefficients;
:func:`pythia.tools.acled_nowcast.build` uses it for the live nowcast behind
``__ext_nowcast_pool``.

Read-only apart from ``acled_nowcast_fit`` (``--write-fit``). CLI:
``python -m pythia.tools.nowcast_backtest --db <duckdb> --out-dir <dir> [--write-fit]``.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

TRAIN_END = "2022-12"          # fit on months up to here, test after
NOWCAST_DAY = 12
LIVE_COMPLETENESS = 0.85
RIDGE = 1.0
SIMS = 2000
SEED = 20261207
MIN_BREAKS_TO_CHOOSE = 30
FIT_TABLE = "acled_nowcast_fit"
METHODS = ("persistence", "v1", "v1_live_completeness", "v2")

#: (name, loader) for early signals Part B adds. A loader returns
#: ``{(iso3, ym): value}`` for the forecast month ym, known by its 13th; a
#: missing table returns {} and the predictor is left out.
EXTRA_PREDICTORS: List[Tuple[str, Callable[[Any], Dict[Tuple[str, str], float]]]] = []


def register_predictor(name: str, loader: Callable[[Any], Dict[Tuple[str, str], float]]) -> None:
    if all(n != name for n, _ in EXTRA_PREDICTORS):
        EXTRA_PREDICTORS.append((name, loader))


def _ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    t = y * 12 + m - 1 + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def _days(ym: str) -> int:
    return calendar.monthrange(int(ym[:4]), int(ym[5:7]))[1]


def _bucket(v: float) -> Optional[int]:
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    return _bucket_index_for_value(float(max(v, 0.0)), "FATALITIES")


def _rps(p: Sequence[float], j: int) -> float:
    from pythia.tools.conflict_scorecard import rps

    return rps(p, j)


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
                                [name]).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_rows(con) -> List[Dict[str, Any]]:
    """One row per country-month with a day-12 count, a final count and a
    level month, plus the last 12 complete months for dispersion."""
    if not _table_exists(con, "acled_country_month_features"):
        return []
    cols = {r[1] for r in con.execute("PRAGMA table_info('acled_country_month_features')").fetchall()}
    if "deaths_to_day12" not in cols:
        return []
    data: Dict[str, Dict[str, Tuple[float, Optional[float]]]] = {}
    for iso, ym, tot, d12 in con.execute(
        "SELECT upper(iso3), ym, deaths_total, deaths_to_day12 FROM acled_country_month_features"
    ).fetchall():
        data.setdefault(str(iso), {})[str(ym)] = (float(tot or 0.0), None if d12 is None else float(d12))
    out: List[Dict[str, Any]] = []
    for iso, months in data.items():
        for ym, (final, d12) in months.items():
            if d12 is None:
                continue
            lvl = months.get(_ym_add(ym, -1))
            if lvl is None:
                continue
            hist = [months[m][0] for m in (_ym_add(ym, -k) for k in range(1, 13)) if m in months]
            last3 = [months[m][0] for m in (_ym_add(ym, -k) for k in range(1, 4)) if m in months]
            out.append({"iso3": iso, "ym": ym, "final": final, "partial": d12, "level": lvl[0],
                        "hist": hist, "mean3": sum(last3) / len(last3) if last3 else lvl[0]})
    out.sort(key=lambda r: (r["ym"], r["iso3"]))
    return out


def extra_features(con) -> Dict[str, Dict[Tuple[str, str], float]]:
    out: Dict[str, Dict[Tuple[str, str], float]] = {}
    for name, loader in EXTRA_PREDICTORS:
        try:
            vals = loader(con)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("nowcast_backtest: predictor %s unavailable (%s)", name, exc)
            vals = {}
        if vals:
            out[name] = vals
    return out


# ---------------------------------------------------------------------------
# methods
# ---------------------------------------------------------------------------
def v1_counts(row: Mapping[str, Any], completeness: float, seed: int) -> List[float]:
    from pythia.tools.acled_nowcast import nb_size_from_history, predictive_counts

    share = NOWCAST_DAY / _days(row["ym"])
    return predictive_counts(row["partial"], share, completeness, row["level"],
                             nb_size_from_history(row["hist"]), n=SIMS, seed=seed)


def design(row: Mapping[str, Any], extras: Mapping[str, Mapping[Tuple[str, str], float]],
           names: Sequence[str]) -> List[float]:
    share = row.get("share") or NOWCAST_DAY / _days(row["ym"])
    x = [1.0, math.log1p(row["partial"] / max(share, 0.05)), math.log1p(row["level"]), math.log1p(row["mean3"])]
    for n in names:
        x.append(float(extras[n].get((row["iso3"], row["ym"]), 0.0)))
    return x


def fit_v2(train: Sequence[Mapping[str, Any]], extras, names) -> Optional[Dict[str, Any]]:
    import numpy as np

    if len(train) < 50:
        return None
    X = np.array([design(r, extras, names) for r in train])
    y = np.array([math.log1p(r["final"]) for r in train])
    mu, sd = X[:, 1:].mean(axis=0), X[:, 1:].std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X[:, 1:] - mu) / sd])
    reg = RIDGE * np.eye(Z.shape[1])
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Z.T @ Z + reg, Z.T @ y)
    resid = y - Z @ beta
    return {"beta": beta.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "names": list(names),
            "resid_sd": float(resid.std(ddof=Z.shape[1])), "n_train": len(train)}


def v2_counts(row: Mapping[str, Any], fit: Mapping[str, Any], extras, seed: int) -> List[float]:
    import numpy as np

    x = np.array(design(row, extras, fit["names"]))
    z = np.concatenate([[1.0], (x[1:] - np.array(fit["mu"])) / np.array(fit["sd"])])
    m = float(z @ np.array(fit["beta"]))
    rng = np.random.default_rng(seed)
    sims = np.expm1(m + fit["resid_sd"] * rng.standard_normal(SIMS))
    return [max(float(row["partial"]), float(v)) for v in sims]


def persistence_probs(level: float) -> List[float]:
    from pythia.buckets import n_buckets_for
    from pythia.tools.score_baselines import PERSISTENCE_SMOOTHING

    k = n_buckets_for("FATALITIES")
    j = _bucket(level)
    return [(1 - PERSISTENCE_SMOOTHING) + PERSISTENCE_SMOOTHING / k if i == j else PERSISTENCE_SMOOTHING / k
            for i in range(k)]


def _probs(counts: Sequence[float]) -> List[float]:
    from pythia.tools.acled_nowcast import counts_to_bucket_probs

    return counts_to_bucket_probs(counts, 0.005)


# ---------------------------------------------------------------------------
# backtest
# ---------------------------------------------------------------------------
def backtest(con, rows: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    rows = rows if rows is not None else load_rows(con)
    extras = extra_features(con)
    names = sorted(extras)
    train = [r for r in rows if r["ym"] <= TRAIN_END]
    test = [r for r in rows if r["ym"] > TRAIN_END]
    fit = fit_v2(train, extras, names)
    fit0 = fit_v2(train, {}, []) if names else fit
    scored: Dict[str, List[Dict[str, Any]]] = {m: [] for m in METHODS}
    if names:
        scored["v2_no_early_signals"] = []
    for i, r in enumerate(test):
        jb = _bucket(r["final"])
        lb = _bucket(r["level"])
        cls = "stay" if jb == lb else "break"
        seed = SEED + i
        vecs: Dict[str, Tuple[List[float], float]] = {}
        vecs["persistence"] = (persistence_probs(r["level"]), r["level"])
        c1 = v1_counts(r, 1.0, seed)
        vecs["v1"] = (_probs(c1), sorted(c1)[len(c1) // 2])
        c1l = v1_counts(r, LIVE_COMPLETENESS, seed)
        vecs["v1_live_completeness"] = (_probs(c1l), sorted(c1l)[len(c1l) // 2])
        if fit:
            c2 = v2_counts(r, fit, extras, seed)
            vecs["v2"] = (_probs(c2), sorted(c2)[len(c2) // 2])
        if names and fit0:
            c0 = v2_counts(r, fit0, {}, seed)
            vecs["v2_no_early_signals"] = (_probs(c0), sorted(c0)[len(c0) // 2])
        for m, (p, med) in vecs.items():
            scored.setdefault(m, []).append({
                "iso3": r["iso3"], "ym": r["ym"], "class": cls,
                "rps": _rps(p, jb), "p_final": p[jb],
                "abs_log_err": abs(math.log1p(max(med, 0.0)) - math.log1p(r["final"])),
            })
    summary = []
    for m, recs in scored.items():
        for cls in ("all", "stay", "break"):
            sub = [x for x in recs if cls == "all" or x["class"] == cls]
            if not sub:
                continue
            summary.append({
                "method": m, "class": cls, "n": len(sub),
                "n_countries": len({x["iso3"] for x in sub}),
                "mean_rps": sum(x["rps"] for x in sub) / len(sub),
                "mean_p_final": sum(x["p_final"] for x in sub) / len(sub),
                "mean_abs_log_err": sum(x["abs_log_err"] for x in sub) / len(sub),
            })
    choice = choose(summary, scored)
    try:
        from pythia.tools.acled_nowcast import measured_reporting_completeness

        measured, n_meas = measured_reporting_completeness(con)
    except Exception:  # noqa: BLE001
        measured, n_meas = None, 0
    return {
        "train_end": TRAIN_END, "n_train": len(train), "n_test": len(test),
        "test_months": [test[0]["ym"], test[-1]["ym"]] if test else None,
        "early_signals": names, "fit": fit, "summary": summary, "choice": choice,
        "optimism": {"measured_reporting_completeness": measured, "measured_cases": n_meas,
                     "note": ("today's count of events dated by the 12th; on the 13th fewer had been "
                              "reported" + (f"; snapshots measure completeness {measured:.2f} "
                                            f"over {n_meas} country-months" if measured is not None
                                            else f"; {n_meas} snapshot country-months, too few to "
                                                 "measure the gap"))},
    }


def _paired_break_diff(scored: Mapping[str, Sequence[Mapping[str, Any]]], a: str, b: str,
                       n_boot: int = 2000) -> Optional[Dict[str, Any]]:
    """Method ``a`` minus ``b`` in RPS on break months, paired on (iso3, ym),
    with a 90% interval from country resamples."""
    import random

    ra = {(x["iso3"], x["ym"]): x["rps"] for x in scored.get(a) or [] if x["class"] == "break"}
    rb = {(x["iso3"], x["ym"]): x["rps"] for x in scored.get(b) or [] if x["class"] == "break"}
    by: Dict[str, List[float]] = {}
    for k in ra.keys() & rb.keys():
        by.setdefault(k[0], []).append(ra[k] - rb[k])
    if not by:
        return None
    n = sum(len(v) for v in by.values())
    mean = sum(sum(v) for v in by.values()) / n
    rng = random.Random(SEED)
    keys = sorted(by)
    boots = []
    for _ in range(n_boot):
        pick = [by[rng.choice(keys)] for _ in keys]
        tot = sum(len(v) for v in pick)
        boots.append(sum(sum(v) for v in pick) / tot)
    boots.sort()
    return {"mean": mean, "lo90": boots[int(0.05 * n_boot)], "hi90": boots[int(0.95 * n_boot) - 1],
            "n": n, "n_countries": len(keys)}


def choose(summary: Sequence[Mapping[str, Any]],
           scored: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None) -> Dict[str, Any]:
    """v1 or v2 (prompt 13): the lower test RPS on all months, unless that
    method is worse on break months with the paired interval clear of zero
    AND its mean break loss exceeds its mean all-months gain."""
    by = {(s["method"], s["class"]): s for s in summary}
    cands = [(by[(m, "all")]["mean_rps"], m) for m in ("v1", "v2") if (m, "all") in by]
    if not cands:
        return {"method": "v1", "basis": "no test months"}
    best = min(cands)[1]
    rps = {m: {c: (by.get((m, c)) or {}).get("mean_rps") for c in ("all", "stay", "break")} for _, m in cands}
    if len(cands) < 2:
        return {"method": best, "basis": "only method with test months", "rps": rps}
    other = "v1" if best == "v2" else "v2"
    gain = rps[other]["all"] - rps[best]["all"]
    brk = _paired_break_diff(scored or {}, best, other) if scored else None
    if brk is None and rps[best]["break"] is not None and rps[other]["break"] is not None:
        brk = {"mean": rps[best]["break"] - rps[other]["break"], "lo90": None, "hi90": None,
               "n": (by.get((best, "break")) or {}).get("n")}
    out = {"rps": rps, "all_months_gain": gain, "break_diff": brk, "all_months_choice": best}
    worse_on_breaks = bool(brk and brk.get("lo90") is not None and brk["lo90"] > 0)
    if not worse_on_breaks:
        why = (f"lower test RPS on all months ({rps[best]['all']:.4f} against {rps[other]['all']:.4f}) and "
               "not worse on break months at 90%")
        if brk and brk.get("lo90") is not None:
            why += f" ({brk['mean']:+.4f} [{brk['lo90']:+.4f}, {brk['hi90']:+.4f}], n={brk['n']})"
        return {**out, "method": best, "basis": why}
    loss = brk["mean"]
    n_all = (by.get((best, "all")) or {}).get("n") or 0
    share = (brk.get("n") or 0) / n_all if n_all else 0.0
    loss_on_all = loss * share
    out.update({"break_share": share, "break_loss_on_all_months_scale": loss_on_all,
                "break_loss_per_break_month": loss})
    ci = f"{loss:+.4f} [{brk['lo90']:+.4f}, {brk['hi90']:+.4f}], n={brk['n']}"
    if loss_on_all < gain:
        return {**out, "method": best,
                "basis": (f"lower test RPS on all months (gain {gain:.4f} a month); worse on break months at 90% "
                          f"({ci}), but that loss is {loss_on_all:.4f} a month over all months ({share:.0%} of "
                          f"months are breaks), smaller than the gain. Per break month the loss ({loss:.4f}) "
                          "is larger than the per-month gain; the rule compares them on one scale")}
    return {**out, "method": other,
            "basis": (f"{best} has the lower test RPS on all months (gain {gain:.4f}) but is worse on break "
                      f"months at 90% ({ci}), {loss_on_all:.4f} a month over all months, more than it gains: "
                      f"{other} chosen")}


def write_fit(con, rep: Mapping[str, Any]) -> None:
    con.execute(f"""CREATE TABLE IF NOT EXISTS {FIT_TABLE} (
        fitted_at TIMESTAMP, method VARCHAR, basis VARCHAR, fit_json VARCHAR,
        train_end VARCHAR, n_train INTEGER, n_test INTEGER, summary_json VARCHAR)""")
    con.execute(f"INSERT INTO {FIT_TABLE} VALUES (?,?,?,?,?,?,?,?)", [
        datetime.now(timezone.utc).replace(tzinfo=None), rep["choice"]["method"], rep["choice"]["basis"],
        json.dumps(rep.get("fit")), rep["train_end"], rep["n_train"], rep["n_test"],
        json.dumps(rep["summary"]),
    ])


def latest_fit(con) -> Optional[Dict[str, Any]]:
    if not _table_exists(con, FIT_TABLE):
        return None
    row = con.execute(f"SELECT method, fit_json FROM {FIT_TABLE} ORDER BY fitted_at DESC LIMIT 1").fetchone()
    if not row:
        return None
    return {"method": row[0], "fit": json.loads(row[1]) if row[1] else None}


def render(rep: Mapping[str, Any]) -> str:
    lines = ["# ACLED nowcast backtest at the 13th", ""]
    if not rep["n_test"]:
        lines.append("No test months: the event features carry no day-12 counts yet (run the ACLED "
                     "features backfill, which records them).")
        return "\n".join(lines) + "\n"
    lines.append(f"Fitted on months to {rep['train_end']} ({rep['n_train']} country-months), tested on "
                 f"{rep['test_months'][0]} to {rep['test_months'][1]} ({rep['n_test']}). Early signals in v2: "
                 f"{', '.join(rep['early_signals']) or 'none present'}.")
    lines += ["", f"Optimism: {rep['optimism']['note']}.", "",
              "| method | months | countries | RPS | P(final bucket) | abs log error |", "|---|---|---|---|---|---|"]
    for cls in ("all", "stay", "break"):
        lines.append(f"| **{cls}** | | | | | |")
        for s in rep["summary"]:
            if s["class"] == cls:
                lines.append(f"| {s['method']} | {s['n']} | {s['n_countries']} | {s['mean_rps']:.4f} | "
                             f"{s['mean_p_final']:.3f} | {s['mean_abs_log_err']:.3f} |")
    c = rep["choice"]
    lines += ["", f"Chosen for the live nowcast: **{c['method']}** ({c['basis']})."]
    b = c.get("break_diff") or {}
    if b.get("lo90") is not None:
        lines += ["", f"{c.get('all_months_choice')} minus the other on break months, paired: "
                      f"{b['mean']:+.4f} [{b['lo90']:+.4f}, {b['hi90']:+.4f}] over {b['n']} country-months "
                      f"({b.get('n_countries')} countries)."]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--write-fit", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    # Register into THIS module. Run as ``python -m``, this module is
    # ``__main__``, and early_signals' import-time registration lands in a
    # second copy imported as pythia.tools.nowcast_backtest, so the backtest
    # never saw a predictor (Dec 2026: "Early signals in v2: none present").
    try:
        from pythia.tools import early_signals

        for name, loader in early_signals.nowcast_predictors():
            register_predictor(name, loader)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("nowcast_backtest: early-signal predictors not registered (%r)", exc)
    con = duckdb.connect(args.db, read_only=not args.write_fit)
    try:
        rep = backtest(con)
        if args.write_fit and rep["n_test"]:
            write_fit(con, rep)
    finally:
        con.close()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "nowcast_backtest.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    with (out / "nowcast_backtest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "class", "n", "n_countries", "mean_rps",
                                           "mean_p_final", "mean_abs_log_err"])
        w.writeheader()
        w.writerows(rep["summary"])
    text = render(rep)
    (out / "nowcast_backtest.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
