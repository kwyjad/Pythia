# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Backtests of ACE/FATALITIES references at production timing (Dec 2026, batch 2).

A forecast is made on the 13th of month M for the six months M+1 .. M+6,
and a candidate sees only what was knowable on that day (``known_at`` = the
13th; the level month and history as ``base_rate_spd`` reads them). A target
month with no ACLED row in a month ACLED was live for is a quiet month (zero),
as the resolver reads it; a month outside the source's coverage is left out.

Every vector is floored and renormalised before it is scored (the rule
``sibyl.reference_backtest`` uses). Reported per horizon and over all
horizons: mean RPS (and Brier and log), and the PAIRED difference from the
reference pool (``__ext_ref_pool``, the production anchor) on the same
(country, month, horizon), each with a 90% interval from 2,000 country
resamples with a fixed seed. Negative = better than the reference pool.

Part A candidates (``--parts count``): the count bootstrap, its size-banded
version, and pools of each with the 12-month conflictology vector at weights
0.25, 0.5 and 0.75, beside conflictology, level-transition and the pool.

CLI: ``python -m pythia.tools.conflict_backtest --db <duckdb> --out-dir <dir>``.
Read-only; changes no production weight.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

LOG = logging.getLogger(__name__)

HORIZONS = (1, 2, 3, 4, 5, 6)
SCORE_TYPES = ("rps", "brier", "log")
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261130
INTERVAL = (0.05, 0.95)
FORECAST_DAY = 13
REFERENCE = "ref_pool"
POOL_WEIGHTS = (0.25, 0.5, 0.75)

CandidateFn = Callable[[Any, str, str, date], Dict[int, List[float]]]


def _ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    i = y * 12 + (m - 1) + k
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def months_between(start: str, end: str) -> List[str]:
    out, ym = [], start
    while ym <= end:
        out.append(ym)
        ym = _ym_add(ym, 1)
    return out


def score_vector(vec: Sequence[float], j: int) -> Dict[str, float]:
    from pythia.tools.base_rate_spd import LEVEL_VOLATILITY_FLOOR
    from pythia.tools.compute_scores import _brier, _log_score, _rps

    v = [max(float(x), LEVEL_VOLATILITY_FLOOR) for x in vec]
    z = sum(v)
    p = [x / z for x in v]
    return {"rps": _rps(p, j), "brier": _brier(p, j), "log": _log_score(p, j)}


@dataclass
class Store:
    """Every scored (candidate, country, forecast month, horizon)."""

    rows: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)

    def add(self, cand: str, *, iso3: str, month: str, h: int, scores: Dict[str, float],
            tags: Optional[Dict[str, Any]] = None) -> None:
        self.rows.setdefault(cand, []).append(
            {"iso3": iso3, "month": month, "h": int(h), **scores, **(tags or {})})


def _cluster_ci(values: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
                draws: int) -> Tuple[float, float]:
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    idx = rng.integers(0, len(uniq), size=(draws, len(uniq)))
    boot = sums[idx].sum(axis=1) / np.maximum(counts[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(boot, INTERVAL)
    return float(lo), float(hi)


def summarise(store: Store, *, reference: str = REFERENCE,
              where: Optional[Callable[[Dict[str, Any]], bool]] = None,
              subset: str = "all", draws: int = BOOTSTRAP_DRAWS,
              seed: int = BOOTSTRAP_SEED) -> List[Dict[str, Any]]:
    """One row per (candidate, horizon or 'all', score type), paired against
    ``reference`` on the same keys. ``where`` keeps a subset of rows."""
    out: List[Dict[str, Any]] = []
    ref_rows = [r for r in store.rows.get(reference, []) if where is None or where(r)]
    ref_by = {(r["iso3"], r["month"], r["h"]): r for r in ref_rows}
    for c_i, cand in enumerate(sorted(store.rows)):
        rows = [r for r in store.rows[cand] if where is None or where(r)]
        for h in list(HORIZONS) + ["all"]:
            sel = [r for r in rows if h == "all" or r["h"] == h]
            for s_i, st in enumerate(SCORE_TYPES):
                row: Dict[str, Any] = {
                    "subset": subset, "candidate": cand, "horizon": h, "score_type": st,
                    "n": len(sel), "n_countries": len({r["iso3"] for r in sel}),
                }
                if not sel:
                    row["status"] = "none"
                    out.append(row)
                    continue
                rng = np.random.default_rng(seed + 101 * c_i + 7 * s_i
                                            + (0 if h == "all" else int(h)))
                vals = np.array([r[st] for r in sel], dtype=float)
                g = np.array([r["iso3"] for r in sel])
                lo, hi = _cluster_ci(vals, g, rng, draws)
                row.update({"status": "ok", "mean": float(vals.mean()), "lo": lo, "hi": hi})
                if cand != reference:
                    pairs = [(r[st] - ref_by[(r["iso3"], r["month"], r["h"])][st], r["iso3"])
                             for r in sel if (r["iso3"], r["month"], r["h"]) in ref_by]
                    if pairs:
                        d = np.array([p for p, _ in pairs])
                        gg = np.array([c for _, c in pairs])
                        dlo, dhi = _cluster_ci(d, gg, rng, draws)
                        row.update({"diff_vs_ref": float(d.mean()), "diff_lo": dlo,
                                    "diff_hi": dhi, "n_paired": len(pairs),
                                    "verdict": ("better" if dhi < 0 else "worse" if dlo > 0
                                                else "no_difference")})
                out.append(row)
    return out


def acled_outcomes(con, first: str, last: str) -> Callable[[str, str], Optional[float]]:
    """Resolved value of (country, month) as the resolver reads it, or None."""
    from pythia.tools.base_rate_spd import _acled_series_all

    by_iso, live = _acled_series_all(con, first, last)

    def outcome(iso3: str, ym: str) -> Optional[float]:
        v = by_iso.get(iso3, {}).get(ym)
        if v is not None:
            return float(v)
        return 0.0 if (ym in live and iso3 in by_iso) else None

    return outcome


def standard_candidates() -> Dict[str, CandidateFn]:
    from pythia.tools import base_rate_spd as brs

    def wrap(fn):
        return lambda con, iso, window, known: fn(con, iso, window, HORIZONS, known)[0]

    return {
        "conflictology12": wrap(brs.conflictology_spds),
        "level_transition": wrap(brs.level_transition_spds),
        REFERENCE: wrap(brs.reference_pool_spds),
    }


def count_candidates() -> Dict[str, CandidateFn]:
    from pythia.tools import base_rate_spd as brs

    def wrap(fn):
        return lambda con, iso, window, known: fn(con, iso, window, HORIZONS, known)[0]

    return {
        "count_bootstrap": wrap(brs.count_bootstrap_spds),
        "count_bootstrap_banded": wrap(brs.count_bootstrap_banded_spds),
        "ref_pool_v2": wrap(brs.reference_pool_v2_spds),
    }


def active_tagger(iso: str, month: str, h: int, y: float, vecs: Dict[str, Any]) -> Dict[str, Any]:
    """``active``: the reference pool's month-1 vector puts under half its mass
    on zero deaths, i.e. a country with conflict now (most of the 233 are not)."""
    v = (vecs.get(REFERENCE) or {}).get(1)
    return {"active": bool(v) and float(v[0]) < 0.5}


#: Derived pools: name -> (left candidate, right candidate, weight on left).
def count_pools() -> Dict[str, Tuple[str, str, float]]:
    out: Dict[str, Tuple[str, str, float]] = {}
    for base in ("count_bootstrap", "count_bootstrap_banded"):
        for w in POOL_WEIGHTS:
            # The weight is on conflictology, as in the reference pool.
            out[f"pool_c12_{w:g}+{base}"] = ("conflictology12", base, w)
    return out


def backtest(
    con,
    forecast_months: Sequence[str],
    candidates: Dict[str, CandidateFn],
    *,
    pools: Optional[Dict[str, Tuple[str, str, float]]] = None,
    countries: Optional[Sequence[str]] = None,
    tagger: Optional[Callable[[str, str, int, float, Dict[str, Any]], Dict[str, Any]]] = None,
    store: Optional[Store] = None,
) -> Tuple[Store, Dict[str, Any]]:
    """Score every candidate for every (country, forecast month, horizon)."""
    from pythia.tools import base_rate_spd as brs
    from pythia.tools.base_rate_spd import _bucket_index_for_value, pool_vectors
    from sibyl.reference_backtest import _cached_acled_series

    store = store or Store()
    if not brs._table_exists(con, brs.CONFLICT_FATALITIES_TABLE):
        return store, {"status": "no_table"}
    isos = list(countries or [r[0] for r in con.execute(
        "SELECT DISTINCT upper(iso3) FROM acled_monthly_fatalities WHERE iso3 IS NOT NULL ORDER BY 1"
    ).fetchall()])
    outcome = acled_outcomes(con, forecast_months[0], _ym_add(forecast_months[-1], 6))
    n_cf = 0
    with _cached_acled_series():
        for m in forecast_months:
            known = date(int(m[:4]), int(m[5:7]), FORECAST_DAY)
            window = _ym_add(m, 1)
            for iso in isos:
                vecs: Dict[str, Dict[int, List[float]]] = {}
                for name, fn in candidates.items():
                    try:
                        vecs[name] = fn(con, iso, window, known) or {}
                    except Exception as exc:  # noqa: BLE001
                        LOG.debug("candidate %s failed for %s %s: %s", name, iso, m, exc)
                        vecs[name] = {}
                if not vecs.get(REFERENCE) and REFERENCE in candidates:
                    continue
                scored = False
                for h in HORIZONS:
                    y = outcome(iso, _ym_add(m, h))
                    if y is None:
                        continue
                    j = _bucket_index_for_value(y, "FATALITIES")
                    if j is None:
                        continue
                    tags = tagger(iso, m, h, y, vecs) if tagger else None
                    this: Dict[str, List[float]] = {n: v[h] for n, v in vecs.items() if v.get(h)}
                    for pname, (a, b, w) in (pools or {}).items():
                        if a in this and b in this and len(this[a]) == len(this[b]):
                            this[pname] = pool_vectors(this[a], this[b], w)
                    for name, vec in this.items():
                        store.add(name, iso3=iso, month=m, h=h, scores=score_vector(vec, j), tags=tags)
                    scored = True
                n_cf += int(scored)
    return store, {"status": "ok", "n_country_forecasts": n_cf, "n_countries": len(isos),
                   "months": [forecast_months[0], forecast_months[-1]]}


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    if isinstance(x, float):
        return f"{x:+.{nd}f}" if nd and abs(x) < 1 and x < 0 else f"{x:.{nd}f}"
    return str(x)


def render_markdown(title: str, rows: Sequence[Dict[str, Any]], manifest: Dict[str, Any],
                    notes: Sequence[str] = ()) -> str:
    lines = [f"# {title}", "", f"Built {manifest.get('built_at')} from `{manifest.get('db')}`.", ""]
    for n in notes:
        lines += [n, ""]
    lines += ["RPS per horizon; `diff` is candidate minus the reference pool on the same "
              "(country, month, horizon), 90% interval from resampling countries. Negative is "
              "better.", ""]
    for subset in sorted({r["subset"] for r in rows}):
        lines += [f"## Subset: {subset}", "",
                  "| candidate | horizon | n | RPS | 90% | diff vs ref_pool | 90% | verdict |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["subset"] != subset or r["score_type"] != "rps" or r.get("status") != "ok":
                continue
            lines.append(
                f"| {r['candidate']} | {r['horizon']} | {r['n']} | {r['mean']:.4f} | "
                f"[{r['lo']:.4f}, {r['hi']:.4f}] | "
                + (f"{r['diff_vs_ref']:+.4f} | [{r['diff_lo']:+.4f}, {r['diff_hi']:+.4f}] | {r['verdict']}"
                   if "diff_vs_ref" in r else "- | - | reference")
                + " |")
        lines.append("")
    return "\n".join(lines)


def write_outputs(out_dir: Path, stem: str, rows: Sequence[Dict[str, Any]],
                  manifest: Dict[str, Any], md: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}.md").write_text(md, encoding="utf-8")
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (out_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out_dir / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2, default=str),
                                                   encoding="utf-8")


def winning_pools(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Candidates that beat the reference pool over all horizons on RPS with
    the 90% interval clear of zero (Part A step 5)."""
    return [r for r in rows if r["subset"] == "all" and r["horizon"] == "all"
            and r["score_type"] == "rps" and r.get("diff_hi") is not None and r["diff_hi"] < 0]


def run_count(con, *, start: str, end: str, countries: Optional[Sequence[str]] = None,
              db_label: str = "") -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cands = {**standard_candidates(), **count_candidates()}
    store, info = backtest(con, months_between(start, end), cands, pools=count_pools(),
                           countries=countries, tagger=active_tagger)
    rows = summarise(store) + summarise(store, where=lambda r: r.get("active"), subset="active")
    manifest = {"part": "A_count", "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "db": db_label, "forecast_day": FORECAST_DAY, "start": start, "end": end,
                "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "country"},
                **info, "winners": [r["candidate"] for r in winning_pools(rows)]}
    return rows, manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--start", default="2021-03")
    ap.add_argument("--end", default="2026-04")
    ap.add_argument("--countries", default="", help="comma list (default: all)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    con = duckdb.connect(args.db, read_only=True)
    countries = [c.strip().upper() for c in args.countries.split(",") if c.strip()] or None
    rows, manifest = run_count(con, start=args.start, end=args.end, countries=countries,
                               db_label=Path(args.db).name)
    md = render_markdown("Count-based references against the reference pool (Part A)", rows, manifest)
    write_outputs(Path(args.out_dir), "count_backtest", rows, manifest, md)
    print(md[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
