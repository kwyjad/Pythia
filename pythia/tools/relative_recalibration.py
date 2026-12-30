# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Recalibration around the anchor, ACE/FATALITIES only (Dec 2026, batch 2 Part D).

``family_recalibration`` fits one factor per ABSOLUTE bucket. The conflict
fault is spread around each country's own centre: a member too sure of the
anchor's bucket in Sudan (bucket 5) and in Niger (bucket 3) is one fault that
a per-bucket fit splits across two buckets and averages away. This fit
expresses every member forecast RELATIVE to the modal bucket of the anchor
the member was shown:

* class 0: two or more buckets below the anchor's mode; 1: one below;
  2: on it; 3: one above; 4: two or more above.

Per (model family, ``base_rate_block_version`` group, ``rc_guidance``), the
grouping and equivalence rules of ``family_recalibration``:

* ``relative``: per class, observed share over mean assigned probability,
  shrunk toward 1 with ``PRIOR_PSEUDO_QUESTIONS`` (20) and clipped to
  [0.5, 2.0] (the family fit's own constants). Applied as
  ``p'_b ∝ p_b x f[class(b - mode)]``, floored and renormalised.
* ``sharpen``: one exponent ``p'_b ∝ p_b ** a``, fitted to minimise mean RPS
  on a 0.05 grid over [0.3, 2.0] and shrunk toward 1 with the same prior.
* compared with the existing ``per_bucket`` fit and with no correction by
  leave-one-month-out RPS (each target month forecast by a fit on the others).
  All four are stored in ``relative_recalibration`` for every group.

The anchor the member was shown: the level-and-volatility vector at the
forecast's own date for a ``prior_anchor_v1``/``_v2`` forecast, the reference
pool for a ``prior_anchor_v3_refpool`` one (the
distribution printed under ``PYTHIA_PRIOR_ANCHOR_SPD``), else the
climatology anchor (``base_rate_spd``), which ``forecast_deviation`` also uses.

Applied in SHADOW only (``PYTHIA_RELATIVE_RECALIBRATION_MODE`` ``off`` |
``shadow``, code default ``off``): ``write_shadow --run-id`` writes each Track 1
member's corrected forecast as ``<model>__recal_rel`` (input: the member's
``<model>__raw`` row where one exists, so a correction is never stacked on
another), and ``ensemble_anchored_v1__recal_rel``, the anchored aggregate
built from the corrected members (equal-weight member mean, the anchored
weights in force, the reference pool at the forecast date). Scored, never
pooled, weighted, advised, counted as a member or fitted as itself.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

HAZARD = "ACE"
METRIC = "FATALITIES"
TABLE = "relative_recalibration"
SUFFIX = "__recal_rel"
N_CLASSES = 5
CLASS_LABELS = ("<=-2", "-1", "0", "+1", ">=+2")
MODES = ("off", "shadow")
EXP_GRID = [round(0.3 + 0.05 * i, 2) for i in range(35)]
METHODS = ("raw", "per_bucket", "relative", "sharpen")


def relative_mode() -> str:
    m = (os.getenv("PYTHIA_RELATIVE_RECALIBRATION_MODE", "off") or "off").strip().lower()
    return m if m in MODES else "off"


def rel_class(bucket: int, mode: int) -> int:
    return min(max(int(bucket) - int(mode), -2), 2) + 2


def _norm(v: Sequence[float]) -> List[float]:
    z = sum(v)
    return [x / z for x in v] if z > 0 else list(v)


def _rps(p: Sequence[float], j: int) -> float:
    from pythia.tools.anchored_pool import rps

    return rps(p, j)


# ---------------------------------------------------------------------------
# Pure fit / apply
# ---------------------------------------------------------------------------

@dataclass
class Item:
    question_id: str
    family: str
    group: Tuple[Optional[str], Optional[str]]
    probs: List[float]
    outcome: int
    anchor_mode: int
    target_ym: str


def _constants():
    from pythia.tools import family_recalibration as fr

    return fr


def fit_relative(items: Sequence[Item]) -> List[float]:
    fr = _constants()
    sum_p = [0.0] * N_CLASSES
    hits = [0.0] * N_CLASSES
    for it in items:
        for b, p in enumerate(it.probs):
            sum_p[rel_class(b, it.anchor_mode)] += p
        hits[rel_class(it.outcome, it.anchor_mode)] += 1.0
    n = len(items) or 1
    n_q = len({it.question_id for it in items})
    return fr.shrunk_spd_factors([s / n for s in sum_p], [h / n for h in hits], n_q)


def apply_relative(probs: Sequence[float], mode: int, factors: Sequence[float]) -> List[float]:
    fr = _constants()
    vec = [max(float(p) * factors[rel_class(b, mode)], fr.SPD_FLOOR) for b, p in enumerate(probs)]
    return _norm(vec)


def apply_sharpen(probs: Sequence[float], a: float) -> List[float]:
    fr = _constants()
    vec = [max(max(float(p), 1e-12) ** float(a), fr.SPD_FLOOR) for p in probs]
    return _norm(vec)


def fit_sharpen(items: Sequence[Item]) -> Tuple[float, float]:
    """(shrunk exponent, best exponent on the grid)."""
    fr = _constants()
    if not items:
        return 1.0, 1.0
    best, best_v = 1.0, None
    for a in EXP_GRID:
        v = sum(_rps(apply_sharpen(it.probs, a), it.outcome) for it in items) / len(items)
        if best_v is None or v < best_v - 1e-12:
            best, best_v = a, v
    n_q = len({it.question_id for it in items})
    return (n_q * best + fr.PRIOR_PSEUDO_QUESTIONS * 1.0) / (n_q + fr.PRIOR_PSEUDO_QUESTIONS), best


def fit_per_bucket(items: Sequence[Item]) -> List[float]:
    fr = _constants()
    k = len(items[0].probs) if items else 0
    sum_p = [0.0] * k
    hits = [0.0] * k
    for it in items:
        for b, p in enumerate(it.probs):
            sum_p[b] += p
        hits[it.outcome] += 1.0
    n = len(items) or 1
    return fr.shrunk_spd_factors([s / n for s in sum_p], [h / n for h in hits],
                                 len({it.question_id for it in items}))


def _apply(method: str, it: Item, fit: Any) -> List[float]:
    if method == "raw":
        return list(it.probs)
    if method == "per_bucket":
        return _constants().apply_spd_factors(it.probs, fit)
    if method == "relative":
        return apply_relative(it.probs, it.anchor_mode, fit)
    return apply_sharpen(it.probs, fit)


def _fit(method: str, items: Sequence[Item]) -> Any:
    if method == "raw":
        return None
    if method == "per_bucket":
        return fit_per_bucket(items)
    if method == "relative":
        return fit_relative(items)
    return fit_sharpen(items)[0]


def lomo_rps(items: Sequence[Item]) -> Dict[str, Optional[float]]:
    """Leave one target month out: each month scored with a fit on the
    others, for every method. A month whose training set falls under
    ``MIN_FIT_QUESTIONS`` questions is scored uncorrected (what the shadow
    writer would do)."""
    fr = _constants()
    months = sorted({it.target_ym for it in items})
    out: Dict[str, Optional[float]] = {}
    for method in METHODS:
        vals: List[float] = []
        for m in months:
            train = [it for it in items if it.target_ym != m]
            test = [it for it in items if it.target_ym == m]
            if len({it.question_id for it in train}) < fr.MIN_FIT_QUESTIONS:
                vals.extend(_rps(it.probs, it.outcome) for it in test)
                continue
            fit = _fit(method, train)
            vals.extend(_rps(_apply(method, it, fit), it.outcome) for it in test)
        out[method] = (sum(vals) / len(vals)) if (vals and len(months) > 1) else None
    return out


# ---------------------------------------------------------------------------
# Loading member forecasts with their anchors
# ---------------------------------------------------------------------------

def _has_col(con, table: str, col: str) -> bool:
    try:
        return any(str(r[1]).lower() == col for r in con.execute(f"PRAGMA table_info('{table}')").fetchall())
    except Exception:  # noqa: BLE001
        return False


def _anchor_mode(con, cache: Dict, iso3: str, window_ym: str, h: int, brbv: Optional[str],
                 known_at: date) -> Optional[int]:
    from pythia.conflict_prompt import REFPOOL_BLOCK_VERSION
    from pythia.tools import base_rate_spd as brs

    v = str(brbv or "")
    if v.startswith("prior_anchor_v1") or v.startswith("prior_anchor_v2"):
        key = ("lv", iso3, window_ym, known_at)
        if key not in cache:
            cache[key] = brs.level_volatility_spds(con, iso3, window_ym, known_at=known_at)[0]
        vec = cache[key].get(int(h))
    elif v == REFPOOL_BLOCK_VERSION:
        key = ("rp", iso3, window_ym, known_at)
        if key not in cache:
            cache[key] = brs.reference_pool_spds(con, iso3, window_ym, known_at=known_at)[0]
        vec = cache[key].get(int(h))
    else:
        key = ("clim", iso3, window_ym)
        if key not in cache:
            cache[key] = brs.base_rate_spd(con, iso3, HAZARD, METRIC, window_ym)[0]
        vec = cache[key]
    if not vec:
        return None
    return max(range(len(vec)), key=lambda i: vec[i])


def member_items(con, *, run_id: Optional[str] = None,
                 with_outcomes: bool = True) -> List[Tuple[Item, Dict[str, Any]]]:
    """Member forecasts as Items (with outcome -1 when ``with_outcomes`` is
    False). Without ``run_id``: resolved, non-test, forecast of record, scored
    class, exact outcomes (the family fit's rules). ``<model>__raw`` is
    preferred over the member row it was corrected into."""
    from pythia.buckets import n_buckets_for
    from pythia.tools import base_rate_spd as brs
    from pythia.tools import family_recalibration as fr
    from pythia.tools.anchored_pool import _forecast_dates

    k = n_buckets_for(METRIC)
    brbv = "fr.base_rate_block_version" if _has_col(con, "forecasts_raw", "base_rate_block_version") else "NULL"
    rcg = "fr.rc_guidance" if _has_col(con, "forecasts_raw", "rc_guidance") else "NULL"
    if run_id:
        run_sql, params = " AND fr.run_id = ?", [run_id]
    else:
        from pythia.tools.forecast_of_record import record_run_clause

        run_sql, params = record_run_clause(con, "fr", keep_runless=False), []
    rows = con.execute(
        f"""
        SELECT fr.run_id, fr.question_id, upper(q.iso3), CAST(q.window_start_date AS VARCHAR),
               fr.model_name, fr.month_index, fr.bucket_index, fr.probability, {brbv}, {rcg},
               COALESCE(q.track, 1)
        FROM forecasts_raw fr JOIN questions q ON q.question_id = fr.question_id
        WHERE upper(q.hazard_code) = ? AND upper(q.metric) = ?
          AND NOT COALESCE(q.is_test, FALSE)
          AND fr.probability IS NOT NULL AND fr.bucket_index BETWEEN 1 AND ?
          AND fr.month_index BETWEEN 1 AND 6{run_sql}
        """,
        [HAZARD, METRIC, k] + params,
    ).fetchall()
    outcomes: Dict[Tuple[str, int], int] = {}
    if with_outcomes:
        from pythia.tools.scoring_class import exact_outcome_clause, scored_only_clause

        for qid, h, v in con.execute(
            f"SELECT r.question_id, r.horizon_m, r.value FROM resolutions r "
            f"WHERE r.value IS NOT NULL{scored_only_clause(con, 'r')}{exact_outcome_clause(con, 'r')}"
        ).fetchall():
            j = brs._bucket_index_for_value(float(v), METRIC)
            if j is not None:
                outcomes[(str(qid), int(h))] = j
    vecs: Dict[Tuple[str, str, str, int], List[float]] = {}
    meta: Dict[Tuple[str, str], Dict[str, Any]] = {}
    versions: Dict[Tuple[str, str, str], Tuple[Any, Any]] = {}
    for run, qid, iso, window, model, h, b, p, v, g, track in rows:
        name = str(model)
        vecs.setdefault((str(run), str(qid), name, int(h)), [0.0] * k)[int(b) - 1] = float(p)
        meta[(str(run), str(qid))] = {"iso3": iso, "window": str(window)[:7], "track": int(track or 1)}
        versions[(str(run), str(qid), name)] = (v, g)
    dates = _forecast_dates(con, meta.keys())
    has_raw = {(r, q, fr.base_model_name(n)) for (r, q, n, _h) in vecs if n.endswith(fr.RAW_SUFFIX)}
    cache: Dict = {}
    out: List[Tuple[Item, Dict[str, Any]]] = []
    for (run, qid, name, h), probs in vecs.items():
        if name.endswith(fr.RAW_SUFFIX):
            base = fr.base_model_name(name)
        else:
            if fr.is_derived_name(name) or (run, qid, name) in has_raw:
                continue
            base = name
        from pythia.forecast_names import is_non_member

        if is_non_member(base) or sum(probs) <= 0:
            continue
        fam = fr._family(base)
        if not fam:
            continue
        j = outcomes.get((qid, h), -1)
        if with_outcomes and j < 0:
            continue
        m = meta[(run, qid)]
        fdate = dates.get((run, qid))
        if fdate is None:
            continue
        v, g = versions[(run, qid, name)]
        mode = _anchor_mode(con, cache, m["iso3"], m["window"], h, v, fdate)
        if mode is None:
            continue
        item = Item(question_id=qid, family=fam, group=(fr.block_version_group(v), g),
                    probs=_norm(probs), outcome=j, anchor_mode=mode,
                    target_ym=brs._add_months(m["window"], h - 1))
        out.append((item, {"run_id": run, "base_model": base, "horizon": h, "brbv": v,
                           "rcg": g, "iso3": m["iso3"], "window": m["window"],
                           "track": m["track"], "forecast_date": fdate}))
    return out


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def ensure_table(con) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            family TEXT, hazard_code TEXT, metric TEXT,
            base_rate_block_version TEXT, rc_guidance TEXT,
            n_questions INTEGER, n_items INTEGER,
            relative_factors_json TEXT, sharpen_exponent DOUBLE, sharpen_best DOUBLE,
            per_bucket_factors_json TEXT,
            rps_raw DOUBLE, lomo_rps_raw DOUBLE, lomo_rps_per_bucket DOUBLE,
            lomo_rps_relative DOUBLE, lomo_rps_sharpen DOUBLE,
            status TEXT, as_of_month TEXT, fitted_at TIMESTAMP, is_test BOOLEAN DEFAULT FALSE)""")


def fit(con, as_of_month: Optional[str] = None) -> Dict[str, Any]:
    """Fit and store every group. Never raises; returns a report."""
    fr = _constants()
    ensure_table(con)
    as_of = as_of_month or date.today().strftime("%Y-%m")
    con.execute(f"DELETE FROM {TABLE} WHERE as_of_month = ?", [as_of])
    try:
        items = [it for it, _m in member_items(con)]
    except Exception as exc:  # noqa: BLE001
        LOG.warning("relative_recalibration: members unreadable: %s", exc)
        return {"as_of_month": as_of, "error": str(exc)}
    groups: Dict[Tuple, List[Item]] = defaultdict(list)
    for it in items:
        groups[(it.family,) + tuple(it.group)].append(it)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    report: Dict[str, Any] = {"as_of_month": as_of, "groups": []}
    for (fam, brbv, rcg), its in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        n_q = len({it.question_id for it in its})
        row: Dict[str, Any] = {"family": fam, "base_rate_block_version": brbv, "rc_guidance": rcg,
                               "n_questions": n_q, "n_items": len(its)}
        if n_q < fr.MIN_FIT_QUESTIONS:
            row["status"] = f"too_few:{n_q}<{fr.MIN_FIT_QUESTIONS}"
            rel = sharp = sharp_best = pb = None
            lomo = {m: None for m in METHODS}
        else:
            rel = fit_relative(its)
            sharp, sharp_best = fit_sharpen(its)
            pb = fit_per_bucket(its)
            lomo = lomo_rps(its)
            row["status"] = "fitted"
        raw_rps = sum(_rps(it.probs, it.outcome) for it in its) / len(its)
        con.execute(
            f"INSERT INTO {TABLE} VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,FALSE)",
            [fam, HAZARD, METRIC, brbv, rcg, n_q, len(its),
             json.dumps([round(f, 4) for f in rel]) if rel else None, sharp, sharp_best,
             json.dumps([round(f, 4) for f in pb]) if pb else None,
             raw_rps, lomo["raw"], lomo["per_bucket"], lomo["relative"], lomo["sharpen"],
             row["status"], as_of, now],
        )
        row.update({"relative_factors": [round(f, 3) for f in rel] if rel else None,
                    "sharpen_exponent": round(sharp, 3) if sharp else None,
                    "rps_raw_in_sample": round(raw_rps, 5),
                    **{f"lomo_{k}": (round(v, 5) if v is not None else None) for k, v in lomo.items()}})
        report["groups"].append(row)
    # Pooled over every group: a summary only, never applied.
    pooled = lomo_rps(items) if len({it.question_id for it in items}) >= fr.MIN_FIT_QUESTIONS else {}
    report["pooled_lomo"] = pooled
    return report


def load_factors(con) -> Dict[Tuple, Dict[str, Any]]:
    """{(family, brbv group, rcg): {relative, sharpen}} from the newest month."""
    if not con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [TABLE]
    ).fetchone()[0]:
        return {}
    rows = con.execute(
        f"""SELECT family, base_rate_block_version, rc_guidance, relative_factors_json,
                   sharpen_exponent, as_of_month FROM {TABLE}
            WHERE status = 'fitted' AND NOT COALESCE(is_test, FALSE)
              AND as_of_month = (SELECT MAX(as_of_month) FROM {TABLE} WHERE NOT COALESCE(is_test, FALSE))"""
    ).fetchall()
    return {(f, b, g): {"relative": json.loads(rf), "sharpen": se, "as_of_month": am}
            for f, b, g, rf, se, am in rows if rf}


# ---------------------------------------------------------------------------
# Shadow rows
# ---------------------------------------------------------------------------

def _write_rows(con, run_id: str, qid: str, iso3: str, model_name: str,
                vectors: Dict[int, List[float]], payload: Dict[str, Any], is_test: bool) -> int:
    from pythia.buckets import labels_for

    labels = labels_for(METRIC)
    con.execute("DELETE FROM forecasts_raw WHERE run_id = ? AND question_id = ? AND model_name = ?",
                [run_id, qid, model_name])
    con.execute("DELETE FROM forecasts_ensemble WHERE run_id = ? AND question_id = ? AND model_name = ?",
                [run_id, qid, model_name])
    spd_json = json.dumps(payload, default=str)
    n = 0
    for h, vec in sorted(vectors.items()):
        for b, p in enumerate(vec, start=1):
            con.execute(
                """INSERT INTO forecasts_raw (run_id, question_id, model_name, month_index, bucket_index,
                       probability, ok, status, spd_json, horizon_m, class_bin, p, is_test)
                   VALUES (?, ?, ?, ?, ?, ?, TRUE, 'ok', ?, ?, ?, ?, ?)""",
                [run_id, qid, model_name, h, b, float(p), spd_json, h,
                 labels[b - 1] if b - 1 < len(labels) else str(b), float(p), is_test],
            )
            con.execute(
                """INSERT INTO forecasts_ensemble (run_id, question_id, iso3, hazard_code, metric, model_name,
                       month_index, bucket_index, probability, ev_value, weights_profile, created_at,
                       status, human_explanation, is_test)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'recal_rel_shadow', CURRENT_TIMESTAMP,
                       'ok', 'relative recalibration, shadow', ?)""",
                [run_id, qid, iso3, HAZARD, METRIC, model_name, h, b, float(p), is_test],
            )
            n += 1
    return n


def write_shadow(con, run_id: str) -> Dict[str, Any]:
    """Write ``<model>__recal_rel`` and ``ensemble_anchored_v1__recal_rel`` for
    one forecaster run. Does nothing unless the mode is ``shadow``. Never raises."""
    from pythia.forecast_names import ANCHORED_T1
    from pythia.tools.anchored_pool import load_weights, mix, group_for_horizon, reference_pool_by_horizon

    report: Dict[str, Any] = {"run_id": run_id, "mode": relative_mode()}
    if relative_mode() != "shadow":
        return report
    try:
        factors = load_factors(con)
        items = member_items(con, run_id=run_id, with_outcomes=False)
        run_test = bool((con.execute(
            "SELECT bool_or(COALESCE(is_test, FALSE)) FROM forecasts_raw WHERE run_id = ?", [run_id]
        ).fetchone() or [False])[0])
        by_member: Dict[Tuple[str, str], Dict[int, List[float]]] = defaultdict(dict)
        info: Dict[Tuple[str, str], Dict[str, Any]] = {}
        no_factor = 0
        for it, m in items:
            key = (it.family,) + tuple(it.group)
            f = factors.get(key)
            fitted_under = key
            if not f:
                # The family fit's rule: factors fitted under another prompt
                # version are computed and stored in shadow, never applied.
                # This whole path is shadow, so they are used and named.
                other = sorted((k for k in factors if k[0] == it.family), key=lambda k: tuple(str(x) for x in k))
                if other:
                    fitted_under = other[-1]
                    f = factors[fitted_under]
            if not f:
                no_factor += 1
                continue
            corrected = apply_relative(it.probs, it.anchor_mode, f["relative"])
            by_member[(it.question_id, m["base_model"])][m["horizon"]] = corrected
            info[(it.question_id, m["base_model"])] = {**m, "family": it.family,
                                                        "factors": f["relative"],
                                                        "as_of_month": f["as_of_month"],
                                                        "fitted_under": list(fitted_under[1:]),
                                                        "same_version": fitted_under == key}
        written = 0
        per_q: Dict[str, List[Dict[int, List[float]]]] = defaultdict(list)
        for (qid, base), vecs in by_member.items():
            m = info[(qid, base)]
            written += _write_rows(con, run_id, qid, m["iso3"], base + SUFFIX, vecs,
                                   {"recal_rel": {"family": m["family"], "factors": m["factors"],
                                                  "as_of_month": m["as_of_month"], "shadow": True,
                                                  "fitted_under": m["fitted_under"],
                                                  "same_prompt_version": m["same_version"]}},
                                   run_test)
            if int(m["track"]) == 1:
                per_q[qid].append(vecs)
        anchored = 0
        weights = load_weights(con, 1)
        for qid, member_vecs in per_q.items():
            first = next(i for (q, _b), i in info.items() if q == qid)
            ref = reference_pool_by_horizon(con, first["iso3"], first["window"], first["forecast_date"])
            out: Dict[int, List[float]] = {}
            for h in range(1, 7):
                vs = [v[h] for v in member_vecs if h in v]
                if not vs or not ref.get(h):
                    continue
                mean = _norm([sum(v[i] for v in vs) / len(vs) for i in range(len(vs[0]))])
                out[h] = mix(mean, ref[h], weights.get(group_for_horizon(h), 0.25))
            if out:
                anchored += _write_rows(con, run_id, qid, first["iso3"], ANCHORED_T1 + SUFFIX, out,
                                        {"recal_rel": {"anchored": True, "weights": weights,
                                                       "member_mean": "equal_weight_corrected"}},
                                        run_test)
        report.update({"member_rows": written, "anchored_rows": anchored,
                       "member_forecasts_without_factors": no_factor,
                       "groups_with_factors": len(factors)})
    except Exception as exc:  # noqa: BLE001
        LOG.warning("relative_recalibration: shadow write failed for %s: %s", run_id, exc)
        report["error"] = str(exc)
    return report


def _connect(db_url: str):
    import duckdb

    path = db_url[len("duckdb:///"):] if db_url.startswith("duckdb:///") else db_url
    return duckdb.connect(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["fit", "write-shadow"])
    ap.add_argument("--db-url", default=os.getenv("PYTHIA_DB_URL", ""))
    ap.add_argument("--as-of-month", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    con = _connect(args.db_url)
    try:
        if args.command == "fit":
            report = fit(con, args.as_of_month)
        else:
            report = write_shadow(con, args.run_id or "") if args.run_id else {"error": "--run-id required"}
    finally:
        con.close()
    print(json.dumps(report, indent=2, default=str))
    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
