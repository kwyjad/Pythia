# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The conflict scorecard: every conflict-death candidate on one yardstick
(Dec 2026, prompt 10 Part G).

Each candidate that forecast ACE/FATALITIES is scored on the same resolved
(question, horizon) pairs, in five outcome classes, against the same two
comparators, so no result is read off a different measure.

**Pairs.** Resolved, non-test, scored-class, exact (not lower-bound)
ACE/FATALITIES horizons. A model is taken from its forecast-of-record run
where it scored there, else from its latest scored run (Sibyl, carried rows);
reference rows (``run_id IS NULL``) are run-less. Hindcast lanes come from
``hindcast_forecasts`` (newest hindcast run per question, horizon, model and
variant) and are named ``hindcast:<variant>:<model>``. ``published_primary`` is
the forecast that stood as Fred's for that run (the stamp, else the map).

**Classes.** The level is the last complete ACLED month the forecaster could
read (:func:`pythia.tools.conflict_breaks.level_bucket`, ``known_at`` = the
forecast time). ``stay`` = the outcome in the level's bucket; ``break1`` = one
bucket away; ``up2`` = two or more buckets above (major escalations and
spikes); ``onset`` = a pair whose target month, at horizons 1-3, is a month
that reached ``ONSET_REACH`` deaths after a quiet year
(:mod:`pythia.tools.escalation_events`, one definition). ``all`` keeps every
pair, including two-or-more-down moves and pairs whose level is unknown.

**Metrics** per candidate and class: mean RPS, the paired difference from
``__ext_ref_pool_v2`` and from ``published_primary`` with 90% intervals from
resampling COUNTRIES (horizons and months of one country share a history),
mean probability on the realised bucket, mean mass two or more buckets above
the level, pairs and countries.

**Power.** For a paired difference the standard error is read off the
interval (half-width / 1.645). The smallest difference detectable is
``(1.645 + 0.842) x se`` (90% two-sided test, 80% power). The further pairs
needed to detect ``TARGET_DIFF_ALL`` (0.002 RPS, all months) or
``TARGET_DIFF_BREAKS`` (0.01, every other class) scale the present count by
``(mdd / target)^2``, assuming pairs per country stay as they are. A row whose
interval spans zero and whose detectable difference exceeds
``CANNOT_JUDGE_MDD`` (0.005) reads ``cannot yet judge``, never
``no difference``. Below ``MIN_PAIRS`` (10) pairs: ``too few``.

**Case review.** Onsets and major escalations are too few for statistics. For
each episode whose first event month a production question covered, the
scorecard lists what each candidate gave the realised bucket and to "two or
more up" on the forecast made the month before (horizon 1; else the shortest
horizon that covered it, named).

Read-only. CLI: ``python -m pythia.tools.conflict_scorecard --db <duckdb>
--out-dir <dir>`` writes ``conflict_scorecard.csv``, ``conflict_scorecard_cases.csv``,
``conflict_scorecard.md`` and ``conflict_scorecard.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

HAZARD = "ACE"
METRIC = "FATALITIES"
REF = "__ext_ref_pool_v2"
PRIMARY = "published_primary"
CLASSES = ("all", "stay", "break1", "up2", "onset")
CLASS_LABELS = {
    "all": "all months",
    "stay": "stays",
    "break1": "breaks of one bucket",
    "up2": "up two buckets or more",
    "onset": "onsets",
}
MIN_PAIRS = 10
Z90 = 1.6448536269514722
Z80 = 0.8416212335729143
TARGET_DIFF_ALL = 0.002
TARGET_DIFF_BREAKS = 0.01
CANNOT_JUDGE_MDD = 0.005
BOOTSTRAP = 2000
SEED = 20261207
CASE_KINDS = ("onset", "escalation")

#: Columns of conflict_scorecard.csv, in order (the performance report reads them).
FIELDS = (
    "candidate", "source", "outcome_class", "n_pairs", "n_countries", "n_questions",
    "mean_rps", "mean_p_realised", "mean_mass_up2",
    "diff_vs_ref_pool_v2", "diff_vs_ref_pool_v2_lo90", "diff_vs_ref_pool_v2_hi90",
    "n_paired_ref_pool_v2", "mdd_vs_ref_pool_v2", "more_pairs_needed_vs_ref_pool_v2",
    "verdict_vs_ref_pool_v2",
    "diff_vs_primary", "diff_vs_primary_lo90", "diff_vs_primary_hi90",
    "n_paired_primary", "mdd_vs_primary", "more_pairs_needed_vs_primary",
    "verdict_vs_primary",
)
CASE_FIELDS = ("kind", "iso3", "event_month", "question_id", "horizon_m", "level_bucket",
               "realised_bucket", "candidate", "p_realised", "mass_up2", "rps")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def _has_col(con, table: str, col: str) -> bool:
    try:
        return any(str(r[1]) == col for r in con.execute(f"PRAGMA table_info('{table}')").fetchall())
    except Exception:  # noqa: BLE001
        return False


def ym_add(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    t = y * 12 + (m - 1) + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def rps(probs: Sequence[float], j: int) -> Optional[float]:
    """Normalised RPS, the same formula ``compute_scores`` stores as ``crps``."""
    k = len(probs)
    if k < 2 or j is None or j < 0 or j >= k:
        return None
    s = sum(float(p) for p in probs)
    if s <= 0:
        return None
    p = [float(x) / s for x in probs]
    cdf = 0.0
    tot = 0.0
    for t in range(k - 1):
        cdf += p[t]
        tot += (cdf - (1.0 if t >= j else 0.0)) ** 2
    return tot / (k - 1)


def _normalise(probs: Sequence[float]) -> Optional[List[float]]:
    try:
        v = [max(0.0, float(x)) for x in probs]
    except (TypeError, ValueError):
        return None
    s = sum(v)
    return [x / s for x in v] if s > 0 else None


def _parse_vector(text: Any) -> Optional[List[float]]:
    if text is None:
        return None
    try:
        obj = json.loads(text) if isinstance(text, str) else text
    except (TypeError, ValueError):
        return None
    if isinstance(obj, dict):
        for key in ("probs", "spd", "probabilities", "vector"):
            if key in obj:
                return _parse_vector(obj[key])
        try:
            items = sorted(((int(k), v) for k, v in obj.items()), key=lambda kv: kv[0])
            return _normalise([v for _, v in items])
        except (TypeError, ValueError):
            return None
    if isinstance(obj, (list, tuple)):
        return _normalise(obj)
    return None


def cluster_ci(by_cluster: Mapping[str, Sequence[float]], n_boot: int = BOOTSTRAP,
               seed: int = SEED) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """(mean, 90% low, 90% high) resampling clusters (countries)."""
    sums = [(sum(v), len(v)) for v in by_cluster.values() if v]
    if not sums:
        return None, None, None
    total = sum(s for s, _ in sums) / sum(n for _, n in sums)
    if len(sums) < 2 or n_boot <= 0:
        return total, None, None
    rng = random.Random(seed)
    n = len(sums)
    stats = []
    for _ in range(n_boot):
        s = c = 0.0
        for _j in range(n):
            a, b = sums[rng.randrange(n)]
            s += a
            c += b
        stats.append(s / c)
    stats.sort()
    return total, stats[int(0.05 * n_boot)], stats[int(0.95 * n_boot) - 1]


def power(lo: Optional[float], hi: Optional[float], n_pairs: int, target: float
          ) -> Tuple[Optional[float], Optional[int]]:
    """(smallest detectable difference, further pairs needed for ``target``)."""
    if lo is None or hi is None or n_pairs <= 0:
        return None, None
    se = (hi - lo) / (2.0 * Z90)
    mdd = (Z90 + Z80) * se
    if mdd <= 0:
        return mdd, 0
    need = int(math.ceil(n_pairs * (mdd / target) ** 2)) - n_pairs
    return mdd, max(0, need)


def verdict(mean: Optional[float], lo: Optional[float], hi: Optional[float], n_pairs: int,
            mdd: Optional[float]) -> str:
    """Candidate minus comparator, lower RPS better."""
    if mean is None or n_pairs < MIN_PAIRS:
        return "too few"
    if lo is None or hi is None:
        return "no interval"
    if hi < 0:
        return "better"
    if lo > 0:
        return "worse"
    if mdd is None or mdd > CANNOT_JUDGE_MDD:
        return "cannot yet judge"
    return "no difference detectable"


def target_for(cls: str) -> float:
    return TARGET_DIFF_ALL if cls == "all" else TARGET_DIFF_BREAKS


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def _bucket(value: Any) -> Optional[int]:
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    if value is None:
        return None
    try:
        return _bucket_index_for_value(float(value), METRIC)
    except (TypeError, ValueError):
        return None


def load_pairs(con, include_test: bool = False) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """``{(qid, h): {iso3, window_ym, target_ym, outcome, outcome_bucket, track,
    record_run}}`` for the resolved ACE/FATALITIES pairs the scorecard covers."""
    from pythia.tools.forecast_of_record import record_runs
    from pythia.tools.scoring_class import exact_outcome_clause, scored_only_clause

    test = "" if include_test else " AND NOT COALESCE(q.is_test, FALSE)"
    track = "q.track" if _has_col(con, "questions", "track") else "NULL"
    sql = f"""
        SELECT r.question_id, r.horizon_m, upper(q.iso3),
               substr(CAST(q.window_start_date AS VARCHAR), 1, 7), r.value, {track}
        FROM resolutions r JOIN questions q ON q.question_id = r.question_id
        WHERE upper(q.hazard_code) = '{HAZARD}' AND upper(q.metric) = '{METRIC}'
          AND r.value IS NOT NULL{test}
          {scored_only_clause(con, 'r')}{exact_outcome_clause(con, 'r')}
    """
    runs = record_runs(con, include_test=include_test)
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for qid, h, iso, wym, value, trk in con.execute(sql).fetchall():
        if not wym or h is None:
            continue
        b = _bucket(value)
        if b is None:
            continue
        out[(str(qid), int(h))] = {
            "iso3": str(iso), "window_ym": str(wym), "target_ym": ym_add(str(wym), int(h) - 1),
            "outcome": float(value), "outcome_bucket": b,
            "track": int(trk) if trk is not None else None,
            "record_run": runs.get(str(qid)),
        }
    return out


def _forecast_times(con, qids: Iterable[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not _table_exists(con, "forecasts_ensemble"):
        return out
    rows = con.execute(
        "SELECT question_id, MAX(created_at) FROM forecasts_ensemble "
        "WHERE NOT COALESCE(is_test, FALSE) GROUP BY 1"
    ).fetchall() if _has_col(con, "forecasts_ensemble", "is_test") else con.execute(
        "SELECT question_id, MAX(created_at) FROM forecasts_ensemble GROUP BY 1").fetchall()
    want = set(qids)
    for q, t in rows:
        if str(q) in want and t is not None:
            out[str(q)] = t
    return out


def attach_classes(con, pairs: Dict[Tuple[str, int], Dict[str, Any]], series=None) -> None:
    """Stamp ``level_bucket``, ``classes`` (a set) and the event row onto each pair."""
    from pythia.tools import escalation_events as ev
    from pythia.tools.conflict_breaks import level_bucket

    times = _forecast_times(con, {q for q, _ in pairs})
    cache: Dict[Tuple[str, str, str], Optional[int]] = {}
    try:
        series = series or ev.load_series(con)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("conflict_scorecard: no ACLED series for event classes (%s)", exc)
        series = None
    firsts = event_first_months(series) if series is not None else {}
    for (qid, h), p in pairs.items():
        known = times.get(qid) or f"{ym_add(p['window_ym'], -1)}-13"
        lb = level_bucket(con, p["iso3"], p["window_ym"], known, cache)
        p["level_bucket"] = lb
        cls = {"all"}
        if lb is not None:
            d = p["outcome_bucket"] - lb
            if d == 0:
                cls.add("stay")
            elif abs(d) == 1:
                cls.add("break1")
            if d >= 2:
                cls.add("up2")
        p["event"] = None
        kind = firsts.get((p["iso3"], p["target_ym"]))
        if kind:
            p["event"] = (kind, p["target_ym"])
            if kind == "onset":
                cls.add("onset")
        p["classes"] = cls


def event_first_months(series) -> Dict[Tuple[str, str], str]:
    """``{(iso3, first event month): 'onset' | 'escalation'}`` from the one
    event definition. An onset outranks an escalation in the same month."""
    from pythia.tools import escalation_events as ev

    out: Dict[Tuple[str, str], str] = {}
    try:
        rows = ev.build_rows(series=series)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("conflict_scorecard: event rows unavailable (%s)", exc)
        return out
    for kind in (ev.ESCALATION, ev.ONSET):
        for (iso, _k, first) in ev.episodes(rows, kind):
            if first:
                out[(iso, first)] = "onset" if kind == ev.ONSET else "escalation"
    return out


def _ensemble_names(con) -> set:
    if not _table_exists(con, "forecasts_ensemble"):
        return set()
    return {str(r[0]) for r in con.execute(
        f"SELECT DISTINCT model_name FROM forecasts_ensemble WHERE upper(hazard_code) = '{HAZARD}' "
        f"AND upper(metric) = '{METRIC}'").fetchall()}


def _vectors(con, table: str, keys: Iterable[Tuple[str, str, str]]) -> Dict[Tuple[str, str, str, int], List[float]]:
    """``{(run, qid, model, h): probs}`` from forecasts_ensemble / forecasts_raw."""
    want = set(keys)
    if not want or not _table_exists(con, table):
        return {}
    qids = sorted({k[1] for k in want})
    acc: Dict[Tuple[str, str, str, int], Dict[int, float]] = defaultdict(dict)
    for i in range(0, len(qids), 500):
        chunk = qids[i:i + 500]
        ph = ",".join("?" * len(chunk))
        for run, q, m, mi, bi, p in con.execute(
            f"SELECT run_id, question_id, model_name, month_index, bucket_index, probability "
            f"FROM {table} WHERE question_id IN ({ph}) AND probability IS NOT NULL", chunk
        ).fetchall():
            if (str(run), str(q), str(m)) not in want or mi is None or bi is None:
                continue
            acc[(str(run), str(q), str(m), int(mi))][int(bi)] = float(p)
    out = {}
    for k, d in acc.items():
        v = _normalise([d[b] for b in sorted(d)])
        if v is not None:
            out[k] = v
    return out


def load_candidates(con, pairs: Mapping[Tuple[str, int], Mapping[str, Any]],
                    include_test: bool = False) -> Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]:
    """``{candidate: {(qid, h): {rps, probs, source}}}``."""
    if not pairs:
        return {}
    test = "" if include_test or not _has_col(con, "scores", "is_test") else \
        " AND NOT COALESCE(s.is_test, FALSE)"
    qids = sorted({q for q, _ in pairs})
    raw: Dict[Tuple[str, str, int], Dict[Optional[str], float]] = defaultdict(dict)
    for i in range(0, len(qids), 500):
        chunk = qids[i:i + 500]
        ph = ",".join("?" * len(chunk))
        for q, h, m, v, run in con.execute(
            f"SELECT s.question_id, s.horizon_m, s.model_name, s.value, s.run_id FROM scores s "
            f"WHERE s.score_type = 'crps' AND s.value IS NOT NULL AND s.question_id IN ({ph}){test}",
            chunk,
        ).fetchall():
            if (str(q), int(h)) not in pairs:
                continue
            raw[(str(m), str(q), int(h))][None if run is None else str(run)] = float(v)
    # choose the run per (model, qid, h): the forecast of record, else the latest.
    chosen: Dict[Tuple[str, str, int], Tuple[Optional[str], float]] = {}
    for (m, q, h), by_run in raw.items():
        rec = pairs[(q, h)].get("record_run")
        if rec in by_run:
            chosen[(m, q, h)] = (rec, by_run[rec])
        elif None in by_run:
            chosen[(m, q, h)] = (None, by_run[None])
        else:
            run = max(by_run)
            chosen[(m, q, h)] = (run, by_run[run])
    ens = _ensemble_names(con)
    ens_keys = {(r, q, m) for (m, q, _h), (r, _v) in chosen.items() if r is not None and m in ens}
    raw_keys = {(r, q, m) for (m, q, _h), (r, _v) in chosen.items() if r is not None and m not in ens}
    vec = _vectors(con, "forecasts_ensemble", ens_keys)
    vec.update(_vectors(con, "forecasts_raw", raw_keys))
    base: Dict[Tuple[str, int, str], List[float]] = {}
    if _table_exists(con, "baseline_scored_forecasts"):
        for q, h, m, js in con.execute(
            "SELECT question_id, horizon_m, model_name, spd_json FROM baseline_scored_forecasts "
            "WHERE upper(metric) = ?", [METRIC]
        ).fetchall():
            v = _parse_vector(js)
            if v is not None:
                base[(str(q), int(h), str(m))] = v
    out: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = defaultdict(dict)
    for (m, q, h), (run, v) in chosen.items():
        probs = vec.get((run, q, m, h)) if run is not None else base.get((q, h, m))
        source = "reference" if m.startswith("__ext_") else "production"
        out[m][(q, h)] = {"rps": v, "probs": probs, "source": source, "run": run}
    _add_primary(con, pairs, out)
    _add_hindcast(con, pairs, out)
    return dict(out)


def _add_primary(con, pairs, out) -> None:
    from pythia import primary_aggregate as pa

    stamps = pa.load_stamps(con)
    for (q, h), p in pairs.items():
        run = p.get("record_run")
        avail = [m for m, d in out.items() if (q, h) in d and d[(q, h)].get("run") == run]
        if not avail:
            continue
        pick = pa.primary_for(stamps, run, q, HAZARD, METRIC, p.get("track"), avail)
        if pick and pick in out:
            rec = dict(out[pick][(q, h)])
            rec["source"] = f"primary:{pick}"
            out[PRIMARY][(q, h)] = rec


def _add_hindcast(con, pairs, out) -> None:
    if not _table_exists(con, "hindcast_forecasts"):
        return
    try:
        rows = con.execute(
            "SELECT question_id, horizon_m, model_id, variant, probs_json, hindcast_run_id "
            "FROM hindcast_forecasts WHERE probs_json IS NOT NULL "
            "AND NOT COALESCE(is_test, FALSE) AND COALESCE(eligible, TRUE)"
        ).fetchall()
    except Exception as exc:  # noqa: BLE001
        LOG.warning("conflict_scorecard: hindcast_forecasts unreadable (%s)", exc)
        return
    newest: Dict[Tuple[str, str, str, int], Tuple[str, List[float]]] = {}
    for q, h, model, variant, js, hrun in rows:
        key = (str(variant), str(model), str(q), int(h))
        if (str(q), int(h)) not in pairs:
            continue
        v = _parse_vector(js)
        if v is None:
            continue
        if key not in newest or str(hrun) > newest[key][0]:
            newest[key] = (str(hrun), v)
    for (variant, model, q, h), (_run, v) in newest.items():
        r = rps(v, pairs[(q, h)]["outcome_bucket"])
        if r is None:
            continue
        out[f"hindcast:{variant}:{model}"][(q, h)] = {"rps": r, "probs": v, "source": "hindcast"}


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def _mass_up2(probs: Optional[Sequence[float]], level: Optional[int]) -> Optional[float]:
    if probs is None or level is None:
        return None
    return float(sum(probs[level + 2:])) if level + 2 < len(probs) else 0.0


def _p_realised(probs: Optional[Sequence[float]], j: int) -> Optional[float]:
    if probs is None or j is None or j >= len(probs):
        return None
    return float(probs[j])


def _mean(xs: Sequence[Optional[float]]) -> Optional[float]:
    v = [x for x in xs if x is not None]
    return sum(v) / len(v) if v else None


def score(pairs: Mapping[Tuple[str, int], Mapping[str, Any]],
          cands: Mapping[str, Mapping[Tuple[str, int], Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    ref = cands.get(REF, {})
    prim = cands.get(PRIMARY, {})
    for name in sorted(cands):
        recs = cands[name]
        source = next(iter(recs.values()))["source"].split(":")[0] if recs else ""
        for cls in CLASSES:
            keys = [k for k in recs if cls in pairs[k].get("classes", {"all"})]
            if not keys:
                continue
            row: Dict[str, Any] = {
                "candidate": name, "source": source, "outcome_class": cls,
                "n_pairs": len(keys),
                "n_countries": len({pairs[k]["iso3"] for k in keys}),
                "n_questions": len({k[0] for k in keys}),
                "mean_rps": _mean([recs[k]["rps"] for k in keys]),
                "mean_p_realised": _mean([_p_realised(recs[k].get("probs"), pairs[k]["outcome_bucket"])
                                          for k in keys]),
                "mean_mass_up2": _mean([_mass_up2(recs[k].get("probs"), pairs[k].get("level_bucket"))
                                        for k in keys]),
            }
            for tag, comp, self_name in (("ref_pool_v2", ref, REF), ("primary", prim, PRIMARY)):
                pref = "diff_vs_" + tag
                if name == self_name:
                    row.update({pref: None, pref + "_lo90": None, pref + "_hi90": None,
                                f"n_paired_{tag}": 0, f"mdd_vs_{tag}": None,
                                f"more_pairs_needed_vs_{tag}": None, f"verdict_vs_{tag}": "self"})
                    continue
                by_c: Dict[str, List[float]] = defaultdict(list)
                for k in keys:
                    if k in comp:
                        by_c[pairs[k]["iso3"]].append(recs[k]["rps"] - comp[k]["rps"])
                n = sum(len(v) for v in by_c.values())
                mean, lo, hi = cluster_ci(by_c)
                mdd, need = power(lo, hi, n, target_for(cls))
                row.update({pref: mean, pref + "_lo90": lo, pref + "_hi90": hi,
                            f"n_paired_{tag}": n, f"mdd_vs_{tag}": mdd,
                            f"more_pairs_needed_vs_{tag}": need,
                            f"verdict_vs_{tag}": verdict(mean, lo, hi, n, mdd)})
            rows.append(row)
    return rows


def case_review(pairs: Mapping[Tuple[str, int], Mapping[str, Any]],
                cands: Mapping[str, Mapping[Tuple[str, int], Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    """One row per (episode, candidate) on the forecast made the month before."""
    best: Dict[Tuple[str, str, str], Tuple[str, int]] = {}
    for (q, h), p in pairs.items():
        ev = p.get("event")
        if not ev or not ev[1] or p["target_ym"] != ev[1]:
            continue
        key = (ev[0], p["iso3"], ev[1])
        if key not in best or h < best[key][1]:
            best[key] = (q, h)
    out: List[Dict[str, Any]] = []
    for (kind, iso, em), (q, h) in sorted(best.items()):
        p = pairs[(q, h)]
        for name in sorted(cands):
            rec = cands[name].get((q, h))
            if rec is None:
                continue
            out.append({
                "kind": kind, "iso3": iso, "event_month": em, "question_id": q, "horizon_m": h,
                "level_bucket": p.get("level_bucket"), "realised_bucket": p["outcome_bucket"],
                "candidate": name,
                "p_realised": _p_realised(rec.get("probs"), p["outcome_bucket"]),
                "mass_up2": _mass_up2(rec.get("probs"), p.get("level_bucket")),
                "rps": rec["rps"],
            })
    return out


def build(con, include_test: bool = False) -> Dict[str, Any]:
    pairs = load_pairs(con, include_test=include_test)
    attach_classes(con, pairs)
    cands = load_candidates(con, pairs, include_test=include_test)
    rows = score(pairs, cands)
    cases = case_review(pairs, cands)
    class_counts = {c: sum(1 for p in pairs.values() if c in p.get("classes", ())) for c in CLASSES}
    return {
        "n_pairs": len(pairs), "n_questions": len({q for q, _ in pairs}),
        "n_countries": len({p["iso3"] for p in pairs.values()}),
        "class_counts": class_counts, "rows": rows, "cases": cases,
        "settings": {"reference": REF, "min_pairs": MIN_PAIRS, "target_diff_all": TARGET_DIFF_ALL,
                     "target_diff_breaks": TARGET_DIFF_BREAKS, "cannot_judge_mdd": CANNOT_JUDGE_MDD,
                     "bootstrap": BOOTSTRAP, "seed": SEED, "resample_unit": "country"},
    }


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def _f(x: Any, nd: int = 4) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _diff(row: Mapping[str, Any], tag: str) -> str:
    m = row.get(f"diff_vs_{tag}")
    if m is None:
        return "-"
    lo, hi = row.get(f"diff_vs_{tag}_lo90"), row.get(f"diff_vs_{tag}_hi90")
    rng = f" [{lo:+.4f}, {hi:+.4f}]" if lo is not None and hi is not None else ""
    return f"{m:+.4f}{rng} {row.get(f'verdict_vs_{tag}')}"


def render_markdown(result: Mapping[str, Any], max_candidates: int = 40) -> str:
    lines = ["# Conflict scorecard (ACE / FATALITIES)", ""]
    lines.append(
        f"{result['n_pairs']} resolved question-horizons, {result['n_questions']} questions, "
        f"{result['n_countries']} countries. Pairs by class: "
        + ", ".join(f"{CLASS_LABELS[c]} {result['class_counts'].get(c, 0)}" for c in CLASSES) + ".")
    lines += ["",
              "Differences are candidate minus comparator in mean RPS (negative is better), with 90% "
              "intervals from resampling countries. `cannot yet judge`: the interval spans zero and the "
              f"smallest difference the sample could detect exceeds {CANNOT_JUDGE_MDD}. `too few`: under "
              f"{MIN_PAIRS} pairs. `more pairs` is the further pairs needed to detect {TARGET_DIFF_ALL} "
              f"(all months) or {TARGET_DIFF_BREAKS} (other classes) against the reference pool.", ""]
    rows = result["rows"]
    order = sorted({r["candidate"] for r in rows},
                   key=lambda c: (c not in (PRIMARY, REF), c.startswith("__ext_"), c))[:max_candidates]
    for cls in CLASSES:
        sub = [r for r in rows if r["outcome_class"] == cls and r["candidate"] in order]
        if not sub:
            continue
        lines += [f"## {CLASS_LABELS[cls].capitalize()}", "",
                  "| candidate | pairs | countries | RPS | P(realised) | mass 2+ up | vs ref_pool_v2 | "
                  "more pairs | vs published primary |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(sub, key=lambda r: order.index(r["candidate"])):
            lines.append(
                f"| {r['candidate']} | {r['n_pairs']} | {r['n_countries']} | {_f(r['mean_rps'])} | "
                f"{_f(r['mean_p_realised'], 3)} | {_f(r['mean_mass_up2'], 3)} | {_diff(r, 'ref_pool_v2')} | "
                f"{_f(r.get('more_pairs_needed_vs_ref_pool_v2'))} | {_diff(r, 'primary')} |")
        lines.append("")
    cases = result["cases"]
    lines += ["## Case review: onsets and major escalations", ""]
    if not cases:
        lines.append("No onset or major escalation fell in a month a resolved question covered.")
    else:
        lines.append("What each candidate gave the realised bucket and two or more buckets up, on the "
                     "forecast made the month before (horizon shown).")
        lines.append("")
        lines += ["| event | country | month | horizon | level -> realised | candidate | P(realised) | "
                  "mass 2+ up |", "|---|---|---|---|---|---|---|---|"]
        for c in cases:
            if c["candidate"] not in (PRIMARY, REF) and not c["candidate"].startswith(("hindcast:", "sibyl")):
                continue
            lines.append(f"| {c['kind']} | {c['iso3']} | {c['event_month']} | {c['horizon_m']} | "
                         f"{_f(c['level_bucket'])} -> {c['realised_bucket']} | {c['candidate']} | "
                         f"{_f(c['p_realised'], 3)} | {_f(c['mass_up2'], 3)} |")
        lines.append("")
        lines.append("Every candidate is in `conflict_scorecard_cases.csv`.")
    return "\n".join(lines) + "\n"


def write_outputs(result: Mapping[str, Any], out_dir: Path) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": out_dir / "conflict_scorecard.csv",
        "cases": out_dir / "conflict_scorecard_cases.csv",
        "md": out_dir / "conflict_scorecard.md",
        "json": out_dir / "conflict_scorecard.json",
    }
    with paths["csv"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in result["rows"]:
            w.writerow(r)
    with paths["cases"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CASE_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in result["cases"]:
            w.writerow(r)
    paths["md"].write_text(render_markdown(result), encoding="utf-8")
    paths["json"].write_text(json.dumps(summary_json(result), indent=2, default=str), encoding="utf-8")
    return paths


def summary_json(result: Mapping[str, Any]) -> Dict[str, Any]:
    """The compact form ``monthly_report_inputs.json`` carries: the comparators,
    every candidate's all-months and break rows, and the case count."""
    keep = [r for r in result["rows"] if r["outcome_class"] in CLASSES]
    return {
        "n_pairs": result["n_pairs"], "n_questions": result["n_questions"],
        "n_countries": result["n_countries"], "class_counts": result["class_counts"],
        "settings": result["settings"], "fields": list(FIELDS),
        "rows": keep, "n_case_rows": len(result["cases"]),
        "cases": [c for c in result["cases"] if c["candidate"] in (PRIMARY, REF)],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--include-test", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    import duckdb

    con = duckdb.connect(args.db, read_only=True)
    try:
        result = build(con, include_test=args.include_test)
    finally:
        con.close()
    paths = write_outputs(result, Path(args.out_dir))
    print(f"conflict scorecard: {result['n_pairs']} pairs, {len(result['rows'])} rows -> {paths['md']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
