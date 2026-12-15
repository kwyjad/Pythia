# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""/v1/forecasts/overview: every forecast of one run, for "All forecasts".

One row per question the run forecast (or, with ``run=all``, per question
from its forecast of record), carrying what the page shows: the expected
figure in the peak month of Fred's published forecast, the multiple of the
country's usual level, the change in the most likely figure since the
previous run that forecast the same question concept, whether this run's
report flagged it, the figure per 1,000 people, and, for a run that is not
the latest, a verdict on how the forecast did against the usual level.

Everything is read, nothing is estimated: a value that cannot be read is
null. Every table is test-filtered. Rows are capped (``_MAX_ROWS``).
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query

from pythia.api.core import (
    _bucket_centroids,
    _con,
    _country_name,
    _execute,
    _heavy,
    _population,
    _rows_from_cursor,
    _table_exists,
    _table_has_columns,
    _test_filter,
)

logger = logging.getLogger(__name__)

router = APIRouter()

#: About 200 questions a run and about 1,200 question concepts in all; the
#: cap is a ceiling, never a page size.
_MAX_ROWS = 5_000
#: Runs listed in the picker.
_MAX_RUNS = 60
#: A run id the picker can name, or one of the two keywords.
_RUN_RE = re.compile(r"^fc_\d{6,12}$")
_QID_RE = re.compile(r"^[A-Za-z0-9_\-]{3,80}$")
#: Below this usual level a multiple is meaningless (compute_deviation's floor).
_RATIO_MIN_BASERATE = 1.0
#: Skill (1 - error / usual error) at or beyond which a question is called
#: better or worse than the usual level; between them it is close.
VERDICT_MARGIN = 0.05
_CLIMATOLOGY = "__ext_climatology"

def _dashboard_preference() -> tuple:
    """The order the home page, the report and the map use: the simple
    average first, then BayesMC, then the single model (interpreter/names.py
    AGGREGATE_PREFERENCE, owner decision 2026-08-10, kept in the Dec 2026
    review). A map override (the anchored blend for conflict deaths) still
    comes first through primary_for. Until Dec 2026 this page took BayesMC
    first, so Pakistan hunger read 1.85x here and 2.0x on the home page."""
    try:
        from interpreter.names import AGGREGATE_PREFERENCE  # noqa: PLC0415

        return tuple(AGGREGATE_PREFERENCE)
    except Exception:  # noqa: BLE001
        return ("ensemble_mean_v2", "ensemble_bayesmc_v2", "track2_flash")


_PREFERENCE = _dashboard_preference()


def question_verdict(model_error: Optional[float], usual_error: Optional[float]) -> Optional[str]:
    """``better`` / ``close`` / ``worse`` from one question's mean error and the
    usual level's on the same months, or None when either is missing."""
    if model_error is None or usual_error is None:
        return None
    m, u = float(model_error), float(usual_error)
    if u <= 0:
        return "close" if m <= 1e-9 else "worse"
    skill = 1.0 - m / u
    if skill >= VERDICT_MARGIN:
        return "better"
    if skill <= -VERDICT_MARGIN:
        return "worse"
    return "close"


def _window_from_qid(qid: str) -> Optional[str]:
    match = re.search(r"_(\d{4}-\d{2})$", str(qid or ""))
    return match.group(1) if match else None


def _add_months(ym: Optional[str], n: int) -> Optional[str]:
    try:
        y, m = int(str(ym)[:4]), int(str(ym)[5:7])
    except (TypeError, ValueError):
        return None
    total = y * 12 + (m - 1) + n
    return f"{total // 12:04d}-{total % 12 + 1:02d}"


def _has_col(con, table: str, col: str) -> bool:
    return _table_has_columns(con, table, [col])


def _list_runs(con, include_test: bool) -> List[Dict[str, Any]]:
    has_test = _has_col(con, "forecasts_ensemble", "is_test")
    test = _test_filter(include_test, "fe") if has_test else ""
    is_test = "BOOL_OR(COALESCE(fe.is_test, FALSE))" if has_test else "FALSE"
    rows = _rows_from_cursor(_execute(
        con,
        f"""
        SELECT fe.run_id, COUNT(DISTINCT fe.question_id) AS n_questions,
               MIN(fe.question_id) AS sample_qid, {is_test} AS is_test
        FROM forecasts_ensemble fe
        WHERE fe.run_id LIKE 'fc\\_%' ESCAPE '\\' {test}
        GROUP BY fe.run_id
        ORDER BY fe.run_id DESC
        LIMIT {_MAX_RUNS}
        """,
    ))
    out = []
    for r in rows:
        first = _window_from_qid(r.get("sample_qid"))
        out.append({
            "run_id": r.get("run_id"),
            "n_questions": int(r.get("n_questions") or 0),
            "window_first": first,
            "window_last": _add_months(first, 5) if first else None,
            "is_test": bool(r.get("is_test")),
        })
    return out


def _target_pairs(con, run: str, include_test: bool, question_id: Optional[str]) -> List[Tuple[str, str]]:
    """(run_id, question_id) pairs the page lists."""
    test = _test_filter(include_test, "fe") if _has_col(con, "forecasts_ensemble", "is_test") else ""
    qfilter = "AND fe.question_id = ?" if question_id else ""
    if run == "all":
        params: List[Any] = [question_id] if question_id else []
        rows = _execute(
            con,
            f"""
            SELECT fe.question_id, MAX(fe.run_id) AS run_id
            FROM forecasts_ensemble fe
            WHERE fe.run_id IS NOT NULL AND fe.run_id <> '' {test} {qfilter}
            GROUP BY fe.question_id
            ORDER BY fe.question_id
            LIMIT {_MAX_ROWS + 1}
            """,
            params,
        ).fetchall()
        return [(str(r[1]), str(r[0])) for r in rows]
    params = [run] + ([question_id] if question_id else [])
    rows = _execute(
        con,
        f"""
        SELECT DISTINCT fe.question_id FROM forecasts_ensemble fe
        WHERE fe.run_id = ? {test} {qfilter}
        ORDER BY fe.question_id
        LIMIT {_MAX_ROWS + 1}
        """,
        params,
    ).fetchall()
    return [(run, str(r[0])) for r in rows]


def _in_list(values: List[str]) -> str:
    return ", ".join("?" for _ in values) or "NULL"


def _question_meta(con, qids: List[str], include_test: bool) -> Dict[str, Dict[str, Any]]:
    want = ["question_id", "iso3", "hazard_code", "metric", "wording", "track",
            "window_start_date", "hs_run_id", "status"]
    have = [c for c in want if _has_col(con, "questions", c)]
    rows = _rows_from_cursor(_execute(
        con,
        f"SELECT {', '.join(have)} FROM questions WHERE question_id IN ({_in_list(qids)})",
        qids,
    ))
    return {str(r["question_id"]): r for r in rows}


def _run_tracks(con, pairs: List[Tuple[str, str]]) -> Dict[Tuple[str, str], int]:
    """The track each run gave the question (run_questions), where recorded."""
    if not _table_exists(con, "run_questions") or not _has_col(con, "run_questions", "forecaster_run_id"):
        return {}
    runs = sorted({p[0] for p in pairs})
    rows = _execute(
        con,
        f"SELECT forecaster_run_id, question_id, track FROM run_questions "
        f"WHERE forecaster_run_id IN ({_in_list(runs)}) AND track IS NOT NULL",
        runs,
    ).fetchall()
    return {(str(r[0]), str(r[1])): int(r[2]) for r in rows}


def _forecast_rows(con, pairs: List[Tuple[str, str]], include_test: bool):
    """{(run, qid): {model: {month: {bucket: prob}}}} for the aggregates."""
    runs = sorted({p[0] for p in pairs})
    qids = sorted({p[1] for p in pairs})
    test = _test_filter(include_test, "fe") if _has_col(con, "forecasts_ensemble", "is_test") else ""
    status = ("AND LOWER(COALESCE(CAST(fe.status AS VARCHAR), 'ok')) = 'ok'"
              if _has_col(con, "forecasts_ensemble", "status") else "")
    rows = _execute(
        con,
        f"""
        SELECT fe.run_id, fe.question_id, fe.model_name, fe.month_index, fe.bucket_index,
               fe.probability
        FROM forecasts_ensemble fe
        WHERE fe.run_id IN ({_in_list(runs)}) AND fe.question_id IN ({_in_list(qids)})
          AND fe.month_index IS NOT NULL AND fe.bucket_index IS NOT NULL
          AND fe.probability IS NOT NULL {status} {test}
        """,
        runs + qids,
    ).fetchall()
    wanted = set(pairs)
    out: Dict[Tuple[str, str], Dict[str, Dict[int, Dict[int, float]]]] = {}
    for run_id, qid, model, month, bucket, prob in rows:
        key = (str(run_id), str(qid))
        if key not in wanted:
            continue
        out.setdefault(key, {}).setdefault(str(model), {}).setdefault(int(month), {})[int(bucket)] = float(prob)
    return out


def _choose_model(stamps, run_id, qid, meta, available) -> Optional[str]:
    try:
        from pythia.primary_aggregate import primary_for

        window = str(meta.get("window_start_date") or "")[:7] or _window_from_qid(qid)
        chosen = primary_for(stamps, run_id, qid, meta.get("hazard_code"), meta.get("metric"),
                             meta.get("track"), available, base=_PREFERENCE, window=window)
        if chosen:
            return chosen
    except Exception:  # noqa: BLE001 - fall back to the default chain
        logger.debug("primary_for failed", exc_info=True)
    for name in _PREFERENCE:
        if name in available:
            return name
    return None


def _peak(metric: str, hazard: str, months: Dict[int, Dict[int, float]], centroid_cache, con,
          peak_horizon: Optional[int] = None):
    """(expected value in the peak month, peak month index, binary flag).

    The peak month is the deviation table's ``peak_horizon`` (the month with
    the largest chance above the size worth acting on, earliest on ties: the
    month the home and country pages name), else the month with the largest
    expected value (yes/no: the largest chance of an alert)."""
    if str(metric).upper() == "EVENT_OCCURRENCE":
        best = None
        for m in sorted(months):
            p = months[m].get(1)
            if p is not None and (best is None or p > best[0] + 1e-12):
                best = (p, m)
        return (best[0], best[1], True) if best else (None, None, True)
    key = (str(metric).upper(), str(hazard).upper())
    if key not in centroid_cache:
        n = max((len(b) for b in months.values()), default=0)
        centroid_cache[key] = _bucket_centroids(con, key[0], key[1], n) if n else []
    cents = centroid_cache[key]
    if not cents:
        return None, None, False
    def ev(m: int) -> float:
        return sum(p * (cents[b - 1] if 0 < b <= len(cents) else 0.0) for b, p in months[m].items())

    if peak_horizon is not None and int(peak_horizon) in months:
        return ev(int(peak_horizon)), int(peak_horizon), False
    best = None
    for m in sorted(months):
        value = ev(m)
        if best is None or value > best[0] + 1e-9:
            best = (value, m)
    return (best[0], best[1], False) if best else (None, None, False)


def _deviation(con, runs: List[str], include_test: bool):
    """{(run, qid): {model: row}} plus a concept index for previous runs."""
    if not _table_exists(con, "forecast_deviation"):
        return {}
    want = ["log_ev_ratio", "eiv_baserate", "p50_peak", "score_family", "peak_horizon",
            "excess_nominal", "movement_threshold"]
    have = [c for c in want if _has_col(con, "forecast_deviation", c)]
    cols = ", ".join(f"fd.{c}" for c in have)
    test = _test_filter(include_test, "fd") if _has_col(con, "forecast_deviation", "is_test") else ""
    rows = _rows_from_cursor(_execute(
        con,
        f"""
        SELECT fd.run_id, fd.question_id, fd.model_name, UPPER(fd.iso3) AS iso3,
               UPPER(fd.hazard_code) AS hazard_code, UPPER(fd.metric) AS metric{', ' + cols if cols else ''}
        FROM forecast_deviation fd
        WHERE fd.run_id IN ({_in_list(runs)}) {test}
        """,
        runs,
    ))
    out: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        out.setdefault((str(r["run_id"]), str(r["question_id"])), {})[str(r["model_name"])] = r
    return out


def _pick_dev(models: Dict[str, Dict[str, Any]], chosen: Optional[str]) -> Optional[Dict[str, Any]]:
    if not models:
        return None
    if chosen and chosen in models:
        return models[chosen]
    for name in _PREFERENCE:
        if name in models:
            return models[name]
    return next(iter(models.values()))


def _ratio(dev: Optional[Dict[str, Any]]) -> Optional[float]:
    if not dev:
        return None
    ler, base = dev.get("log_ev_ratio"), dev.get("eiv_baserate")
    if (dev.get("score_family") or "spd") != "spd" or ler is None or base is None:
        return None
    if float(base) < _RATIO_MIN_BASERATE:
        return None
    return math.exp(float(ler))


#: A usual level below this share of the size worth planning for (the
#: metric's movement threshold: 50,000 people, 100 deaths) is "near zero":
#: a multiple of it is large and says little. Ecuador floods read 52 times
#: usual on a usual level of 7,560 people (Dec 2026 review).
_SMALL_USUAL_SHARE = 0.2


def _usual_level_small(dev: Optional[Dict[str, Any]]) -> Optional[bool]:
    """True when the ratio rests on a usual level near zero; None when unknown."""
    if not dev or (dev.get("score_family") or "spd") != "spd":
        return None
    base, thr = dev.get("eiv_baserate"), dev.get("movement_threshold")
    if base is None or thr is None or float(thr) <= 0:
        return None
    return float(base) < _SMALL_USUAL_SHARE * float(thr)


def _flagged(con, runs: List[str], include_test: bool) -> Dict[str, Tuple[set, set]]:
    """{run: (question ids, (iso3, hazard, metric) concepts)} the run's report listed."""
    if not runs or not _table_exists(con, "interpretations"):
        return {}
    rows = _rows_from_cursor(_execute(
        con,
        f"""
        SELECT run_id, content_json FROM (
            SELECT run_id, content_json, ROW_NUMBER() OVER (
                PARTITION BY run_id ORDER BY version DESC) AS rn
            FROM interpretations
            WHERE kind = 'combined' AND status = 'ok' AND run_id IN ({_in_list(runs)})
              {_test_filter(include_test)}
        ) WHERE rn = 1
        """,
        runs,
    ))
    out: Dict[str, Tuple[set, set]] = {}
    for r in rows:
        try:
            content = json.loads(r.get("content_json") or "{}")
        except (TypeError, ValueError):
            continue
        qids, concepts = set(), set()
        for e in content.get("attention") or []:
            if not isinstance(e, dict):
                continue
            qids.update(str(q) for q in (e.get("question_ids") or []) if q)
            concepts.add((str(e.get("iso3") or "").upper(), str(e.get("hazard_code") or "").upper(),
                          str(e.get("metric") or "").upper()))
        out[str(r["run_id"])] = (qids, concepts)
    return out


def _scores(con, pairs: List[Tuple[str, str]], chosen: Dict[Tuple[str, str], str], include_test: bool):
    """{(run, qid): {"months": [...], "model_error", "usual_error", "verdict"}}."""
    if not pairs or not _table_exists(con, "scores"):
        return {}
    qids = sorted({p[1] for p in pairs})
    test = _test_filter(include_test, "s") if _has_col(con, "scores", "is_test") else ""
    try:
        from pythia.tools.scoring_class import scored_only_clause

        scored = scored_only_clause(con, "s") if _table_exists(con, "resolutions") else ""
    except Exception:  # noqa: BLE001
        scored = ""
    rows = _execute(
        con,
        f"""
        SELECT s.run_id, s.question_id, s.model_name, s.horizon_m, s.value
        FROM scores s
        WHERE s.score_type = 'brier' AND s.question_id IN ({_in_list(qids)})
          AND s.value IS NOT NULL {test} {scored}
        """,
        qids,
    ).fetchall()
    clim: Dict[Tuple[str, int], float] = {}
    model: Dict[Tuple[str, str, str], Dict[int, float]] = {}
    for run_id, qid, name, h, v in rows:
        if name == _CLIMATOLOGY:
            clim[(str(qid), int(h))] = float(v)
        elif run_id:
            model.setdefault((str(run_id), str(qid), str(name)), {})[int(h)] = float(v)
    out = {}
    for pair in pairs:
        name = chosen.get(pair)
        by_h = model.get((pair[0], pair[1], name or ""), {})
        months = []
        for h in sorted(by_h):
            u = clim.get((pair[1], h))
            if u is None:
                continue
            months.append({"horizon_m": h, "model_error": by_h[h], "usual_error": u})
        if not months:
            out[pair] = {"months": [], "model_error": None, "usual_error": None, "verdict": None}
            continue
        m = sum(x["model_error"] for x in months) / len(months)
        u = sum(x["usual_error"] for x in months) / len(months)
        out[pair] = {"months": months, "model_error": m, "usual_error": u,
                     "verdict": question_verdict(m, u)}
    return out


def _previous_p50(con, rows: List[Dict[str, Any]], include_test: bool) -> Dict[Tuple[str, str], Optional[float]]:
    """Most likely figure of the previous production run that forecast the
    same (country, hazard, measure), at that run's own peak month."""
    if not rows or not _table_exists(con, "forecast_deviation") or not _has_col(con, "forecast_deviation", "p50_peak"):
        return {}
    newest = max(str(r["run_id"]) for r in rows)
    test = _test_filter(include_test, "fd") if _has_col(con, "forecast_deviation", "is_test") else ""
    hist = _rows_from_cursor(_execute(
        con,
        f"""
        SELECT fd.run_id, fd.question_id, fd.model_name, UPPER(fd.iso3) AS iso3,
               UPPER(fd.hazard_code) AS hazard_code, UPPER(fd.metric) AS metric, fd.p50_peak
        FROM forecast_deviation fd
        WHERE fd.run_id IS NOT NULL AND fd.run_id < ? AND fd.p50_peak IS NOT NULL {test}
        """,
        [newest],
    ))
    by_concept: Dict[Tuple[str, str, str], Dict[str, Dict[str, float]]] = {}
    for h in hist:
        key = (h["iso3"], h["hazard_code"], h["metric"])
        by_concept.setdefault(key, {}).setdefault(str(h["run_id"]), {})[str(h["model_name"])] = float(h["p50_peak"])
    out = {}
    for r in rows:
        key = (str(r["iso3"]).upper(), str(r["hazard_code"]).upper(), str(r["metric"]).upper())
        runs = by_concept.get(key, {})
        earlier = sorted((rid for rid in runs if rid < str(r["run_id"])), reverse=True)
        value = None
        if earlier:
            models = runs[earlier[0]]
            pick = r.get("model") if r.get("model") in models else next(
                (n for n in _PREFERENCE if n in models), next(iter(models)))
            value = models.get(pick)
        out[(str(r["run_id"]), str(r["question_id"]))] = value
    return out


@router.get("/v1/forecasts/overview")
@_heavy
def forecasts_overview(
    run: str = Query("latest"),
    question_id: Optional[str] = Query(None),
    include_test: bool = Query(False),
):
    """Every forecast of one run (``run=fc_<id>``, ``latest`` or ``all``)."""
    run = (run or "latest").strip()
    if run not in ("latest", "all") and not _RUN_RE.match(run):
        raise HTTPException(status_code=400, detail="run must be latest, all or a forecaster run id")
    if question_id is not None and not _QID_RE.match(question_id):
        raise HTTPException(status_code=400, detail="invalid question_id")
    out: Dict[str, Any] = {"runs": [], "run": None, "latest_run": None, "is_latest": False,
                           "rows": [], "truncated": False, "verdict_margin": VERDICT_MARGIN}
    con = _con()
    if not _table_exists(con, "forecasts_ensemble") or not _table_exists(con, "questions"):
        return out
    runs = _list_runs(con, include_test)
    out["runs"] = runs
    latest = runs[0]["run_id"] if runs else None
    out["latest_run"] = latest
    if run == "latest":
        if not latest:
            return out
        run = latest
    out["run"] = run
    out["is_latest"] = run == latest

    pairs = _target_pairs(con, run, include_test, question_id)
    if len(pairs) > _MAX_ROWS:
        pairs = pairs[:_MAX_ROWS]
        out["truncated"] = True
    if not pairs:
        return out
    qids = sorted({p[1] for p in pairs})
    meta = _question_meta(con, qids, include_test)
    tracks = _run_tracks(con, pairs)
    fcast = _forecast_rows(con, pairs, include_test)
    try:
        from pythia.primary_aggregate import load_stamps

        stamps = load_stamps(con)
    except Exception:  # noqa: BLE001
        stamps = {}
    pair_runs = sorted({p[0] for p in pairs})
    devs = _deviation(con, pair_runs, include_test)
    flags = _flagged(con, pair_runs, include_test)
    centroid_cache: Dict[Tuple[str, str], List[float]] = {}

    rows: List[Dict[str, Any]] = []
    chosen: Dict[Tuple[str, str], str] = {}
    for pair in pairs:
        run_id, qid = pair
        m = meta.get(qid)
        if not m:
            continue
        track = tracks.get(pair, m.get("track"))
        meta_track = dict(m, track=track)
        models = fcast.get(pair, {})
        model = _choose_model(stamps, run_id, qid, meta_track, list(models)) if models else None
        if model:
            chosen[pair] = model
        dev = _pick_dev(devs.get(pair, {}), model)
        expected, peak_idx, binary = (None, None, str(m.get("metric") or "").upper() == "EVENT_OCCURRENCE")
        if model:
            expected, peak_idx, binary = _peak(str(m.get("metric") or ""), str(m.get("hazard_code") or ""),
                                               models[model], centroid_cache, con,
                                               (dev or {}).get("peak_horizon"))
        window = str(m.get("window_start_date") or "")[:7] or _window_from_qid(qid)
        iso3 = str(m.get("iso3") or "").upper()
        pop = _population(iso3)
        qset, cset = flags.get(run_id, (set(), set()))
        concept = (iso3, str(m.get("hazard_code") or "").upper(), str(m.get("metric") or "").upper())
        rows.append({
            "question_id": qid,
            "run_id": run_id,
            "hs_run_id": m.get("hs_run_id"),
            "iso3": iso3,
            "country_name": _country_name(iso3) or None,
            "hazard_code": m.get("hazard_code"),
            "metric": m.get("metric"),
            "wording": m.get("wording"),
            "status": m.get("status"),
            "track": track,
            "window_start": window,
            "window_end": _add_months(window, 5) if window else None,
            "model": model,
            "is_binary": binary,
            "expected_peak": expected,
            "peak_month": _add_months(window, int(peak_idx) - 1) if window and peak_idx else None,
            "per_1000": (expected / pop * 1000.0) if (expected is not None and pop and not binary) else None,
            "usual_level_ratio": _ratio(dev),
            # The report's ordering: expected people (or deaths) above the
            # usual level, in the published forecast (All forecasts sorts on
            # this by default since Dec 2026).
            "expected_excess": (dev.get("excess_nominal") if dev and not binary else None),
            "usual_level": (dev.get("eiv_baserate") if dev and not binary else None),
            "usual_level_small": _usual_level_small(dev) if not binary else None,
            "p50_peak": dev.get("p50_peak") if dev else None,
            "flagged": qid in qset or concept in cset,
        })

    prev = _previous_p50(con, rows, include_test)
    for r in rows:
        before = prev.get((r["run_id"], r["question_id"]))
        r["previous_p50_peak"] = before
        r["change_p50"] = (float(r["p50_peak"]) - float(before)
                           if r.get("p50_peak") is not None and before is not None else None)

    # A verdict only where outcomes can exist: never for the latest run's own
    # forecasts in the table (the page hides the column there too).
    want_scores = question_id is not None or not out["is_latest"]
    if want_scores:
        score_pairs = [(r["run_id"], r["question_id"]) for r in rows
                       if question_id is not None or r["run_id"] != latest]
        sc = _scores(con, score_pairs, chosen, include_test)
        for r in rows:
            key = (r["run_id"], r["question_id"])
            if key in sc:
                r["score"] = sc[key]
    out["rows"] = rows
    return out
