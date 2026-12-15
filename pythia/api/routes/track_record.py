# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""/v1/performance/track_record: the raw sums behind the Track record page.

The page (web/src/app/track-record, Dec 2026 redesign prompt 4) asks how
good Fred's forecasts are against the country's usual level. This route
returns SUMS and CELL COUNTS, never finished means, so every rule the page
applies (the verdicts, the trend sentences, grouping hazards into "All") is
a pure function in web/src/lib/track_record.ts and pinned by its tests.

"Fred's forecast" here is the DASHBOARD's choice, not the published map in
pythia/primary_aggregate.py: per question the first of ``DASHBOARD_CHAIN``
that scored it. The simple average comes first because it scores better
overall than the BayesMC blend (owner decision, Dec 2026). The pipeline, the
stored forecasts and the Interpreter are untouched by this choice.

Every score filter of /v1/performance/scores applies (test rows, blocked
hazards, indicative ACE/PA months, forecast of record, prompt lanes). A cell
is one (question, horizon). Families (range against yes/no) are kept apart.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query

from pythia.api.core import (
    _con,
    _country_name,
    _execute,
    _heavy,
    _rows_from_cursor,
    _table_exists,
    _table_has_columns,
)
from pythia.api.routes.forecast_overview import _list_runs
from pythia.api.routes.performance import (
    CLIMATOLOGY_MODEL,
    _forecast_month_sql,
    _score_filters,
)

logger = logging.getLogger(__name__)

router = APIRouter()

#: Per question, the first of these that scored it is "Fred's forecast" on
#: the dashboard: the simple average (Track 1), then BayesMC for a question
#: that somehow has no average, then the single model (Track 2).
DASHBOARD_CHAIN: Tuple[str, ...] = ("ensemble_mean_v2", "ensemble_bayesmc_v2", "track2_flash")
#: The history-based reference (defined for conflict deaths).
HISTORY_MODEL = "__ext_ref_pool_v2"
#: Score types the page can show. Yes/no questions carry Brier only.
_SCORE_TYPES = ("brier", "log", "crps")
_MAX_ROWS = 500_000


def _line_of(model: str) -> Optional[str]:
    if model == CLIMATOLOGY_MODEL:
        return "usual"
    if model == HISTORY_MODEL:
        return "history"
    if model in DASHBOARD_CHAIN:
        return "fred"
    return None


def _add(acc: Dict[str, float], key: str, value: float) -> None:
    acc[key + "_sum"] = acc.get(key + "_sum", 0.0) + value
    acc[key + "_cells"] = acc.get(key + "_cells", 0) + 1


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group scored cells into the page's sums. Pure, so a test pins it.

    ``rows``: one per scored cell with question_id, horizon_m, hazard_code,
    metric, model_name, value, month (forecast month, may be None) and run_id.
    """
    chain_rank = {m: i for i, m in enumerate(DASHBOARD_CHAIN)}
    fred_model: Dict[str, Tuple[int, str]] = {}
    for r in rows:
        m = str(r.get("model_name") or "")
        if m in chain_rank:
            q = str(r["question_id"])
            cur = fred_model.get(q)
            if cur is None or chain_rank[m] < cur[0]:
                fred_model[q] = (chain_rank[m], m)

    # (question, horizon) -> line -> value; plus question facts.
    cells: Dict[Tuple[str, int], Dict[str, float]] = {}
    qinfo: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        q = str(r["question_id"])
        m = str(r.get("model_name") or "")
        line = _line_of(m)
        if line is None:
            continue
        if line == "fred" and fred_model.get(q, (None, None))[1] != m:
            continue
        cells.setdefault((q, int(r.get("horizon_m") or 0)), {})[line] = float(r["value"])
        info = qinfo.setdefault(q, {
            "hazard_code": str(r.get("hazard_code") or "").upper(),
            "metric": str(r.get("metric") or "").upper(),
            "month": None,
            "run_id": None,
        })
        if r.get("month") and not info["month"]:
            info["month"] = r["month"]
        if line == "fred" and r.get("run_id"):
            info["run_id"] = r["run_id"]

    series: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    runs: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for (q, _h), vals in cells.items():
        info = qinfo[q]
        hz, metric, month, run_id = info["hazard_code"], info["metric"], info["month"], info["run_id"]
        fam = "binary" if metric == "EVENT_OCCURRENCE" else "spd"
        # By month: each line on its own (unpaired), plus Fred and the usual
        # level on the cells both scored (paired, for the verdicts).
        if month:
            acc = series.setdefault((month, hz, metric, fam), {"questions": {}})
            for line, v in vals.items():
                _add(acc, line, v)
                acc["questions"].setdefault(line, set()).add(q)
            if "fred" in vals and "usual" in vals:
                _add(acc, "paired_fred_usual", vals["fred"])
                _add(acc, "paired_usual", vals["usual"])
                acc["questions"].setdefault("paired_usual", set()).add(q)
        if run_id:
            racc = runs.setdefault((run_id, hz, metric), {"family": fam, "questions": {}})
            for line, v in vals.items():
                _add(racc, line, v)
                racc["questions"].setdefault(line, set()).add(q)
            for other in ("usual", "history"):
                if "fred" in vals and other in vals:
                    _add(racc, f"paired_fred_{other}", vals["fred"])
                    _add(racc, f"paired_{other}", vals[other])

    def _flatten(acc: Dict[str, Any]) -> Dict[str, Any]:
        out = {k: v for k, v in acc.items() if k != "questions"}
        for line, qs in acc["questions"].items():
            out[f"{line}_questions"] = len(qs)
        return out

    by_month = [
        {"month": mo, "hazard_code": hz, "metric": me, "family": fam, **_flatten(acc)}
        for (mo, hz, me, fam), acc in sorted(series.items())
    ]
    by_run = [
        {"run_id": rid, "hazard_code": hz, "metric": me, **_flatten(acc)}
        for (rid, hz, me), acc in sorted(runs.items())
    ]
    return {"by_month": by_month, "by_run": by_run}


def _last_scored_at(con, include_test: bool) -> Optional[str]:
    for table in ("scores", "resolutions"):
        if _table_exists(con, table) and _table_has_columns(con, table, ["created_at"]):
            test = (
                " WHERE NOT COALESCE(is_test, FALSE)"
                if not include_test and _table_has_columns(con, table, ["is_test"]) else ""
            )
            try:
                row = _execute(con, f"SELECT MAX(created_at) FROM {table}{test}").fetchone()
            except Exception:  # noqa: BLE001
                continue
            if row and row[0] is not None:
                return str(row[0])[:10]
    return None


@router.get("/v1/performance/track_record")
@_heavy
def performance_track_record(
    track: Optional[int] = Query(None, description="1 or 2; omit for both"),
    score_type: str = Query("brier", description="brier, log or crps"),
    include_test: bool = Query(False),
):
    """Sums of error by forecast month and by forecast run, per hazard and
    measure, for Fred's forecast (DASHBOARD_CHAIN), the history-based
    reference and the country's usual level, plus the run list."""
    if score_type not in _SCORE_TYPES:
        raise HTTPException(status_code=400, detail="score_type must be brier, log or crps")
    if track is not None and track not in (1, 2):
        raise HTTPException(status_code=400, detail="track must be 1 or 2")
    empty: Dict[str, Any] = {
        "dashboard_chain": list(DASHBOARD_CHAIN),
        "history_model": HISTORY_MODEL,
        "usual_model": CLIMATOLOGY_MODEL,
        "score_type": score_type,
        "by_month": [],
        "by_run": [],
        "runs": [],
        "last_scored_at": None,
        "country_names": {},
        "n_checked": 0,
        "n_checkable": 0,
    }
    con = _con()
    if not _table_exists(con, "scores") or not _table_exists(con, "questions"):
        return empty
    # The one definition of "checked" (performance.checked_counts), so the
    # home page and Track record print the same two numbers from this one
    # response (Dec 2026 post-redesign review).
    try:
        from pythia.api.routes.performance import checked_counts  # noqa: PLC0415

        empty["n_checked"], empty["n_checkable"] = checked_counts(include_test)
    except Exception:  # noqa: BLE001
        logger.debug("track record checked counts failed", exc_info=True)
    try:
        empty["runs"] = _list_runs(con, include_test) if _table_exists(con, "forecasts_ensemble") else []
    except Exception:  # noqa: BLE001 - the run list is additive
        logger.debug("track record run list failed", exc_info=True)
    empty["last_scored_at"] = _last_scored_at(con, include_test)
    # Names for every country with a question, so the page can label a
    # question id (the best and worst calls) without a second table.
    try:
        iso_rows = _execute(con, "SELECT DISTINCT UPPER(iso3) FROM questions WHERE iso3 IS NOT NULL").fetchall()
        empty["country_names"] = {
            str(r[0]): _country_name(str(r[0])) for r in iso_rows if r[0] and _country_name(str(r[0]))
        }
    except Exception:  # noqa: BLE001
        logger.debug("track record country names failed", exc_info=True)

    f = _score_filters(con, metric=None, track=track, include_test=include_test)
    month_sql = _forecast_month_sql(con, include_test) or "NULL"
    run_col = "s.run_id" if _table_has_columns(con, "scores", ["run_id"]) else "NULL"
    models = list(DASHBOARD_CHAIN) + [HISTORY_MODEL, CLIMATOLOGY_MODEL]
    placeholders = ", ".join(f"'{m}'" for m in models)
    params = dict(f["params"])
    params["score_type"] = score_type
    try:
        rows = _rows_from_cursor(_execute(con, f"""
            SELECT s.question_id, s.horizon_m, s.model_name, s.value,
                   UPPER(q.hazard_code) AS hazard_code, UPPER(q.metric) AS metric,
                   {month_sql} AS month, {run_col} AS run_id
            FROM scores s
            JOIN questions q ON q.question_id = s.question_id
            WHERE s.value IS NOT NULL AND s.score_type = :score_type
              AND s.model_name IN ({placeholders})
              {f["metric_filter"]} {f["track_filter"]}{f["test_filter"]}{f["scored"]}{f["record"]}
            LIMIT {_MAX_ROWS}
        """, params))
    except Exception:  # noqa: BLE001 - an older schema degrades to empty
        logger.debug("track record scores failed", exc_info=True)
        return empty
    empty.update(summarise(rows))
    return empty
