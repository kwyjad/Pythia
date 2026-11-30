# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Interpreter routes: /v1/interpreter/*.

Serves the plain-language reports stored in ``interpretations`` (written by
interpreter/run.py) and the per-ISO3 attention values for the interpreter
page's map (read from ``forecast_deviation``).

Contracts:
- every "latest" selection threads ``include_test`` and filters
  ``COALESCE(is_test, FALSE) = FALSE`` when it is off;
- a pre-interpreter DB (no ``interpretations`` table, or no rows) returns
  ``has_interpretation: false`` — never a 500 — so the frontend renders an
  explicit empty state rather than zeros;
- prose placeholders are resolved SERVER-side via interpreter.render (the
  same implementation the stored markdown used), so the dashboard never
  re-implements figure formatting. Import-light: interpreter.render pulls
  only stdlib + interpreter.lexicon (see test_api_lazy_pipeline_import.py's
  constraint on this process).
"""

import json
import logging
import math
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query

from pythia.api.core import (
    _con,
    _execute,
    _rows_from_cursor,
    _table_exists,
    _test_filter,
)

logger = logging.getLogger(__name__)

router = APIRouter()

_LN2 = math.log(2.0)

def _model_preference() -> tuple[str, ...]:
    """Best-available aggregate per question, single-sourced.

    Defensive import: the API must not 500 because the interpreter package
    moved. The literal fallback is the same order.
    """
    try:
        from interpreter.names import AGGREGATE_PREFERENCE

        return tuple(AGGREGATE_PREFERENCE)
    except Exception:  # noqa: BLE001
        return ("ensemble_mean_v2", "ensemble_bayesmc_v2", "track2_flash")


_MODEL_PREFERENCE = _model_preference()


def _pref_cases(alias: str) -> str:
    """The Interpreter's order with a primary-map override first
    (pythia/primary_aggregate.py); exactly the order above with none set."""
    try:
        from pythia.primary_aggregate import sql_order_whens

        return sql_order_whens(
            f"{alias}.model_name", f"{alias}.hazard_code", f"{alias}.metric",
            f"(SELECT _pq.track FROM questions _pq WHERE _pq.question_id = {alias}.question_id)",
            base=_MODEL_PREFERENCE)
    except Exception:  # noqa: BLE001
        return " ".join(f"WHEN {alias}.model_name = '{m}' THEN {i}" for i, m in enumerate(_MODEL_PREFERENCE))

_KINDS = ("current", "scored", "combined")

# Columns served in list views (everything except the heavy content/figure
# payloads).
_LIGHT_COLUMNS = (
    "interpretation_id, kind, run_id, hs_run_id, scored_run_id, version, "
    "template_version, model_name, thinking_level, status, cost_usd, "
    "input_tokens, output_tokens, created_at, is_test"
)


def _maybe_json(raw: Any) -> Any:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _name_attention_entries(content: Any) -> None:
    """Stamp full country, hazard and metric names onto each entry.

    The dashboard should not have to carry a second copy of the country table
    in TypeScript, and two copies would eventually disagree. The names come
    from the same ``interpreter.names`` module the PDF and the markdown use.
    """
    if not isinstance(content, dict):
        return
    try:
        from interpreter import names as _names
    except Exception:  # noqa: BLE001 - names are a nicety, never a 500
        return
    for entry in content.get("attention") or []:
        if not isinstance(entry, dict):
            continue
        entry["country_name"] = _names.country_name(entry.get("iso3"))
        entry["hazard_name"] = _names.hazard_name(entry.get("hazard_code"))
        entry["metric_name"] = _names.metric_name(entry.get("metric"), short=True)


def _stamp_scoring_notes(content: Any, figures: Dict[str, Any]) -> None:
    """Copy the generated note for an indicative conflict displacement entry
    (``extras.scoring_notes``, from the pack) onto the entry, so the page says
    what the PDF says: the forecast stands but cannot be marked."""
    notes = ((figures or {}).get("extras") or {}).get("scoring_notes") or {}
    if not (notes and isinstance(content, dict)):
        return
    for entry in content.get("attention") or []:
        if not isinstance(entry, dict):
            continue
        for qid in entry.get("question_ids") or []:
            if str(qid) in notes:
                entry["scoring_note"] = notes[str(qid)]
                break


def _shape_full(row: Dict[str, Any]) -> Dict[str, Any]:
    """One interpretation row -> API shape (content resolved server-side)."""
    content = _maybe_json(row.pop("content_json", None))
    figures = _maybe_json(row.pop("figures_json", None)) or {}
    validation = _maybe_json(row.pop("validation_json", None))

    content_resolved = None
    unresolved: List[str] = []
    if isinstance(content, dict):
        try:
            from interpreter.render import FigureResolver, resolve_content

            resolver = FigureResolver(
                per_question=figures.get("per_question") or {},
                global_figures=figures.get("global") or {},
            )
            content_resolved = resolve_content(content, resolver)
            unresolved = resolver.misses
            _name_attention_entries(content_resolved)
            _stamp_scoring_notes(content_resolved, figures)
        except Exception:  # noqa: BLE001 - serve the raw content over a 500
            logger.exception("interpreter content resolution failed")
            content_resolved = content

    row["content"] = content
    row["content_resolved"] = content_resolved
    row["validation"] = validation
    row["unresolved_figures"] = unresolved
    return row


@router.get("/v1/interpreter/latest")
def interpreter_latest(
    kind: str = Query("combined"),
    include_test: bool = Query(False),
):
    """The newest interpretation of this kind (highest version of the newest
    run). ``has_interpretation: false`` when none exists."""
    if kind not in _KINDS:
        raise HTTPException(status_code=400, detail=f"kind must be one of {_KINDS}")
    con = _con()
    if not _table_exists(con, "interpretations"):
        return {"has_interpretation": False, "kind": kind}
    rows = _rows_from_cursor(
        _execute(
            con,
            f"""
            SELECT * FROM interpretations
            WHERE kind = ?{_test_filter(include_test)}
            ORDER BY created_at DESC, version DESC
            LIMIT 1
            """,
            [kind],
        )
    )
    if not rows:
        return {"has_interpretation": False, "kind": kind}
    return {
        "has_interpretation": True,
        "kind": kind,
        "interpretation": _shape_full(rows[0]),
    }


@router.get("/v1/interpreter/versions")
def interpreter_versions(
    kind: Optional[str] = Query(None),
    run_id: Optional[str] = Query(None),
    include_test: bool = Query(False),
):
    """The version list for the selector (light rows, newest first)."""
    con = _con()
    if not _table_exists(con, "interpretations"):
        return {"rows": []}
    clauses = ""
    params: List[Any] = []
    if kind:
        if kind not in _KINDS:
            raise HTTPException(status_code=400, detail=f"kind must be one of {_KINDS}")
        clauses += " AND kind = ?"
        params.append(kind)
    if run_id:
        clauses += " AND COALESCE(run_id, scored_run_id, '') = ?"
        params.append(run_id)
    rows = _rows_from_cursor(
        _execute(
            con,
            f"""
            SELECT {_LIGHT_COLUMNS} FROM interpretations
            WHERE 1=1{clauses}{_test_filter(include_test)}
            ORDER BY created_at DESC, version DESC
            """,
            params,
        )
    )
    return {"rows": rows}


def _has_movement_columns(con) -> bool:
    """Does this DB carry the v4 movement columns on forecast_deviation?

    compute_deviation adds them by migration, so a canonical DB from before
    that migration will not have them and must still serve a map.
    """
    try:
        rows = _execute(con, "PRAGMA table_info('forecast_deviation')").fetchall()
    except Exception:  # noqa: BLE001 - no columns is the safe answer
        return False
    have = {str(r[1]).lower() for r in rows}
    return {"delta_p50", "delta_p90", "movement_threshold"} <= have


@router.get("/v1/interpreter/attention_map")
def interpreter_attention_map(
    run_id: Optional[str] = Query(None),
    include_test: bool = Query(False),
):
    """Per-ISO3 movement values for the interpreter map.

    ``movement`` is SIGNED: how far the figure a planner would act on sits
    from its historical level, as a multiple of the size worth mobilising
    against, taking the largest-magnitude movement where a country carries
    several hazards. The direction is the point. Until v4 this served an
    UNDIRECTED divergence, so a country whose forecast had fallen was shaded
    exactly like one whose forecast had risen, and the map contradicted the
    report's own text about it.

    ``attention`` is retained beside it (the old unsigned scaling) so a
    dashboard build that has not caught up still renders. Every table touched
    is test-filtered.
    """
    con = _con()
    if not _table_exists(con, "forecast_deviation") or not _table_exists(con, "questions"):
        return {"has_data": False, "has_movement": False, "run_id": None, "rows": []}

    if not run_id:
        rows = _execute(
            con,
            f"""
            SELECT MAX(fd.run_id) FROM forecast_deviation fd
            JOIN questions q ON q.question_id = fd.question_id
            WHERE fd.run_id IS NOT NULL AND fd.run_id <> ''
              {_test_filter(include_test, "fd")}{_test_filter(include_test, "q")}
            """,
        ).fetchall()
        run_id = rows[0][0] if rows and rows[0] and rows[0][0] else None
    if not run_id:
        return {"has_data": False, "has_movement": False, "run_id": None,
                "rows": []}

    pref_cases = _pref_cases("fd")
    # A DB written before compute_deviation gained the movement columns still
    # has to serve a map. Without this guard the whole endpoint 500s on an
    # older canonical DB, which on the dashboard is indistinguishable from
    # "there is no report" — the exact soft-fail the report page exists to
    # avoid. Absent the columns the rows carry movement=None and the map
    # renders every country neutral, which is true: nothing is known about
    # the direction.
    has_movement = _has_movement_columns(con)
    # GREATEST ignores NULLs and is NULL only when both are — exactly
    # gating.material_movement, and the same expression interpreter/mapviz.py
    # uses, so the printed map and this one cannot disagree.
    move_expr = (
        """CASE WHEN GREATEST(p.delta_p50, p.delta_p90) IS NULL
                     OR p.movement_threshold IS NULL
                     OR p.movement_threshold = 0
                THEN NULL
                ELSE GREATEST(p.delta_p50, p.delta_p90) / p.movement_threshold
           END"""
        if has_movement else "CAST(NULL AS DOUBLE)"
    )
    rows = _rows_from_cursor(
        _execute(
            con,
            f"""
            WITH preferred AS (
                SELECT fd.*, ROW_NUMBER() OVER (
                    PARTITION BY fd.question_id
                    ORDER BY CASE {pref_cases} ELSE 99 END
                ) AS rn
                FROM forecast_deviation fd
                JOIN questions q ON q.question_id = fd.question_id
                WHERE fd.run_id = ?
                  {_test_filter(include_test, "fd")}{_test_filter(include_test, "q")}
            ),
            scaled AS (
                SELECT p.*, {move_expr} AS signed_move
                FROM preferred p WHERE p.rn = 1
            ),
            ranked AS (
                SELECT s.*, ROW_NUMBER() OVER (
                    PARTITION BY s.iso3
                    ORDER BY COALESCE(ABS(s.signed_move), -1) DESC,
                             COALESCE(s.js_vs_baserate, -1) DESC
                ) AS iso_rank
                FROM scaled s
            )
            SELECT r.iso3,
                   r.js_vs_baserate,
                   r.signed_move,
                   r.hazard_code,
                   r.metric,
                   r.eiv_nominal,
                   agg.n_questions
            FROM ranked r
            JOIN (
                SELECT iso3, COUNT(*) AS n_questions
                FROM preferred WHERE rn = 1 GROUP BY iso3
            ) agg ON agg.iso3 = r.iso3
            WHERE r.iso_rank = 1
            ORDER BY r.iso3
            """,
            [run_id],
        )
    )
    for r in rows:
        js = r.get("js_vs_baserate")
        r["attention"] = (
            max(0.0, min(float(js) / _LN2, 1.0)) if js is not None else None
        )
        move = r.pop("signed_move", None)
        # Clamped to +/-3 thresholds, the same bound the printed map applies,
        # so one runaway movement cannot flatten the whole ramp.
        r["movement"] = (
            max(-3.0, min(float(move), 3.0)) if move is not None else None
        )
    # Whether the map can be DRAWN, reported separately from whether there are
    # rows at all. A database predating the movement migration, or one whose
    # deviation rows have not been recomputed, yields rows with movement=None
    # for every country — which renders as a uniformly grey world under a
    # legend promising colours. That is a soft-fail wearing the empty state's
    # clothes, and the dashboard is not allowed to do that, so the frontend is
    # told which case it is in and says so.
    return {
        "has_data": bool(rows),
        "has_movement": any(r.get("movement") is not None for r in rows),
        "movement_columns_present": has_movement,
        "run_id": run_id,
        "rows": rows,
    }


# The dynamic path is declared LAST so the literal routes above always win.
@router.get("/v1/interpreter/{interpretation_id}")
def interpreter_get(interpretation_id: str):
    """One report by id (any status — the frontend banners non-ok rows)."""
    con = _con()
    if not _table_exists(con, "interpretations"):
        raise HTTPException(status_code=404, detail="no interpretations in this DB")
    rows = _rows_from_cursor(
        _execute(
            con,
            "SELECT * FROM interpretations WHERE interpretation_id = ? "
            "ORDER BY version DESC LIMIT 1",
            [interpretation_id],
        )
    )
    if not rows:
        raise HTTPException(status_code=404, detail="interpretation not found")
    return {"interpretation": _shape_full(rows[0])}
