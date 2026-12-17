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
    _heavy,
    _table_has_columns,
    _validate_iso3_param,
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


def _stamp_lead_times(content: Any, figures: Dict[str, Any]) -> None:
    """Give each entry the lead time its decision date was derived with, and
    the generated planning sentence where the entry carries none.

    The model may leave ``lead_time_months`` out; the pack's decision calendar
    (``extras.decision_calendar.lead_time_months``, per hazard) holds the value
    the deadline was computed from, so the dashboard can say when the peak is
    (deadline + lead) without a second copy of the config. An entry that
    already carries a value keeps it; no value is invented where neither has
    one.
    """
    extras = (figures or {}).get("extras") or {}
    sentences = extras.get("planning_sentences") or {}
    if isinstance(content, dict) and isinstance(sentences, dict):
        # The generated planning sentence (interpreter/panels.py), as the PDF
        # prints it: a frame with two numbers, never written by the model.
        for entry in content.get("attention") or []:
            if not isinstance(entry, dict) or entry.get("planning_sentence"):
                continue
            for qid in entry.get("question_ids") or []:
                if sentences.get(str(qid)):
                    entry["planning_sentence"] = str(sentences[str(qid)])
                    break
    leads = (extras.get("decision_calendar") or {}).get(
        "lead_time_months"
    ) or {}
    if not (leads and isinstance(content, dict)):
        return
    for entry in content.get("attention") or []:
        if not isinstance(entry, dict) or entry.get("lead_time_months") is not None:
            continue
        lead = leads.get(str(entry.get("hazard_code") or "").upper())
        if isinstance(lead, (int, float)) and not isinstance(lead, bool):
            entry["lead_time_months"] = int(lead)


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
            _stamp_lead_times(content_resolved, figures)
            # A stored report whose action repeats "the decision is overdue"
            # beside the generated decision point (Dec 2026 review).
            from interpreter.decisions import strip_overdue_from_content  # noqa: PLC0415

            strip_overdue_from_content(content_resolved)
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
    extras = (_maybe_json(rows[0].get("figures_json")) or {}).get("extras") or {}
    shaped = _shape_full(rows[0])
    out = {
        "has_interpretation": True,
        "kind": kind,
        "interpretation": shaped,
    }
    if kind == "combined":
        out["entry_changes"] = _entry_changes(con, shaped, include_test)
        out["hazard_highlights"] = _hazard_highlights(extras)
        out["action_sizes"] = _action_sizes(extras)
        out["rank_mode"] = extras.get("rank_mode")
    return out


def _hazard_highlights(extras: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """Fred's top forecast for each kind of hazard, as stored with the report
    (``figures_json.extras.hazard_highlights``, Dec 2026). None for a report
    stored before it existed, so the page hides the section rather than
    inventing one. Names are filled where the stored entry lacks them."""
    items = extras.get("hazard_highlights")
    if not isinstance(items, list):
        return None
    try:
        from interpreter import names as _names
    except Exception:  # noqa: BLE001
        _names = None
    out: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        entry = dict(item)
        if _names is not None and entry.get("iso3") and not entry.get("country_name"):
            entry["country_name"] = _names.country_name(entry.get("iso3"))
        out.append(entry)
    return out


def _action_sizes(extras: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """The sizes the report's lists are ranked against: as stored with the
    report, else today's configuration (one implementation,
    ``interpreter.packs.action_sizes``)."""
    stored = extras.get("action_sizes")
    if isinstance(stored, list) and stored:
        return stored
    try:
        from interpreter.packs import action_sizes

        return action_sizes()
    except Exception:  # a tooltip, never a 500
        logger.debug("action sizes unavailable", exc_info=True)
        return None


def _entry_key(e: Dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(e.get("iso3") or "").upper(),
        str(e.get("hazard_code") or "").upper(),
        str(e.get("metric") or "").upper(),
    )


def entry_changes(current: List[Dict[str, Any]], previous: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Which of this report's entries are new, kept or gone since the last.

    Generated from the two lists, never written by the model, so the home
    page's "How the forecast changed" box describes the list it sits beside
    (Dec 2026 review: the model's prose there described the run's whole
    attention index, so it named flood alerts that were not on the list).
    Matched on (country, hazard, measure), since question ids carry the
    epoch and never match across runs. Names come from ``interpreter.names``.
    """
    try:
        from interpreter import names as _names
    except Exception:  # noqa: BLE001
        _names = None

    def _shape(key: tuple[str, str, str]) -> Dict[str, Any]:
        iso3, hz, metric = key
        return {
            "iso3": iso3,
            "hazard_code": hz,
            "metric": metric,
            "country_name": _names.country_name(iso3) if _names else iso3,
        }

    cur = [_entry_key(e) for e in current if isinstance(e, dict)]
    prev = {_entry_key(e) for e in previous if isinstance(e, dict)}
    cur_set = set(cur)
    seen: set = set()
    ordered = [k for k in cur if not (k in seen or seen.add(k))]
    return {
        "entered": [_shape(k) for k in ordered if k not in prev],
        "stayed": [_shape(k) for k in ordered if k in prev],
        "left": [_shape(k) for k in sorted(prev - cur_set)],
    }


def _entry_changes(con, shaped: Dict[str, Any], include_test: bool) -> Optional[Dict[str, Any]]:
    """``entry_changes`` against the newest ok combined report of an earlier
    run; None when there is no earlier report or the read fails."""
    run_id = shaped.get("run_id")
    content = shaped.get("content") or {}
    if not run_id or not isinstance(content, dict):
        return None
    try:
        prev_rows = _rows_from_cursor(
            _execute(
                con,
                f"""
                SELECT run_id, hs_run_id, content_json FROM interpretations
                WHERE kind = 'combined' AND status = 'ok'
                  AND run_id IS NOT NULL AND run_id < ?
                  {_test_filter(include_test)}
                ORDER BY run_id DESC, version DESC
                LIMIT 1
                """,
                [run_id],
            )
        )
    except Exception:  # noqa: BLE001 - a nicety, never a 500
        logger.debug("previous report lookup failed", exc_info=True)
        return None
    if not prev_rows:
        return None
    prev = _maybe_json(prev_rows[0].get("content_json")) or {}
    out = entry_changes(content.get("attention") or [], prev.get("attention") or [])
    out["previous_run_id"] = prev_rows[0].get("run_id")
    out["previous_hs_run_id"] = prev_rows[0].get("hs_run_id")
    return out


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
    n_forecasts, n_countries = _run_forecast_counts(con, run_id, include_test)
    n_scanned = _run_countries_scanned(con, run_id, include_test)
    return {
        "has_data": bool(rows),
        "has_movement": any(r.get("movement") is not None for r in rows),
        "movement_columns_present": has_movement,
        "run_id": run_id,
        "rows": rows,
        # Every question the run forecast, the definition All forecasts and
        # Latest run use. The map's own rows cover only questions with a
        # usual-level anchor, so summing their n_questions undercounted the
        # run (126 against 132 on 13 Dec 2026, Dec 2026 dashboard review).
        "n_forecasts": n_forecasts,
        "n_countries_forecast": n_countries,
        # Countries the horizon scan looked at for this run (hs_triage), so the
        # home page can say "looked at N countries and made forecasts for M".
        "n_countries_scanned": n_scanned,
    }


def _run_countries_scanned(con, run_id: str, include_test: bool) -> int | None:
    """Distinct countries in hs_triage for the HS run behind a forecaster run.

    The HS run is read from run_questions (forecaster_run_id), else from the
    questions' origin. None when the tables are absent or nothing matches.
    """
    if not _table_exists(con, "hs_triage") or not _table_exists(con, "forecasts_ensemble"):
        return None
    try:
        hs_run = None
        if _table_exists(con, "run_questions"):
            row = _execute(
                con,
                "SELECT MAX(hs_run_id) FROM run_questions WHERE forecaster_run_id = ?",
                [run_id],
            ).fetchone()
            hs_run = row[0] if row and row[0] else None
        if not hs_run:
            row = _execute(
                con,
                """
                SELECT MAX(q.hs_run_id) FROM forecasts_ensemble fe
                JOIN questions q ON q.question_id = fe.question_id
                WHERE fe.run_id = ?
                """,
                [run_id],
            ).fetchone()
            hs_run = row[0] if row and row[0] else None
        if not hs_run:
            return None
        row = _execute(
            con,
            f"""
            SELECT COUNT(DISTINCT iso3) FROM hs_triage
            WHERE run_id = ? {_test_filter(include_test)}
            """,
            [hs_run],
        ).fetchone()
    except Exception:  # noqa: BLE001 - a count must never break the map
        return None
    return int(row[0]) if row and row[0] else None


def _run_forecast_counts(con, run_id: str, include_test: bool) -> tuple[int | None, int | None]:
    """(questions, countries) the run wrote a pooled forecast for.

    One definition for "forecasts in a run": distinct questions with a row in
    forecasts_ensemble under the run id, test-filtered like the rest of the
    route. None when the table is absent or the query fails.
    """
    if not _table_exists(con, "forecasts_ensemble"):
        return None, None
    try:
        row = _execute(
            con,
            f"""
            SELECT COUNT(DISTINCT fe.question_id), COUNT(DISTINCT q.iso3)
            FROM forecasts_ensemble fe
            JOIN questions q ON q.question_id = fe.question_id
            WHERE fe.run_id = ?
              {_test_filter(include_test, "fe")}{_test_filter(include_test, "q")}
            """,
            [run_id],
        ).fetchone()
    except Exception:  # noqa: BLE001 - a count must never break the map
        return None, None
    if not row:
        return None, None
    return int(row[0] or 0), int(row[1] or 0)


#: A usual level below this expected impact is too small to divide by: the
#: ratio is left out rather than shown as a huge multiple (compute_deviation's
#: own EV_FLOOR, restated so this process need not import the tool).
_RATIO_MIN_BASERATE = 1.0
#: How many recent reports the country page's "flagged in" strip looks back.
_FLAG_HISTORY_RUNS = 6
#: How many stored reports a flag streak may read (two a month for years).
_FLAG_HISTORY_MAX_REPORTS = 120
#: The outlook rows are one per question of one run; a country holds a dozen.
_OUTLOOK_MAX_ROWS = 200
#: Every country of one run (about 200 questions a run).
_OUTLOOK_MAX_ROWS_ALL = 2000


def outlook_direction(delta_p50: Optional[float], delta_p90: Optional[float],
                      threshold: Optional[float]) -> Optional[str]:
    """``worsen`` / ``level`` / ``ease`` from the movement the report's gate
    reads (interpreter/gating.material_movement), or None when it cannot be
    computed. Worsen: the larger of the two movements clears the threshold.
    Ease: both fell by at least the threshold."""
    moves = [float(v) for v in (delta_p50, delta_p90) if v is not None]
    if not moves or threshold is None or float(threshold) <= 0:
        return None
    thr = float(threshold)
    if max(moves) >= thr:
        return "worsen"
    if max(moves) <= -thr:
        return "ease"
    return "level"


def _add_months(ym: str, n: int) -> Optional[str]:
    try:
        y, m = int(ym[:4]), int(ym[5:7])
    except (TypeError, ValueError):
        return None
    total = y * 12 + (m - 1) + n
    return f"{total // 12:04d}-{total % 12 + 1:02d}"


def _report_month(hs_run_id: Any, created_at: Any) -> str:
    """The month a report is ABOUT: its scan's month, else the day written
    (scripts/ai_bundle/build_current_run_bundle._report_month)."""
    text = str(hs_run_id or "")
    if text.startswith("hs_") and len(text) >= 9 and text[3:9].isdigit():
        return f"{text[3:7]}-{text[7:9]}"
    return str(created_at or "")[:7]


@router.get("/v1/interpreter/country_outlook")
@_heavy
def interpreter_country_outlook(
    iso3: Optional[str] = Query(None),
    include_test: bool = Query(False),
):
    """One country's forecasts in the newest run, for the country page.
    With no ``iso3``, every country's (no flag history), for the home page.

    Per question (the published aggregate, as the attention map chooses it):
    the multiple of the usual level (``exp(log_ev_ratio)``, range forecasts
    only, and only where the usual level is large enough to divide by), the
    direction of the movement the report's gate reads, the peak month, and
    the two planning figures. Plus, per (hazard, metric), which of the last
    few stored reports listed it. Every table is test-filtered; a value that
    cannot be read is null, never estimated.
    """
    iso = _validate_iso3_param(iso3)
    out: Dict[str, Any] = {"iso3": iso, "run_id": None, "rows": [], "flag_history": []}
    con = _con()
    if not _table_exists(con, "forecast_deviation") or not _table_exists(con, "questions"):
        return out

    run = _execute(
        con,
        f"""
        SELECT MAX(fd.run_id) FROM forecast_deviation fd
        JOIN questions q ON q.question_id = fd.question_id
        WHERE fd.run_id IS NOT NULL AND fd.run_id <> ''
          {_test_filter(include_test, "fd")}{_test_filter(include_test, "q")}
        """,
    ).fetchall()
    run_id = run[0][0] if run and run[0] and run[0][0] else None
    if not run_id:
        return out
    out["run_id"] = run_id

    want = ["log_ev_ratio", "eiv_baserate", "peak_horizon", "p50_peak", "p90_peak",
            "baserate_p50_peak", "delta_p50", "delta_p90", "movement_threshold"]
    have = {c for c in want if _table_has_columns(con, "forecast_deviation", [c])}
    cols = ", ".join(f"r.{c}" if c in have else f"CAST(NULL AS DOUBLE) AS {c}" for c in want)
    window_col = (
        "CAST(q.window_start_date AS VARCHAR)"
        if _table_has_columns(con, "questions", ["window_start_date"]) else "NULL"
    )
    rows = _rows_from_cursor(
        _execute(
            con,
            f"""
            WITH preferred AS (
                SELECT fd.*, ROW_NUMBER() OVER (
                    PARTITION BY fd.question_id
                    ORDER BY CASE {_pref_cases("fd")} ELSE 99 END
                ) AS rn
                FROM forecast_deviation fd
                JOIN questions q ON q.question_id = fd.question_id
                WHERE fd.run_id = ? {"AND UPPER(fd.iso3) = ?" if iso else ""}
                  {_test_filter(include_test, "fd")}{_test_filter(include_test, "q")}
            )
            SELECT r.question_id, UPPER(r.iso3) AS iso3, r.hazard_code, r.metric, r.score_family,
                   {window_col} AS window_start, {cols}
            FROM preferred r JOIN questions q ON q.question_id = r.question_id
            WHERE r.rn = 1
            ORDER BY r.hazard_code, r.metric
            LIMIT {_OUTLOOK_MAX_ROWS if iso else _OUTLOOK_MAX_ROWS_ALL}
            """,
            [run_id, iso] if iso else [run_id],
        )
    )
    shaped = []
    for r in rows:
        ratio = None
        ler, base = r.get("log_ev_ratio"), r.get("eiv_baserate")
        if (r.get("score_family") or "spd") == "spd" and ler is not None and base is not None \
                and float(base) >= _RATIO_MIN_BASERATE:
            ratio = math.exp(float(ler))
        start = str(r.get("window_start") or "")[:7] or None
        peak_h = r.get("peak_horizon")
        peak_month = _add_months(start, int(peak_h) - 1) if start and peak_h else None
        shaped.append({
            "question_id": r.get("question_id"),
            "iso3": r.get("iso3"),
            "hazard_code": r.get("hazard_code"),
            "metric": r.get("metric"),
            "score_family": r.get("score_family"),
            "window_start": start,
            "window_end": _add_months(start, 5) if start else None,
            "usual_level_ratio": ratio,
            "direction": outlook_direction(r.get("delta_p50"), r.get("delta_p90"),
                                           r.get("movement_threshold")),
            "peak_month": peak_month,
            "p50_peak": r.get("p50_peak"),
            "p90_peak": r.get("p90_peak"),
            "baserate_p50_peak": r.get("baserate_p50_peak"),
        })
    out["rows"] = shaped

    # Which stored reports listed each (hazard, metric) for this country, and
    # for each risk the newest report flags, how long it has been flagged:
    # interpreter.persistence.flag_streak, the definition the report itself
    # uses (one report per calendar month, consecutive months). The strip
    # reaches back to the first month of the longest streak, so no earlier
    # flagging report is left out (Dec 2026: six reports dropped August).
    if iso and _table_exists(con, "interpretations"):
        from interpreter import persistence as _persistence

        reports = _rows_from_cursor(
            _execute(
                con,
                f"""
                SELECT run_id, hs_run_id, created_at, content_json FROM (
                    SELECT run_id, hs_run_id, created_at, content_json, ROW_NUMBER() OVER (
                        PARTITION BY run_id ORDER BY version DESC) AS rn
                    FROM interpretations
                    WHERE kind IN ('current', 'combined') AND status = 'ok'
                      AND run_id IS NOT NULL
                      {_test_filter(include_test)}
                ) WHERE rn = 1
                ORDER BY created_at DESC
                LIMIT {_FLAG_HISTORY_MAX_REPORTS}
                """,
            )
        )
        parsed = []
        for rep in reports:
            content = _maybe_json(rep.get("content_json")) or {}
            keys = {
                (iso, str(e.get("hazard_code") or "").upper(), str(e.get("metric") or "").upper())
                for e in (content.get("attention") or [])
                if isinstance(e, dict) and str(e.get("iso3") or "").upper() == iso
            }
            parsed.append({
                "run_id": rep.get("run_id"),
                "hs_run_id": rep.get("hs_run_id"),
                "month": _report_month(rep.get("hs_run_id"), rep.get("created_at")),
                "created_at": str(rep.get("created_at") or ""),
                "keys": keys,
            })
        # Newest month first, then newest report within it (the bundle's order).
        parsed.sort(key=lambda r: (r["month"], r["created_at"]), reverse=True)

        streaks: Dict[str, Any] = {}
        oldest_month: Optional[str] = None
        if parsed:
            newest = parsed[0]
            others = [(r["month"], r["keys"]) for r in parsed[1:]]
            for key in sorted(newest["keys"]):
                months, n_reports = _persistence.flag_streak(key, others, newest["month"])
                label = f"{key[1]}/{key[2]}"
                streaks[label] = {
                    "months": months,
                    "reports": n_reports,
                    "phrase": _persistence.persistence_phrase(months, n_reports),
                }
                first = _add_months(newest["month"], -(months - 1))
                if first and (oldest_month is None or first < oldest_month):
                    oldest_month = first
        shown = [
            r for i, r in enumerate(parsed)
            if i < _FLAG_HISTORY_RUNS or (oldest_month and r["month"] >= oldest_month)
        ]
        out["flag_history"] = [
            {"run_id": r["run_id"], "hs_run_id": r["hs_run_id"],
             "flagged": sorted(f"{k[1]}/{k[2]}" for k in r["keys"])}
            for r in reversed(shown)
        ]
        out["flag_streaks"] = streaks
    return out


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
