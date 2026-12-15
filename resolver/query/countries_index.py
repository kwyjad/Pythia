# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Compute country index stats from DuckDB for the API."""

from __future__ import annotations

import logging
from typing import Any

from pythia.db.helpers import table_exists as _table_exists, table_columns as _table_columns, pick_column as _pick_column

LOGGER = logging.getLogger(__name__)
if not LOGGER.handlers:  # pragma: no cover - silence library default
    LOGGER.addHandler(logging.NullHandler())

_INFO_FLAGS: set[str] = set()


def _info_once(key: str, message: str) -> None:
    if key in _INFO_FLAGS:
        return
    _INFO_FLAGS.add(key)
    LOGGER.info(message)


def _test_clause(conn, table: str, alias: str, include_test: bool) -> str:
    """AND-able condition excluding test rows; '' when not applicable.

    Every sub-query in this module must apply this to each test-stampable
    table it touches (questions, hs_runs, hs_triage, forecasts_ensemble) —
    before July 2026 only ``_base_rows`` filtered ``is_test``, so the
    Countries page leaked test-run countries/dates with the Test toggle OFF.
    """
    if include_test:
        return ""
    if "is_test" not in _table_columns(conn, table):
        return ""
    prefix = f"{alias}." if alias else ""
    return f" AND COALESCE({prefix}is_test, FALSE) = FALSE"


def _base_rows(
    conn,
    metric_scope: str | None = None,
    hs_run_id: str | None = None,
    forecaster_run_id: str | None = None,
    include_test: bool = False,
) -> dict[str, dict[str, Any]]:
    test_clause = "" if include_test else " AND COALESCE(q.is_test, FALSE) = FALSE"
    test_clause_no_alias = "" if include_test else " AND COALESCE(is_test, FALSE) = FALSE"
    base = {}
    try:
        if forecaster_run_id:
            # Scope to questions that have forecasts in the specified run.
            clauses: list[str] = []
            params: list[str] = []
            if metric_scope:
                clauses.append("UPPER(q.metric) = ?")
                params.append(metric_scope.upper())
            where = (" AND " + " AND ".join(clauses)) if clauses else ""
            rows = conn.execute(
                f"""
                SELECT
                  UPPER(q.iso3) AS iso3,
                  COUNT(DISTINCT q.question_id) AS n_questions
                FROM questions q
                JOIN forecasts_ensemble fe ON fe.question_id = q.question_id
                WHERE fe.run_id = ?{where}{test_clause}
                GROUP BY 1
                ORDER BY 1
                """,
                [forecaster_run_id] + params,
            ).fetchall()
        else:
            clauses = []
            params = []
            if metric_scope:
                clauses.append("UPPER(metric) = ?")
                params.append(metric_scope.upper())
            if hs_run_id:
                clauses.append("hs_run_id = ?")
                params.append(hs_run_id)
            if not include_test:
                clauses.append("COALESCE(is_test, FALSE) = FALSE")
            where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = conn.execute(
                f"""
                SELECT
                  UPPER(iso3) AS iso3,
                  COUNT(DISTINCT question_id) AS n_questions
                FROM questions
                {where}
                GROUP BY 1
                ORDER BY 1
                """,
                params,
            ).fetchall()
    except Exception:
        LOGGER.exception("Failed to query base country rows")
        return base

    for iso3, n_questions in rows or []:
        if not iso3:
            continue
        base[str(iso3).upper()] = {
            "iso3": str(iso3).upper(),
            "n_questions": int(n_questions or 0),
            "n_forecasted": 0,
            "last_triaged": None,
            "last_forecasted": None,
            "highest_rc_level": None,
            "highest_rc_score": None,
        }
    return base


def _add_hs_country_list(
    conn,
    base: dict[str, dict[str, Any]],
    hs_run_id: str | None = None,
    forecaster_run_id: str | None = None,
    include_test: bool = False,
) -> None:
    """Add countries from ``hs_triage`` that are in the HS country list but
    don't yet appear in *base* (e.g. countries with no questions for the
    selected metric).  These will show as 'in country list but not forecasted'
    on the map."""
    if not _table_exists(conn, "hs_triage"):
        return

    hs_cols = _table_columns(conn, "hs_triage")
    run_col = _pick_column(hs_cols, ["run_id", "hs_run_id"])
    iso_col = _pick_column(hs_cols, ["iso3"])
    if not (run_col and iso_col):
        return

    ht_test = _test_clause(conn, "hs_triage", "ht", include_test)
    q_test = _test_clause(conn, "questions", "q", include_test)
    fe_test = _test_clause(conn, "forecasts_ensemble", "fe", include_test)
    try:
        if forecaster_run_id:
            rows = conn.execute(
                f"""
                SELECT DISTINCT UPPER(ht.{iso_col}) AS iso3
                FROM hs_triage ht
                WHERE ht.{run_col} IN (
                    SELECT DISTINCT q.hs_run_id
                    FROM questions q
                    JOIN forecasts_ensemble fe ON fe.question_id = q.question_id
                    WHERE fe.run_id = ?
                      AND q.hs_run_id IS NOT NULL{q_test}{fe_test}
                )
                AND ht.{iso_col} IS NOT NULL{ht_test}
                """,
                [forecaster_run_id],
            ).fetchall()
        elif hs_run_id:
            rows = conn.execute(
                f"""
                SELECT DISTINCT UPPER(ht.{iso_col}) AS iso3
                FROM hs_triage ht
                WHERE ht.{run_col} = ?
                  AND ht.{iso_col} IS NOT NULL{ht_test}
                """,
                [hs_run_id],
            ).fetchall()
        else:
            return
    except Exception:
        LOGGER.exception("Failed to query HS country list from hs_triage")
        return

    for (iso3,) in rows or []:
        if not iso3:
            continue
        key = str(iso3).upper()
        if key not in base:
            base[key] = {
                "iso3": key,
                "n_questions": 0,
                "n_forecasted": 0,
                "last_triaged": None,
                "last_forecasted": None,
                "highest_rc_level": None,
                "highest_rc_score": None,
                "in_country_list": True,
            }
        else:
            base[key]["in_country_list"] = True

    # Mark existing entries that weren't from hs_triage
    for key in base:
        if "in_country_list" not in base[key]:
            base[key]["in_country_list"] = True  # has questions → in list


def _update_last_triaged(
    conn, base: dict[str, dict[str, Any]], include_test: bool = False
) -> None:
    if not base:
        return
    if not _table_exists(conn, "hs_runs"):
        return

    q_cols = _table_columns(conn, "questions")
    h_cols = _table_columns(conn, "hs_runs")
    q_run_col = _pick_column(q_cols, ["hs_run_id", "run_id"])
    h_run_col = _pick_column(h_cols, ["hs_run_id", "run_id"])

    ts_expr = None
    if "created_at" in h_cols and "generated_at" in h_cols:
        ts_expr = "COALESCE(h.created_at, h.generated_at)"
    elif "created_at" in h_cols:
        ts_expr = "h.created_at"
    elif "generated_at" in h_cols:
        ts_expr = "h.generated_at"

    if not (q_run_col and h_run_col and ts_expr):
        LOGGER.info("Skipping last_triaged; hs_runs join columns missing.")
        return

    q_test = _test_clause(conn, "questions", "q", include_test)
    h_test = _test_clause(conn, "hs_runs", "h", include_test)
    try:
        rows = conn.execute(
            f"""
            SELECT
              UPPER(q.iso3) AS iso3,
              STRFTIME(MAX({ts_expr}), '%Y-%m-%d') AS last_triaged
            FROM questions q
            JOIN hs_runs h ON q.{q_run_col} = h.{h_run_col}
            WHERE 1=1{q_test}{h_test}
            GROUP BY 1
            ORDER BY 1
            """
        ).fetchall()
    except Exception:
        LOGGER.exception("Failed to compute last_triaged")
        return

    for iso3, last_triaged in rows or []:
        key = str(iso3).upper() if iso3 else None
        if key and key in base:
            base[key]["last_triaged"] = last_triaged


def forecast_run_row_sql(alias: str = "fe", has_run_id: bool = True) -> str:
    """SQL predicate: a forecasts_ensemble row written by a forecast run.

    Leaves out backfills, Sibyl and derived copies, and rows with no run id
    (the run-less references), so a date read from what remains is the date
    of a production forecast run.
    """
    return (
        f"{alias}.model_name IS NOT NULL"
        f" AND LOWER({alias}.model_name) NOT LIKE '%\\_backfill' ESCAPE '\\'"
        f" AND LOWER({alias}.model_name) <> 'sibyl'"
        f" AND {alias}.model_name NOT LIKE '%\\_\\_%' ESCAPE '\\'"
        + (f" AND COALESCE({alias}.run_id, '') <> ''" if has_run_id else "")
    )


def _update_forecasts(
    conn,
    base: dict[str, dict[str, Any]],
    forecaster_run_id: str | None = None,
    include_test: bool = False,
) -> None:
    if not base:
        return
    if not _table_exists(conn, "forecasts_ensemble"):
        return

    fe_cols = _table_columns(conn, "forecasts_ensemble")
    status_col = _pick_column(fe_cols, ["status"])
    prob_col = _pick_column(fe_cols, ["probability", "p"])
    horizon_col = _pick_column(fe_cols, ["month_index", "horizon_m"])
    bucket_col = _pick_column(fe_cols, ["bucket_index", "class_bin"])
    ts_col = _pick_column(fe_cols, ["created_at", "timestamp"])

    if status_col:
        filter_expr = f"fe.{status_col} = 'ok'"
    elif prob_col and horizon_col and bucket_col:
        filter_expr = (
            f"fe.{prob_col} IS NOT NULL AND "
            f"fe.{horizon_col} IS NOT NULL AND "
            f"fe.{bucket_col} IS NOT NULL"
        )
    else:
        LOGGER.info("Skipping forecast stats; forecasts_ensemble columns missing.")
        return
    # Only the forecast runs' own rows count. A backfill (`*_backfill`, written
    # under past run ids with the day it was built), Sibyl's second opinion
    # (written a day after its run) and derived copies (`<model>__raw`) are
    # not forecasts made that day: on the 13 Dec 2026 release they gave twelve
    # countries a "last forecasted" of 11 Dec 2026 and one of 14 Nov 2026,
    # days on which no forecast run happened (Dec 2026 dashboard review).
    if "model_name" in fe_cols:
        filter_expr = f"({filter_expr}) AND {forecast_run_row_sql('fe', 'run_id' in fe_cols)}"

    last_expr = (
        f"STRFTIME(MAX(CASE WHEN {filter_expr} THEN fe.{ts_col} END), '%Y-%m-%d') "
        "AS last_forecasted"
        if ts_col
        else "NULL AS last_forecasted"
    )

    run_filter = ""
    run_params: list[str] = []
    if forecaster_run_id and "run_id" in fe_cols:
        run_filter = " AND fe.run_id = ?"
        run_params = [forecaster_run_id]
    # Test-run forecasts go in the JOIN condition (not WHERE) so a question
    # whose only forecasts are test rows still appears with n_forecasted=0.
    run_filter += _test_clause(conn, "forecasts_ensemble", "fe", include_test)
    q_test = _test_clause(conn, "questions", "q", include_test)

    try:
        rows = conn.execute(
            f"""
            SELECT
              UPPER(q.iso3) AS iso3,
              COUNT(DISTINCT CASE WHEN {filter_expr} THEN fe.question_id END) AS n_forecasted,
              {last_expr}
            FROM questions q
            LEFT JOIN forecasts_ensemble fe ON fe.question_id = q.question_id{run_filter}
            WHERE 1=1{q_test}
            GROUP BY 1
            ORDER BY 1
            """,
            run_params,
        ).fetchall()
    except Exception:
        LOGGER.exception("Failed to compute forecast stats")
        return

    for iso3, n_forecasted, last_forecasted in rows or []:
        key = str(iso3).upper() if iso3 else None
        if key and key in base:
            base[key]["n_forecasted"] = int(n_forecasted or 0)
            base[key]["last_forecasted"] = last_forecasted


def _hs_run_id_for_month(conn, year_month: str, include_test: bool = False) -> str | None:
    """Return the HS run ID whose timestamp falls within *year_month* (YYYY-MM).

    Prefers ``hs_runs``; falls back to ``hs_triage.created_at``.
    Returns the most-recent run in that month, or ``None``.
    """
    if _table_exists(conn, "hs_runs"):
        hs_cols = _table_columns(conn, "hs_runs")
        run_col = _pick_column(hs_cols, ["hs_run_id", "run_id"])
        if run_col:
            if "created_at" in hs_cols and "generated_at" in hs_cols:
                ts_expr = "COALESCE(created_at, generated_at)"
            elif "created_at" in hs_cols:
                ts_expr = "created_at"
            elif "generated_at" in hs_cols:
                ts_expr = "generated_at"
            else:
                ts_expr = None
            if ts_expr:
                row = conn.execute(
                    f"""
                    SELECT {run_col}
                    FROM hs_runs
                    WHERE STRFTIME({ts_expr}, '%Y-%m') = ?{_test_clause(conn, "hs_runs", "", include_test)}
                    ORDER BY {ts_expr} DESC NULLS LAST
                    LIMIT 1
                    """,
                    [year_month],
                ).fetchone()
                if row and row[0]:
                    return str(row[0])

    if _table_exists(conn, "hs_triage"):
        triage_cols = _table_columns(conn, "hs_triage")
        run_col = _pick_column(triage_cols, ["run_id", "hs_run_id"])
        if run_col and "created_at" in triage_cols:
            row = conn.execute(
                f"""
                SELECT DISTINCT {run_col}
                FROM hs_triage
                WHERE STRFTIME(created_at, '%Y-%m') = ?{_test_clause(conn, "hs_triage", "", include_test)}
                ORDER BY created_at DESC NULLS LAST
                LIMIT 1
                """,
                [year_month],
            ).fetchone()
            if row and row[0]:
                return str(row[0])

    return None


def _latest_hs_run_id(conn, include_test: bool = False) -> str | None:
    if _table_exists(conn, "hs_runs"):
        hs_cols = _table_columns(conn, "hs_runs")
        run_col = _pick_column(hs_cols, ["hs_run_id", "run_id"])
        if run_col:
            if "created_at" in hs_cols and "generated_at" in hs_cols:
                ts_expr = "COALESCE(created_at, generated_at)"
            elif "created_at" in hs_cols:
                ts_expr = "created_at"
            elif "generated_at" in hs_cols:
                ts_expr = "generated_at"
            else:
                ts_expr = None
            if ts_expr:
                row = conn.execute(
                    f"""
                    SELECT {run_col}
                    FROM hs_runs
                    WHERE 1=1{_test_clause(conn, "hs_runs", "", include_test)}
                    ORDER BY {ts_expr} DESC NULLS LAST
                    LIMIT 1
                    """
                ).fetchone()
                if row and row[0]:
                    return str(row[0])

    if not _table_exists(conn, "hs_triage"):
        return None

    triage_cols = _table_columns(conn, "hs_triage")
    run_col = _pick_column(triage_cols, ["run_id", "hs_run_id"])
    if not run_col:
        return None
    if "created_at" in triage_cols:
        order_expr = "created_at DESC NULLS LAST"
    else:
        order_expr = f"{run_col} DESC NULLS LAST"
    row = conn.execute(
        f"""
        SELECT {run_col}
        FROM hs_triage
        WHERE 1=1{_test_clause(conn, "hs_triage", "", include_test)}
        ORDER BY {order_expr}
        LIMIT 1
        """
    ).fetchone()
    if row and row[0]:
        return str(row[0])
    return None


def _update_highest_rc(
    conn,
    base: dict[str, dict[str, Any]],
    hs_run_id: str | None = None,
    forecaster_run_id: str | None = None,
    include_test: bool = False,
) -> None:
    """Populate ``highest_rc_level`` / ``highest_rc_score`` in *base*.

    When *forecaster_run_id* is given, RC data is scoped to the HS run(s)
    associated with questions in that forecaster run.
    When *hs_run_id* is given, RC data is taken from that single run (used when
    the caller has a specific run-month context).  When both are ``None``, RC data
    is joined through the ``questions`` table so each country gets RC values
    only from the run(s) that produced its questions.
    """
    if not base:
        return
    if not _table_exists(conn, "hs_triage"):
        return

    hs_cols = _table_columns(conn, "hs_triage")
    run_col = _pick_column(hs_cols, ["run_id", "hs_run_id"])
    iso_col = _pick_column(hs_cols, ["iso3"])
    level_col = _pick_column(hs_cols, ["regime_change_level"])
    score_col = _pick_column(hs_cols, ["regime_change_score"])

    if not (run_col and iso_col and level_col and score_col):
        _info_once(
            "highest_rc_missing_columns",
            "Skipping highest_rc fields; hs_triage missing regime_change columns.",
        )
        return

    ht_test = _test_clause(conn, "hs_triage", "ht", include_test)
    q_test = _test_clause(conn, "questions", "q", include_test)
    fe_test = _test_clause(conn, "forecasts_ensemble", "fe", include_test)
    try:
        if forecaster_run_id:
            # Forecaster-run mode: scope RC data to the HS run(s) associated
            # with questions in this specific forecaster run.
            rows = conn.execute(
                f"""
                SELECT
                  UPPER(ht.{iso_col}) AS iso3,
                  MAX(ht.{level_col}) AS highest_rc_level,
                  MAX(ht.{score_col}) AS highest_rc_score
                FROM hs_triage ht
                JOIN questions q
                  ON q.hs_run_id = ht.{run_col}
                 AND UPPER(q.iso3) = UPPER(ht.{iso_col})
                JOIN forecasts_ensemble fe
                  ON fe.question_id = q.question_id
                WHERE fe.run_id = ?{ht_test}{q_test}{fe_test}
                GROUP BY 1
                ORDER BY 1
                """,
                [forecaster_run_id],
            ).fetchall()
        elif hs_run_id:
            # Single-run mode: take RC from the specified run only.
            rows = conn.execute(
                f"""
                SELECT
                  UPPER(ht.{iso_col}) AS iso3,
                  MAX(ht.{level_col}) AS highest_rc_level,
                  MAX(ht.{score_col}) AS highest_rc_score
                FROM hs_triage ht
                WHERE ht.{run_col} = ?{ht_test}
                GROUP BY 1
                ORDER BY 1
                """,
                [hs_run_id],
            ).fetchall()
        else:
            # Per-country mode: join through questions so each country's RC
            # comes from the same run(s) that produced its questions.  This
            # avoids leaking RC data from a newer run onto countries whose
            # questions belong to an older run that predates RC scoring.
            rows = conn.execute(
                f"""
                SELECT
                  UPPER(ht.{iso_col}) AS iso3,
                  MAX(ht.{level_col}) AS highest_rc_level,
                  MAX(ht.{score_col}) AS highest_rc_score
                FROM hs_triage ht
                JOIN questions q
                  ON q.hs_run_id = ht.{run_col}
                 AND UPPER(q.iso3) = UPPER(ht.{iso_col})
                WHERE 1=1{ht_test}{q_test}
                GROUP BY 1
                ORDER BY 1
                """,
            ).fetchall()
    except Exception:
        LOGGER.exception("Failed to compute highest_rc fields")
        return

    for iso3, highest_rc_level, highest_rc_score in rows or []:
        key = str(iso3).upper() if iso3 else None
        if key and key in base:
            base[key]["highest_rc_level"] = (
                int(highest_rc_level) if highest_rc_level is not None else None
            )
            base[key]["highest_rc_score"] = (
                float(highest_rc_score) if highest_rc_score is not None else None
            )


def compute_countries_index(
    conn,
    metric_scope: str | None = None,
    year_month: str | None = None,
    forecaster_run_id: str | None = None,
    include_test: bool = False,
) -> list[dict[str, Any]]:
    if conn is None:
        return []
    if not _table_exists(conn, "questions"):
        return []

    q_cols = _table_columns(conn, "questions")
    if "iso3" not in q_cols or "question_id" not in q_cols:
        LOGGER.warning("questions table missing iso3/question_id columns.")
        return []

    # When a specific forecaster run is provided, scope everything to that run.
    if forecaster_run_id:
        base = _base_rows(conn, metric_scope=metric_scope, forecaster_run_id=forecaster_run_id, include_test=include_test)
        # Add HS country list countries (may have 0 questions for this metric).
        _add_hs_country_list(conn, base, forecaster_run_id=forecaster_run_id, include_test=include_test)
        if not base:
            return []
        _update_last_triaged(conn, base, include_test=include_test)
        _update_forecasts(conn, base, forecaster_run_id=forecaster_run_id, include_test=include_test)
        _update_highest_rc(conn, base, forecaster_run_id=forecaster_run_id, include_test=include_test)
        return [base[key] for key in sorted(base)]

    # Resolve the HS run for the requested month (or latest).
    hs_run_id: str | None = None
    if year_month:
        hs_run_id = _hs_run_id_for_month(conn, year_month, include_test=include_test)
    if not hs_run_id:
        hs_run_id = _latest_hs_run_id(conn, include_test=include_test)

    # Filter base rows by metric and run.
    run_filter = hs_run_id if year_month else None
    base = _base_rows(conn, metric_scope=metric_scope, hs_run_id=run_filter, include_test=include_test)
    # Add HS country list countries (may have 0 questions for this metric).
    _add_hs_country_list(conn, base, hs_run_id=hs_run_id, include_test=include_test)
    if not base:
        return []

    _update_last_triaged(conn, base, include_test=include_test)
    _update_forecasts(conn, base, include_test=include_test)
    # When a specific month is requested, use that run's RC data.
    # Otherwise let _update_highest_rc join through questions so each
    # country's RC comes from the run(s) that produced its questions.
    _update_highest_rc(conn, base, hs_run_id=hs_run_id if year_month else None, include_test=include_test)

    return [base[key] for key in sorted(base)]
