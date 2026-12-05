# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Helpers for aggregating LLM cost and latency summaries."""

from __future__ import annotations

import logging

import pandas as pd

from pythia.db.helpers import table_exists as _table_exists, table_columns as _table_columns, pick_column as _pick_column

COST_COLUMNS = [
    "grain",
    "row_type",
    "year",
    "month",
    "run_id",
    "model",
    "phase",
    "total_cost_usd",
    "n_questions",
    "avg_cost_per_question",
    "median_cost_per_question",
    "n_countries",
    "avg_cost_per_country",
    "median_cost_per_country",
]

LATENCY_COLUMNS = [
    "run_id",
    "year",
    "month",
    "model",
    "phase",
    "n_calls",
    "p50_elapsed_ms",
    "p90_elapsed_ms",
]

RUN_RUNTIME_COLUMNS = [
    "run_date",
    "run_id",
    "year",
    "month",
    "n_questions",
    "n_countries",
    "question_p50_ms",
    "question_p90_ms",
    "country_p50_ms",
    "country_p90_ms",
    "web_search_ms",
    "hs_ms",
    "research_ms",
    "forecast_ms",
    "scenario_ms",
    "prediction_markets_ms",
    "sibyl_ms",
    "resolution_ms",
    "interpreter_ms",
    "escalation_ms",
    "other_ms",
    "total_ms",
]

logger = logging.getLogger(__name__)

# Canonical phase buckets. Every llm_calls row is mapped to exactly one of these by
# phase_group(); anything that cannot be classified lands in "other" (surfaced by the
# diagnostic in _load_llm_calls so "other" means genuinely unmapped, not un-recovered).
CANONICAL_PHASES = [
    "web_search",
    "hs",
    "research",
    "forecast",
    "scenario",
    "prediction_markets",
    "sibyl",
    "resolution",
    "interpreter",
    "escalation",
    "other",
]


def phase_group(phase: str | None) -> str:
    """Map a raw ``phase`` (or ``component``) string to a canonical phase bucket.

    Ordered most-specific first. Recognizes both real ``phase`` values (e.g.
    ``"sibyl"``, ``"spd_forecast"``) and known ``component`` values (e.g.
    ``"HorizonScanner"``, ``"prediction_markets"``, ``"Researcher"``) so that
    phase-less generic rows can be attributed via their component (see
    ``_load_llm_calls``).
    """
    if not phase:
        return "other"
    value = str(phase).strip().lower()
    if not value:
        return "other"
    if "sibyl" in value:
        return "sibyl"
    if "prediction_market" in value or value in {"pm", "market"}:
        return "prediction_markets"
    # The PA resolution machine's document extraction (extract.py writes
    # phase='hazard_extraction', component='HazardResolution'). Checked
    # before the generic branches: "hazard_extraction" must not fall into
    # a web/hs bucket by substring accident, and the machine's spend must
    # never land in "other" — that is how Sibyl's went missing once.
    if "hazard" in value or value == "resolution":
        return "resolution"
    # The interpreter's report-generation call (interpreter/run.py writes
    # phase='interpreter', component='Interpreter'). Before the generic
    # branches for the same reason as hazard_extraction: one Opus call per
    # cycle in "other" is exactly how Sibyl's spend went missing once.
    if "interpreter" in value:
        return "interpreter"
    # The escalation layer's judge (pythia/tools/escalation_judge.py writes
    # phase='escalation'); before "hs"/"web" so no substring catches it.
    if value == "escalation" or "escalation_judge" in value:
        return "escalation"
    if "web" in value:  # web_search, web_research
        return "web_search"
    if value.startswith("hs") or "horizon" in value or "triage" in value:
        return "hs"  # HorizonScanner, hs.json_repair, hs_triage
    if "research" in value:  # Researcher, research_step
        return "research"
    if "scenario" in value:  # ScenarioWriter, scenario_build
        return "scenario"
    if "spd" in value or "forecast" in value or "ensemble" in value or "binary" in value:
        return "forecast"  # Forecaster, spd_v2, binary_v2, run_ensemble_*
    return "other"



def _normalize_string(series: pd.Series) -> pd.Series:
    """Normalize a string series: strip whitespace, convert empty/NA to None.

    Compatible with both object and StringDtype (pandas 3.0+).
    """
    # Convert to object dtype to avoid pd.NA vs None issues with StringDtype
    s = series.astype(object)
    s = s.where(s.notna(), None)

    def _clean(value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text if text else None

    return s.map(_clean)


def _load_llm_calls(conn, track: int | None = None, include_test: bool = False) -> pd.DataFrame:
    if not _table_exists(conn, "llm_calls"):
        return pd.DataFrame()

    cols = _table_columns(conn, "llm_calls")
    run_id_col = _pick_column(cols, ["run_id"])
    hs_run_id_col = _pick_column(cols, ["hs_run_id"])
    question_id_col = _pick_column(cols, ["question_id"])
    iso3_col = _pick_column(cols, ["iso3"])
    hazard_code_col = _pick_column(cols, ["hazard_code"])
    phase_col = _pick_column(cols, ["phase"])
    component_col = _pick_column(cols, ["component"])
    fc_run_id_col = _pick_column(cols, ["forecaster_run_id"])
    model_id_col = _pick_column(cols, ["model_id"])
    model_name_col = _pick_column(cols, ["model_name"])
    cost_col = _pick_column(cols, ["cost_usd"])
    elapsed_col = _pick_column(cols, ["elapsed_ms"])
    created_col = _pick_column(cols, ["created_at", "timestamp"])

    run_expr = f"CAST(lc.{run_id_col} AS VARCHAR) AS run_id" if run_id_col else "NULL AS run_id"
    hs_run_expr = (
        f"CAST(lc.{hs_run_id_col} AS VARCHAR) AS hs_run_id" if hs_run_id_col else "NULL AS hs_run_id"
    )
    question_expr = (
        f"CAST(lc.{question_id_col} AS VARCHAR) AS question_id"
        if question_id_col
        else "NULL AS question_id"
    )
    iso3_expr = f"CAST(lc.{iso3_col} AS VARCHAR) AS iso3" if iso3_col else "NULL AS iso3"
    phase_expr = f"CAST(lc.{phase_col} AS VARCHAR) AS phase" if phase_col else "NULL AS phase"
    component_expr = (
        f"CAST(lc.{component_col} AS VARCHAR) AS component"
        if component_col
        else "NULL AS component"
    )
    fc_run_expr = (
        f"CAST(lc.{fc_run_id_col} AS VARCHAR) AS forecaster_run_id"
        if fc_run_id_col
        else "NULL AS forecaster_run_id"
    )
    model_id_expr = (
        f"CAST(lc.{model_id_col} AS VARCHAR) AS model_id" if model_id_col else "NULL AS model_id"
    )
    model_name_expr = (
        f"CAST(lc.{model_name_col} AS VARCHAR) AS model_name"
        if model_name_col
        else "NULL AS model_name"
    )
    cost_expr = f"CAST(lc.{cost_col} AS DOUBLE) AS cost_usd" if cost_col else "0.0 AS cost_usd"
    elapsed_expr = (
        f"CAST(lc.{elapsed_col} AS DOUBLE) AS elapsed_ms" if elapsed_col else "NULL AS elapsed_ms"
    )
    created_expr = f"lc.{created_col} AS created_at" if created_col else "NULL AS created_at"

    # Build track resolution via LEFT JOINs to questions and hs_triage
    has_questions = _table_exists(conn, "questions")
    has_triage = _table_exists(conn, "hs_triage")
    q_has_track = has_questions and "track" in _table_columns(conn, "questions")
    t_has_track = has_triage and "track" in _table_columns(conn, "hs_triage")

    # Deduplicated hs_triage subquery to avoid row multiplication
    triage_sub = (
        "(SELECT run_id, iso3, hazard_code, track"
        " FROM (SELECT *, ROW_NUMBER() OVER ("
        "   PARTITION BY run_id, UPPER(iso3), UPPER(hazard_code)"
        "   ORDER BY created_at DESC NULLS LAST"
        " ) AS _rn FROM hs_triage) WHERE _rn = 1) t"
    )

    joins = ""
    track_select = "NULL AS track"
    if q_has_track and t_has_track and question_id_col and hs_run_id_col and iso3_col and hazard_code_col:
        joins = (
            f" LEFT JOIN questions q ON lc.{question_id_col} = q.question_id"
            f" LEFT JOIN {triage_sub} ON lc.{hs_run_id_col} = t.run_id"
            f" AND UPPER(lc.{iso3_col}) = UPPER(t.iso3)"
            f" AND UPPER(lc.{hazard_code_col}) = UPPER(t.hazard_code)"
        )
        track_select = "COALESCE(q.track, t.track) AS track"
    elif q_has_track and question_id_col:
        joins = f" LEFT JOIN questions q ON lc.{question_id_col} = q.question_id"
        track_select = "q.track AS track"
    elif t_has_track and hs_run_id_col and iso3_col and hazard_code_col:
        joins = (
            f" LEFT JOIN {triage_sub} ON lc.{hs_run_id_col} = t.run_id"
            f" AND UPPER(lc.{iso3_col}) = UPPER(t.iso3)"
            f" AND UPPER(lc.{hazard_code_col}) = UPPER(t.hazard_code)"
        )
        track_select = "t.track AS track"

    where = ""
    params: list[int] = []
    if track is not None and joins:
        # Build WHERE using the same track expression as the SELECT
        if q_has_track and t_has_track and question_id_col and hs_run_id_col and iso3_col and hazard_code_col:
            where = " WHERE COALESCE(q.track, t.track) = ?"
        elif q_has_track and question_id_col:
            where = " WHERE q.track = ?"
        elif t_has_track and hs_run_id_col and iso3_col and hazard_code_col:
            where = " WHERE t.track = ?"
        if where:
            params = [track]

    test_clause = "" if include_test else " AND COALESCE(lc.is_test, FALSE) = FALSE"
    if where:
        combined_where = where + test_clause
    elif test_clause:
        combined_where = " WHERE" + test_clause[4:]  # strip leading " AND"
    else:
        combined_where = ""

    sql = f"""
        SELECT
            {run_expr},
            {hs_run_expr},
            {question_expr},
            {iso3_expr},
            {phase_expr},
            {component_expr},
            {fc_run_expr},
            {model_id_expr},
            {model_name_expr},
            {cost_expr},
            {elapsed_expr},
            {created_expr},
            {track_select}
        FROM llm_calls lc{joins}{combined_where}
    """

    df = conn.execute(sql, params).fetchdf() if params else conn.execute(sql).fetchdf()
    if df.empty:
        return df

    for col in [
        "run_id",
        "hs_run_id",
        "forecaster_run_id",
        "question_id",
        "iso3",
        "phase",
        "component",
        "model_id",
        "model_name",
    ]:
        df[col] = _normalize_string(df[col])

    df["cost_usd"] = pd.to_numeric(df["cost_usd"], errors="coerce").fillna(0.0)
    df["elapsed_ms"] = pd.to_numeric(df["elapsed_ms"], errors="coerce")

    # Coalesce model_id → model_name → "unknown" (compatible with StringDtype)
    model_id = df["model_id"]
    model_name = df["model_name"]
    model = model_id.where(model_id.notna(), model_name)
    model = model.fillna("unknown")
    df["model"] = model

    # Attribute phase-less generic rows via their `component` (e.g. HorizonScanner,
    # prediction_markets, Researcher) before collapsing to canonical buckets. The
    # attribution data already exists in the DB — the old code just discarded it.
    phase_source = df["phase"].where(df["phase"].notna(), df["component"])
    df["phase"] = phase_source.map(phase_group)

    # Run linkage: prefer run_id, then hs_run_id, then forecaster_run_id (generic
    # rows write the forecaster run to forecaster_run_id, not run_id).
    run_key = df["run_id"].where(df["run_id"].notna(), df["hs_run_id"])
    run_key = run_key.where(run_key.notna(), df["forecaster_run_id"])
    df["run_id"] = run_key

    has_country_instance = df["run_id"].notna() & df["iso3"].notna()
    df["country_instance"] = None
    df.loc[has_country_instance, "country_instance"] = (
        df.loc[has_country_instance, "run_id"]
        + ":"
        + df.loc[has_country_instance, "iso3"]
    )

    created_at = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    df["year"] = created_at.dt.year.astype("Int64")
    df["month"] = created_at.dt.month.astype("Int64")
    df["created_at"] = created_at

    # Diagnostic: surface the components still landing in "other" so that bucket
    # means "genuinely unmapped", not "un-recovered". A non-empty breakdown here is
    # a signal to add a phase_group branch (or a real phase at the call site).
    other_mask = df["phase"] == "other"
    if bool(other_mask.any()):
        unmapped = (
            df.loc[other_mask, "component"].fillna("<null>").value_counts().head(10).to_dict()
        )
        logger.info(
            "costs: %d rows in 'other' phase; top components=%s",
            int(other_mask.sum()),
            unmapped,
        )

    return df[
        [
            "run_id",
            "question_id",
            "iso3",
            "country_instance",
            "phase",
            "model",
            "cost_usd",
            "elapsed_ms",
            "year",
            "month",
            "created_at",
        ]
    ]


def _with_group(df: pd.DataFrame, group_cols: list[str]) -> tuple[pd.DataFrame, list[str], bool]:
    if group_cols:
        return df, group_cols, False
    df = df.copy()
    df["_all"] = "all"
    return df, ["_all"], True


def _attach_entity_stats(
    summary: pd.DataFrame,
    df: pd.DataFrame,
    group_cols: list[str],
    entity_col: str,
    n_col: str,
    avg_col: str,
    median_col: str,
) -> pd.DataFrame:
    if entity_col not in df.columns or df[entity_col].isna().all():
        summary[n_col] = 0
        summary[avg_col] = None
        summary[median_col] = None
        return summary

    entity_df = df.dropna(subset=[entity_col])
    if entity_df.empty:
        summary[n_col] = 0
        summary[avg_col] = None
        summary[median_col] = None
        return summary

    per_entity = (
        entity_df.groupby(group_cols + [entity_col], dropna=False)["cost_usd"]
        .sum()
        .reset_index()
    )
    stats = (
        per_entity.groupby(group_cols, dropna=False)["cost_usd"]
        .agg(["mean", "median", "count"])
        .reset_index()
        .rename(columns={"mean": avg_col, "median": median_col, "count": n_col})
    )
    merged = summary.merge(stats, on=group_cols, how="left")
    merged[n_col] = merged[n_col].fillna(0).astype(int)
    return merged


def _compute_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=group_cols + ["total_cost_usd"])

    total = (
        df.groupby(group_cols, dropna=False)["cost_usd"]
        .sum()
        .reset_index()
        .rename(columns={"cost_usd": "total_cost_usd"})
    )
    summary = _attach_entity_stats(
        total, df, group_cols, "question_id", "n_questions", "avg_cost_per_question", "median_cost_per_question"
    )
    country_entity_col = "iso3"
    if "country_instance" in df.columns and not df["country_instance"].isna().all():
        country_entity_col = "country_instance"
    summary = _attach_entity_stats(
        summary,
        df,
        group_cols,
        country_entity_col,
        "n_countries",
        "avg_cost_per_country",
        "median_cost_per_country",
    )
    return summary


def _finalize_costs_frame(
    df: pd.DataFrame,
    grain: str,
    row_type: str,
    include_model: bool,
    include_phase: bool,
) -> pd.DataFrame:
    df = df.copy()
    df["grain"] = grain
    df["row_type"] = row_type
    if "year" not in df.columns:
        df["year"] = pd.NA
    if "month" not in df.columns:
        df["month"] = pd.NA
    if "run_id" not in df.columns:
        df["run_id"] = pd.NA
    if "model" not in df.columns:
        df["model"] = pd.NA
    if "phase" not in df.columns:
        df["phase"] = pd.NA
    if not include_model:
        df["model"] = pd.NA
    if not include_phase:
        df["phase"] = pd.NA
    for col in [
        "total_cost_usd",
        "n_questions",
        "avg_cost_per_question",
        "median_cost_per_question",
        "n_countries",
        "avg_cost_per_country",
        "median_cost_per_country",
    ]:
        if col not in df.columns:
            df[col] = pd.NA
    return df[COST_COLUMNS]


def _build_costs_grain(df: pd.DataFrame, grain: str, group_cols: list[str]) -> dict[str, pd.DataFrame]:
    if df.empty:
        empty = pd.DataFrame(columns=COST_COLUMNS)
        return {"summary": empty, "by_model": empty, "by_phase": empty}

    df_grouped, group_cols_use, drop_all = _with_group(df, group_cols)
    summary = _compute_summary(df_grouped, group_cols_use)
    by_model = _compute_summary(df_grouped, group_cols_use + ["model"])
    by_phase = _compute_summary(df_grouped, group_cols_use + ["phase"])

    if drop_all:
        summary = summary.drop(columns=group_cols_use)
        by_model = by_model.drop(columns=group_cols_use)
        by_phase = by_phase.drop(columns=group_cols_use)

    return {
        "summary": _finalize_costs_frame(summary, grain, "summary", include_model=False, include_phase=False),
        "by_model": _finalize_costs_frame(by_model, grain, "by_model", include_model=True, include_phase=False),
        "by_phase": _finalize_costs_frame(by_phase, grain, "by_phase", include_model=False, include_phase=True),
    }


def build_costs_total(conn, track: int | None = None, include_test: bool = False) -> dict[str, pd.DataFrame]:
    df = _load_llm_calls(conn, track=track, include_test=include_test)
    return _build_costs_grain(df, "total", [])


def build_costs_monthly(conn, track: int | None = None, include_test: bool = False) -> dict[str, pd.DataFrame]:
    df = _load_llm_calls(conn, track=track, include_test=include_test)
    return _build_costs_grain(df, "monthly", ["year", "month"])


def build_costs_runs(conn, track: int | None = None, include_test: bool = False) -> dict[str, pd.DataFrame]:
    df = _load_llm_calls(conn, track=track, include_test=include_test)
    if df.empty:
        empty = pd.DataFrame(columns=COST_COLUMNS)
        return {"summary": empty, "by_model": empty, "by_phase": empty}

    metadata = (
        df.groupby(["run_id"], dropna=False)["created_at"]
        .min()
        .reset_index()
        .rename(columns={"created_at": "run_created_at"})
    )
    if not metadata.empty:
        metadata["year"] = metadata["run_created_at"].dt.year.astype("Int64")
        metadata["month"] = metadata["run_created_at"].dt.month.astype("Int64")
    else:
        metadata["year"] = pd.NA
        metadata["month"] = pd.NA

    tables = _build_costs_grain(df, "run", ["run_id"])
    for key, table in tables.items():
        if table.empty:
            continue
        table = table.merge(metadata[["run_id", "year", "month"]], on="run_id", how="left")
        table["year"] = table["year_y"].combine_first(table["year_x"])
        table["month"] = table["month_y"].combine_first(table["month_x"])
        table = table.drop(columns=["year_x", "year_y", "month_x", "month_y"])
        tables[key] = table[COST_COLUMNS]
    return tables


def build_latencies_runs(conn, track: int | None = None, include_test: bool = False) -> pd.DataFrame:
    df = _load_llm_calls(conn, track=track, include_test=include_test)
    if df.empty or "elapsed_ms" not in df.columns:
        return pd.DataFrame(columns=LATENCY_COLUMNS)

    df = df[df["elapsed_ms"].notna()]
    if df.empty:
        return pd.DataFrame(columns=LATENCY_COLUMNS)

    group_cols = ["run_id", "year", "month", "model", "phase"]
    agg = (
        df.groupby(group_cols, dropna=False)["elapsed_ms"]
        .agg(
            n_calls="count",
            p50_elapsed_ms="median",
            p90_elapsed_ms=lambda s: s.quantile(0.9),
        )
        .reset_index()
    )
    agg["n_calls"] = agg["n_calls"].fillna(0).astype(int)
    return agg[LATENCY_COLUMNS]


def _empty_run_runtimes_frame(**attrs: int) -> pd.DataFrame:
    empty = pd.DataFrame(columns=RUN_RUNTIME_COLUMNS)
    if attrs:
        empty.attrs.update(attrs)
    return empty


def build_run_runtimes(conn, track: int | None = None, include_test: bool = False) -> pd.DataFrame:
    df = _load_llm_calls(conn, track=track, include_test=include_test)
    total_rows = len(df)
    missing_elapsed_ms = int(df["elapsed_ms"].isna().sum()) if "elapsed_ms" in df.columns else total_rows
    missing_created_at = (
        int(df["created_at"].isna().sum()) if "created_at" in df.columns else total_rows
    )
    missing_run_id = int(df["run_id"].isna().sum()) if "run_id" in df.columns else total_rows
    attrs = {
        "total_rows": total_rows,
        "missing_elapsed_ms": missing_elapsed_ms,
        "missing_created_at": missing_created_at,
        "missing_run_id": missing_run_id,
    }

    if df.empty or "elapsed_ms" not in df.columns or "created_at" not in df.columns:
        return _empty_run_runtimes_frame(**attrs)

    df = df[df["elapsed_ms"].notna() & df["created_at"].notna() & df["run_id"].notna()]
    if df.empty:
        return _empty_run_runtimes_frame(**attrs)

    base = (
        df.groupby("run_id", as_index=False)
        .agg(
            run_created_at=("created_at", "min"),
            n_questions=("question_id", lambda s: s.dropna().nunique()),
            n_countries=("iso3", lambda s: s.dropna().nunique()),
        )
        .reset_index(drop=True)
    )
    base["run_date"] = base["run_created_at"].dt.strftime("%Y-%m-%d")
    base["year"] = base["run_created_at"].dt.year.astype("Int64")
    base["month"] = base["run_created_at"].dt.month.astype("Int64")
    if not base["run_id"].is_unique:
        counts = base["run_id"].value_counts().head(10).to_dict()
        logger.error("run_runtimes duplicate run_id rows detected: %s", counts)
        raise ValueError("run_runtimes base rows are not unique by run_id")

    phase_totals = (
        df.groupby(["run_id", "phase"], as_index=False)["elapsed_ms"].sum()
    )
    pivot = phase_totals.pivot(index="run_id", columns="phase", values="elapsed_ms")
    pivot = pivot.fillna(0.0)
    known_phases = set(CANONICAL_PHASES)
    other_cols = [col for col in pivot.columns if col not in known_phases]
    if other_cols:
        pivot["other"] = pivot.get("other", 0.0) + pivot[other_cols].sum(axis=1)
        pivot = pivot.drop(columns=other_cols)
    for phase in known_phases:
        if phase not in pivot.columns:
            pivot[phase] = 0.0
    pivot = pivot.reset_index()
    phase_columns = {
        "web_search": "web_search_ms",
        "hs": "hs_ms",
        "research": "research_ms",
        "forecast": "forecast_ms",
        "scenario": "scenario_ms",
        "prediction_markets": "prediction_markets_ms",
        "sibyl": "sibyl_ms",
        "resolution": "resolution_ms",
        "interpreter": "interpreter_ms",
        "escalation": "escalation_ms",
        "other": "other_ms",
    }
    pivot = pivot.rename(columns=phase_columns)
    for column in phase_columns.values():
        pivot[column] = pd.to_numeric(pivot[column], errors="coerce").fillna(0.0)
    pivot["total_ms"] = pivot[list(phase_columns.values())].sum(axis=1)
    if not pivot["run_id"].is_unique:
        counts = pivot["run_id"].value_counts().head(10).to_dict()
        logger.error("run_runtimes phase totals not unique: %s", counts)
        raise ValueError("run_runtimes phase totals are not unique by run_id")

    q_totals = (
        df.dropna(subset=["question_id"])
        .groupby(["run_id", "question_id"])["elapsed_ms"]
        .sum()
    )
    q_pct = (
        q_totals.groupby("run_id").quantile([0.5, 0.9]).unstack()
        if not q_totals.empty
        else pd.DataFrame()
    )
    if not q_pct.empty:
        q_pct = q_pct.rename(columns={0.5: "question_p50_ms", 0.9: "question_p90_ms"}).reset_index()
    else:
        q_pct = pd.DataFrame(columns=["run_id", "question_p50_ms", "question_p90_ms"])

    c_totals = (
        df.dropna(subset=["iso3"])
        .groupby(["run_id", "iso3"])["elapsed_ms"]
        .sum()
    )
    c_pct = (
        c_totals.groupby("run_id").quantile([0.5, 0.9]).unstack()
        if not c_totals.empty
        else pd.DataFrame()
    )
    if not c_pct.empty:
        c_pct = c_pct.rename(columns={0.5: "country_p50_ms", 0.9: "country_p90_ms"}).reset_index()
    else:
        c_pct = pd.DataFrame(columns=["run_id", "country_p50_ms", "country_p90_ms"])

    merged = base.merge(pivot, on="run_id", how="left", validate="one_to_one")
    merged = merged.merge(q_pct, on="run_id", how="left", validate="one_to_one")
    merged = merged.merge(c_pct, on="run_id", how="left", validate="one_to_one")

    for column in phase_columns.values():
        if column not in merged.columns:
            merged[column] = 0.0
        merged[column] = merged[column].fillna(0.0)
    if "total_ms" not in merged.columns:
        merged["total_ms"] = merged[list(phase_columns.values())].sum(axis=1)

    for column in RUN_RUNTIME_COLUMNS:
        if column not in merged.columns:
            merged[column] = None

    if not merged["run_id"].is_unique:
        counts = merged["run_id"].value_counts().head(10).to_dict()
        logger.error("run_runtimes merge produced duplicate run_id rows: %s", counts)
        raise ValueError("run_runtimes output is not unique by run_id")

    missing_percentiles = merged[
        merged[
            ["question_p50_ms", "question_p90_ms", "country_p50_ms", "country_p90_ms"]
        ].isna().any(axis=1)
    ]
    if not missing_percentiles.empty:
        question_groups = q_totals.groupby(level=0).size()
        country_groups = c_totals.groupby(level=0).size()
        for _, row in missing_percentiles.iterrows():
            run_id = row["run_id"]
            logger.warning(
                "run_runtimes missing percentiles run_id=%s question_groups=%s country_groups=%s",
                run_id,
                int(question_groups.get(run_id, 0)),
                int(country_groups.get(run_id, 0)),
            )

    merged.attrs.update(attrs)
    return merged[RUN_RUNTIME_COLUMNS]
