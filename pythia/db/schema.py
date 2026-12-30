# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

from __future__ import annotations

import atexit
import logging
import os
import threading
from pathlib import Path
from typing import Optional, Sequence

import duckdb
from duckdb import CatalogException

from pythia.buckets import BucketSpec, BUCKET_SPECS, bucket_schema_version
from pythia.config import load as load_config

PYTHIA_DEFAULT_DB_URL = "duckdb:///data/resolver.duckdb"

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Connection pool — reuse DuckDB connections instead of open/close per call.
# ---------------------------------------------------------------------------
_POOL_LOCK = threading.Lock()
_CONN_POOL: dict[str, list[duckdb.DuckDBPyConnection]] = {}  # db_path → [conn, ...]
_MAX_POOL_SIZE = 4


class _PooledConnection:
    """Thin proxy that returns the connection to the pool on close()."""

    __slots__ = ("_raw", "_pool_key", "_returned")

    def __init__(self, raw: duckdb.DuckDBPyConnection, pool_key: str) -> None:
        self._raw = raw
        self._pool_key = pool_key
        self._returned = False

    def __getattr__(self, name: str):
        return getattr(self._raw, name)

    def close(self) -> None:
        if self._returned:
            return
        self._returned = True
        _return_to_pool(self._pool_key, self._raw)

    def __del__(self) -> None:
        self.close()


def _return_to_pool(pool_key: str, conn: duckdb.DuckDBPyConnection) -> None:
    with _POOL_LOCK:
        pool = _CONN_POOL.setdefault(pool_key, [])
        if len(pool) < _MAX_POOL_SIZE:
            try:
                conn.execute("SELECT 1")
                pool.append(conn)
                return
            except Exception:
                pass
        # Pool full or unhealthy — actually close.
        try:
            conn.close()
        except Exception:
            pass


def _checkout_from_pool(pool_key: str) -> duckdb.DuckDBPyConnection | None:
    with _POOL_LOCK:
        pool = _CONN_POOL.get(pool_key, [])
        while pool:
            conn = pool.pop()
            try:
                conn.execute("SELECT 1")
                return conn
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
    return None


def _close_all_pooled() -> None:
    with _POOL_LOCK:
        for pool in _CONN_POOL.values():
            for conn in pool:
                try:
                    conn.close()
                except Exception:
                    pass
        _CONN_POOL.clear()


atexit.register(_close_all_pooled)


def close_pooled_connections() -> None:
    """Really close every idle pooled connection.

    ``_PooledConnection.close()`` keeps the underlying DuckDB connection open
    in the pool, and DuckDB caches a database instance per path while ANY
    connection to it is open. A long-lived process that swaps the file under
    a path (the API's release sync) must call this first, or every reopen is
    handed the instance it already had: the API served the DB it booted with
    until it restarted (Oct 2026).
    """
    _close_all_pooled()


def get_db_url() -> str:
    """Return the DuckDB URL Pythia should use.

    Precedence:
    1. PYTHIA_DB_URL environment variable
    2. app.db_url from config
    3. PYTHIA_DEFAULT_DB_URL fallback
    """

    try:
        cfg = load_config() or {}
    except Exception:
        cfg = {}

    app_cfg = cfg.get("app") or {}
    cfg_url = app_cfg.get("db_url")
    env_url = os.getenv("PYTHIA_DB_URL")

    if env_url:
        if env_url != cfg_url:
            logger.debug(
                "Using PYTHIA_DB_URL override for DuckDB (env wins over config): %s",
                env_url,
            )
        return env_url

    if cfg_url:
        logger.debug("Using DuckDB URL from config: %s", cfg_url)
        return cfg_url

    logger.debug("Using PYTHIA default DuckDB URL: %s", PYTHIA_DEFAULT_DB_URL)
    return PYTHIA_DEFAULT_DB_URL


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection for Pythia using the configured URL.

    For file-backed databases, we always open in read-write mode to avoid
    DuckDB's "different configuration" error when mixing read-only and
    read-write connections in the same process. For in-memory DBs we honour
    the caller's requested read_only flag.

    File-backed connections are drawn from a pool when available.  The
    returned object is a thin wrapper whose ``close()`` returns the
    underlying connection to the pool instead of destroying it.
    """

    url = get_db_url()
    if url.startswith("duckdb:///"):
        db_path = url[len("duckdb:///") :]
    else:
        db_path = url

    if db_path not in {":memory:"}:
        db_path_obj = Path(db_path)
        parent = db_path_obj.parent
        if parent:
            parent.mkdir(parents=True, exist_ok=True)

    if db_path == ":memory:":
        effective_read_only = read_only
        logger.debug(
            "Connecting to DuckDB at %s (requested read_only=%s, using_read_only=%s)",
            db_path,
            read_only,
            effective_read_only,
        )
        return duckdb.connect(db_path, read_only=effective_read_only)

    effective_read_only = False

    # Try to reuse a pooled connection for file-backed databases.
    pooled = _checkout_from_pool(db_path)
    if pooled is not None:
        logger.debug("Reusing pooled DuckDB connection for %s", db_path)
        return _PooledConnection(pooled, db_path)

    logger.debug(
        "Opening new DuckDB connection for %s (requested read_only=%s, forcing_read_only=%s for file-backed DB)",
        db_path,
        read_only,
        effective_read_only,
    )
    raw = duckdb.connect(db_path, read_only=effective_read_only)
    return _PooledConnection(raw, db_path)


def _existing_columns(con: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    """Return a set of existing column names for a given table, lower-cased."""

    try:
        rows = con.execute(f"PRAGMA table_info('{table}')").fetchall()
    except Exception:
        return set()
    return {str(r[1]).lower() for r in rows}


def _ensure_table_and_columns(
    con: duckdb.DuckDBPyConnection,
    table: str,
    create_sql: str,
    required_columns: dict[str, str],
) -> None:
    """Ensure a table exists and contains required columns."""

    con.execute(create_sql)
    existing = _existing_columns(con, table)

    for col, col_type in required_columns.items():
        if col.lower() in existing:
            continue
        try:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")
        except CatalogException:
            continue


def _ensure_hs_triage_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the hs_triage table exists for HS v2 triage outputs."""

    _ensure_table_and_columns(
        con,
        "hs_triage",
        """
        CREATE TABLE IF NOT EXISTS hs_triage (
            run_id TEXT NOT NULL,
            iso3 TEXT NOT NULL,
            hazard_code TEXT NOT NULL,
            tier TEXT NOT NULL,
            triage_score DOUBLE NOT NULL,
            need_full_spd BOOLEAN NOT NULL,
            drivers_json TEXT,
            regime_shifts_json TEXT,
            data_quality_json TEXT,
            scenario_stub TEXT,
            regime_change_likelihood DOUBLE,
            regime_change_magnitude DOUBLE,
            regime_change_score DOUBLE,
            regime_change_level INTEGER,
            regime_change_direction TEXT,
            regime_change_window TEXT,
            regime_change_json TEXT,
            track INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        {
            "run_id": "TEXT",
            "iso3": "TEXT",
            "hazard_code": "TEXT",
            "tier": "TEXT",
            "triage_score": "DOUBLE",
            "need_full_spd": "BOOLEAN",
            "drivers_json": "TEXT",
            "regime_shifts_json": "TEXT",
            "data_quality_json": "TEXT",
            "scenario_stub": "TEXT",
            "regime_change_likelihood": "DOUBLE",
            "regime_change_magnitude": "DOUBLE",
            "regime_change_score": "DOUBLE",
            "regime_change_level": "INTEGER",
            "regime_change_direction": "TEXT",
            "regime_change_window": "TEXT",
            "regime_change_json": "TEXT",
            "track": "INTEGER",
            "created_at": "TIMESTAMP",
            "is_test": "BOOLEAN DEFAULT FALSE",
        },
    )


def _ensure_question_research_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the question_research table exists for Researcher v2 outputs."""

    _ensure_table_and_columns(
        con,
        "question_research",
        """
        CREATE TABLE IF NOT EXISTS question_research (
            run_id TEXT NOT NULL,
            question_id TEXT NOT NULL,
            iso3 TEXT NOT NULL,
            hazard_code TEXT NOT NULL,
            metric TEXT NOT NULL,
            research_json TEXT NOT NULL,
            hs_evidence_json TEXT,
            question_evidence_json TEXT,
            merged_evidence_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        {
            "run_id": "TEXT",
            "question_id": "TEXT",
            "iso3": "TEXT",
            "hazard_code": "TEXT",
            "metric": "TEXT",
            "research_json": "TEXT",
            "hs_evidence_json": "TEXT",
            "question_evidence_json": "TEXT",
            "merged_evidence_json": "TEXT",
            "created_at": "TIMESTAMP",
            "is_test": "BOOLEAN DEFAULT FALSE",
        },
    )


def _ensure_question_run_metrics_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the question_run_metrics table exists for per-question metrics."""

    _ensure_table_and_columns(
        con,
        "question_run_metrics",
        """
        CREATE TABLE IF NOT EXISTS question_run_metrics (
            run_id TEXT NOT NULL,
            question_id TEXT NOT NULL,
            iso3 TEXT,
            hazard_code TEXT,
            metric TEXT,
            started_at_utc TIMESTAMP,
            finished_at_utc TIMESTAMP,
            wall_ms BIGINT,
            compute_ms BIGINT,
            queue_ms BIGINT,
            cost_usd DOUBLE,
            n_spd_models_expected INTEGER,
            n_spd_models_ok INTEGER,
            missing_model_ids_json TEXT,
            phase_max_ms_json TEXT,
            phase_cost_usd_json TEXT,
            PRIMARY KEY (run_id, question_id)
        );
        """,
        {
            "run_id": "TEXT",
            "question_id": "TEXT",
            "iso3": "TEXT",
            "hazard_code": "TEXT",
            "metric": "TEXT",
            "started_at_utc": "TIMESTAMP",
            "finished_at_utc": "TIMESTAMP",
            "wall_ms": "BIGINT",
            "compute_ms": "BIGINT",
            "queue_ms": "BIGINT",
            "cost_usd": "DOUBLE",
            "n_spd_models_expected": "INTEGER",
            "n_spd_models_ok": "INTEGER",
            "missing_model_ids_json": "TEXT",
            "phase_max_ms_json": "TEXT",
            "phase_cost_usd_json": "TEXT",
            "is_test": "BOOLEAN DEFAULT FALSE",
        },
    )


def _ensure_scenarios_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the scenarios table exists for Scenario Writer outputs."""

    _ensure_table_and_columns(
        con,
        "scenarios",
        """
        CREATE TABLE IF NOT EXISTS scenarios (
            run_id TEXT NOT NULL,
            iso3 TEXT NOT NULL,
            hazard_code TEXT NOT NULL,
            metric TEXT NOT NULL,
            scenario_type TEXT NOT NULL,
            bucket_label TEXT NOT NULL,
            probability DOUBLE NOT NULL,
            text TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        {
            "run_id": "TEXT",
            "iso3": "TEXT",
            "hazard_code": "TEXT",
            "metric": "TEXT",
            "scenario_type": "TEXT",
            "bucket_label": "TEXT",
            "probability": "DOUBLE",
            "text": "TEXT",
            "created_at": "TIMESTAMP",
            "is_test": "BOOLEAN DEFAULT FALSE",
        },
    )


def _ensure_acled_political_events_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the acled_political_events table exists."""

    _ensure_table_and_columns(
        con,
        "acled_political_events",
        """
        CREATE TABLE IF NOT EXISTS acled_political_events (
            iso3             VARCHAR NOT NULL,
            event_id         VARCHAR NOT NULL,
            event_date       VARCHAR,
            event_type       VARCHAR,
            sub_event_type   VARCHAR,
            actor1           VARCHAR,
            actor2           VARCHAR,
            admin1           VARCHAR,
            location         VARCHAR,
            notes_excerpt    VARCHAR,
            fatalities       INTEGER,
            fetched_at       VARCHAR,
            PRIMARY KEY (iso3, event_id)
        );
        """,
        {
            "iso3": "VARCHAR",
            "event_id": "VARCHAR",
            "event_date": "VARCHAR",
            "event_type": "VARCHAR",
            "sub_event_type": "VARCHAR",
            "actor1": "VARCHAR",
            "actor2": "VARCHAR",
            "admin1": "VARCHAR",
            "location": "VARCHAR",
            "notes_excerpt": "VARCHAR",
            "fatalities": "INTEGER",
            "fetched_at": "VARCHAR",
        },
    )


def _ensure_acaps_inform_severity_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the acaps_inform_severity table exists."""

    _ensure_table_and_columns(
        con,
        "acaps_inform_severity",
        """
        CREATE TABLE IF NOT EXISTS acaps_inform_severity (
            iso3                VARCHAR NOT NULL,
            crisis_id           VARCHAR NOT NULL,
            snapshot_date       VARCHAR NOT NULL,
            severity_score      DOUBLE,
            severity_category   VARCHAR,
            impact_score        DOUBLE,
            conditions_score    DOUBLE,
            complexity_score    DOUBLE,
            crisis_name         VARCHAR,
            top_indicators_json VARCHAR,
            fetched_at          VARCHAR,
            PRIMARY KEY (iso3, crisis_id, snapshot_date)
        );
        """,
        {
            "iso3": "VARCHAR",
            "crisis_id": "VARCHAR",
            "snapshot_date": "VARCHAR",
            "severity_score": "DOUBLE",
            "severity_category": "VARCHAR",
            "impact_score": "DOUBLE",
            "conditions_score": "DOUBLE",
            "complexity_score": "DOUBLE",
            "crisis_name": "VARCHAR",
            "top_indicators_json": "VARCHAR",
            "fetched_at": "VARCHAR",
        },
    )


def _ensure_acaps_inform_severity_trend_table(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Ensure the acaps_inform_severity_trend table exists."""

    _ensure_table_and_columns(
        con,
        "acaps_inform_severity_trend",
        """
        CREATE TABLE IF NOT EXISTS acaps_inform_severity_trend (
            iso3           VARCHAR NOT NULL,
            snapshot_date  VARCHAR NOT NULL,
            score          DOUBLE,
            fetched_at     VARCHAR,
            source         VARCHAR,
            PRIMARY KEY (iso3, snapshot_date)
        );
        """,
        {
            "iso3": "VARCHAR",
            "snapshot_date": "VARCHAR",
            "score": "DOUBLE",
            "fetched_at": "VARCHAR",
            "source": "VARCHAR",
        },
    )


def _ensure_acaps_risk_radar_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the acaps_risk_radar table exists."""

    _ensure_table_and_columns(
        con,
        "acaps_risk_radar",
        """
        CREATE TABLE IF NOT EXISTS acaps_risk_radar (
            iso3              VARCHAR NOT NULL,
            risk_id           VARCHAR NOT NULL,
            risk_title        VARCHAR,
            risk_type         VARCHAR,
            risk_level        VARCHAR,
            probability       VARCHAR,
            impact            INTEGER,
            risk_trend        VARCHAR,
            expected_exposure VARCHAR,
            triggers_summary  VARCHAR,
            rationale_excerpt VARCHAR,
            triggers_json     VARCHAR,
            status            VARCHAR,
            fetched_at        VARCHAR,
            PRIMARY KEY (iso3, risk_id)
        );
        """,
        {
            "iso3": "VARCHAR",
            "risk_id": "VARCHAR",
            "risk_title": "VARCHAR",
            "risk_type": "VARCHAR",
            "risk_level": "VARCHAR",
            "probability": "VARCHAR",
            "impact": "INTEGER",
            "risk_trend": "VARCHAR",
            "expected_exposure": "VARCHAR",
            "triggers_summary": "VARCHAR",
            "rationale_excerpt": "VARCHAR",
            "triggers_json": "VARCHAR",
            "status": "VARCHAR",
            "fetched_at": "VARCHAR",
        },
    )


def _ensure_acaps_daily_monitoring_table(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Ensure the acaps_daily_monitoring table exists."""

    _ensure_table_and_columns(
        con,
        "acaps_daily_monitoring",
        """
        CREATE TABLE IF NOT EXISTS acaps_daily_monitoring (
            iso3                VARCHAR NOT NULL,
            entry_id            VARCHAR NOT NULL,
            entry_date          VARCHAR,
            latest_developments VARCHAR,
            source              VARCHAR,
            weekly_pick         BOOLEAN,
            fetched_at          VARCHAR,
            PRIMARY KEY (iso3, entry_id)
        );
        """,
        {
            "iso3": "VARCHAR",
            "entry_id": "VARCHAR",
            "entry_date": "VARCHAR",
            "latest_developments": "VARCHAR",
            "source": "VARCHAR",
            "weekly_pick": "BOOLEAN",
            "fetched_at": "VARCHAR",
        },
    )


def _ensure_acaps_humanitarian_access_table(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Ensure the acaps_humanitarian_access table exists."""

    _ensure_table_and_columns(
        con,
        "acaps_humanitarian_access",
        """
        CREATE TABLE IF NOT EXISTS acaps_humanitarian_access (
            iso3              VARCHAR NOT NULL,
            crisis_id         VARCHAR NOT NULL,
            snapshot_date     VARCHAR,
            access_score      DOUBLE,
            access_category   VARCHAR,
            fetched_at        VARCHAR,
            PRIMARY KEY (iso3, crisis_id, snapshot_date)
        );
        """,
        {
            "iso3": "VARCHAR",
            "crisis_id": "VARCHAR",
            "snapshot_date": "VARCHAR",
            "access_score": "DOUBLE",
            "access_category": "VARCHAR",
            "fetched_at": "VARCHAR",
        },
    )


def _seed_bucket_definitions(
    con: duckdb.DuckDBPyConnection,
    metric: str,
    specs: Sequence[BucketSpec],
) -> None:
    """Ensure bucket_definitions rows exist for a metric."""

    metric_upper = metric.upper()
    rows = con.execute(
        """
        SELECT COUNT(*)
        FROM bucket_definitions
        WHERE upper(metric) = ?
        """,
        [metric_upper],
    ).fetchone()

    if rows and (rows[0] or 0) >= len(specs):
        return

    con.execute(
        """
        DELETE FROM bucket_definitions
        WHERE upper(metric) = ?
        """,
        [metric_upper],
    )

    for spec in specs:
        con.execute(
            """
            INSERT INTO bucket_definitions (
                metric, bucket_index, label, lower_bound, upper_bound
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                metric_upper,
                int(spec.idx),
                spec.label,
                None if spec.lower is None else float(spec.lower),
                None if spec.upper is None else float(spec.upper),
            ],
        )


def _seed_bucket_centroids(
    con: duckdb.DuckDBPyConnection,
    metric: str,
    specs: Sequence[BucketSpec],
) -> None:
    """Ensure wildcard centroids exist in bucket_centroids."""

    metric_upper = metric.upper()
    version = bucket_schema_version(metric)
    rows = con.execute(
        """
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE schema_version = ?)
        FROM bucket_centroids
        WHERE upper(metric) = ? AND hazard_code = '*'
        """,
        [version, metric_upper],
    ).fetchone()

    total = (rows[0] or 0) if rows else 0
    current = (rows[1] or 0) if rows else 0
    # Reseed when incomplete OR when any wildcard row predates the current
    # bucket-boundary layout (schema_version NULL or stale) — seeds are
    # derived from BUCKET_SPECS, so rebuilding is always safe.
    if total >= len(specs) and current == total:
        return

    con.execute(
        """
        DELETE FROM bucket_centroids
        WHERE upper(metric) = ? AND hazard_code = '*'
        """,
        [metric_upper],
    )

    for spec in specs:
        con.execute(
            """
            INSERT INTO bucket_centroids
                (hazard_code, metric, bucket_index, centroid, schema_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            ["*", metric_upper, int(spec.idx), float(spec.centroid), version],
        )


def ensure_sibyl_calibration_advice_table(con: duckdb.DuckDBPyConnection) -> None:
    """Sibyl's own calibration advice, one row per (month, class).

    Written by ``sibyl.advice`` and read by ``sibyl.calibration.load_advice``.
    Deliberately separate from ``calibration_advice``: the standard generator
    deletes that table's non-shared rows every month, and Sibyl's advice must
    not depend on (or leak into) the standard track's. The pooled row across
    the four classes carries ``hazard_code = metric = '*'``. A row is written
    for every class with a scored question, with an empty ``advice`` when the
    class is gated, so ``findings_json`` always says how far it has to go.
    """
    _ensure_table_and_columns(
        con,
        "sibyl_calibration_advice",
        """
        CREATE TABLE IF NOT EXISTS sibyl_calibration_advice (
            as_of_month TEXT,
            hazard_code TEXT,
            metric TEXT,
            scope TEXT,
            n_questions INTEGER,
            advice TEXT,
            findings_json TEXT,
            advice_version TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (as_of_month, hazard_code, metric)
        );
        """,
        {
            "as_of_month": "TEXT",
            "hazard_code": "TEXT",
            "metric": "TEXT",
            "scope": "TEXT",
            "n_questions": "INTEGER",
            "advice": "TEXT",
            "findings_json": "TEXT",
            "advice_version": "TEXT",
            "created_at": "TIMESTAMP",
        },
    )


def ensure_sibyl_measurement_tables(con: duckdb.DuckDBPyConnection) -> None:
    """The tables Sibyl's measurement loop writes (Oct 2026, Part 6).

    * ``sibyl_evidence``: one row per tool result a trial saw (the text shown
      to the model, and for a document its text before extraction, capped).
      Third-party page text: left out of the public release.
    * ``sibyl_variant_scores``: scores that do not fit ``scores``' shape (the
      FL/TC two-part scores, and the shadow trial against Claude's lane C
      trial).
    * ``sibyl_pool_weights``: the fitted reference weight, one row per month.
    * ``sibyl_postmortem_notes`` and ``sibyl_lessons``: the post-mortem loop.
    """
    _ensure_table_and_columns(
        con,
        "sibyl_evidence",
        """
        CREATE TABLE IF NOT EXISTS sibyl_evidence (
            sibyl_run_id TEXT,
            question_id TEXT,
            trial_index INTEGER,
            step INTEGER,
            call_index INTEGER,
            tool TEXT,
            target TEXT,
            lane TEXT,
            retrieved_at TIMESTAMP,
            http_status INTEGER,
            ok BOOLEAN,
            sha256 TEXT,
            shown_text TEXT,
            doc_text TEXT,
            doc_chars INTEGER,
            is_test BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            role TEXT
        );
        """,
        {
            "role": "TEXT",
            "sibyl_run_id": "TEXT", "question_id": "TEXT", "trial_index": "INTEGER",
            "step": "INTEGER", "call_index": "INTEGER", "tool": "TEXT", "target": "TEXT",
            "lane": "TEXT", "retrieved_at": "TIMESTAMP", "http_status": "INTEGER",
            "ok": "BOOLEAN", "sha256": "TEXT", "shown_text": "TEXT", "doc_text": "TEXT",
            "doc_chars": "INTEGER", "is_test": "BOOLEAN DEFAULT FALSE",
            "created_at": "TIMESTAMP",
        },
    )
    _ensure_table_and_columns(
        con,
        "sibyl_variant_scores",
        """
        CREATE TABLE IF NOT EXISTS sibyl_variant_scores (
            question_id TEXT,
            horizon_m INTEGER,
            series TEXT,
            score_type TEXT,
            value DOUBLE,
            sibyl_run_id TEXT,
            detail_json TEXT,
            is_test BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        {
            "question_id": "TEXT", "horizon_m": "INTEGER", "series": "TEXT",
            "score_type": "TEXT", "value": "DOUBLE", "sibyl_run_id": "TEXT",
            "detail_json": "TEXT", "is_test": "BOOLEAN DEFAULT FALSE",
            "created_at": "TIMESTAMP",
        },
    )
    _ensure_table_and_columns(
        con,
        "sibyl_pool_weights",
        """
        CREATE TABLE IF NOT EXISTS sibyl_pool_weights (
            as_of_month TEXT PRIMARY KEY,
            weight DOUBLE,
            n_questions INTEGER,
            fitted_weight DOUBLE,
            status TEXT,
            losses_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        {
            "as_of_month": "TEXT", "weight": "DOUBLE", "n_questions": "INTEGER",
            "fitted_weight": "DOUBLE", "status": "TEXT", "losses_json": "TEXT",
            "created_at": "TIMESTAMP",
        },
    )
    _ensure_table_and_columns(
        con,
        "sibyl_postmortem_notes",
        """
        CREATE TABLE IF NOT EXISTS sibyl_postmortem_notes (
            question_id TEXT,
            sibyl_run_id TEXT,
            iso3 TEXT,
            hazard_code TEXT,
            metric TEXT,
            note_json TEXT,
            model TEXT,
            cost_usd DOUBLE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (question_id, sibyl_run_id)
        );
        """,
        {
            "question_id": "TEXT", "sibyl_run_id": "TEXT", "iso3": "TEXT",
            "hazard_code": "TEXT", "metric": "TEXT", "note_json": "TEXT",
            "model": "TEXT", "cost_usd": "DOUBLE", "created_at": "TIMESTAMP",
            # Failure types (Oct 2026, review Part 2): the labels and the
            # evidence for each, unknown labels kept raw, status labelled |
            # unlabelled; and the note prompt's version ('pm_v2'). NULL on
            # notes written before, which are re-labelled.
            "failure_types_json": "TEXT", "prompt_version": "TEXT",
        },
    )
    _ensure_table_and_columns(
        con,
        "sibyl_lessons",
        """
        CREATE TABLE IF NOT EXISTS sibyl_lessons (
            hazard_code TEXT,
            metric TEXT,
            version INTEGER,
            as_of_month TEXT,
            lessons_text TEXT,
            lessons_json TEXT,
            n_notes INTEGER,
            rejected_json TEXT,
            model TEXT,
            cost_usd DOUBLE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (hazard_code, metric, version)
        );
        """,
        {
            "hazard_code": "TEXT", "metric": "TEXT", "version": "INTEGER",
            "as_of_month": "TEXT", "lessons_text": "TEXT", "lessons_json": "TEXT",
            "n_notes": "INTEGER", "rejected_json": "TEXT", "model": "TEXT",
            "cost_usd": "DOUBLE", "created_at": "TIMESTAMP",
        },
    )


def _ensure_calibration_advice_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the calibration_advice table exists with all columns."""

    _ensure_table_and_columns(
        con,
        "calibration_advice",
        """
        CREATE TABLE IF NOT EXISTS calibration_advice (
            as_of_month TEXT,
            hazard_code TEXT,
            metric TEXT,
            model_name TEXT DEFAULT '__shared__',
            advice TEXT,
            findings_json TEXT,
            advice_version TEXT DEFAULT 'v1',
            created_at TIMESTAMP DEFAULT now(),
            PRIMARY KEY (as_of_month, hazard_code, metric, model_name)
        )
        """,
        {
            "as_of_month": "TEXT",
            "hazard_code": "TEXT",
            "metric": "TEXT",
            "model_name": "TEXT",
            "advice": "TEXT",
            "findings_json": "TEXT",
            "advice_version": "TEXT",
            "created_at": "TIMESTAMP",
        },
    )

    # Backfill NULL model_name to sentinel
    try:
        con.execute(
            "UPDATE calibration_advice SET model_name = '__shared__' WHERE model_name IS NULL"
        )
    except Exception:
        pass

    # DuckDB does not support ALTER TABLE DROP CONSTRAINT for PRIMARY KEY,
    # and ALTER TABLE RENAME is blocked by DependencyException when a PK exists.
    # Strategy: CTAS into temp → DROP original (cascades) → CREATE fresh → INSERT back.
    try:
        pk_rows = con.execute(
            """
            SELECT constraint_name
            FROM information_schema.table_constraints
            WHERE table_name = 'calibration_advice'
              AND constraint_type = 'PRIMARY KEY'
            """
        ).fetchall()
        if pk_rows:
            old_cols = {
                str(r[1]).lower()
                for r in con.execute(
                    "PRAGMA table_info('calibration_advice')"
                ).fetchall()
            }
            col_exprs = []
            for col, fb in (
                ("as_of_month", None),
                ("hazard_code", None),
                ("metric", None),
                ("model_name", "COALESCE(model_name, '__shared__')"),
                ("advice", None),
                ("findings_json", "NULL"),
                ("advice_version", "'v1'"),
                ("created_at", "now()"),
            ):
                if col in old_cols:
                    col_exprs.append(
                        fb if fb and col == "model_name" else col
                    )
                else:
                    col_exprs.append(fb or "NULL")

            select_expr = ", ".join(col_exprs)
            con.execute("DROP TABLE IF EXISTS _calibration_advice_tmp")
            con.execute(
                f"CREATE TABLE _calibration_advice_tmp AS "
                f"SELECT {select_expr} FROM calibration_advice"
            )
            con.execute("DROP TABLE calibration_advice")
            con.execute(
                """
                CREATE TABLE calibration_advice (
                    as_of_month    TEXT,
                    hazard_code    TEXT,
                    metric         TEXT,
                    model_name     TEXT DEFAULT '__shared__',
                    advice         TEXT,
                    findings_json  TEXT,
                    advice_version TEXT DEFAULT 'v1',
                    created_at     TIMESTAMP DEFAULT now()
                )
                """
            )
            con.execute(
                "INSERT INTO calibration_advice "
                "SELECT * FROM _calibration_advice_tmp"
            )
            con.execute("DROP TABLE _calibration_advice_tmp")
    except Exception:
        # Best-effort recovery from temp table.
        try:
            con.execute(
                "CREATE TABLE IF NOT EXISTS calibration_advice AS "
                "SELECT * FROM _calibration_advice_tmp"
            )
            con.execute("DROP TABLE IF EXISTS _calibration_advice_tmp")
        except Exception:
            pass

    try:
        con.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS ux_calibration_advice "
            "ON calibration_advice (as_of_month, hazard_code, metric, model_name)"
        )
    except Exception:
        pass


def _ensure_enso_state_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the enso_state table exists."""

    _ensure_table_and_columns(
        con,
        "enso_state",
        """
        CREATE TABLE IF NOT EXISTS enso_state (
            fetch_date DATE NOT NULL,
            enso_phase VARCHAR,
            nino34_anomaly DOUBLE,
            iod_phase VARCHAR,
            forecast_json VARCHAR,
            plume_json VARCHAR,
            raw_context VARCHAR,
            -- The phase is COMPUTED from oni, never scraped. observation_date
            -- is when the index was OBSERVED, which is not fetch_date: a
            -- carried-forward row keeps its original observation date and
            -- states its own age, so nothing reads it as current.
            oni DOUBLE,
            enso_strength VARCHAR,
            oni_basis VARCHAR,
            observation_date DATE,
            source_rank_used INTEGER,
            nino34_source VARCHAR,
            status VARCHAR,
            age_days INTEGER,
            scraped_phase VARCHAR,
            index_evidence_json VARCHAR,
            warnings_json VARCHAR,
            -- The newest WEEKLY Niño 3.4 reading, NULL when only the seasonal
            -- ONI table answered (never filled from the ONI).
            nino34_weekly DOUBLE,
            -- 'live' (what a run wrote), 'historical' (the published ONI
            -- table, one row per season, keyed on its observation date) or
            -- 'repaired' (a pre-fix live row rebuilt from the ONI history).
            -- "The state as of today" reads live/repaired rows only.
            row_kind VARCHAR,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            -- When this ROW was last written. created_at is first-seen and
            -- never moves for a row an INSERT OR REPLACE matched, so it
            -- cannot answer "did this run touch anything": two runs on one
            -- day share a fetch_date, and the second kept the first's
            -- created_at. Every writer sets this explicitly.
            updated_at TIMESTAMP,
            PRIMARY KEY (fetch_date)
        );
        """,
        {
            "fetch_date": "DATE",
            "enso_phase": "VARCHAR",
            "nino34_anomaly": "DOUBLE",
            "iod_phase": "VARCHAR",
            "forecast_json": "VARCHAR",
            "plume_json": "VARCHAR",
            "raw_context": "VARCHAR",
            "oni": "DOUBLE",
            "enso_strength": "VARCHAR",
            "oni_basis": "VARCHAR",
            "observation_date": "DATE",
            "source_rank_used": "INTEGER",
            "nino34_source": "VARCHAR",
            "status": "VARCHAR",
            "age_days": "INTEGER",
            "scraped_phase": "VARCHAR",
            "index_evidence_json": "VARCHAR",
            "warnings_json": "VARCHAR",
            "nino34_weekly": "DOUBLE",
            "row_kind": "VARCHAR",
            "created_at": "TIMESTAMP",
            "updated_at": "TIMESTAMP",
        },
    )


def _ensure_source_coverage_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the source_coverage table exists.

    Per-(metric, iso3, ym) record of where resolution source data exists.
    Rebuilt by pythia/tools/source_coverage.py at the start of each
    compute_resolutions run; gates zero-defaulting (month coverage +
    country universe) and gives dashboards a queryable coverage map.
    """

    _ensure_table_and_columns(
        con,
        "source_coverage",
        """
        CREATE TABLE IF NOT EXISTS source_coverage (
            metric VARCHAR NOT NULL,
            iso3 VARCHAR NOT NULL,
            ym VARCHAR NOT NULL,
            row_count INTEGER NOT NULL DEFAULT 0,
            refreshed_at TIMESTAMP,
            PRIMARY KEY (metric, iso3, ym)
        );
        """,
        {
            "metric": "VARCHAR",
            "iso3": "VARCHAR",
            "ym": "VARCHAR",
            "row_count": "INTEGER",
            "refreshed_at": "TIMESTAMP",
        },
    )


def _ensure_crisiswatch_entries_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the crisiswatch_entries table exists."""

    _ensure_table_and_columns(
        con,
        "crisiswatch_entries",
        """
        CREATE TABLE IF NOT EXISTS crisiswatch_entries (
            iso3 VARCHAR NOT NULL,
            month INTEGER NOT NULL,
            year INTEGER NOT NULL,
            arrow VARCHAR,
            alert_type VARCHAR,
            summary VARCHAR,
            country_name VARCHAR,
            fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            content_hash VARCHAR,
            PRIMARY KEY (iso3, year, month)
        );
        """,
        {
            "iso3": "VARCHAR",
            "month": "INTEGER",
            "year": "INTEGER",
            "arrow": "VARCHAR",
            "alert_type": "VARCHAR",
            "summary": "VARCHAR",
            "country_name": "VARCHAR",
            "fetched_at": "TIMESTAMP",
            # sha256 over (arrow, alert_type, summary, country_name): the
            # DB writer rewrites a row, and moves fetched_at, only when this
            # changes. A republished edition with identical content leaves
            # the row untouched (Sept 2026).
            "content_hash": "VARCHAR",
        },
    )


HDX_SIGNALS_DDL = """
        CREATE TABLE IF NOT EXISTS hdx_signals (
            iso3              VARCHAR NOT NULL,
            hazard_code       VARCHAR NOT NULL,
            indicator         VARCHAR NOT NULL,
            concern_level     VARCHAR,
            indicator_value   DOUBLE,
            description       VARCHAR,
            source_url        VARCHAR,
            signal_date       VARCHAR NOT NULL,
            fetched_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (iso3, indicator, signal_date, hazard_code)
        );
        """


def _primary_key_columns(con: duckdb.DuckDBPyConnection, table: str) -> list[str]:
    """The PK column names of a table, lowercased; empty when it has none."""

    try:
        rows = con.execute(
            "SELECT constraint_column_names FROM duckdb_constraints() "
            "WHERE lower(table_name) = ? AND constraint_type = 'PRIMARY KEY'",
            [table.lower()],
        ).fetchall()
    except Exception:  # noqa: BLE001 - introspection must never fail a startup
        return []
    for (cols,) in rows:
        return [str(c).lower() for c in (cols or [])]
    return []


def _ensure_hdx_signals_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the hdx_signals table exists, keyed on the hazard too.

    Until Sept 2026 the key was ``(iso3, indicator, signal_date)`` while the
    writer emits ONE ROW PER HAZARD an indicator maps to — so an indicator
    mapped to {ACE, DR} collided with itself and only the last hazard
    survived. ``load_hdx_signals_from_db`` filters on ``hazard_code``, so the
    losing hazard's prompt lost the signal outright: 2,808 rows written,
    1,423 stored, and the missing 1,385 were hazard attributions, not
    duplicates. The key now carries the hazard; an indicator that maps to no
    hazard stores ``''`` rather than NULL, because a PK column cannot be
    null and an absent mapping is a fact worth keeping.
    """

    existing = _existing_columns(con, "hdx_signals")
    if existing and "hazard_code" not in _primary_key_columns(con, "hdx_signals"):
        _migrate_hdx_signals(con)
        return
    _ensure_table_and_columns(
        con,
        "hdx_signals",
        HDX_SIGNALS_DDL,
        {
            "iso3": "VARCHAR",
            "hazard_code": "VARCHAR",
            "indicator": "VARCHAR",
            "concern_level": "VARCHAR",
            "indicator_value": "DOUBLE",
            "description": "VARCHAR",
            "source_url": "VARCHAR",
            "signal_date": "VARCHAR",
            "fetched_at": "TIMESTAMP",
        },
    )


def _migrate_hdx_signals(con: duckdb.DuckDBPyConnection) -> dict:
    """Rebuild hdx_signals on the hazard-bearing key. Returns counts.

    The old table is renamed aside and dropped only once the new one holds
    its rows — a kill between a DROP and a RENAME is how a live table
    becomes an empty one. NULL hazard codes become ``''``. The rebuild
    cannot recover the hazard rows the old key discarded; the next fetch
    writes them.
    """

    counts = {"rows_before": 0, "rows_after": 0}
    try:
        counts["rows_before"] = int(
            con.execute("SELECT COUNT(*) FROM hdx_signals").fetchone()[0]
        )
    except Exception:  # noqa: BLE001
        return counts
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute("DROP TABLE IF EXISTS hdx_signals__old")
        con.execute("ALTER TABLE hdx_signals RENAME TO hdx_signals__old")
        con.execute(HDX_SIGNALS_DDL)
        con.execute(
            """
            INSERT OR REPLACE INTO hdx_signals
                (iso3, hazard_code, indicator, concern_level, indicator_value,
                 description, source_url, signal_date, fetched_at)
            SELECT iso3, COALESCE(hazard_code, ''), indicator, concern_level,
                   indicator_value, description, source_url, signal_date,
                   fetched_at
            FROM hdx_signals__old
            WHERE iso3 IS NOT NULL AND indicator IS NOT NULL
              AND signal_date IS NOT NULL
            """
        )
        con.execute("DROP TABLE hdx_signals__old")
        con.execute("COMMIT")
    except Exception:  # noqa: BLE001
        con.execute("ROLLBACK")
        raise
    counts["rows_after"] = int(
        con.execute("SELECT COUNT(*) FROM hdx_signals").fetchone()[0]
    )
    return counts


def _ensure_gdelt_conflict_indicators_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the gdelt_conflict_indicators table exists.

    Stores per-country daily aggregates of GDELT 1.0 event data, classified
    by CAMEO tier (T1 direct violence, T2 escalatory, T3 political
    deterioration) and Goldstein/tone averages.  Used as a media-derived
    conflict intensity signal for ACE prompts.
    """

    _ensure_table_and_columns(
        con,
        "gdelt_conflict_indicators",
        """
        CREATE TABLE IF NOT EXISTS gdelt_conflict_indicators (
            iso3                     VARCHAR NOT NULL,
            event_date               DATE NOT NULL,
            total_events             INTEGER DEFAULT 0,
            material_conflict_events INTEGER DEFAULT 0,
            verbal_conflict_events   INTEGER DEFAULT 0,
            tier1_events             INTEGER DEFAULT 0,
            tier2_events             INTEGER DEFAULT 0,
            tier3_events             INTEGER DEFAULT 0,
            avg_goldstein            DOUBLE,
            avg_tone_conflict        DOUBLE,
            top_codes_json           VARCHAR,
            is_test                  BOOLEAN DEFAULT FALSE,
            fetched_at               TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (iso3, event_date)
        );
        """,
        {
            "iso3": "VARCHAR",
            "event_date": "DATE",
            "total_events": "INTEGER",
            "material_conflict_events": "INTEGER",
            "verbal_conflict_events": "INTEGER",
            "tier1_events": "INTEGER",
            "tier2_events": "INTEGER",
            "tier3_events": "INTEGER",
            "avg_goldstein": "DOUBLE",
            "avg_tone_conflict": "DOUBLE",
            "top_codes_json": "VARCHAR",
            "is_test": "BOOLEAN",
            "fetched_at": "TIMESTAMP",
        },
    )


#: The outlook table's shape since Sept 2026. The old table was keyed on
#: ``(basin, source, fetched_at)``, which is a key on the CLOCK: every run
#: appended a complete copy of every outlook it found, 56 rows held 8
#: outlooks, and the duplicates masked the one real misread among them.
#: ``issue_date_key`` is the ISO issue date, or the reason it is absent —
#: a primary key cannot hold NULL, and an undated outlook still has to
#: upsert onto itself rather than append.
SEASONAL_TC_OUTLOOKS_DDL = """
CREATE TABLE IF NOT EXISTS seasonal_tc_outlooks (
    basin VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    forecast_season VARCHAR NOT NULL,
    category VARCHAR NOT NULL,
    issue_date DATE,
    issue_date_key VARCHAR NOT NULL,
    issue_date_reason VARCHAR,
    season_reason VARCHAR,
    named_storms_forecast VARCHAR,
    named_storms_reason VARCHAR,
    raw_json VARCHAR,
    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (basin, source, forecast_season, issue_date_key, category)
);
"""


def _ensure_seasonal_tc_outlooks_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the seasonal_tc_outlooks table exists in its keyed shape.

    A table in the pre-September-2026 shape (no ``issue_date_key``) is
    rebuilt: its rows are carried over with the issue date parsed out of
    ``raw_json`` (free text such as "October 2025" becomes the first of the
    month with a reason; nothing becomes NULL with a reason), deduplicated
    on the new key keeping the EARLIEST ``fetched_at``, and the old table
    is dropped only after the new one holds them. Idempotent.
    """

    existing = _existing_columns(con, "seasonal_tc_outlooks")
    if existing and "issue_date_key" not in existing:
        _migrate_seasonal_tc_outlooks(con)
        return
    _ensure_table_and_columns(
        con,
        "seasonal_tc_outlooks",
        SEASONAL_TC_OUTLOOKS_DDL,
        {
            "basin": "VARCHAR",
            "source": "VARCHAR",
            "forecast_season": "VARCHAR",
            "category": "VARCHAR",
            "issue_date": "DATE",
            "issue_date_key": "VARCHAR",
            "issue_date_reason": "VARCHAR",
            "season_reason": "VARCHAR",
            "named_storms_forecast": "VARCHAR",
            "named_storms_reason": "VARCHAR",
            "raw_json": "VARCHAR",
            "fetched_at": "TIMESTAMP",
            "updated_at": "TIMESTAMP",
        },
    )


def _migrate_seasonal_tc_outlooks(con: duckdb.DuckDBPyConnection) -> dict:
    """Rebuild the clock-keyed table on the outlook key. Returns counts."""

    from horizon_scanner.seasonal_tc.dates import parse_issue_date

    rows = con.execute(
        "SELECT basin, source, forecast_season, named_storms_forecast, category, "
        "raw_json, fetched_at FROM seasonal_tc_outlooks ORDER BY fetched_at"
    ).fetchall()
    import json as _json

    kept: dict[tuple, list] = {}
    dropped_baselines = 0
    for basin, source, season, storms, category, raw_json, fetched_at in rows:
        try:
            raw = _json.loads(raw_json) if raw_json else {}
        except Exception:
            raw = {}
        iso, reason = parse_issue_date(raw.get("issue_date"))
        if not iso and str(raw.get("forecast_type") or "") == "climatology_context":
            reason = "climatology_context_has_no_issue_date"
        season_label = str(season or raw.get("season") or raw.get("season_year") or "")
        # A season that starts three or more years before the row was
        # fetched is a climatology baseline read as a season ("1980-81",
        # from BoM's "averages since 1980-81"). Nobody forecast it; an
        # absent row is honest and this one is not.
        try:
            start_year = int(str(season_label)[:4])
        except ValueError:
            start_year = None
        if (
            start_year is not None and fetched_at is not None
            and start_year < fetched_at.year - 2
        ):
            dropped_baselines += 1
            continue
        key = (
            str(basin or ""), str(source or ""), season_label,
            iso or f"undated:{reason}", str(category or raw.get("forecast_type") or ""),
        )
        if key in kept:
            continue  # rows are ordered by fetched_at: the first is the earliest
        kept[key] = [
            key[0], key[1], key[2], key[4], iso, key[3], reason,
            None if season_label else "legacy_row_carried_no_season",
            str(storms) if storms not in (None, "") else None,
            None if storms not in (None, "") else "legacy_row_carried_no_count",
            raw_json, fetched_at, fetched_at,
        ]

    con.execute("BEGIN")
    try:
        con.execute("DROP TABLE IF EXISTS seasonal_tc_outlooks__migrated")
        con.execute(SEASONAL_TC_OUTLOOKS_DDL.replace(
            "seasonal_tc_outlooks (", "seasonal_tc_outlooks__migrated ("
        ))
        if kept:
            con.executemany(
                "INSERT INTO seasonal_tc_outlooks__migrated VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                list(kept.values()),
            )
        con.execute("ALTER TABLE seasonal_tc_outlooks RENAME TO seasonal_tc_outlooks__legacy")
        con.execute("ALTER TABLE seasonal_tc_outlooks__migrated RENAME TO seasonal_tc_outlooks")
        con.execute("DROP TABLE seasonal_tc_outlooks__legacy")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    counts = {
        "rows_before": len(rows), "rows_after": len(kept),
        "collapsed": len(rows) - len(kept) - dropped_baselines,
        "dropped_baseline_misreads": dropped_baselines,
    }
    logger.info(
        "seasonal_tc_outlooks: rebuilt on the outlook key — %d rows became %d "
        "(%d duplicate fetches collapsed, earliest fetched_at kept; %d climatology "
        "baselines misread as seasons deleted)",
        counts["rows_before"], counts["rows_after"], counts["collapsed"],
        counts["dropped_baseline_misreads"],
    )
    return counts

def _ensure_seasonal_tc_context_cache_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the seasonal_tc_context_cache table exists."""

    _ensure_table_and_columns(
        con,
        "seasonal_tc_context_cache",
        """
        CREATE TABLE IF NOT EXISTS seasonal_tc_context_cache (
            iso3 VARCHAR NOT NULL,
            context_text VARCHAR,
            fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (iso3)
        );
        """,
        {
            "iso3": "VARCHAR",
            "context_text": "VARCHAR",
            "fetched_at": "TIMESTAMP",
        },
    )


#: Tables this schema once declared that nothing has ever written. Each was
#: created on every startup, counted by every diagnostic, and carried zero
#: rows through every run — so the empty-table check could not tell them
#: from a writer that had failed. ``ipc_phases`` belonged to the retired
#: ``pythia/ipc_phases.py`` connector; ``pm_checks`` to a prediction-market
#: check that was never built; ``meta_runs`` and the two ``gtmc1_*`` tables
#: to designs that never gained a writer. A table is dropped only when it is
#: EMPTY: a row somebody wrote is evidence, and evidence is never deleted by
#: a startup migration.
DEAD_TABLES: tuple[str, ...] = (
    "ipc_phases",
    "pm_checks",
    "meta_runs",
    "gtmc1_runs",
    "gtmc1_actors",
)


def drop_dead_tables(
    con: duckdb.DuckDBPyConnection, tables: Sequence[str] = DEAD_TABLES
) -> dict[str, str]:
    """Drop each dead table that exists and is empty. Idempotent, never raises.

    Returns ``{table: "dropped" | "kept_non_empty" | "absent"}``.
    """

    outcome: dict[str, str] = {}
    try:
        existing = {
            str(r[0])
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
    except Exception as exc:  # pragma: no cover - a listing failure is not fatal
        logger.warning("drop_dead_tables: could not list tables: %s", exc)
        return outcome
    for table in tables:
        if table not in existing:
            outcome[table] = "absent"
            continue
        try:
            n = int(con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            if n:
                outcome[table] = "kept_non_empty"
                logger.warning(
                    "drop_dead_tables: %s has no writer but holds %d rows; kept",
                    table, n,
                )
                continue
            con.execute(f'DROP TABLE IF EXISTS "{table}"')
            outcome[table] = "dropped"
            logger.info("drop_dead_tables: dropped empty dead table %s", table)
        except Exception as exc:  # noqa: BLE001 - a migration must not fail startup
            outcome[table] = f"error: {exc}"
            logger.warning("drop_dead_tables: could not drop %s: %s", table, exc)
    return outcome


def ensure_schema(con: Optional[duckdb.DuckDBPyConnection] = None) -> None:
    """
    Ensure all Pythia-related tables exist in DuckDB.

    This is idempotent and safe to call multiple times.
    """

    own_con = con is None
    if own_con:
        con = connect(read_only=False)

    assert con is not None

    try:
        _ensure_table_and_columns(
            con,
            "hs_runs",
            """
            CREATE TABLE IF NOT EXISTS hs_runs (
                hs_run_id TEXT,
                generated_at TIMESTAMP,
                git_sha TEXT,
                config_profile TEXT,
                countries_json TEXT,
                requested_countries_json TEXT,
                skipped_entries_json TEXT
            );
            """,
            {
                "hs_run_id": "TEXT",
                "generated_at": "TIMESTAMP",
                "git_sha": "TEXT",
                "config_profile": "TEXT",
                "countries_json": "TEXT",
                "requested_countries_json": "TEXT",
                "skipped_entries_json": "TEXT",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        _ensure_table_and_columns(
            con,
            "hs_scenarios",
            """
            CREATE TABLE IF NOT EXISTS hs_scenarios (
                hs_run_id TEXT,
                scenario_id TEXT,
                iso3 TEXT,
                hazard_code TEXT,
                scenario_title TEXT,
                likely_month TEXT,
                probability_pct DOUBLE,
                pin_best_guess DOUBLE,
                pa_best_guess DOUBLE,
                scenario_markdown TEXT,
                scenario_json TEXT
            );
            """,
            {
                "hs_run_id": "TEXT",
                "scenario_id": "TEXT",
                "iso3": "TEXT",
                "hazard_code": "TEXT",
                "scenario_title": "TEXT",
                "likely_month": "TEXT",
                "probability_pct": "DOUBLE",
                "pin_best_guess": "DOUBLE",
                "pa_best_guess": "DOUBLE",
                "scenario_markdown": "TEXT",
                "scenario_json": "TEXT",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        _ensure_table_and_columns(
            con,
            "hs_country_reports",
            """
            CREATE TABLE IF NOT EXISTS hs_country_reports (
                hs_run_id TEXT,
                iso3 TEXT,
                report_markdown TEXT,
                sources_json TEXT,
                grounded BOOLEAN,
                grounding_debug_json TEXT,
                structural_context TEXT,
                recent_signals_json TEXT
            );
            """,
            {
                "hs_run_id": "TEXT",
                "iso3": "TEXT",
                "report_markdown": "TEXT",
                "sources_json": "TEXT",
                "grounded": "BOOLEAN",
                "grounding_debug_json": "TEXT",
                "structural_context": "TEXT",
                "recent_signals_json": "TEXT",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        _ensure_table_and_columns(
            con,
            "hs_hazard_tail_packs",
            """
            CREATE TABLE IF NOT EXISTS hs_hazard_tail_packs (
                hs_run_id TEXT,
                iso3 TEXT,
                hazard_code TEXT,
                rc_level INTEGER,
                rc_score DOUBLE,
                rc_direction TEXT,
                rc_window TEXT,
                query TEXT,
                report_markdown TEXT,
                sources_json TEXT,
                grounded BOOLEAN,
                grounding_debug_json TEXT,
                structural_context TEXT,
                recent_signals_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """,
            {
                "hs_run_id": "TEXT",
                "iso3": "TEXT",
                "hazard_code": "TEXT",
                "rc_level": "INTEGER",
                "rc_score": "DOUBLE",
                "rc_direction": "TEXT",
                "rc_window": "TEXT",
                "query": "TEXT",
                "report_markdown": "TEXT",
                "sources_json": "TEXT",
                "grounded": "BOOLEAN",
                "grounding_debug_json": "TEXT",
                "structural_context": "TEXT",
                "recent_signals_json": "TEXT",
                "created_at": "TIMESTAMP",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        _ensure_table_and_columns(
            con,
            "hs_adversarial_checks",
            """
            CREATE TABLE IF NOT EXISTS hs_adversarial_checks (
                hs_run_id       TEXT,
                iso3            TEXT,
                hazard_code     TEXT,
                rc_level        INTEGER,
                net_assessment  TEXT,
                summary         TEXT,
                payload_json    TEXT,
                sources_json    TEXT,
                grounded        BOOLEAN,
                model_id        TEXT,
                prompt_version  TEXT,
                created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """,
            {
                "hs_run_id": "TEXT",
                "iso3": "TEXT",
                "hazard_code": "TEXT",
                "rc_level": "INTEGER",
                "net_assessment": "TEXT",
                "summary": "TEXT",
                "payload_json": "TEXT",
                "sources_json": "TEXT",
                "grounded": "BOOLEAN",
                "model_id": "TEXT",
                "prompt_version": "TEXT",
                "created_at": "TIMESTAMP",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        _ensure_question_run_metrics_table(con)

        _ensure_table_and_columns(
            con,
            "run_provenance",
            """
            CREATE TABLE IF NOT EXISTS run_provenance (
                run_id TEXT,
                hs_run_id TEXT,
                forecaster_run_id TEXT,
                artifact_run_id TEXT,
                artifact_workflow TEXT,
                artifact_name TEXT,
                db_sha256 TEXT,
                db_size_bytes BIGINT,
                facts_resolved_before BIGINT,
                facts_resolved_after BIGINT,
                facts_deltas_before BIGINT,
                facts_deltas_after BIGINT,
                snapshots_before BIGINT,
                snapshots_after BIGINT,
                hs_triage_before BIGINT,
                hs_triage_after BIGINT,
                questions_before BIGINT,
                questions_after BIGINT,
                forecasts_raw_before BIGINT,
                forecasts_raw_after BIGINT,
                forecasts_ensemble_before BIGINT,
                forecasts_ensemble_after BIGINT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """,
            {
                "run_id": "TEXT",
                "hs_run_id": "TEXT",
                "forecaster_run_id": "TEXT",
                "artifact_run_id": "TEXT",
                "artifact_workflow": "TEXT",
                "artifact_name": "TEXT",
                "db_sha256": "TEXT",
                "db_size_bytes": "BIGINT",
                "facts_resolved_before": "BIGINT",
                "facts_resolved_after": "BIGINT",
                "facts_deltas_before": "BIGINT",
                "facts_deltas_after": "BIGINT",
                "snapshots_before": "BIGINT",
                "snapshots_after": "BIGINT",
                "hs_triage_before": "BIGINT",
                "hs_triage_after": "BIGINT",
                "questions_before": "BIGINT",
                "questions_after": "BIGINT",
                "forecasts_raw_before": "BIGINT",
                "forecasts_raw_after": "BIGINT",
                "forecasts_ensemble_before": "BIGINT",
                "forecasts_ensemble_after": "BIGINT",
                "created_at": "TIMESTAMP",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        _ensure_table_and_columns(
            con,
            "questions",
            """
            CREATE TABLE IF NOT EXISTS questions (
                question_id TEXT,
                hs_run_id TEXT,
                scenario_ids_json TEXT,
                iso3 TEXT,
                hazard_code TEXT,
                metric TEXT,
                target_month TEXT,
                window_start_date DATE,
                window_end_date DATE,
                wording TEXT,
                status TEXT,
                pythia_metadata_json TEXT,
                track INTEGER
            );
            """,
            {
                "question_id": "TEXT",
                "hs_run_id": "TEXT",
                "scenario_ids_json": "TEXT",
                "iso3": "TEXT",
                "hazard_code": "TEXT",
                "metric": "TEXT",
                "target_month": "TEXT",
                "window_start_date": "DATE",
                "window_end_date": "DATE",
                "wording": "TEXT",
                "status": "TEXT",
                "pythia_metadata_json": "TEXT",
                "track": "INTEGER",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        # A run's question SET, apart from a question's origin (Oct 2026):
        # see pythia/run_questions.py.
        from pythia.run_questions import ensure_run_questions  # noqa: PLC0415

        ensure_run_questions(con)

        _ensure_table_and_columns(
            con,
            "forecasts_ensemble",
            """
            CREATE TABLE IF NOT EXISTS forecasts_ensemble (
                run_id TEXT,
                question_id TEXT,
                iso3 TEXT,
                hazard_code TEXT,
                metric TEXT,
                model_name TEXT,
                month_index INTEGER,
                bucket_index INTEGER,
                probability DOUBLE,
                ev_value DOUBLE,
                weights_profile TEXT,
                created_at TIMESTAMP,
                status TEXT,
                human_explanation TEXT,
                reasoning_trace_json TEXT
            );
            """,
            {
                "run_id": "TEXT",
                "question_id": "TEXT",
                "iso3": "TEXT",
                "hazard_code": "TEXT",
                "metric": "TEXT",
                "model_name": "TEXT",
                "month_index": "INTEGER",
                "bucket_index": "INTEGER",
                "probability": "DOUBLE",
                "ev_value": "DOUBLE",
                "weights_profile": "TEXT",
                "created_at": "TIMESTAMP",
                "horizon_m": "INTEGER",
                "class_bin": "TEXT",
                "p": "DOUBLE",
                "status": "TEXT",
                "human_explanation": "TEXT",
                "is_test": "BOOLEAN DEFAULT FALSE",
                "reasoning_trace_json": "TEXT",
                # Advice experiment arm (PYTHIA_ADVICE_EXPERIMENT_SHARE).
                "advice_arm": "TEXT",
                # Adversarial counter-evidence experiment
                # (PYTHIA_ADVERSARIAL_WITHHELD_SHARE, Nov 2026): 'shown',
                # 'withheld', 'n/a' (not eligible), NULL before it existed.
                "adversarial_arm": "TEXT",
            },
        )

        _ensure_table_and_columns(
            con,
            "forecasts_raw",
            """
            CREATE TABLE IF NOT EXISTS forecasts_raw (
                run_id TEXT,
                question_id TEXT,
                model_name TEXT,
                month_index INTEGER,
                bucket_index INTEGER,
                probability DOUBLE,
                ok BOOLEAN,
                elapsed_ms INTEGER,
                cost_usd DOUBLE,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                total_tokens INTEGER,
                status TEXT,
                spd_json TEXT,
                human_explanation TEXT,
                reasoning_trace_json TEXT
            );
            """,
            {
                "run_id": "TEXT",
                "question_id": "TEXT",
                "model_name": "TEXT",
                "month_index": "INTEGER",
                "bucket_index": "INTEGER",
                "probability": "DOUBLE",
                "ok": "BOOLEAN",
                "elapsed_ms": "INTEGER",
                "cost_usd": "DOUBLE",
                "prompt_tokens": "INTEGER",
                "completion_tokens": "INTEGER",
                "total_tokens": "INTEGER",
                "status": "TEXT",
                "spd_json": "TEXT",
                "human_explanation": "TEXT",
                "horizon_m": "INTEGER",
                "class_bin": "TEXT",
                "p": "DOUBLE",
                "is_test": "BOOLEAN DEFAULT FALSE",
                "reasoning_trace_json": "TEXT",
                # Which regime-change prompt guidance the member saw
                # ("shift_v1" under PYTHIA_RC_SHIFT_GUIDANCE=1, NULL otherwise),
                # so anything fitted on member forecasts can tell the two apart.
                "rc_guidance": "TEXT",
                "base_rate_block_version": "TEXT",
                # Family recalibration (PYTHIA_FAMILY_RECALIBRATION_MODE): what
                # was applied or shadowed on this member row, and why.
                "recalibration_json": "TEXT",
                # Advice experiment arm (PYTHIA_ADVICE_EXPERIMENT_SHARE).
                "advice_arm": "TEXT",
                # RC shift-guidance split test (PYTHIA_RC_SHIFT_SHARE, Oct
                # 2026): 'shift' or 'control' on Track 1 member rows, NULL
                # when the test was off.
                "rc_shift_arm": "TEXT",
                # Adversarial counter-evidence experiment
                # (PYTHIA_ADVERSARIAL_WITHHELD_SHARE, Nov 2026): 'shown',
                # 'withheld' or 'n/a'; NULL before the experiment existed.
                "adversarial_arm": "TEXT",
                # Paired prompt lanes (PYTHIA_PROMPT_LANES, Dec 2026): the
                # variant prompt a ``<model>__lane_<variant>`` row answered
                # (ace_v2a, ace_v2b); NULL on every production row.
                "prompt_variant": "TEXT",
            },
        )

        _ensure_table_and_columns(
            con,
            "sibyl_runs",
            """
            CREATE TABLE IF NOT EXISTS sibyl_runs (
                sibyl_run_id TEXT,
                hs_run_id TEXT,
                as_of DATE,
                model TEXT,
                k INTEGER,
                max_steps INTEGER,
                aggregation TEXT,
                run_hard_cap_usd DOUBLE,
                budget_capped BOOLEAN,
                run_cost_usd DOUBLE,
                opus_cost_usd DOUBLE,
                brave_cost_usd DOUBLE,
                n_selected INTEGER,
                n_forecast INTEGER,
                n_skipped INTEGER,
                config_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """,
            {
                "sibyl_run_id": "TEXT",
                "hs_run_id": "TEXT",
                "as_of": "DATE",
                "model": "TEXT",
                "k": "INTEGER",
                "max_steps": "INTEGER",
                "aggregation": "TEXT",
                "run_hard_cap_usd": "DOUBLE",
                "budget_capped": "BOOLEAN",
                "run_cost_usd": "DOUBLE",
                "opus_cost_usd": "DOUBLE",
                "brave_cost_usd": "DOUBLE",
                "n_selected": "INTEGER",
                "n_forecast": "INTEGER",
                "n_skipped": "INTEGER",
                "config_json": "TEXT",
                "created_at": "TIMESTAMP",
                "is_test": "BOOLEAN DEFAULT FALSE",
                # The trial loop stopped starting questions at
                # SIBYL_MAX_RUNTIME_MIN (the job is the release trigger and
                # has a hard timeout). Separate from budget_capped.
                "time_capped": "BOOLEAN DEFAULT FALSE",
                # Tool health (Oct 2026): Brave searches made, searches the
                # provider did not answer, circuit-breaker trips seen, and
                # documents read. NULL on runs written before.
                "n_search_calls": "INTEGER",
                "n_search_failed": "INTEGER",
                "n_breaker_trips": "INTEGER",
                "n_docs_read": "INTEGER",
                # Spend on the document-extraction model (sibyl/extract.py),
                # inside run_cost_usd beside opus and brave. Oct 2026.
                "extraction_cost_usd": "DOUBLE",
                # Process measures (Oct 2026, Part 6), over the run's
                # trials and forecasts: share of trials whose resolver plan
                # slot ended done, documents read per trial, share of ledger
                # items carrying both a date and a figure, share of forecasts
                # with a bucket at the floor, and the mean month-1 JSD of the
                # raw pool from Sibyl's reference. NULL on earlier runs.
                "share_resolver_done": "DOUBLE",
                "docs_per_trial": "DOUBLE",
                "share_ledger_dated_figure": "DOUBLE",
                "share_forecasts_at_floor": "DOUBLE",
                "mean_jsd_from_reference": "DOUBLE",
                # Research depth (Oct 2026, review Part 1): the median
                # trial's documents read, the share of trials under the
                # submit gate's document count, mean steps and tool calls per
                # trial, the share of documents read from wikipedia.org, and
                # the trials the step limit ended with the gate unmet.
                "median_docs_per_trial": "DOUBLE",
                "share_trials_under_doc_gate": "DOUBLE",
                "steps_per_trial": "DOUBLE",
                "tool_calls_per_trial": "DOUBLE",
                "share_docs_wikipedia": "DOUBLE",
                "n_submit_gate_unmet": "INTEGER",
                # Part 5: live resolver reads taken and refused, and the share
                # of trials whose nowcast plan slot ended done.
                "n_resolver_live_ok": "INTEGER",
                "n_resolver_live_failed": "INTEGER",
                "share_nowcast_done": "DOUBLE",
                # The reference weight the run's pool used, and where it came
                # from ('fitted' | 'fixed' | 'backtest').
                "reference_weight": "DOUBLE",
                "reference_weight_source": "TEXT",
                # The shadow arm (Oct 2026, Part 7, sibyl/shadow.py): whether
                # it ran ('on' | 'off' | 'backtest' | 'expired' | 'no_key' |
                # 'no_shadow_call' | 'unknown_model' | 'unsupported_provider'),
                # on what, how many trials and series, how many questions it
                # skipped near the caps, and its own spend (also in
                # run_cost_usd). NULL on earlier runs.
                "shadow_status": "TEXT",
                "shadow_model": "TEXT",
                "n_shadow_trials": "INTEGER",
                "n_shadow_series": "INTEGER",
                "n_shadow_skipped": "INTEGER",
                "shadow_cost_usd": "DOUBLE",
                # The run-time cost gate (2026-10-14, sibyl/run.py): realised
                # cost per question (a one-trial control counts as 1/K of a
                # question) over SIBYL_STATED_COST_PER_QUESTION_USD after the
                # first three questions; 'ok' | 'warn' (above 1.5x) | 'stop'
                # (above 2.5x: no new question started) | NULL (not reached).
                # n_single_trial counts forecasts pooled from one valid trial.
                "cost_gate_status": "TEXT",
                "cost_gate_ratio": "DOUBLE",
                "stated_cost_per_question_usd": "DOUBLE",
                "n_single_trial": "INTEGER",
                # The critic loop (Dec 2026, shadow only, sibyl/critic.py):
                # 'ok' | 'off' | 'backtest' | 'not_started' | 'expired' |
                # 'unknown_model' | 'unsupported_provider' | 'no_key' |
                # 'cap' | 'error'; the critic model, series written,
                # questions skipped for cost, and its spend (cost kind
                # 'critic', also in run_cost_usd). NULL on earlier runs.
                "critic_status": "TEXT",
                "critic_model": "TEXT",
                "n_critic_series": "INTEGER",
                "n_critic_skipped": "INTEGER",
                "critic_cost_usd": "DOUBLE",
            },
        )

        _ensure_table_and_columns(
            con,
            "sibyl_forecasts",
            """
            CREATE TABLE IF NOT EXISTS sibyl_forecasts (
                sibyl_run_id TEXT,
                run_id TEXT,
                question_id TEXT,
                iso3 TEXT,
                hazard_code TEXT,
                metric TEXT,
                track TEXT,
                status TEXT,
                skip_reason TEXT,
                as_of DATE,
                k INTEGER,
                aggregation TEXT,
                volatility_score DOUBLE,
                triage_score DOUBLE,
                pooled_quantiles_json TEXT,
                trials_json TEXT,
                bucket_probs_json TEXT,
                js_divergence_vs_standard DOUBLE,
                js_divergence_inter_trial DOUBLE,
                cost_usd DOUBLE,
                opus_cost_usd DOUBLE,
                brave_cost_usd DOUBLE,
                leakage_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """,
            {
                "sibyl_run_id": "TEXT",
                "run_id": "TEXT",
                "question_id": "TEXT",
                "iso3": "TEXT",
                "hazard_code": "TEXT",
                "metric": "TEXT",
                "track": "TEXT",
                "status": "TEXT",
                "skip_reason": "TEXT",
                "as_of": "DATE",
                "k": "INTEGER",
                "aggregation": "TEXT",
                "volatility_score": "DOUBLE",
                "triage_score": "DOUBLE",
                "pooled_quantiles_json": "TEXT",
                "trials_json": "TEXT",
                "bucket_probs_json": "TEXT",
                "js_divergence_vs_standard": "DOUBLE",
                "js_divergence_inter_trial": "DOUBLE",
                "cost_usd": "DOUBLE",
                "opus_cost_usd": "DOUBLE",
                "brave_cost_usd": "DOUBLE",
                "leakage_json": "TEXT",
                "created_at": "TIMESTAMP",
                "is_test": "BOOLEAN DEFAULT FALSE",
                # Which selection pass chose the question: 'floor' (one of a
                # hazard's guaranteed slots) or 'fill' (open competition on
                # volatility). NULL on rows written before Oct 2026.
                "selection_pass": "TEXT",
                # The outside view as it stood at forecast time
                # (BaseRate.to_dict()), so the advice generator can ask
                # whether departing from it helped. NULL before Oct 2026.
                "base_rate_json": "TEXT",
                # Advice experiment (SIBYL_ADVICE_EXPERIMENT_SHARE): 'advice',
                # 'no_advice', or NULL when no advice existed for the class.
                "advice_arm": "TEXT",
                # The sibyl_calibration_advice month whose text the prompt
                # carried (NULL when it carried none).
                "advice_as_of_month": "TEXT",
                # Did the forecast rest on evidence (Oct 2026)? Written by
                # sibyl.run; rows from before are filled by
                # sibyl.evidence.backfill_evidence_ok. FALSE rows stay stored
                # and scored, and every reader of Sibyl's record leaves them
                # out (the July 2026 run's searches all failed).
                "evidence_ok": "BOOLEAN",
                # Sibyl's reference and pool (Oct 2026): the reference
                # vectors by month with source and weight; the pooled trials
                # BEFORE the reference (bucket vectors and quantiles per
                # month — what the advice loop compares outcomes with); and
                # the published vectors. bucket_probs_json keeps the final
                # month-1 vector and pooled_quantiles_json the raw month-1
                # quantiles at the old seven levels, for older readers.
                "reference_json": "TEXT",
                "raw_by_month_json": "TEXT",
                "final_by_month_json": "TEXT",
                "extraction_cost_usd": "DOUBLE",
                # Extra trials and the outlier guard (Oct 2026): which rule
                # called for extra trials ('disagreement' | 'departure', NULL
                # when none), and the measures behind both decisions (largest
                # pairwise month-1 JSD, departure JSD, month-1 medians, the
                # trials left out as outliers).
                "extra_trials_rule": "TEXT",
                "trial_checks_json": "TEXT",
                # The resolving source's latest reading shown to the trials
                # (Oct 2026, review Part 5, sibyl/resolver_reading.py): its
                # source, its aggregates or the reason it could not be read.
                # NULL on earlier rows and where nothing was shown.
                "resolver_reading_json": "TEXT",
                # The structured-data starting pack (Oct 2026, review Part 6,
                # sibyl/pack.py): the arm (pack | no_pack | pack_empty under the
                # question-level design to 2026-10-13; paired | pack_empty | no_pack
                # (controls) since 2026-10-14; NULL in backtest and on earlier rows) and the sections shown,
                # dropped for length, the block's size and any load error.
                "pack_arm": "TEXT",
                "pack_json": "TEXT",
                # 2026-10-14: the forecast was pooled from one valid trial
                # (SIBYL_MIN_VALID_TRIALS=1 at K=2). Shown on the dashboard
                # and in the bundles; NULL on earlier rows.
                "single_trial": "BOOLEAN",
                # The shadow arm (Oct 2026, Part 7): the shadow series (the
                # pool with the Claude lane C trial replaced by the shadow
                # model's), its trial, and its spend. Never in the forecast
                # tables; scored as __ext_sibyl_shadow. cost_usd above is
                # production spend only.
                "shadow_json": "TEXT",
                "shadow_cost_usd": "DOUBLE",
                # The critic loop (Dec 2026, shadow only): the defender's
                # final forecast through production's post-steps, every
                # round, and the loop's spend. Never in the forecast tables;
                # scored as __ext_sibyl_critic.
                "critic_json": "TEXT",
                "critic_cost_usd": "DOUBLE",
            },
        )

        ensure_sibyl_measurement_tables(con)

        _ensure_table_and_columns(
            con,
            "question_context",
            """
            CREATE TABLE IF NOT EXISTS question_context (
                run_id TEXT,
                question_id TEXT,
                iso3 TEXT,
                hazard_code TEXT,
                metric TEXT,
                snapshot_start_month TEXT,
                snapshot_end_month TEXT,
                pa_history_json TEXT,
                context_json TEXT
            );
            """,
            {
                "run_id": "TEXT",
                "question_id": "TEXT",
                "iso3": "TEXT",
                "hazard_code": "TEXT",
                "metric": "TEXT",
                "snapshot_start_month": "TEXT",
                "snapshot_end_month": "TEXT",
                "pa_history_json": "TEXT",
                "context_json": "TEXT",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        _ensure_table_and_columns(
            con,
            "bucket_definitions",
            """
            CREATE TABLE IF NOT EXISTS bucket_definitions (
                metric TEXT,
                bucket_index INTEGER,
                label TEXT,
                lower_bound DOUBLE,
                upper_bound DOUBLE
            );
            """,
            {
                "metric": "TEXT",
                "bucket_index": "INTEGER",
                "label": "TEXT",
                "lower_bound": "DOUBLE",
                "upper_bound": "DOUBLE",
            },
        )

        con.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS ux_bucket_definitions
            ON bucket_definitions (metric, bucket_index)
            """
        )

        _ensure_table_and_columns(
            con,
            "bucket_centroids",
            """
            CREATE TABLE IF NOT EXISTS bucket_centroids (
                hazard_code TEXT,
                metric TEXT,
                bucket_index INTEGER,
                centroid DOUBLE,
                as_of_month TEXT,
                schema_version TEXT,
                prior_centroid DOUBLE,
                prior_as_of_month TEXT
            );
            """,
            {
                "hazard_code": "TEXT",
                "metric": "TEXT",
                "bucket_index": "INTEGER",
                "centroid": "DOUBLE",
                "as_of_month": "TEXT",
                "schema_version": "TEXT",
                # The value an EMA row replaced, so a second run in the same
                # month blends from it rather than from its own output
                # (Nov 2026; compute_bucket_centroids.update_bucket_centroids_ema).
                "prior_centroid": "DOUBLE",
                "prior_as_of_month": "TEXT",
            },
        )

        # Legacy index on (hazard_code, metric, bucket_index) for seed/default rows
        con.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS ux_bucket_centroids
            ON bucket_centroids (hazard_code, metric, bucket_index)
            """
        )

        for metric, specs in BUCKET_SPECS.items():
            _seed_bucket_definitions(con, metric, specs)
            _seed_bucket_centroids(con, metric, specs)

        # --- eiv_scores table (Phase 1 — EIV scoring) ---
        # Deviation-from-base-rate rows, one per (run, question, aggregate
        # model). Written by pythia/tools/compute_deviation.py; idempotency is
        # DELETE-per-run-then-INSERT there. baserate_json stores the anchor
        # distribution so every row is reproducible without re-querying the
        # source tables.
        _ensure_table_and_columns(
            con,
            "forecast_deviation",
            """
            CREATE TABLE IF NOT EXISTS forecast_deviation (
                run_id TEXT,
                question_id TEXT,
                model_name TEXT,
                iso3 TEXT,
                hazard_code TEXT,
                metric TEXT,
                score_family TEXT,
                js_vs_baserate DOUBLE,
                log_ev_ratio DOUBLE,
                eiv_nominal DOUBLE,
                eiv_per_100k DOUBLE,
                baserate_source TEXT,
                baserate_json TEXT,
                created_at TIMESTAMP DEFAULT now()
            );
            """,
            {
                "run_id": "TEXT",
                "question_id": "TEXT",
                "model_name": "TEXT",
                "iso3": "TEXT",
                "hazard_code": "TEXT",
                "metric": "TEXT",
                "score_family": "TEXT",
                "js_vs_baserate": "DOUBLE",
                "log_ev_ratio": "DOUBLE",
                "eiv_nominal": "DOUBLE",
                "eiv_per_100k": "DOUBLE",
                "baserate_source": "TEXT",
                "baserate_json": "TEXT",
                "created_at": "TIMESTAMP",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        # Interpreter reports (interpreter/store.py writes; versioned per
        # (kind, run key) — a re-run with --force appends a new version, it
        # never overwrites. content_json is the validated structured output,
        # content_md the rendered report; the PDF is NOT stored here (it
        # rides as a release asset).
        _ensure_table_and_columns(
            con,
            "interpretations",
            """
            CREATE TABLE IF NOT EXISTS interpretations (
                interpretation_id TEXT,
                kind TEXT,
                run_id TEXT,
                hs_run_id TEXT,
                scored_run_id TEXT,
                version INTEGER,
                template_version TEXT,
                model_name TEXT,
                thinking_level TEXT,
                prompt_hash TEXT,
                pack_hash TEXT,
                content_json TEXT,
                content_md TEXT,
                figures_json TEXT,
                status TEXT,
                validation_json TEXT,
                cost_usd DOUBLE,
                input_tokens INTEGER,
                output_tokens INTEGER,
                created_at TIMESTAMP DEFAULT now()
            );
            """,
            {
                "interpretation_id": "TEXT",
                "kind": "TEXT",
                "run_id": "TEXT",
                "hs_run_id": "TEXT",
                "scored_run_id": "TEXT",
                "version": "INTEGER",
                "template_version": "TEXT",
                "model_name": "TEXT",
                "thinking_level": "TEXT",
                "prompt_hash": "TEXT",
                "pack_hash": "TEXT",
                "content_json": "TEXT",
                "content_md": "TEXT",
                "figures_json": "TEXT",
                "status": "TEXT",
                "validation_json": "TEXT",
                "cost_usd": "DOUBLE",
                "input_tokens": "INTEGER",
                "output_tokens": "INTEGER",
                "created_at": "TIMESTAMP",
                "is_test": "BOOLEAN DEFAULT FALSE",
                # Hash of the scores a scored report was written from
                # (interpreter/store.py): a changed score set earns a new
                # version instead of being skipped as "already exists".
                "outcome_hash": "TEXT",
                # {question: {month: outcome}} the scored report was written
                # from (interpreter/rescoring.py).
                "outcomes_json": "TEXT",
            },
        )

        # NOTE: PK removed; idempotency is handled by DELETE-before-INSERT in
        # compute_scores.py. The run_id column allows per-run scoring.
        _ensure_table_and_columns(
            con,
            "eiv_scores",
            """
            CREATE TABLE IF NOT EXISTS eiv_scores (
                question_id TEXT,
                horizon_m INTEGER,
                metric TEXT,
                model_name TEXT,
                eiv_forecast DOUBLE,
                actual_value DOUBLE,
                log_ratio_err DOUBLE,
                within_20pct BOOLEAN,
                centroid_version TEXT,
                created_at TIMESTAMP DEFAULT now(),
                run_id TEXT
            );
            """,
            {
                "question_id": "TEXT",
                "horizon_m": "INTEGER",
                "metric": "TEXT",
                "model_name": "TEXT",
                "eiv_forecast": "DOUBLE",
                "actual_value": "DOUBLE",
                "log_ratio_err": "DOUBLE",
                "within_20pct": "BOOLEAN",
                "centroid_version": "TEXT",
                "created_at": "TIMESTAMP",
                "run_id": "TEXT",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        _ensure_table_and_columns(
            con,
            "llm_calls",
            """
            CREATE TABLE IF NOT EXISTS llm_calls (
                call_id TEXT,
                run_id TEXT,
                hs_run_id TEXT,
                question_id TEXT,
                call_type TEXT,
                phase TEXT,
                model_name TEXT,
                provider TEXT,
                model_id TEXT,
                prompt_text TEXT,
                response_text TEXT,
                parsed_json TEXT,
                usage_json TEXT,
                elapsed_ms INTEGER,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                total_tokens INTEGER,
                cost_usd DOUBLE,
                error_text TEXT,
                status TEXT,
                error_type TEXT,
                error_message TEXT,
                hazard_scores_json TEXT,
                hazard_scores_parse_ok BOOLEAN,
                response_format TEXT,
                timestamp TIMESTAMP,
                iso3 TEXT,
                hazard_code TEXT,
                metric TEXT
            );
            """,
            {
                "call_id": "TEXT",
                "run_id": "TEXT",
                "hs_run_id": "TEXT",
                "question_id": "TEXT",
                "call_type": "TEXT",
                "phase": "TEXT",
                "model_name": "TEXT",
                "provider": "TEXT",
                "model_id": "TEXT",
                "prompt_text": "TEXT",
                "response_text": "TEXT",
                "parsed_json": "TEXT",
                "usage_json": "TEXT",
                "elapsed_ms": "INTEGER",
                "prompt_tokens": "INTEGER",
                "completion_tokens": "INTEGER",
                "total_tokens": "INTEGER",
                "cost_usd": "DOUBLE",
                "error_text": "TEXT",
                "status": "TEXT",
                "error_type": "TEXT",
                "error_message": "TEXT",
                "hazard_scores_json": "TEXT",
                "hazard_scores_parse_ok": "BOOLEAN",
                "response_format": "TEXT",
                "timestamp": "TIMESTAMP",
                "iso3": "TEXT",
                "hazard_code": "TEXT",
                "metric": "TEXT",
                "is_test": "BOOLEAN DEFAULT FALSE",
                "is_shadow": "BOOLEAN DEFAULT FALSE",
                # The name of the one-off work a call belongs to
                # (PYTHIA_ONE_OFF, pythia/cycle_budget.py); NULL inside a cycle.
                "one_off": "TEXT",
            },
        )

        # Provider Batch-API state (pythia/llm_batch.py). The DB travels in
        # the pythia-resolver-db(-staged) artifact between pipeline stages, so
        # these two tables ARE the cross-stage batch state: a submit stage
        # enqueues rows + provider batch ids here, the poller reads pending
        # batches, and a collect stage replays results out of
        # llm_batch_requests instead of re-hitting the provider.
        _ensure_table_and_columns(
            con,
            "llm_batches",
            """
            CREATE TABLE IF NOT EXISTS llm_batches (
                batch_id TEXT PRIMARY KEY,
                provider TEXT,
                provider_batch_id TEXT,
                family TEXT,
                run_id TEXT,
                hs_run_id TEXT,
                pipeline_id TEXT,
                stage TEXT,
                model_id TEXT,
                status TEXT,
                n_requests INTEGER,
                n_succeeded INTEGER,
                n_errored INTEGER,
                n_expired INTEGER,
                n_fallback_sync INTEGER,
                input_file_id TEXT,
                output_file_id TEXT,
                error_file_id TEXT,
                results_url TEXT,
                submitted_at TIMESTAMP,
                first_polled_at TIMESTAMP,
                ended_at TIMESTAMP,
                collected_at TIMESTAMP,
                error_text TEXT,
                is_test BOOLEAN DEFAULT FALSE
            );
            """,
            {
                "batch_id": "TEXT",
                "provider": "TEXT",
                "provider_batch_id": "TEXT",
                "family": "TEXT",
                "run_id": "TEXT",
                "hs_run_id": "TEXT",
                "pipeline_id": "TEXT",
                "stage": "TEXT",
                "model_id": "TEXT",
                "status": "TEXT",
                "n_requests": "INTEGER",
                "n_succeeded": "INTEGER",
                "n_errored": "INTEGER",
                "n_expired": "INTEGER",
                "n_fallback_sync": "INTEGER",
                "input_file_id": "TEXT",
                "output_file_id": "TEXT",
                "error_file_id": "TEXT",
                "results_url": "TEXT",
                "submitted_at": "TIMESTAMP",
                # Added after the table shipped: the gap between submitting a
                # batch and first hearing back is the poller's latency, and
                # without it a pipeline parked between stages looks the same
                # as one waiting on a slow provider.
                "first_polled_at": "TIMESTAMP",
                "ended_at": "TIMESTAMP",
                "collected_at": "TIMESTAMP",
                "error_text": "TEXT",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        _ensure_table_and_columns(
            con,
            "llm_batch_requests",
            """
            CREATE TABLE IF NOT EXISTS llm_batch_requests (
                custom_id TEXT PRIMARY KEY,
                batch_id TEXT,
                provider TEXT,
                model_id TEXT,
                family TEXT,
                question_id TEXT,
                iso3 TEXT,
                hazard_code TEXT,
                metric TEXT,
                model_key TEXT,
                pass_idx INTEGER,
                anchor_month TEXT,
                pipeline_id TEXT,
                prompt_sha256 TEXT,
                request_body_json TEXT,
                status TEXT,
                response_text TEXT,
                usage_json TEXT,
                error_text TEXT,
                created_at TIMESTAMP,
                completed_at TIMESTAMP,
                is_test BOOLEAN DEFAULT FALSE
            );
            """,
            {
                "custom_id": "TEXT",
                "batch_id": "TEXT",
                "provider": "TEXT",
                "model_id": "TEXT",
                "family": "TEXT",
                "question_id": "TEXT",
                "iso3": "TEXT",
                "hazard_code": "TEXT",
                "metric": "TEXT",
                "model_key": "TEXT",
                "pass_idx": "INTEGER",
                "anchor_month": "TEXT",
                "pipeline_id": "TEXT",
                "prompt_sha256": "TEXT",
                "request_body_json": "TEXT",
                "status": "TEXT",
                "response_text": "TEXT",
                "usage_json": "TEXT",
                "error_text": "TEXT",
                "created_at": "TIMESTAMP",
                "completed_at": "TIMESTAMP",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        # Cross-stage carry state for the staged Horizon Scanner (Phase 4 of
        # the Batch-API pipeline): the hs_rc_collect stage persists each
        # country's merged RC result here so hs_finalize reuses the exact
        # dicts (triage rc_promoted decisions + hs_triage writes) instead of
        # re-deriving them (JSON-repair re-runs could drift). Keyed by
        # (run_id, iso3, stage_key); missing rows fall back to batch replay.
        _ensure_table_and_columns(
            con,
            "hs_stage_state",
            """
            CREATE TABLE IF NOT EXISTS hs_stage_state (
                run_id TEXT,
                iso3 TEXT,
                stage_key TEXT,
                payload_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                is_test BOOLEAN DEFAULT FALSE
            );
            """,
            {
                "run_id": "TEXT",
                "iso3": "TEXT",
                "stage_key": "TEXT",
                "payload_json": "TEXT",
                "created_at": "TIMESTAMP",
                "is_test": "BOOLEAN DEFAULT FALSE",
            },
        )

        # ``gtmc1_runs`` and ``gtmc1_actors`` used to be declared here. Nothing
        # has ever written either, so every connection created them and
        # ``drop_dead_tables`` dropped them again a moment later — churn that
        # cost a little time on every open and taught the empty-table check to
        # be ignored. They stay in ``DEAD_TABLES`` so an old database still
        # loses them; they are simply no longer created.

        _ensure_table_and_columns(
            con,
            "seasonal_forecasts",
            """
            CREATE TABLE IF NOT EXISTS seasonal_forecasts (
                iso3              TEXT NOT NULL,
                variable          TEXT NOT NULL,
                lead_months       INTEGER NOT NULL,
                anomaly_value     DOUBLE,
                tercile_category  TEXT,
                forecast_issue_date DATE NOT NULL,
                created_at        TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                fetched_at        TIMESTAMP,
                units             TEXT,
                CONSTRAINT seasonal_forecasts_unique
                    UNIQUE (iso3, variable, lead_months, forecast_issue_date)
            );
            """,
            {
                "iso3": "TEXT",
                "variable": "TEXT",
                "lead_months": "INTEGER",
                "anomaly_value": "DOUBLE",
                "tercile_category": "TEXT",
                "forecast_issue_date": "DATE",
                "created_at": "TIMESTAMP",
                "fetched_at": "TIMESTAMP",
                "units": "TEXT",
            },
        )

        _ensure_table_and_columns(
            con,
            "conflict_forecasts",
            """
            CREATE TABLE IF NOT EXISTS conflict_forecasts (
                source              VARCHAR NOT NULL,
                iso3                VARCHAR NOT NULL,
                hazard_code         VARCHAR NOT NULL,
                metric              VARCHAR NOT NULL,
                lead_months         INTEGER NOT NULL,
                value               DOUBLE NOT NULL,
                forecast_issue_date DATE NOT NULL,
                target_month        DATE NOT NULL,
                model_version       VARCHAR,
                -- Stamped at write time from each source's own staleness
                -- threshold (resolver.tools.fetch_conflict_forecasts), and
                -- re-stamped on every write so the age is current. A stale
                -- vintage is flagged on the row, never only in a log line.
                is_stale_vintage    BOOLEAN,
                vintage_age_days    INTEGER,
                created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (source, iso3, hazard_code, metric, lead_months, forecast_issue_date)
            );
            """,
            {
                "source": "VARCHAR",
                "iso3": "VARCHAR",
                "hazard_code": "VARCHAR",
                "metric": "VARCHAR",
                "lead_months": "INTEGER",
                "value": "DOUBLE",
                "forecast_issue_date": "DATE",
                "target_month": "DATE",
                "model_version": "VARCHAR",
                "is_stale_vintage": "BOOLEAN",
                "vintage_age_days": "INTEGER",
                "created_at": "TIMESTAMP",
            },
        )

        _ensure_table_and_columns(
            con,
            "views_scored_forecasts",
            """
            CREATE TABLE IF NOT EXISTS views_scored_forecasts (
                question_id     TEXT,
                horizon_m       INTEGER,
                views_value     DOUBLE,
                views_issue_date TEXT,
                views_model_version TEXT,
                synthetic_spd   TEXT,
                sigma_used      DOUBLE,
                resolved_value  DOUBLE,
                resolved_bucket INTEGER,
                brier           DOUBLE,
                log_score       DOUBLE,
                crps            DOUBLE,
                created_at      TIMESTAMP DEFAULT now(),
                PRIMARY KEY (question_id, horizon_m)
            )
            """,
            {
                "question_id": "TEXT",
                "horizon_m": "INTEGER",
                "views_value": "DOUBLE",
                "views_issue_date": "TEXT",
                "views_model_version": "TEXT",
                "synthetic_spd": "TEXT",
                "sigma_used": "DOUBLE",
                "resolved_value": "DOUBLE",
                "resolved_bucket": "INTEGER",
                "brier": "DOUBLE",
                "log_score": "DOUBLE",
                "crps": "DOUBLE",
                "created_at": "TIMESTAMP",
            },
        )

        _ensure_hs_triage_table(con)
        _ensure_question_research_table(con)
        _ensure_scenarios_table(con)
        _ensure_acled_political_events_table(con)
        _ensure_acaps_inform_severity_table(con)
        _ensure_acaps_inform_severity_trend_table(con)
        _ensure_acaps_risk_radar_table(con)
        _ensure_acaps_daily_monitoring_table(con)
        _ensure_acaps_humanitarian_access_table(con)
        _ensure_calibration_advice_table(con)
        ensure_sibyl_calibration_advice_table(con)
        _ensure_crisiswatch_entries_table(con)
        _ensure_hdx_signals_table(con)
        _ensure_gdelt_conflict_indicators_table(con)
        _ensure_enso_state_table(con)
        _ensure_seasonal_tc_outlooks_table(con)
        _ensure_seasonal_tc_context_cache_table(con)
        _ensure_source_coverage_table(con)
        drop_dead_tables(con)
    finally:
        if own_con and con is not None:
            con.close()
