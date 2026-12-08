# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Score reference forecasters against Pythia resolutions.

Modeled directly on ``pythia/tools/score_views.py`` (the ``__ext_`` external
benchmark convention). Two reference forecasters:

- ``__ext_climatology`` — the base-rate SPD from ``pythia.tools.base_rate_spd``,
  i.e. "what you would have said with no model". The anchor is the SAME base
  rate the forecaster was shown at prompt time, built from history strictly
  before the question window.
- ``__ext_uniform`` — flat across buckets (0.5 for binary questions). The floor.

Both are scored with the same Brier/log/CRPS functions ``compute_scores.py``
uses, written to ``scores`` with ``run_id IS NULL``. Binary EVENT_OCCURRENCE
questions get a single binary Brier row (``(p - outcome)^2``), same as the
live binary scoring path — binary and SPD scores are NEVER blended.

Skill, computed downstream and never stored ambiguously:

    skill = 1 - (fred_score / climatology_score)

per (score_family, score_type), never across them.

The ``__ext_`` prefix keeps these rows out of the calibration weight softmax
(``compute_calibration_pythia`` filters ``model_name NOT LIKE '__ext_%'``) and
routes them into the Performance page's external-benchmark rendering.

Two more references score ACE/FATALITIES (and persistence DR Phase 3+):
``__ext_persistence`` (the last observed value, smoothed at a fixed 0.1) and
``__ext_level_volatility`` (the last complete month the forecaster could have
read, spread by how far counts like it move; the distribution the prompt
shows under PYTHIA_PRIOR_ANCHOR_SPD). ``__ext_level_transition`` is the same
recipe with moves counted only from months that started in the level's
bucket; it is scored and never shown to a model.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from pythia.buckets import n_buckets_for
from pythia.config import load as load_cfg
from pythia.tools.base_rate_spd import (
    base_rate_spd,
    forecast_months,
    last_observed_value,
    conflictology_spds,
    count_bootstrap_banded_spds,
    count_bootstrap_spds,
    level_transition_spds,
    reference_pool_v2_spds,
    level_volatility_spds,
    reference_pool_spds,
)
from pythia.tools.acled_nowcast import nowcast_pool_spds
from pythia.tools.compute_deviation import _anchor_ym
from pythia.tools.compute_scores import (
    _brier,
    _brier_censored,
    _bucket_index,
    _crps_like,
    _log_score,
    _log_score_censored,
    _rps_censored,
)
from pythia.tools.scoring_class import censored_applies, migrate_resolutions_is_lower_bound
from resolver.db import duckdb_io

LOGGER = logging.getLogger(__name__)
if not LOGGER.handlers:
    LOGGER.addHandler(logging.NullHandler())

CLIMATOLOGY_MODEL_NAME = "__ext_climatology"
UNIFORM_MODEL_NAME = "__ext_uniform"

SPD_METRICS = ("PA", "FATALITIES", "PHASE3PLUS_IN_NEED")

#: "Next month looks like last month": the last observed value before the
#: window, placed in its bucket. The hardest simple reference for a
#: persistent quantity (a Phase 3+ caseload, a war's monthly death toll),
#: where climatology over three years is easy to beat by standing still.
PERSISTENCE_MODEL_NAME = "__ext_persistence"
#: (hazard, metric) pairs with a persistence reference.
PERSISTENCE_PAIRS = frozenset({
    ("ACE", "FATALITIES"), ("DR", "PHASE3PLUS_IN_NEED"),
    # Since Oct 2026: IDMC conflict displacement is its own series, so the
    # month before the window has a value (or an observed quiet zero).
    ("ACE", "PA"),
})
#: Share of the mass spread evenly over every bucket. A pure one-hot vector
#: gives an infinite log loss whenever the outcome leaves the bucket, which
#: says nothing useful; 0.1 keeps the reference sharp (90% + 0.1/k on the
#: persisted bucket) and every log score finite. It is a fixed constant on
#: purpose: tuning it against outcomes would make the reference a model.
PERSISTENCE_SMOOTHING = 0.1

#: Where the level is now and how far counts like it move: the last complete
#: month the forecaster could have read, spread by the bucket moves observed
#: over the same number of months (``base_rate_spd.level_volatility_spds``).
#: It is the distribution the prompt shows under PYTHIA_PRIOR_ANCHOR_SPD, so
#: it is also the score of a member that copied its prior and changed nothing.
LEVEL_VOLATILITY_MODEL_NAME = "__ext_level_volatility"
LEVEL_VOLATILITY_PAIRS = frozenset({("ACE", "FATALITIES")})

#: The same recipe with moves counted only from pairs that START in the
#: level's bucket (``base_rate_spd.level_transition_spds``). Scored, never
#: shown to a model: it tests whether conditioning the spread on where a
#: country is now beats pooling every move it has made.
LEVEL_TRANSITION_MODEL_NAME = "__ext_level_transition"

#: Bucket shares of the country's last 12 complete months, the same at every
#: horizon (``base_rate_spd.conflictology_spds``). Sibyl's reference is built
#: from it, and scoring it on every ACE/FATALITIES question lets the owner
#: compare anchors. Scored only; the ensemble's prior is unchanged.
CONFLICTOLOGY12_MODEL_NAME = "__ext_conflictology12"

#: 0.75 x the 12-month vector + 0.25 x level_transition, per horizon
#: (``base_rate_spd.reference_pool_spds``): Sibyl's ACE/FATALITIES reference.
REF_POOL_MODEL_NAME = "__ext_ref_pool"

#: Count-based references (Dec 2026, batch 2 Part A): the level moved by
#: every change in ``log1p(count)`` over the same gap, mapped to buckets
#: afterwards (``base_rate_spd.count_bootstrap_spds``), and the same with the
#: changes taken only from months in the level's size band. Scored only.
COUNT_BOOTSTRAP_MODEL_NAME = "__ext_count_bootstrap"
COUNT_BOOTSTRAP_BANDED_MODEL_NAME = "__ext_count_bootstrap_banded"

#: The reference pool recomputed with the ACLED month in progress as the
#: newest level, read as a distribution, weighted by the share of the month
#: covered (``acled_nowcast.nowcast_pool_spds``, Part B). No row where no
#: partial snapshot is dated on or before the forecast.
NOWCAST_POOL_MODEL_NAME = "__ext_nowcast_pool"
#: 0.75 x the 12-month shares + 0.25 x the banded count bootstrap
#: (``base_rate_spd.reference_pool_v2_spds``): the pool that beat the
#: reference pool in the Part A backtest. Scored only.
REF_POOL_V2_MODEL_NAME = "__ext_ref_pool_v2"

#: The level references, in the order they are scored:
#: (model name, counter stem, builder).
_LEVEL_REFERENCES = (
    (LEVEL_VOLATILITY_MODEL_NAME, "level_volatility", level_volatility_spds),
    (LEVEL_TRANSITION_MODEL_NAME, "level_transition", level_transition_spds),
    (CONFLICTOLOGY12_MODEL_NAME, "conflictology12", conflictology_spds),
    (REF_POOL_MODEL_NAME, "ref_pool", reference_pool_spds),
    (COUNT_BOOTSTRAP_MODEL_NAME, "count_bootstrap", count_bootstrap_spds),
    (COUNT_BOOTSTRAP_BANDED_MODEL_NAME, "count_bootstrap_banded", count_bootstrap_banded_spds),
    (REF_POOL_V2_MODEL_NAME, "ref_pool_v2", reference_pool_v2_spds),
    (NOWCAST_POOL_MODEL_NAME, "nowcast_pool", nowcast_pool_spds),
)


def _forecast_time(conn, question_id: str):
    """When the question's forecast of record was made (None if unknown).

    The level-and-volatility reference must read the level the forecaster
    could have read, not the one the table holds at scoring time.

    Prompt 12 Part G (Dec 2026): until then this was ``MAX(created_at)`` over
    every ``forecasts_ensemble`` row of the question, and the anchored and
    event backfills write rows under past run ids with today's
    ``created_at``, so once a backfill had run every reference was built as of
    TODAY. Now: the earliest row of the newest production run that holds a
    forecast that is not a backfill (the forecast of record's own rows).
    """
    for test_clause in ("AND NOT COALESCE(is_test, FALSE)", ""):
        try:
            row = conn.execute(
                f"""
                WITH runs AS (
                    SELECT run_id, MIN(created_at) AS t0 FROM forecasts_ensemble
                    WHERE question_id = ? AND model_name NOT LIKE '%\\_backfill' ESCAPE '\\'
                      AND created_at IS NOT NULL {test_clause}
                    GROUP BY run_id
                )
                SELECT t0 FROM runs ORDER BY t0 DESC LIMIT 1
                """,
                [question_id],
            ).fetchone()
        except Exception:  # noqa: BLE001
            return None
        if row and row[0] is not None:
            return row[0]
    return None


def persistence_spd(value: float, metric: str) -> Optional[List[float]]:
    """The smoothed one-hot vector for ``value``, or None when unbucketable."""
    k = n_buckets_for(metric)
    j = _bucket_index(float(value), metric)
    if not k or j is None:
        return None
    eps = PERSISTENCE_SMOOTHING
    vec = [eps / k] * k
    vec[j] += 1.0 - eps
    return vec


def _table_exists(conn, name: str) -> bool:
    try:
        conn.execute(f"SELECT 1 FROM {name} LIMIT 0")
        return True
    except Exception:
        return False


def _utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _load_resolution_pairs(conn) -> List[Dict[str, Any]]:
    """(question, horizon) pairs with resolutions — the same join
    compute_scores runs, plus the window anchor columns."""
    sql = """
      SELECT
        q.question_id,
        q.iso3,
        q.hazard_code,
        upper(q.metric) AS metric,
        r.horizon_m,
        r.value AS resolved_value,
        q.window_start_date,
        q.target_month,
        COALESCE(q.is_test, FALSE) AS is_test,
        COALESCE(r.is_lower_bound, FALSE) AS is_lower_bound,
        q.hs_run_id
      FROM questions q
      JOIN resolutions r ON q.question_id = r.question_id
      JOIN hs_runs h ON q.hs_run_id = h.hs_run_id
      WHERE upper(q.metric) IN ('PA','FATALITIES','EVENT_OCCURRENCE','PHASE3PLUS_IN_NEED')
      ORDER BY q.question_id, r.horizon_m
    """
    rows = conn.execute(sql).fetchall()
    return [
        {
            "question_id": r[0],
            "iso3": r[1],
            "hazard_code": r[2],
            "metric": r[3],
            "horizon_m": int(r[4]),
            "resolved_value": r[5],
            "window_start_date": r[6],
            "target_month": r[7],
            "is_test": bool(r[8]),
            "is_lower_bound": bool(r[9]),
            "hs_run_id": r[10],
        }
        for r in rows
    ]


def _score_rows(vec: List[float], j: int, censored: bool) -> List[Tuple[str, float]]:
    """The three SPD scores, exact or censored (a lower-bound outcome, see
    compute_scores), so a reference is scored the same way as the models it
    is paired with."""
    if censored:
        return [("brier_censored", _brier_censored(vec, j)),
                ("log_censored", _log_score_censored(vec, j)),
                ("crps_censored", _rps_censored(vec, j))]
    return [("brier", _brier(vec, j)), ("log", _log_score(vec, j)), ("crps", _crps_like(vec, j))]


def _write_scores(
    conn,
    *,
    question_id: str,
    horizon_m: int,
    metric: str,
    model_name: str,
    score_rows: List[Tuple[str, float]],
    is_test: bool,
    now: datetime,
) -> None:
    """Idempotent delete-then-insert, run_id IS NULL (external convention)."""
    conn.execute(
        """
        DELETE FROM scores
        WHERE question_id = ? AND horizon_m = ? AND metric = ?
          AND model_name = ? AND run_id IS NULL
        """,
        [question_id, horizon_m, metric, model_name],
    )
    conn.executemany(
        """
        INSERT INTO scores
            (question_id, horizon_m, metric, score_type, model_name, value,
             run_id, created_at, is_test)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (question_id, horizon_m, metric, score_type, model_name, value,
             None, now, is_test)
            for score_type, value in score_rows
        ],
    )


def ensure_baseline_tables(conn) -> None:
    """``scores`` (defensive) and the ``baseline_scored_forecasts`` audit table.

    Shared with ``sibyl.score_variants``, which writes through the same path.
    """
    # Defensive — normally created by compute_scores in the same run.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS scores (
          question_id TEXT,
          horizon_m INTEGER,
          metric TEXT,
          score_type TEXT,
          model_name TEXT,
          value DOUBLE,
          run_id TEXT,
          created_at TIMESTAMP DEFAULT now(),
          is_test BOOLEAN DEFAULT FALSE
        )
        """
    )
    # Audit trail: the reference SPD actually scored, per horizon.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS baseline_scored_forecasts (
            question_id TEXT,
            horizon_m INTEGER,
            model_name TEXT,
            metric TEXT,
            spd_json TEXT,
            baserate_source TEXT,
            resolved_value DOUBLE,
            resolved_bucket INTEGER,
            created_at TIMESTAMP DEFAULT now(),
            PRIMARY KEY (question_id, horizon_m, model_name)
        )
        """
    )


def score_baselines(db_url: str) -> Dict[str, int]:
    """Score __ext_climatology and __ext_uniform for every resolved horizon.

    Returns counters (for tests and the workflow log).
    """
    if not duckdb_io.DUCKDB_AVAILABLE:
        raise RuntimeError(duckdb_io.duckdb_unavailable_reason())
    conn = duckdb_io.get_db(db_url or duckdb_io.DEFAULT_DB_URL)
    counters = {
        "scored_climatology": 0,
        "scored_uniform": 0,
        "scored_persistence": 0,
        "skipped_no_persistence": 0,
        "scored_level_volatility": 0,
        "skipped_no_level_volatility": 0,
        "scored_level_transition": 0,
        "skipped_no_level_transition": 0,
        "scored_conflictology12": 0,
        "skipped_no_conflictology12": 0,
        "scored_ref_pool": 0,
        "skipped_no_ref_pool": 0,
        "scored_count_bootstrap": 0,
        "skipped_no_count_bootstrap": 0,
        "scored_count_bootstrap_banded": 0,
        "skipped_no_count_bootstrap_banded": 0,
        "scored_rc_conditional": 0,
        "skipped_no_rc_conditional": 0,
        "scored_rc_conditional_shadow": 0,
        "skipped_no_rc_conditional_shadow": 0,
        "scored_ref_pool_v2": 0,
        "skipped_no_ref_pool_v2": 0,
        "scored_nowcast_pool": 0,
        "skipped_no_nowcast_pool": 0,
        "skipped_no_baserate": 0,
        "skipped_bad_resolution": 0,
    }
    try:
        ensure_baseline_tables(conn)

        for table in ("questions", "resolutions", "hs_runs"):
            if not _table_exists(conn, table):
                LOGGER.info("score_baselines: table %s not found; nothing to do.", table)
                return counters

        migrate_resolutions_is_lower_bound(conn)
        pairs = _load_resolution_pairs(conn)
        LOGGER.info("score_baselines: %d (question, horizon) pairs with resolutions.", len(pairs))
        if not pairs:
            return counters

        base_cache: Dict[str, Tuple[list, str, dict]] = {}
        persist_cache: Dict[str, Optional[Tuple[float, str, str]]] = {}
        lv_cache: Dict[Tuple[str, str], Tuple[dict, str, dict]] = {}
        known_cache: Dict[str, Any] = {}
        rc_models: Dict[str, Any] = {}
        rc_cache: Dict[Tuple[str, str], Tuple[dict, dict]] = {}
        now = _utcnow_naive()

        for pair in pairs:
            qid = pair["question_id"]
            metric = pair["metric"]
            hm = pair["horizon_m"]
            resolved = pair["resolved_value"]
            if resolved is None:
                counters["skipped_bad_resolution"] += 1
                continue

            anchor = _anchor_ym(pair["window_start_date"], pair["target_month"])
            if anchor is None:
                counters["skipped_bad_resolution"] += 1
                LOGGER.warning("score_baselines: %s has no window anchor; skipping.", qid)
                continue

            if qid not in base_cache:
                base_cache[qid] = base_rate_spd(
                    conn, pair["iso3"], pair["hazard_code"], metric, anchor
                )
            base_probs, base_source, base_detail = base_cache[qid]

            is_binary = metric == "EVENT_OCCURRENCE"

            if is_binary:
                outcome = float(resolved)
                horizon_ym = forecast_months(anchor)[hm - 1] if 1 <= hm <= 6 else None
                # Uniform floor: a 50/50 guess.
                brier_u = (0.5 - outcome) ** 2
                _write_scores(
                    conn, question_id=qid, horizon_m=hm, metric=metric,
                    model_name=UNIFORM_MODEL_NAME,
                    score_rows=[("brier", brier_u)],
                    is_test=pair["is_test"], now=now,
                )
                _audit(conn, qid, hm, UNIFORM_MODEL_NAME, metric, [0.5, 0.5],
                       "uniform", resolved, None, now)
                counters["scored_uniform"] += 1

                if not base_probs:
                    counters["skipped_no_baserate"] += 1
                    LOGGER.info(
                        "score_baselines: no climatology for %s (%s/%s): %s",
                        qid, pair["hazard_code"], metric,
                        base_detail.get("reason", "unknown"),
                    )
                    continue
                probs_by_month = base_detail.get("probs_by_month") or {}
                if horizon_ym and horizon_ym in probs_by_month:
                    p_b = float(probs_by_month[horizon_ym][0])
                else:
                    p_b = float(base_probs[0])
                brier_c = (p_b - outcome) ** 2
                _write_scores(
                    conn, question_id=qid, horizon_m=hm, metric=metric,
                    model_name=CLIMATOLOGY_MODEL_NAME,
                    score_rows=[("brier", brier_c)],
                    is_test=pair["is_test"], now=now,
                )
                _audit(conn, qid, hm, CLIMATOLOGY_MODEL_NAME, metric,
                       [p_b, 1.0 - p_b], base_source, resolved, None, now)
                counters["scored_climatology"] += 1
                continue

            if metric not in SPD_METRICS:
                continue
            k = n_buckets_for(metric)
            if k == 0:
                continue
            j = _bucket_index(float(resolved), metric)
            if j is None:
                counters["skipped_bad_resolution"] += 1
                continue
            censored = censored_applies(pair["hazard_code"], metric, pair.get("is_lower_bound"))
            if censored and j == 0:
                # A lower bound in bucket 0 states nothing; clear and skip.
                conn.execute(
                    "DELETE FROM scores WHERE question_id = ? AND horizon_m = ? AND metric = ? "
                    "AND model_name LIKE '\\_\\_ext\\_%' ESCAPE '\\' AND run_id IS NULL",
                    [qid, hm, metric],
                )
                counters["skipped_lower_bound_bucket_0"] = counters.get("skipped_lower_bound_bucket_0", 0) + 1
                continue

            uniform = [1.0 / k] * k
            _write_scores(
                conn, question_id=qid, horizon_m=hm, metric=metric,
                model_name=UNIFORM_MODEL_NAME,
                score_rows=_score_rows(uniform, j, censored),
                is_test=pair["is_test"], now=now,
            )
            _audit(conn, qid, hm, UNIFORM_MODEL_NAME, metric, uniform,
                   "uniform", resolved, j, now)
            counters["scored_uniform"] += 1

            if (str(pair["hazard_code"] or "").upper(), metric) in PERSISTENCE_PAIRS:
                if qid not in persist_cache:
                    persist_cache[qid] = last_observed_value(
                        conn, pair["iso3"], pair["hazard_code"], metric, anchor
                    )
                last = persist_cache[qid]
                vec = persistence_spd(last[0], metric) if last else None
                if vec is None:
                    counters["skipped_no_persistence"] += 1
                else:
                    _write_scores(
                        conn, question_id=qid, horizon_m=hm, metric=metric,
                        model_name=PERSISTENCE_MODEL_NAME,
                        score_rows=_score_rows(vec, j, censored),
                        is_test=pair["is_test"], now=now,
                    )
                    _audit(conn, qid, hm, PERSISTENCE_MODEL_NAME, metric, vec,
                           f"persistence:{last[2]}:{last[1]}={last[0]:g}",
                           resolved, j, now)
                    counters["scored_persistence"] += 1

            if (str(pair["hazard_code"] or "").upper(), metric) in LEVEL_VOLATILITY_PAIRS:
                if qid not in known_cache:
                    known_cache[qid] = _forecast_time(conn, qid) or anchor + "-01"
                for ref_name, stem, builder in _LEVEL_REFERENCES:
                    key = (ref_name, qid)
                    if key not in lv_cache:
                        lv_cache[key] = builder(
                            conn, pair["iso3"], anchor, known_at=known_cache[qid]
                        )
                    lv_spds, _lv_source, lv_detail = lv_cache[key]
                    lv_vec = lv_spds.get(hm)
                    if not lv_vec or len(lv_vec) != k:
                        counters[f"skipped_no_{stem}"] += 1
                        continue
                    # The pool's level lives in its conflictology part.
                    lv_level = lv_detail.get("conflictology") or lv_detail
                    hd = (lv_detail.get("horizons") or {}).get(str(hm)) or {}
                    _write_scores(
                        conn, question_id=qid, horizon_m=hm, metric=metric,
                        model_name=ref_name,
                        score_rows=_score_rows(lv_vec, j, censored),
                        is_test=pair["is_test"], now=now,
                    )
                    _audit(
                        conn, qid, hm, ref_name, metric, lv_vec,
                        (
                            f"{stem}:{lv_level.get('level_month')}="
                            f"{float(lv_level.get('level_value') or 0):g}"
                            f":gap{hd.get('gap_months')}:pairs{hd.get('n_pairs')}"
                            f"{':pooled' if hd.get('pooled') else ''}"
                            f":known_at={lv_level.get('known_at')}"
                        ),
                        resolved, j, now,
                    )
                    counters[f"scored_{stem}"] += 1

            if (str(pair["hazard_code"] or "").upper(), metric) in LEVEL_VOLATILITY_PAIRS:
                _score_rc_conditional(
                    conn, pair, anchor, k, j, censored, now, counters,
                    rc_models, rc_cache, known_cache,
                )

            if not base_probs:
                counters["skipped_no_baserate"] += 1
                LOGGER.info(
                    "score_baselines: no climatology for %s (%s/%s): %s",
                    qid, pair["hazard_code"], metric,
                    base_detail.get("reason", "unknown"),
                )
                continue
            if len(base_probs) != k:
                counters["skipped_no_baserate"] += 1
                LOGGER.warning(
                    "score_baselines: climatology bucket count %d != %d for %s; skipping.",
                    len(base_probs), k, qid,
                )
                continue
            _write_scores(
                conn, question_id=qid, horizon_m=hm, metric=metric,
                model_name=CLIMATOLOGY_MODEL_NAME,
                score_rows=_score_rows(base_probs, j, censored),
                is_test=pair["is_test"], now=now,
            )
            _audit(conn, qid, hm, CLIMATOLOGY_MODEL_NAME, metric, base_probs,
                   base_source, resolved, j, now)
            counters["scored_climatology"] += 1

        _score_event_references(conn, pairs, counters, now)

        LOGGER.info(
            "score_baselines: climatology=%d uniform=%d persistence=%d level_volatility=%d "
            "level_transition=%d no_baserate=%d bad_resolution=%d",
            counters["scored_climatology"], counters["scored_uniform"],
            counters["scored_persistence"], counters["scored_level_volatility"],
            counters["scored_level_transition"],
            counters["skipped_no_baserate"], counters["skipped_bad_resolution"],
        )
        return counters
    finally:
        duckdb_io.close_db(conn)


#: Prompt 11 Parts C to E (Dec 2026): drought and cyclone event references and
#: the Phase 3+ projection reference, each read as the database stood on the
#: question's forecast date (``created_at``), because GDACS drought alerts and
#: Phase 3+ rows for a month often arrive weeks later.
EVENT_REFERENCE_GROUPS = {("DR", "EVENT_OCCURRENCE"): "__ext_dr_event_ref",
                          ("TC", "EVENT_OCCURRENCE"): "__ext_tc_event_ref",
                          ("DR", "PHASE3PLUS_IN_NEED"): "__ext_phase3_proj"}


def _score_event_references(conn, pairs, counters, now) -> None:
    """Score the three references on every resolved question of their group.
    Never raises."""
    from datetime import datetime as _dt

    try:
        from pythia.tools.anchored_events import reference_vectors
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("score_baselines: event references unavailable: %s", exc)
        return
    cache: Dict[str, Dict[int, list]] = {}
    try:
        from pythia.tools.forecast_of_record import record_runs

        rec = record_runs(conn)
    except Exception:  # noqa: BLE001
        rec = {}

    def _asof(qid: str):
        # The run of record's own minting time (``fc_<epoch seconds>``), never
        # MAX(created_at): an anchored backfill row written today would make
        # the "forecast time" today and read outcomes the forecast never had.
        run = rec.get(qid) or ""
        tail = run[3:] if run.startswith("fc_") else ""
        if tail.isdigit():
            return _dt.utcfromtimestamp(int(tail))
        ft = _forecast_time(conn, qid)
        return ft if isinstance(ft, _dt) else None

    for pair in pairs:
        key = (str(pair["hazard_code"]).upper(), str(pair["metric"]).upper())
        name = EVENT_REFERENCE_GROUPS.get(key)
        if not name or pair["resolved_value"] is None:
            continue
        stem = name.replace("__ext_", "")
        counters.setdefault(f"scored_{stem}", 0)
        counters.setdefault(f"skipped_no_{stem}", 0)
        qid, hm = pair["question_id"], pair["horizon_m"]
        try:
            anchor = _anchor_ym(pair["window_start_date"], pair["target_month"])
            if anchor is None:
                counters[f"skipped_no_{stem}"] += 1
                continue
            if qid not in cache:
                cache[qid] = reference_vectors(conn, key[0], key[1], pair["iso3"], anchor, _asof(qid))
            vec = cache[qid].get(int(hm))
            if not vec:
                counters[f"skipped_no_{stem}"] += 1
                continue
            if key[1] == "EVENT_OCCURRENCE":
                p = float(vec[0])
                rows = [("brier", (p - float(pair["resolved_value"])) ** 2)]
                _write_scores(conn, question_id=qid, horizon_m=hm, metric=key[1], model_name=name,
                              score_rows=rows, is_test=pair["is_test"], now=now)
                _audit(conn, qid, hm, name, key[1], [p, 1.0 - p], name, pair["resolved_value"], None, now)
            else:
                j = _bucket_index(float(pair["resolved_value"]), key[1])
                if j is None or len(vec) != n_buckets_for(key[1]):
                    counters[f"skipped_no_{stem}"] += 1
                    continue
                _write_scores(conn, question_id=qid, horizon_m=hm, metric=key[1], model_name=name,
                              score_rows=_score_rows(vec, j, False), is_test=pair["is_test"], now=now)
                _audit(conn, qid, hm, name, key[1], vec, name, pair["resolved_value"], j, now)
            counters[f"scored_{stem}"] += 1
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("score_baselines: %s failed for %s: %s", name, qid, exc)
            counters[f"skipped_no_{stem}"] += 1


def _score_rc_conditional(conn, pair, anchor, k, j, censored, now, counters,
                          models, cache, known_cache) -> None:
    """``__ext_rc_conditional`` (production flags) and ``_shadow`` (the RC
    shadow arm's flags): the reference pool tilted by what the question's flag
    has been worth, fitted on outcomes known before its forecast
    (``pythia.tools.rc_transition``, Part C). Never raises."""
    from pythia.tools.rc_transition import MODEL_NAME, SOURCES, RcConditional

    qid, hm = pair["question_id"], pair["horizon_m"]
    for source in SOURCES:
        stem = "rc_conditional" if source == "production" else "rc_conditional_shadow"
        try:
            if source not in models:
                models[source] = RcConditional(conn, source)
            key = (source, qid)
            if key not in cache:
                if qid not in known_cache:
                    known_cache[qid] = _forecast_time(conn, qid) or anchor + "-01"
                cache[key] = models[source].spds(
                    question_id=qid, hs_run_id=pair.get("hs_run_id") or "",
                    iso3=pair["iso3"], window_ym=anchor, known_at=known_cache[qid],
                )
            spds, detail = cache[key]
            vec = spds.get(hm)
            if not vec or len(vec) != k:
                counters[f"skipped_no_{stem}"] += 1
                continue
            name = MODEL_NAME[source]
            _write_scores(conn, question_id=qid, horizon_m=hm, metric=pair["metric"],
                          model_name=name, score_rows=_score_rows(vec, j, censored),
                          is_test=pair["is_test"], now=now)
            _audit(conn, qid, hm, name, pair["metric"], vec,
                   f"{stem}:level{detail.get('rc_level')}:{detail.get('direction')}"
                   f":tilted={str(hm) in (detail.get('horizons') or {})}"
                   f":known_at={detail.get('known_at')}",
                   pair["resolved_value"], j, now)
            counters[f"scored_{stem}"] += 1
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("score_baselines: %s failed for %s: %s", stem, qid, exc)
            counters[f"skipped_no_{stem}"] += 1


def _audit(
    conn,
    question_id: str,
    horizon_m: int,
    model_name: str,
    metric: str,
    spd: List[float],
    source: str,
    resolved_value: Any,
    resolved_bucket: Optional[int],
    now: datetime,
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO baseline_scored_forecasts
            (question_id, horizon_m, model_name, metric, spd_json,
             baserate_source, resolved_value, resolved_bucket, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            question_id, horizon_m, model_name, metric,
            json.dumps([round(float(p), 6) for p in spd]),
            source,
            float(resolved_value) if resolved_value is not None else None,
            resolved_bucket, now,
        ],
    )


def _get_db_url_from_config() -> str:
    cfg = load_cfg()
    app_cfg = cfg.get("app", {}) if isinstance(cfg, dict) else {}
    db_url = str(app_cfg.get("db_url", "")).strip()
    return db_url or duckdb_io.DEFAULT_DB_URL


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score climatology/uniform reference forecasts against resolutions.",
    )
    parser.add_argument("--db-url", default=None, help="DuckDB URL (default: from config).")
    parser.add_argument("--report-json", default=None,
                        help="Write the run's counters here (scripts/ci/chain_diagnostics.py)")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    counters = score_baselines(db_url=args.db_url or _get_db_url_from_config())
    if args.report_json:
        from pythia.tools.compute_resolutions import write_report_json

        write_report_json(args.report_json, dict(counters or {}))


if __name__ == "__main__":
    main()
