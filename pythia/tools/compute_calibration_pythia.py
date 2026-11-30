# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

from __future__ import annotations

import argparse
import logging
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from pythia.tools.forecast_of_record import record_run_clause
from pythia.tools.scoring_class import exact_score_types_sql, scored_only_clause
from pythia.config import load as load_cfg
from resolver.db import duckdb_io


LOGGER = logging.getLogger(__name__)
if not LOGGER.handlers:
    LOGGER.addHandler(logging.NullHandler())


# Shared rollback-safe DuckDB helpers (see pythia/tools/_db_utils.py).
from pythia.tools._db_utils import (
    add_column_if_missing as _add_column_if_missing,
    apply_compute_memory_guard,
    column_exists as _column_exists,
    rollback_quietly as _rollback_quietly,
    row_count as _row_count,
    table_exists as _table_exists,
)


MIN_QUESTIONS = 20
HALF_LIFE_MONTHS = 12.0

# Score rows written for ensemble aggregations rather than individual
# ensemble members. These must NOT compete in the per-model weight softmax:
# they are outputs of the ensemble, not inputs to it, and (being aggregates)
# they typically have the best Brier — diluting every member's weight and
# making the "best model" advice name an aggregate. NULL model_name rows
# (the ensemble score convention in compute_scores) are excluded likewise.
# The list is single-sourced in ``pythia.forecast_names`` (Dec 2026: it gained
# the anchored aggregates ``ensemble_anchored_v1`` / ``track2_anchored_v1``).
from pythia.forecast_names import AGGREGATE_NAMES as _AGGREGATE_NAMES
from pythia.forecast_names import is_derived_or_lane as _is_derived_or_lane

AGGREGATE_MODEL_NAMES = frozenset(_AGGREGATE_NAMES)

# A new version of a model family inherits its predecessor's time-decayed
# Brier as a prior worth this many questions. With n questions of its own
# the new version's Brier is (n*own + K*prior) / (n + K), so the prior fades
# as its own record grows: after 10 questions it carries half the weight.
FAMILY_PRIOR_QUESTIONS = float(os.getenv("CALIBRATION_FAMILY_PRIOR_QUESTIONS", "10"))


def _current_members() -> Optional[List[str]]:
    """Voting ensemble model ids from config, or None if unreadable."""
    try:
        from pythia.llm_profiles import voting_ensemble_model_ids

        ids = voting_ensemble_model_ids()
        return ids or None
    except Exception:  # noqa: BLE001
        return None


def _retired_ids(current: List[str]) -> set:
    """Ids named in a model family that are no longer a voting member."""
    try:
        from pythia.llm_profiles import get_model_families

        named = {mid for ids in get_model_families().values() for mid in ids}
    except Exception:  # noqa: BLE001
        return set()
    return named - set(current)


def _predecessors(model_id: str) -> List[str]:
    try:
        from pythia.llm_profiles import family_predecessors

        return family_predecessors(model_id)
    except Exception:  # noqa: BLE001
        return []


# Adaptive softmax temperature (replaces fixed TEMP_SOFTMAX = 0.1)
TEMP_SOFTMAX_BASE = 0.1       # asymptotic temperature at high N
TEMP_SOFTMAX_HIGH = 0.5       # temperature at low N
TEMP_SOFTMAX_HALFLIFE_N = 50  # N at which temperature is halfway between HIGH and BASE


def _adaptive_softmax_temp(n_questions: int) -> float:
    """Compute softmax temperature that shrinks toward uniform at low N.

    At n_questions=20 (MIN_QUESTIONS), temperature ~ 0.39 -> mild differentiation.
    At n_questions=50, temperature ~ 0.30 -> moderate differentiation.
    At n_questions=200+, temperature ~ 0.12 -> sharp differentiation (close to original).

    Uses exponential decay from HIGH to BASE with half-life at HALFLIFE_N.
    """
    decay = math.exp(-math.log(2.0) * n_questions / TEMP_SOFTMAX_HALFLIFE_N)
    return TEMP_SOFTMAX_BASE + (TEMP_SOFTMAX_HIGH - TEMP_SOFTMAX_BASE) * decay


@dataclass
class Sample:
    question_key: Tuple[str, str, str, str]
    hazard_code: str
    metric: str
    model_name: Optional[str]
    score_type: str
    value: float
    observed_month: str


def _get_db_url_from_config() -> str:
    cfg = load_cfg()
    app_cfg = cfg.get("app", {}) if isinstance(cfg, dict) else {}
    db_url = str(app_cfg.get("db_url", "")).strip()
    if not db_url:
        db_url = duckdb_io.DEFAULT_DB_URL
        LOGGER.warning("app.db_url missing; falling back to %s", db_url)
    else:
        LOGGER.info("Using app.db_url from config: %s", db_url)
    return db_url


def _months_diff(as_of_month: str, obs_month: str) -> int:
    ay, am = map(int, as_of_month.split("-"))
    oy, om = map(int, obs_month.split("-"))
    return max(0, (ay - oy) * 12 + (am - om))


def _load_samples(conn, as_of_month: str) -> List[Sample]:
    sql = """
      SELECT
        s.question_id,
        s.horizon_m,
        s.metric,
        s.score_type,
        s.model_name,
        s.value,
        q.iso3,
        q.hazard_code,
        q.target_month,
        r.observed_month
      FROM scores s
      JOIN questions q ON q.question_id = s.question_id
      JOIN resolutions r
        ON r.question_id = s.question_id
       AND r.horizon_m = s.horizon_m
      JOIN hs_runs h ON q.hs_run_id = h.hs_run_id
      WHERE r.observed_month <= ?
        AND (s.model_name IS NULL OR s.model_name NOT LIKE '__ext_%')
        AND COALESCE(q.is_test, FALSE) = FALSE
    """
    # A production question can carry a same-epoch test run's scores, which
    # compute_scores stamps is_test on the SCORE row; the question flag alone
    # let them into the weights.
    if _column_exists(conn, "scores", "is_test"):
        sql += "        AND COALESCE(s.is_test, FALSE) = FALSE\n"
    # An indicative ACE/PA month (pythia/tools/scoring_class.py) is a
    # selected sample and never moves a weight.
    sql += scored_only_clause(conn, "s", prefix="        AND ") + "\n"
    # A censored score (an ACE/PA lower-bound outcome, Nov 2026) is on its
    # own scale and never moves a weight or an average here.
    sql += "        AND " + exact_score_types_sql("s") + "\n"
    # One run per question: its forecast of record (the latest production
    # run that forecast it). A same-epoch rerun (13 Oct 2026 re-asked most of
    # the 1 Oct questions) would otherwise weigh a question once per run.
    sql += "        " + record_run_clause(conn, "s").strip() + "\n"
    rows = conn.execute(sql, [as_of_month]).fetchall()

    samples: List[Sample] = []
    for (
        question_id,
        horizon_m,
        metric,
        score_type,
        model_name,
        value,
        iso3,
        hazard_code,
        target_month,
        observed_month,
    ) in rows:
        hk = (str(iso3 or "").upper(), str(hazard_code or "").upper(), str(metric or "").upper(), str(target_month))
        samples.append(
            Sample(
                question_key=hk,
                hazard_code=str(hazard_code or "").upper(),
                metric=str(metric or "").upper(),
                model_name=model_name,
                score_type=str(score_type or "").lower(),
                value=float(value),
                observed_month=str(observed_month or target_month),
            )
        )
    LOGGER.info("Loaded %d scoring samples from scores.", len(samples))
    return samples


def _group_by_hazard_metric(samples: List[Sample]) -> Dict[Tuple[str, str], List[Sample]]:
    groups: Dict[Tuple[str, str], List[Sample]] = defaultdict(list)
    for s in samples:
        groups[(s.hazard_code, s.metric)].append(s)
    return groups


def _compute_weights_for_group(
    as_of_month: str,
    samples: List[Sample],
    current_members: Optional[List[str]] = None,
) -> Tuple[List[Dict], str]:
    # Weights are computed over individual ensemble members only — aggregate
    # rows (ensemble_mean_v2/bayesmc/track2_flash/NULL) are excluded so they
    # cannot dilute member weights or win "best model" advice.
    member_samples = [
        s
        for s in samples
        if s.model_name is not None and s.model_name not in AGGREGATE_MODEL_NAMES
        # ``<model>__raw`` / ``<model>__recal`` (family recalibration) are
        # scored so the correction can be judged, and never weighted.
        # Prompt lanes (``<model>__lane_<variant>``) are paired shadows.
        and not _is_derived_or_lane(s.model_name)
    ]
    brier_samples = [s for s in member_samples if s.score_type == "brier"]
    if not brier_samples:
        return [], (
            "No member-model Brier samples available for calibration "
            "(aggregate/ensemble score rows are excluded from weighting)."
        )

    question_keys = {s.question_key for s in brier_samples}
    n_questions = len(question_keys)
    if n_questions < MIN_QUESTIONS:
        return [], f"Insufficient resolved questions for calibration (got {n_questions}, need {MIN_QUESTIONS})."

    lambda_ = math.log(2.0) / HALF_LIFE_MONTHS

    agg: Dict[str, Dict[Optional[str], Tuple[float, float]]] = defaultdict(lambda: defaultdict(lambda: (0.0, 0.0)))
    counts_samples: Dict[Optional[str], int] = defaultdict(int)

    for s in member_samples:
        age_m = _months_diff(as_of_month, s.observed_month)
        w = math.exp(-lambda_ * age_m)
        cur_sum, cur_w = agg[s.score_type][s.model_name]
        agg[s.score_type][s.model_name] = (cur_sum + w * s.value, cur_w + w)
        if s.score_type == "brier":
            counts_samples[s.model_name] += 1

    avg_scores: Dict[str, Dict[Optional[str], float]] = defaultdict(dict)
    for score_type, per_model in agg.items():
        for model_name, (wsum, wtot) in per_model.items():
            if wtot > 0.0:
                avg_scores[score_type][model_name] = wsum / wtot

    brier_avgs = avg_scores.get("brier", {})
    if not brier_avgs:
        return [], "No Brier scores after aggregation."

    inherited_from: Dict[Optional[str], str] = {}
    if current_members:
        # The softmax is over the members that will actually vote. A retired
        # version keeps no share of it (a share it holds is weight no current
        # member can use), but its record is carried to its successor as a
        # prior that fades as the successor builds its own.
        brier_wtot = {m: wt for m, (_, wt) in agg.get("brier", {}).items()}
        retired = _retired_ids(current_members)
        # Scored models that are neither current nor a known retired version
        # (an ad-hoc override run, a name from before the model registry)
        # keep their place: only a version the registry says was replaced
        # is removed.
        carried: Dict[Optional[str], float] = {
            m: b for m, b in brier_avgs.items()
            if m not in retired and m not in current_members
        }
        for m in current_members:
            own = brier_avgs.get(m)
            own_w = brier_wtot.get(m, 0.0)
            prior = None
            for pred in _predecessors(m):
                if pred in brier_avgs:
                    prior = pred
                    break
            if prior is not None and FAMILY_PRIOR_QUESTIONS > 0:
                k = FAMILY_PRIOR_QUESTIONS
                own_part = (own or 0.0) * own_w if own is not None else 0.0
                carried[m] = (own_part + k * brier_avgs[prior]) / ((own_w if own is not None else 0.0) + k)
                inherited_from[m] = prior
            elif own is not None:
                carried[m] = own
        if not carried:
            return [], (
                "No current ensemble member (or predecessor in its model family) "
                "has Brier samples in this group."
            )
        brier_avgs = carried

    model_names = list(brier_avgs.keys())

    # Adaptive temperature — milder differentiation at low N
    temp = _adaptive_softmax_temp(n_questions)
    LOGGER.info(
        "Softmax temperature for n=%d: %.3f (base=%.2f, high=%.2f)",
        n_questions, temp, TEMP_SOFTMAX_BASE, TEMP_SOFTMAX_HIGH,
    )

    raw_vals: Dict[Optional[str], float] = {m: -brier_avgs[m] for m in model_names}
    max_raw = max(raw_vals.values())

    weights: Dict[Optional[str], float] = {}
    denom = 0.0
    for m, rv in raw_vals.items():
        x = math.exp((rv - max_raw) / temp)
        weights[m] = x
        denom += x

    if denom <= 0.0:
        k = len(model_names)
        return (
            [
                {
                    "model_name": m,
                    "weight": 1.0 / float(k),
                    "avg_brier": brier_avgs[m],
                    "avg_log": avg_scores.get("log", {}).get(m),
                    "avg_crps": avg_scores.get("crps", {}).get(m),
                    "n_samples": counts_samples.get(m, 0),
                    "n_questions": n_questions,
                    "inherited_from": inherited_from.get(m),
                }
                for m in model_names
            ],
            "Weights defaulted to uniform due to numerical instability.",
        )

    for m in model_names:
        weights[m] = weights[m] / denom

    weights_rows: List[Dict] = []
    for m in model_names:
        weights_rows.append(
            {
                "model_name": m,
                "weight": weights[m],
                "avg_brier": brier_avgs[m],
                "avg_log": avg_scores.get("log", {}).get(m),
                "avg_crps": avg_scores.get("crps", {}).get(m),
                "n_samples": counts_samples.get(m, 0),
                "n_questions": n_questions,
                "inherited_from": inherited_from.get(m),
            }
        )

    sorted_models = sorted(model_names, key=lambda mm: brier_avgs[mm])
    best = sorted_models[0]
    worst = sorted_models[-1]

    advice_lines = [
        f"As of {as_of_month}, model '{best}' has the lowest (best) Brier score in this hazard/metric.",
    ]
    if len(sorted_models) > 1:
        advice_lines.append(
            f"Model '{worst}' has the highest (worst) Brier score; its forecasts should be down-weighted."
        )
    advice_lines.append(
        f"Weights computed via time-decayed Brier (half-life {HALF_LIFE_MONTHS:.0f}mo) "
        f"and softmax (adaptive temp={temp:.3f} for n={n_questions})."
    )

    if inherited_from:
        advice_lines.append(
            "Carried forward from a predecessor in the same model family: "
            + ", ".join(f"{m} <- {p}" for m, p in sorted(inherited_from.items()))
            + f" (prior worth {FAMILY_PRIOR_QUESTIONS:g} questions)."
        )

    advice_text = " ".join(advice_lines)
    return weights_rows, advice_text


def compute_calibration_pythia(
    db_url: str,
    as_of: Optional[date] = None,
    holdout_months: int = 0,
) -> None:
    if as_of is None:
        as_of = date.today()
    as_of_month = as_of.strftime("%Y-%m")

    if not duckdb_io.DUCKDB_AVAILABLE:
        raise RuntimeError(duckdb_io.duckdb_unavailable_reason())

    conn = duckdb_io.get_db(db_url or duckdb_io.DEFAULT_DB_URL)
    apply_compute_memory_guard(conn)

    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS calibration_weights (
              as_of_month TEXT,
              hazard_code TEXT,
              metric TEXT,
              model_name TEXT,
              weight DOUBLE,
              n_questions INTEGER,
              n_samples INTEGER,
              avg_brier DOUBLE,
              avg_log DOUBLE,
              avg_crps DOUBLE,
              train_cutoff_month TEXT,
              created_at TIMESTAMP DEFAULT now()
            )
            """
        )
        # Ensure train_cutoff_month column exists on existing tables.
        # Must use _add_column_if_missing to avoid leaving the DuckDB connection
        # in an aborted-transaction state when the column already exists.
        _add_column_if_missing(
            conn, "calibration_weights", "train_cutoff_month", "TEXT"
        )
        _add_column_if_missing(
            conn, "calibration_weights", "inherited_from", "TEXT"
        )
        # calibration_advice schema must match pythia/db/schema.py — 4-column PK
        # including model_name. The previous 3-column PK here would re-trigger
        # the dual-constraint failure documented in CLAUDE.md on a fresh DB.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS calibration_advice (
              as_of_month TEXT,
              hazard_code TEXT,
              metric TEXT,
              model_name TEXT,
              advice TEXT,
              findings_json TEXT,
              advice_version TEXT,
              created_at TIMESTAMP DEFAULT now(),
              PRIMARY KEY (as_of_month, hazard_code, metric, model_name)
            )
            """
        )

        # Ensure is_test column exists on questions (migration for older DBs).
        if _table_exists(conn, "questions"):
            _add_column_if_missing(
                conn, "questions", "is_test", "BOOLEAN DEFAULT FALSE"
            )

        # Early exit if scores table doesn't exist or is empty
        if not _table_exists(conn, "scores"):
            LOGGER.info("compute_calibration_pythia: scores table not found; nothing to do.")
            return

        s_count = _row_count(conn, "scores")
        if s_count == 0:
            LOGGER.info("compute_calibration_pythia: scores table is empty; nothing to do.")
            return

        # Cross-validation: optionally hold out recent months
        if holdout_months > 0:
            cutoff_date = as_of.replace(day=1)
            for _ in range(holdout_months):
                cutoff_date = (cutoff_date - timedelta(days=1)).replace(day=1)
            train_cutoff_month = cutoff_date.strftime("%Y-%m")
            LOGGER.info(
                "Holdout mode: training on data up to %s, holding out %d months.",
                train_cutoff_month, holdout_months,
            )
        else:
            train_cutoff_month = as_of_month

        samples = _load_samples(conn, train_cutoff_month)
        groups = _group_by_hazard_metric(samples)
        current_members = _current_members()
        LOGGER.info("Calibration softmax members: %s", current_members or "all scored models")

        total_weight_rows = 0
        for (hazard_code, metric), group_samples in groups.items():
            LOGGER.info(
                "Computing calibration for hazard=%s metric=%s with %d samples.",
                hazard_code,
                metric,
                len(group_samples),
            )
            weight_rows, advice_text = _compute_weights_for_group(
                as_of_month, group_samples, current_members=current_members
            )
            if not weight_rows:
                LOGGER.info(
                    "Skipping calibration for hazard=%s metric=%s: %s",
                    hazard_code,
                    metric,
                    advice_text,
                )
                continue

            conn.execute(
                """
                DELETE FROM calibration_weights
                WHERE as_of_month = ? AND hazard_code = ? AND metric = ?
                """,
                [as_of_month, hazard_code, metric],
            )
            # Only delete our own '__shared__' row; per-model advice is owned
            # by generate_calibration_advice.py and must not be clobbered here.
            conn.execute(
                """
                DELETE FROM calibration_advice
                WHERE as_of_month = ? AND hazard_code = ? AND metric = ?
                  AND model_name = '__shared__'
                """,
                [as_of_month, hazard_code, metric],
            )

            now = datetime.now(timezone.utc).replace(tzinfo=None)
            conn.executemany(
                """
                INSERT INTO calibration_weights (
                  as_of_month, hazard_code, metric, model_name, weight,
                  n_questions, n_samples, avg_brier, avg_log, avg_crps,
                  train_cutoff_month, created_at, inherited_from
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        as_of_month,
                        hazard_code,
                        metric,
                        row["model_name"],
                        row["weight"],
                        row["n_questions"],
                        row["n_samples"],
                        row["avg_brier"],
                        row["avg_log"],
                        row["avg_crps"],
                        train_cutoff_month,
                        now,
                        row.get("inherited_from"),
                    )
                    for row in weight_rows
                ],
            )
            # model_name='__shared__' marks advice that applies to all models
            # (the per-model-specific advice is written by generate_calibration_advice.py).
            # model_name is part of the calibration_advice PRIMARY KEY.
            conn.execute(
                """
                INSERT INTO calibration_advice (
                  as_of_month, hazard_code, metric, model_name, advice, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [as_of_month, hazard_code, metric, "__shared__", advice_text, now],
            )

            total_weight_rows += len(weight_rows)

        LOGGER.info(
            "compute_calibration_pythia: wrote %d calibration_weights rows for as_of_month=%s.",
            total_weight_rows,
            as_of_month,
        )
    finally:
        duckdb_io.close_db(conn)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Pythia calibration weights/advice from scores.")
    parser.add_argument(
        "--db-url",
        default=None,
        help=(
            "DuckDB URL (default: app.db_url from pythia.config, or duckdb:///"
            "/data/resolver.duckdb)"
        ),
    )
    parser.add_argument(
        "--holdout-months",
        type=int,
        default=0,
        help="Number of most recent months to hold out for evaluation (0 = use all data).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

    db_url = args.db_url or _get_db_url_from_config()
    compute_calibration_pythia(db_url=db_url, holdout_months=args.holdout_months)


if __name__ == "__main__":
    main()
