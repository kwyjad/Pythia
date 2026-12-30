# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""Where each registered experiment stands, every scoring round (Dec 2026).

Reads ``docs/experiments_register.yml`` and the scored database, and writes:

* ``experiment_followup.csv`` (and the same rows under ``experiments_followup``
  in ``monthly_report_inputs.json``): one row per register entry with the
  resolved questions per arm, the difference and its 90% interval (paired
  where the unit is paired, resampling questions), rounds since the first
  run, rounds spent in ``decide``, the round the threshold is projected to be
  met at the current rate, and ``next_action``:

  - ``wait``          threshold not met (with the projection)
  - ``decide_now``    threshold met; ``rule_says`` states what the rule says
  - ``overdue``       in ``decide_now`` two rounds or more, or past ``review_by``
  - ``unregistered``  an arm value or a lane/shadow model nobody registered
  - ``no_data``       registered as running, first run passed, no stamped rows
  - ``not_running``   a prompt lane the newest lane selection left out (the
                      gate's reason in ``note``); raises no issue
  - ``not_run_budget`` its newest run was dropped to keep the monthly cycle
                      inside its budget (pythia/cycle_budget.py); ``note``
                      says "not run, budget" and which cycles
  - ``none``          decided or abandoned

* ``prompt_lanes.csv``: per lane and track, the paired RPS difference (lane
  minus the same model's production forecast), its interval, mean mass on the
  anchor's modal bucket, mean entropy, and the share of traces with no update.

Rounds are calendar months; a question counts toward an arm from the round
after its first resolved month. Never raises out of :func:`emit`.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from scripts.ai_bundle.common import write_csv

REGISTER_PATH = Path(__file__).resolve().parents[2] / "docs" / "experiments_register.yml"
FOLLOWUP_FILE = "experiment_followup.csv"
LANES_FILE = "prompt_lanes.csv"
BLIND_FILE = "blind_lanes.csv"
BLIND_COLUMNS = ["base_model", "comparison", "mean", "lo90", "hi90", "n_pairs", "n_questions", "corr", "n"]
NEXT_ACTIONS = ("wait", "decide_now", "overdue", "unregistered", "no_data", "not_run_budget", "not_running",
                "none")
#: Columns on the forecast tables that mark an experiment arm.
ARM_COLUMNS = ("advice_arm", "rc_shift_arm", "adversarial_arm", "prompt_variant")
#: The default chain; arm comparisons read the primary per question through
#: pythia/primary_aggregate.py (its stamp, else the map in force).
PRIMARY = ("ensemble_mean_v2", "ensemble_bayesmc_v2", "track2_flash")
FOLLOWUP_COLUMNS = [
    "id", "status", "next_action", "rule_says", "metric", "comparison", "arm_a", "arm_b",
    "n_a", "n_b", "diff", "lo90", "hi90", "paired", "first_run", "rounds_since_first_run",
    "rounds_in_decide", "min_n_per_arm", "projected_round", "review_by", "stamped_rows",
    "judged_in", "live_status", "note",
    # The months that moved (Dec 2026, pre-13 December follow-up): the paired
    # comparison on breaks only and on stays only, ACE/FATALITIES pairs.
    "diff_breaks", "lo90_breaks", "hi90_breaks", "n_breaks",
    "diff_stays", "lo90_stays", "hi90_stays", "n_stays", "breaks_disagree",
    # Cycles this experiment lost to the monthly budget (January 2027).
    "cycles_not_run_budget",
]


# ---------------------------------------------------------------------------
# Register
# ---------------------------------------------------------------------------

def load_register(path: Path | str = REGISTER_PATH) -> Dict[str, Any]:
    import yaml

    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    doc.setdefault("experiments", [])
    doc.setdefault("not_experiments", {})
    return doc


def claimed_arm_values(register: Mapping[str, Any]) -> Dict[str, set]:
    """``{column: {values}}`` every entry claims (arms and ignored values)."""
    out: Dict[str, set] = {}
    for e in register.get("experiments") or []:
        arms = e.get("arms") or {}
        col = str(arms.get("column") or "").split(".")[-1]
        m = e.get("measure") or {}
        if m.get("kind") == "lane":
            out.setdefault("prompt_variant", set()).add(str(m.get("variant")))
            continue
        if not col:
            continue
        vals = set(str(v) for v in (arms.get("values") or [])) | set(str(v) for v in (arms.get("ignore") or []))
        out.setdefault(col, set()).update(vals)
    return out


def registered_flags(register: Mapping[str, Any]) -> set:
    flags = {str((e.get("flag") or {}).get("name") or "") for e in register.get("experiments") or []}
    return {f for f in flags if f} | set((register.get("not_experiments") or {}).keys())


def registered_columns(register: Mapping[str, Any]) -> set:
    cols = set()
    for e in register.get("experiments") or []:
        col = str((e.get("arms") or {}).get("column") or "").split(".")[-1]
        if col:
            cols.add(col)
        m = e.get("measure") or {}
        if m.get("kind") == "paired_suffix":
            cols.add("recalibration_mode")
        if m.get("kind") == "lane":
            cols.add("prompt_variant")
    return cols | set((register.get("not_experiments") or {}).keys())


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _ym(d: Any) -> Optional[str]:
    if d is None:
        return None
    s = str(d)
    return s[:7] if len(s) >= 7 else None


def _months_between(a: str, b: str) -> int:
    return (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])


def _add(ym: str, n: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7]) + n
    y += (m - 1) // 12
    m = (m - 1) % 12 + 1
    return f"{y:04d}-{m:02d}"


def _has_table(con, t: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [t]).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def _cols(con, t: str) -> set:
    try:
        return {str(r[1]).lower() for r in con.execute(f"PRAGMA table_info('{t}')").fetchall()}
    except Exception:  # noqa: BLE001
        return set()


def _plain_failure(exc: BaseException, what: str = "query") -> str:
    """A measure's failure in words. An absent table is the usual cause on a
    public release (licensed and pipeline-internal tables are left out of it,
    build_release_db.EXCLUDED_TABLES) or before a writer has run once, and a
    reader should not have to decode a DuckDB CatalogException to learn it."""
    import re

    msg = str(exc)
    m = re.search(r"Table with name ([A-Za-z0-9_\.]+) does not exist", msg)
    if m:
        return (f"table {m.group(1)} is not in this database (left out of the public release, "
                f"or not yet created by its writer)")
    if type(exc).__name__ == "CatalogException":
        return f"the {what} names something this database does not hold: {msg.splitlines()[0][:160]}"
    return f"{what} failed: {type(exc).__name__}: {msg.splitlines()[0][:160] if msg else ''}".rstrip(": ")


def _score_col(metric: str) -> str:
    return "crps" if str(metric or "").lower() in ("rps", "crps") else str(metric or "brier").lower()


def _scored_clause(con) -> str:
    try:
        from pythia.tools.scoring_class import exact_outcome_clause, scored_only_clause

        return scored_only_clause(con, "r") + exact_outcome_clause(con, "r")
    except Exception:  # noqa: BLE001
        return ""


def _ci_paired(by_q: Mapping[str, Sequence[float]]):
    from scripts.ai_bundle.error_attribution import _cluster_mean_ci

    return _cluster_mean_ci(by_q, n_boot=2000)


def _ci_unpaired(a: Mapping[str, Sequence[float]], b: Mapping[str, Sequence[float]]):
    from scripts.ai_bundle.error_attribution import _diff_ci

    return _diff_ci(a, b, n_boot=2000)


# ---------------------------------------------------------------------------
# Measures: {arm: {question_id: [values]}}, first-resolved month per question,
# and stamped forecast rows.
# ---------------------------------------------------------------------------

def _record_clause(con, alias: str) -> str:
    try:
        from pythia.tools.forecast_of_record import record_run_clause

        return record_run_clause(con, alias)
    except Exception:  # noqa: BLE001
        return ""


def _scope_sql(m: Mapping[str, Any]) -> Tuple[str, List[Any]]:
    sql, params = "", []
    if m.get("hazard"):
        sql += " AND upper(q.hazard_code) = ?"
        params.append(str(m["hazard"]).upper())
    if m.get("metric"):
        sql += " AND upper(q.metric) = ?"
        params.append(str(m["metric"]).upper())
    if m.get("score_family") == "spd":
        sql += " AND upper(q.metric) <> 'EVENT_OCCURRENCE'"
    if m.get("track") is not None:
        sql += " AND q.track = ?"
        params.append(int(m["track"]))
    if m.get("window_from"):
        # Live questions only: a reference scored retroactively on every
        # resolved question is compared from the first window it could not
        # have been tuned on (Dec 2026, conflict batch 2).
        sql += " AND CAST(q.window_start_date AS DATE) >= CAST(? AS DATE)"
        params.append(str(m["window_from"])[:7] + "-01")
    return sql, params


def _first_months(con, qids: Sequence[str]) -> Dict[str, str]:
    """The month a question's first resolved horizon was observed, as YYYY-MM."""
    if not qids:
        return {}
    ph = ",".join("?" for _ in qids)
    rows = con.execute(
        f"SELECT q.question_id, CAST(q.window_start_date AS VARCHAR), MIN(r.horizon_m) "
        f"FROM questions q JOIN resolutions r ON r.question_id = q.question_id "
        f"WHERE q.question_id IN ({ph}) GROUP BY 1, 2",
        list(qids),
    ).fetchall()
    out = {}
    for qid, ws, h in rows:
        y = _ym(ws)
        if y and h:
            out[str(qid)] = _add(y, int(h) - 1)
    return out


def measure_arm_column(con, m: Mapping[str, Any]) -> Dict[str, Any]:
    col = str(m["column"])
    # The arm is read off forecasts_ensemble where that table carries it,
    # else off the member rows (rc_shift_arm is stamped on forecasts_raw only).
    arm_table = next((t for t in ("forecasts_ensemble", "forecasts_raw") if col in _cols(con, t)), None)
    if arm_table is None:
        return {"by_arm": {}, "stamped": 0, "paired": False, "reason": f"no forecast table carries {col}"}
    scope, params = _scope_sql(m)
    sc = _score_col(m.get("score_type") or "crps")
    rec = _record_clause(con, "s")
    from pythia import primary_aggregate as _pa

    cands = _pa.all_candidates()
    rows = con.execute(
        f"""
        WITH arm AS (
            SELECT run_id, question_id, MAX({col}) AS arm FROM {arm_table}
            WHERE {col} IS NOT NULL GROUP BY 1, 2
        )
        SELECT s.question_id, s.model_name, arm.arm, s.value, s.run_id,
               upper(q.hazard_code), upper(q.metric), q.track
        FROM scores s
        JOIN questions q ON q.question_id = s.question_id
        JOIN resolutions r ON r.question_id = s.question_id AND r.horizon_m = s.horizon_m
        JOIN arm ON arm.run_id = s.run_id AND arm.question_id = s.question_id
        WHERE s.score_type = ? AND s.model_name IN ({",".join("?" for _ in cands)})
          AND NOT COALESCE(q.is_test, FALSE){scope}{rec}{_scored_clause(con)}
        """,
        [sc, *cands, *params],
    ).fetchall()
    # One aggregate per question: its stamped primary, else the map's
    # (pythia/primary_aggregate.py).
    per_q: Dict[str, Dict[str, Tuple[str, List[float]]]] = {}
    ident: Dict[str, Tuple[Any, Any, Any, Any]] = {}
    for qid, model, arm, v, run, hz, met, tr in rows:
        per_q.setdefault(str(qid), {}).setdefault(str(model), (str(arm), []))[1].append(float(v))
        ident[str(qid)] = (run, hz, met, tr)
    stamps = _pa.load_stamps(con)
    by_arm: Dict[str, Dict[str, List[float]]] = {}
    for qid, per_model in per_q.items():
        run, hz, met, tr = ident[qid]
        name = _pa.primary_for(stamps, run, qid, hz, met, tr, per_model)
        if name:
            arm, vals = per_model[name]
            by_arm.setdefault(arm, {})[qid] = vals
    stamped = con.execute(
        f"SELECT COUNT(*) FROM {arm_table} WHERE {col} IN (?, ?)", [m["a"], m["b"]]
    ).fetchone()[0]
    return {"by_arm": by_arm, "stamped": int(stamped or 0), "paired": False}


def _diffs_by_q(rows) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {}
    for r in rows:
        qid, a, b = r[0], r[2], r[3]
        out.setdefault(str(qid), []).append(float(a) - float(b))
    return out


class _BreakClassifier:
    """``break`` / ``stay`` / None per (question, horizon, run), for
    ACE/FATALITIES questions (``pythia.tools.conflict_breaks``). The forecast
    date is the run's own ``forecasts_ensemble.created_at``; a reference row
    (no run) takes its question's forecast of record."""

    def __init__(self, con):
        self.con = con
        self._q: Optional[Dict[str, Tuple[str, str]]] = None
        self._dates: Dict[Tuple[str, str], Any] = {}
        self._record: Dict[str, str] = {}
        self._out: Dict[Tuple[str, int], Optional[int]] = {}
        self._level_cache: Dict[Tuple, Optional[int]] = {}

    def _load(self) -> None:
        self._q = {}
        try:
            for qid, iso3, ws in self.con.execute(
                "SELECT question_id, upper(iso3), CAST(window_start_date AS VARCHAR) FROM questions "
                "WHERE upper(hazard_code) = 'ACE' AND upper(metric) = 'FATALITIES'"
            ).fetchall():
                self._q[str(qid)] = (str(iso3), str(ws)[:7])
            for run, qid, ts in self.con.execute(
                "SELECT run_id, question_id, MIN(created_at) FROM forecasts_ensemble "
                "WHERE NOT COALESCE(is_test, FALSE) GROUP BY 1, 2"
            ).fetchall():
                if str(qid) in self._q and ts is not None:
                    self._dates[(str(run), str(qid))] = ts
                    if str(run) > self._record.get(str(qid), ""):
                        self._record[str(qid)] = str(run)
            from pythia.tools.base_rate_spd import _bucket_index_for_value

            for qid, h, v in self.con.execute(
                "SELECT question_id, horizon_m, value FROM resolutions WHERE value IS NOT NULL"
            ).fetchall():
                if str(qid) in self._q:
                    self._out[(str(qid), int(h))] = _bucket_index_for_value(float(v), "FATALITIES")
        except Exception:  # noqa: BLE001
            pass

    def __call__(self, qid: Any, h: Any, run: Any) -> Optional[str]:
        from pythia.tools import conflict_breaks as cb

        if self._q is None:
            self._load()
        qid = str(qid)
        if qid not in (self._q or {}) or h is None:
            return None
        run = str(run) if run else self._record.get(qid)
        when = self._dates.get((str(run), qid)) if run else None
        if when is None:
            return None
        iso3, window = self._q[qid]
        lb = cb.level_bucket(self.con, iso3, window, when, self._level_cache)
        return cb.classify(lb, self._out.get((qid, int(h))))


def _tagged(rows, classify) -> Dict[str, List[Tuple[float, Optional[str]]]]:
    out: Dict[str, List[Tuple[float, Optional[str]]]] = {}
    for r in rows:
        if len(r) < 6:
            continue
        qid, a, b, h, run = r[0], r[2], r[3], r[4], r[5]
        out.setdefault(str(qid), []).append((float(a) - float(b), classify(qid, h, run)))
    return out


def _pair_run_clause(con, m: Mapping[str, Any]) -> str:
    """How ``sa`` (model a) and ``sb`` (model b) rows pair on run.

    * Both carry a run id: the same run.
    * One is run-less (every ``__ext_*`` reference is scored with ``run_id``
      NULL): it pairs with the other model's forecast of record
      (pythia/tools/forecast_of_record.py), so each question counts once and a
      reference scored retroactively still meets a model that has run ids.
      Before Dec 2026 the join compared ``COALESCE(run_id, '')`` and paired
      nothing in that case (sibyl_conflict_vs_reference read 0/0).
    * Both run-less: they pair.
    * ``b_any_run``: no run condition (a model from any run of the question).
    """
    if m.get("b_any_run"):
        return ""
    try:
        from pythia.tools.forecast_of_record import record_run_subquery

        rec = record_run_subquery(con, "sa.question_id")
    except Exception:  # noqa: BLE001
        rec = None
    if not rec or "run_id" not in _cols(con, "forecasts_ensemble"):
        return "AND COALESCE(sa.run_id, '') = COALESCE(sb.run_id, '')"
    return (
        "AND (sa.run_id = sb.run_id"
        " OR (COALESCE(sa.run_id, '') = '' AND COALESCE(sb.run_id, '') = '')"
        f" OR (COALESCE(sb.run_id, '') = '' AND sa.run_id = {rec})"
        f" OR (COALESCE(sa.run_id, '') = '' AND sb.run_id = {rec}))"
    )


def measure_paired_models(con, m: Mapping[str, Any]) -> Dict[str, Any]:
    scope, sparams = _scope_sql(m)
    sc = _score_col(m.get("score_type") or "crps")
    rows = con.execute(
        f"""
        SELECT sa.question_id, sa.model_name, sa.value, sb.value, sa.horizon_m,
               COALESCE(NULLIF(sa.run_id, ''), sb.run_id)
        FROM scores sa
        JOIN scores sb ON sb.question_id = sa.question_id AND sb.horizon_m = sa.horizon_m
             AND sb.score_type = sa.score_type
             {_pair_run_clause(con, m)}
             AND sb.model_name = ?
        JOIN questions q ON q.question_id = sa.question_id
        JOIN resolutions r ON r.question_id = sa.question_id AND r.horizon_m = sa.horizon_m
        WHERE sa.score_type = ? AND sa.model_name = ?
          AND NOT COALESCE(q.is_test, FALSE){scope}{_scored_clause(con)}
        """,
        [m["b"], sc, m["a"], *sparams],
    ).fetchall()
    by_q = _diffs_by_q(rows)
    stamped = con.execute(
        "SELECT COUNT(*) FROM forecasts_raw WHERE model_name = ?", [m["a"]]
    ).fetchone()[0] if _has_table(con, "forecasts_raw") else 0
    if not stamped and _has_table(con, "scores"):
        stamped = con.execute("SELECT COUNT(*) FROM scores WHERE model_name = ?", [m["a"]]).fetchone()[0]
    return {"by_arm": {m["a"]: by_q, m["b"]: by_q}, "paired_diffs": by_q, "rows": rows,
            "stamped": int(stamped or 0), "paired": True}


def measure_paired_suffix(con, m: Mapping[str, Any]) -> Dict[str, Any]:
    """Corrected minus uncorrected, member by member, from both modes of
    family recalibration:

    * applied groups: ``<m>`` (corrected) minus ``<m><suffix_b>`` (``__raw``);
    * shadowed groups: ``<m><shadow_suffix>`` (``__recal``, corrected) minus
      ``<m>`` (uncorrected).

    Until Dec 2026 only the first pairing was read, and every applied group
    so far is DR Phase 3+, which no forecast's window had resolved, while the
    shadowed ACE groups of the 13 October run had 16 resolved questions: the
    entry read 0/0 beside 16,542 stamped rows. The scorer scores ``__raw`` and
    ``__recal`` rows like any other (compute_scores reads every model in
    forecasts_raw); nothing published changes."""
    scope, sparams = _scope_sql(m)
    sc = _score_col(m.get("score_type") or "crps")
    sb = str(m.get("suffix_b") or "__raw")
    shadow = m.get("shadow_suffix")
    shadow = str(shadow) if shadow else ""

    def _pairs(corrected_expr: str, uncorrected_expr: str, like: str) -> list:
        return con.execute(
            f"""
            SELECT sa.question_id, sa.model_name, sa.value, sb.value, sa.horizon_m, sa.run_id
            FROM scores sa
            JOIN scores sb ON sb.question_id = sa.question_id AND sb.horizon_m = sa.horizon_m
                 AND sb.score_type = sa.score_type
                 AND COALESCE(sa.run_id, '') = COALESCE(sb.run_id, '')
                 AND {uncorrected_expr}
            JOIN questions q ON q.question_id = sa.question_id
            JOIN resolutions r ON r.question_id = sa.question_id AND r.horizon_m = sa.horizon_m
            WHERE sa.score_type = ? AND {corrected_expr}
              AND NOT COALESCE(q.is_test, FALSE){scope}{_scored_clause(con)}
            """,
            [sc, like, *sparams],
        ).fetchall()

    def _like(suffix: str) -> str:
        return "%" + suffix.replace("_", "\\_")

    # Applied: sb = sa || '__raw' (the corrected row sa has no suffix).
    rows = con.execute(
        f"""
        SELECT sa.question_id, sa.model_name, sa.value, sb.value, sa.horizon_m, sa.run_id
        FROM scores sa
        JOIN scores sb ON sb.question_id = sa.question_id AND sb.horizon_m = sa.horizon_m
             AND sb.score_type = sa.score_type
             AND COALESCE(sa.run_id, '') = COALESCE(sb.run_id, '')
             AND sb.model_name = sa.model_name || ?
        JOIN questions q ON q.question_id = sa.question_id
        JOIN resolutions r ON r.question_id = sa.question_id AND r.horizon_m = sa.horizon_m
        WHERE sa.score_type = ?
          AND NOT COALESCE(q.is_test, FALSE){scope}{_scored_clause(con)}
        """,
        [sb, sc, *sparams],
    ).fetchall()
    n_applied = len(rows)
    n_shadow = 0
    if shadow:
        # Shadowed: sa = '<m>__recal', sb = '<m>' (exact suffix, so
        # '__recal_rel' copies are not read).
        srows = _pairs(
            "sa.model_name LIKE ? ESCAPE '\\'",
            f"sa.model_name = sb.model_name || '{shadow}'",
            _like(shadow),
        )
        n_shadow = len(srows)
        rows = list(rows) + list(srows)
    by_q = _diffs_by_q(rows)
    stamped = 0
    if _has_table(con, "forecasts_raw"):
        for suf in [sb] + ([shadow] if shadow else []):
            stamped += con.execute(
                "SELECT COUNT(*) FROM forecasts_raw WHERE model_name LIKE ? ESCAPE '\\'", [_like(suf)],
            ).fetchone()[0] or 0
    return {"by_arm": {"corrected": by_q, "uncorrected": by_q}, "paired_diffs": by_q, "rows": rows,
            "stamped": int(stamped or 0), "paired": True,
            "pairs_by_mode": {"applied": n_applied, "shadowed": n_shadow}}


def _lane_like(variant: str) -> str:
    return "%" + ("__lane_" + variant).replace("_", "\\_")


def _provider_of(name: str) -> str:
    n = name.lower()
    if "claude" in n:
        return "anthropic"
    if "gemini" in n or "flash" in n:
        return "google"
    if "gpt" in n:
        return "openai"
    return ""


def measure_lane(con, m: Mapping[str, Any]) -> Dict[str, Any]:
    """Lane minus the same model's production forecast, or, with
    ``vs_variant``, minus the same model's ``vs_variant`` lane (batch 3
    variants are read against ace_v2b, ace_short_low against ace_short; where
    production itself sent ace_v2b, that is the member's own forecast:
    ``conflict_prompt.v2b_reference_sql``), or,
    with ``vs_model``, minus that model on the same (question, horizon): a
    run-less reference (``__ext_ref_pool_v2``) pairs with the question's
    forecast of record, as in ``paired_models`` (Dec 2026: ace_dated on Opus,
    Track 1, judged against the published anchor).

    ``production_prompt`` names the prompt production must have been sent for a
    lane-minus-production pair to count: ``ace_v2b`` for ace_legacy, ``legacy``
    (the default) for every lane first compared with the old prompt. A pooled
    mean over both would compare a lane with two different things.
    ``production_minus_lane`` turns the difference round, so that a negative
    figure favours what production sends."""
    from pythia.conflict_prompt import v2b_production_sql, v2b_reference_sql

    scope, sparams = _scope_sql(m)
    sc = _score_col(m.get("score_type") or "crps")
    variant = str(m["variant"])
    marker = "__lane_" + variant
    sb_table = "scores"
    if m.get("vs_variant") == "ace_v2b":
        sb_table = v2b_reference_sql(con)
        pair_sql = ("AND COALESCE(sa.run_id, '') = COALESCE(sb.run_id, '') "
                    "AND sb.base_model = replace(sa.model_name, ?, '')")
        pair_params: List[Any] = [marker]
    elif m.get("vs_model"):
        pair_sql = f"{_pair_run_clause(con, m)} AND sb.model_name = ?"
        pair_params = [str(m["vs_model"])]
    else:
        base_marker = ("__lane_" + str(m["vs_variant"])) if m.get("vs_variant") else ""
        pair_sql = ("AND COALESCE(sa.run_id, '') = COALESCE(sb.run_id, '') "
                    "AND sb.model_name = replace(sa.model_name, ?, ?)")
        pair_params = [marker, base_marker]
        if not base_marker:
            want_new = str(m.get("production_prompt") or "legacy") == "ace_v2b"
            pair_sql += (f" AND {'' if want_new else 'NOT '}EXISTS (SELECT 1 FROM {v2b_production_sql(con)} pr "
                         "WHERE pr.run_id = sb.run_id AND pr.question_id = sb.question_id "
                         "AND pr.base_model = sb.model_name)")
            if want_new:
                # The lane is never recalibrated, so production is read before it.
                sb_table = ("(SELECT run_id, question_id, horizon_m, score_type, base_model AS model_name, value "
                            f"FROM {v2b_reference_sql(con)})")
    rows = con.execute(
        f"""
        SELECT sa.question_id, sa.model_name, sa.value, sb.value, sa.horizon_m, sa.run_id
        FROM scores sa
        JOIN {sb_table} sb ON sb.question_id = sa.question_id AND sb.horizon_m = sa.horizon_m
             AND sb.score_type = sa.score_type
             {pair_sql}
        JOIN questions q ON q.question_id = sa.question_id
        JOIN resolutions r ON r.question_id = sa.question_id AND r.horizon_m = sa.horizon_m
        WHERE sa.score_type = ? AND sa.model_name LIKE ? ESCAPE '\\'
          AND NOT COALESCE(q.is_test, FALSE){scope}{_scored_clause(con)}
        """,
        [*pair_params, sc, _lane_like(variant), *sparams],
    ).fetchall()
    prov = str(m.get("provider") or "")
    rows = [r for r in rows if not prov or _provider_of(str(r[1]).replace(marker, "")) == prov]
    if m.get("production_minus_lane"):
        rows = [(r[0], r[1], r[3], r[2], *r[4:]) for r in rows]
    by_q = _diffs_by_q(rows)
    stamped = 0
    if _has_table(con, "forecasts_raw"):
        names = [r[0] for r in con.execute(
            "SELECT DISTINCT model_name FROM forecasts_raw WHERE model_name LIKE ? ESCAPE '\\'",
            [_lane_like(variant)]).fetchall()]
        names = [n for n in names if not prov or _provider_of(str(n).replace(marker, "")) == prov]
        if names:
            stamped = con.execute(
                f"SELECT COUNT(*) FROM forecasts_raw WHERE model_name IN ({','.join('?' for _ in names)})",
                names,
            ).fetchone()[0]
    other = str(m.get("vs_model") or m.get("vs_variant") or "production")
    return {"by_arm": {"lane": by_q, other: by_q}, "paired_diffs": by_q, "rows": rows,
            "stamped": int(stamped or 0), "paired": True}


def measure_count_sql(con, m: Mapping[str, Any]) -> Dict[str, Any]:
    try:
        rows = con.execute(str(m["sql"])).fetchall()
    except Exception as exc:  # noqa: BLE001
        return {"by_arm": {}, "stamped": 0, "paired": False, "counts_only": True,
                "reason": _plain_failure(exc, "count query"), "table_absent": _is_absent(exc)}
    counts = {str(a): int(n or 0) for a, n in rows}
    return {"by_arm": {}, "counts": counts, "stamped": sum(counts.values()), "paired": False,
            "counts_only": True}


def measure_paired_sql(con, m: Mapping[str, Any]) -> Dict[str, Any]:
    """A paired comparison whose rows come from SQL returning ``(unit, a_score,
    b_score)``, lower better (Dec 2026, the escalation layer: binary Brier of
    the screen, the pool and the judges on ``escalation_outcomes``). Units are
    resampled whole.

    ``stamped`` is the entry's ``stamped_sql`` (the treatment's own rows,
    resolved or not) where it gives one: the pairs exist only once outcomes
    resolve, so counting them read an empty join as "no data" while the
    treatment had run (escalation_screen: 198 screen rows, 0 outcomes)."""
    stamped: Optional[int] = None
    stamped_reason: Optional[str] = None
    if m.get("stamped_sql"):
        try:
            stamped = int(con.execute(str(m["stamped_sql"])).fetchone()[0] or 0)
        except Exception as exc:  # noqa: BLE001
            stamped_reason = _plain_failure(exc, "stamped query")
    try:
        rows = con.execute(str(m["sql"])).fetchall()
    except Exception as exc:  # noqa: BLE001
        out = {"by_arm": {}, "stamped": stamped or 0, "paired": True,
               "reason": _plain_failure(exc, "paired query"), "table_absent": _is_absent(exc)}
        return out
    by_q: Dict[str, List[float]] = {}
    for unit, a_s, b_s in rows:
        if a_s is None or b_s is None:
            continue
        by_q.setdefault(str(unit), []).append(float(a_s) - float(b_s))
    out = {"by_arm": {m["a"]: by_q, m["b"]: by_q}, "paired_diffs": by_q,
           "stamped": stamped if stamped is not None else len(rows), "paired": True,
           "stamped_from_sql": stamped is not None}
    if stamped_reason:
        out["reason"] = stamped_reason
    return out


def measure_episodes(con, m: Mapping[str, Any], cache: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Escalation signals (Dec 2026): how many distinct onset and major
    escalation episodes (pythia/tools/escalation_events.py) the test period
    holds within the months the signal covers. A signal is judged only once
    both events reach ``min_n_per_arm``; the row compares the SMALLER count
    with it. Counting the feature's own rows (the old count_sql) read
    "decide_now" on tens of thousands of rows while the test period held 4
    onsets and 9 major escalations.

    Measure keys: ``coverage_sql`` returning ``(iso3, ym)`` rows (or ``ym``
    alone, for every country) the feature has a reading for; ``split`` (a
    name in escalation_signals.SPLITS) or ``test_start`` (YYYY-MM; default
    escalation_events.TEST_START). An episode counts when its first event
    month is in the test period and at least one forecast row that sees it
    has its level month (the month before the forecast) covered."""
    from pythia.tools import escalation_events as ee

    test_start = str(m.get("test_start") or "")[:7]
    if m.get("split"):
        from pythia.tools.escalation_signals import SPLITS

        if str(m["split"]) not in SPLITS:
            return {"by_arm": {}, "stamped": 0, "paired": False, "counts_only": True,
                    "reason": f"unknown split {m['split']!r}"}
        test_start = SPLITS[str(m["split"])][4]
    test_start = test_start or ee.TEST_START
    cache = cache if cache is not None else {}
    try:
        if "rows" not in cache:
            cache["rows"] = ee.build_rows(series=ee.load_series(con))
        rows = cache["rows"]
    except Exception as exc:  # noqa: BLE001
        return {"by_arm": {}, "stamped": 0, "paired": False, "counts_only": True,
                "reason": _plain_failure(exc, "episode count"), "table_absent": _is_absent(exc)}
    covered: Optional[set] = None
    all_countries: Optional[set] = None
    if m.get("coverage_sql"):
        try:
            cov = con.execute(str(m["coverage_sql"])).fetchall()
        except Exception as exc:  # noqa: BLE001
            return {"by_arm": {}, "stamped": 0, "paired": False, "counts_only": True,
                    "reason": _plain_failure(exc, "coverage query"), "table_absent": _is_absent(exc)}
        covered, all_countries = set(), set()
        for r in cov:
            if len(r) >= 2 and r[0] is not None and r[1] is not None:
                covered.add((str(r[0]).upper(), str(r[1])[:7]))
            elif r and r[0] is not None:
                all_countries.add(str(r[0])[:7])

    def _is_covered(row: Any) -> bool:
        if covered is None:
            return True
        level = ee.ym_add(row.month, -1)
        return (row.iso3, level) in covered or level in all_countries

    counts: Dict[str, int] = {}
    for kind in (ee.ONSET, ee.ESCALATION):
        n = 0
        for ep, seen_by in ee.episodes(rows, kind).items():
            if ep[2] >= test_start and any(_is_covered(r) for r in seen_by):
                n += 1
        counts[kind] = n
    stamped = (len(covered) + len(all_countries)) if covered is not None else len(rows)
    return {"by_arm": {}, "counts": counts, "stamped": stamped, "paired": False,
            "counts_only": True, "test_start": test_start}


def _is_absent(exc: BaseException) -> bool:
    return "does not exist" in str(exc) and type(exc).__name__ == "CatalogException"


MEASURES = {
    "arm_column": measure_arm_column,
    "paired_models": measure_paired_models,
    "paired_suffix": measure_paired_suffix,
    "lane": measure_lane,
    "count_sql": measure_count_sql,
    "paired_sql": measure_paired_sql,
    "episodes": measure_episodes,
}


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def _pending_rounds(con, m: Mapping[str, Any], arm_values: Sequence[str]) -> Dict[str, List[str]]:
    """Questions carrying each arm (or model) with no resolution yet, as the
    round their first horizon resolves (window start + 1 month)."""
    kind = m.get("kind")
    scope, params = _scope_sql(m)
    out: Dict[str, List[str]] = {}
    try:
        if kind == "arm_column":
            col = str(m["column"])
            table = next((t for t in ("forecasts_ensemble", "forecasts_raw") if col in _cols(con, t)), None)
            if not table:
                return {}
            for arm in arm_values:
                rows = con.execute(
                    f"SELECT DISTINCT q.question_id, CAST(q.window_start_date AS VARCHAR) "
                    f"FROM {table} f JOIN questions q ON q.question_id = f.question_id "
                    f"WHERE f.{col} = ? AND NOT COALESCE(q.is_test, FALSE){scope} "
                    f"AND NOT EXISTS (SELECT 1 FROM resolutions r WHERE r.question_id = q.question_id)",
                    [arm, *params],
                ).fetchall()
                out[arm] = [_add(_ym(w), 1) for _q, w in rows if _ym(w)]
        elif kind in ("paired_models", "lane", "paired_suffix"):
            if kind == "paired_models" and str(m["a"]).startswith("__ext_"):
                # A reference is scored at resolution and has no forecast
                # row: every forecast question in scope will be scored.
                where, wp = "f.model_name IS NOT NULL", []
            elif kind == "paired_models":
                where, wp = "f.model_name = ?", [m["a"]]
            elif kind == "lane":
                where, wp = "f.model_name LIKE ? ESCAPE '\\'", [_lane_like(str(m["variant"]))]
            else:
                sufs = [str(m.get("suffix_b") or "__raw")] + ([str(m["shadow_suffix"])] if m.get("shadow_suffix") else [])
                where = "(" + " OR ".join("f.model_name LIKE ? ESCAPE '\\'" for _ in sufs) + ")"
                wp = ["%" + x.replace("_", "\\_") for x in sufs]
            rows = con.execute(
                f"SELECT DISTINCT q.question_id, CAST(q.window_start_date AS VARCHAR), f.model_name "
                f"FROM forecasts_raw f JOIN questions q ON q.question_id = f.question_id "
                f"WHERE {where} AND NOT COALESCE(q.is_test, FALSE){scope} "
                f"AND NOT EXISTS (SELECT 1 FROM resolutions r WHERE r.question_id = q.question_id)",
                [*wp, *params],
            ).fetchall()
            prov = str(m.get("provider") or "")
            if kind == "lane" and prov:
                marker = "__lane_" + str(m["variant"])
                rows = [r for r in rows if _provider_of(str(r[2]).replace(marker, "")) == prov]
            out["paired"] = sorted({_add(_ym(w), 1) for _q, w, _n in rows if _ym(w)})
    except Exception:  # noqa: BLE001
        return {}
    return out


def _scope_rate(con, entry: Mapping[str, Any]) -> Optional[float]:
    """Questions per arm a monthly run adds: the scoped questions of the
    latest production run, times the smaller arm's share. An estimate."""
    m = entry.get("measure") or {}
    if m.get("kind") == "count_sql" or not _has_table(con, "forecasts_ensemble"):
        return None
    mm = dict(m)
    # The rate is how many questions a run adds now; a live-only window
    # (window_from) bounds which questions count, not how fast they arrive.
    mm.pop("window_from", None)
    scope_doc = entry.get("scope") or {}
    for key in ("hazard", "metric"):
        v = scope_doc.get(key)
        if v and str(v).isupper() and " " not in str(v) and key not in mm:
            mm[key] = v
    if mm.get("track") is None and str(scope_doc.get("track")) in ("1", "2"):
        mm["track"] = int(scope_doc["track"])
    if m.get("kind") == "lane" and str(m.get("provider")) == "anthropic":
        mm["track"] = 1
    scope, params = _scope_sql(mm)
    try:
        latest = con.execute(
            "SELECT MAX(run_id) FROM forecasts_ensemble WHERE NOT COALESCE(is_test, FALSE)"
        ).fetchone()[0]
        if not latest:
            return None
        n = con.execute(
            f"SELECT COUNT(DISTINCT q.question_id) FROM forecasts_ensemble f "
            f"JOIN questions q ON q.question_id = f.question_id WHERE f.run_id = ?{scope}",
            [latest, *params],
        ).fetchone()[0]
    except Exception:  # noqa: BLE001
        return None
    share = 1.0
    if m.get("kind") == "arm_column":
        try:
            sh = float((entry.get("flag") or {}).get("production"))
            share = min(sh, 1.0 - sh) if 0 < sh < 1 else 1.0
        except (TypeError, ValueError):
            share = 0.5
    return float(n or 0) * share


def project_round(*, n_now: Mapping[str, int], pending: Mapping[str, List[str]], rate: Optional[float],
                  round_ym: str, today: date, first_run: Optional[str], min_n: int,
                  horizon_rounds: int = 48) -> Optional[str]:
    """The first round at which the smallest arm reaches ``min_n``: resolved
    questions now, plus stamped questions as their first horizon resolves,
    plus ``rate`` new questions an arm a month from the first run not yet
    made (a run on the 13th of month M first resolves at round M+2)."""
    if min_n <= 0:
        return None
    next_run = round_ym if today.day < 13 else _add(round_ym, 1)
    fr = _ym(first_run)
    if fr and _months_between(next_run, fr) > 0:
        next_run = fr
    start_new = _add(next_run, 2)
    arms = list(n_now.keys()) or list(pending.keys()) or ["paired"]
    for k in range(0, horizon_rounds + 1):
        r = _add(round_ym, k)
        counts = []
        for arm in arms:
            c = int(n_now.get(arm, 0)) + sum(1 for x in pending.get(arm, pending.get("paired", [])) if x <= r)
            counts.append(c)
        extra = 0.0
        if rate and _months_between(start_new, r) >= 0:
            extra = rate * (_months_between(start_new, r) + 1)
        if min(counts) + extra >= min_n:
            return r
    return None


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

def _arm_labels(entry: Mapping[str, Any], res: Mapping[str, Any]) -> Tuple[str, str]:
    m = entry.get("measure") or {}
    if m.get("kind") in ("arm_column", "paired_models", "paired_sql"):
        return str(m.get("a")), str(m.get("b"))
    if m.get("kind") == "paired_suffix":
        return "corrected", "uncorrected"
    if m.get("kind") == "lane":
        return "lane", str(m.get("vs_model") or m.get("vs_variant") or "production")
    if m.get("kind") == "episodes":
        return "onset", "escalation"
    keys = sorted((res.get("counts") or {}).keys())
    return (keys[0] if keys else "a"), (keys[1] if len(keys) > 1 else "")


def _crossing_round(first_by_q: Mapping[str, str], qids_a: Sequence[str], qids_b: Sequence[str],
                    threshold: int, paired: bool) -> Optional[str]:
    """The first round at which both arms held ``threshold`` resolved questions."""
    if threshold <= 0:
        return None
    rounds_a = sorted(_add(first_by_q[q], 1) for q in qids_a if q in first_by_q)
    rounds_b = rounds_a if paired else sorted(_add(first_by_q[q], 1) for q in qids_b if q in first_by_q)
    if len(rounds_a) < threshold or len(rounds_b) < threshold:
        return None
    return max(rounds_a[threshold - 1], rounds_b[threshold - 1])


def _break_columns(rows, classify) -> Dict[str, Any]:
    """The breaks-only and stays-only paired comparison, and whether it points
    the other way from all months. Empty where no pair is classifiable."""
    from pythia.tools import conflict_breaks as cb

    tagged = _tagged(rows or [], classify)
    if not any(cls for v in tagged.values() for _d, cls in v):
        return {}
    split = cb.split_paired(tagged, ci=_ci_paired)
    bk, st = split[cb.BREAK], split[cb.STAY]
    return {
        "diff_breaks": bk["mean"], "lo90_breaks": bk["lo90"], "hi90_breaks": bk["hi90"],
        "n_breaks": bk["n_pairs"],
        "diff_stays": st["mean"], "lo90_stays": st["lo90"], "hi90_stays": st["hi90"],
        "n_stays": st["n_pairs"],
        "breaks_disagree": cb.opposite_directions(split),
    }


def _entry_tracks(entry: Mapping[str, Any]) -> List[str]:
    """The tracks an entry covers: ``measure.track``, else ``scope.track``
    (``both`` or unset: 1 and 2)."""
    m = entry.get("measure") or {}
    t = m.get("track")
    if t is None:
        t = (entry.get("scope") or {}).get("track")
    if str(t) in ("1", "2"):
        return [str(t)]
    return ["1", "2"]


def lane_not_running_reason(con, entry: Mapping[str, Any]) -> Optional[str]:
    """Why a lane entry's (variant, model, track) does not run, from the newest
    production lane selection; None when it runs on one of its tracks, or when
    no selection carries a per-track decision (nothing to say it was left out)."""
    m = entry.get("measure") or {}
    sel = _latest_selection(con)
    if not sel:
        return None
    variant, prov = str(m.get("variant")), str(m.get("provider") or "")
    d = (sel.get("decisions") or {}).get(variant)
    live = (sel.get("live_on_track") or {}).get(variant)
    if live is None and isinstance(d, dict):
        live = d.get("live_on_track")
    if not isinstance(live, dict):
        return None
    tracks = _entry_tracks(entry)
    for t in tracks:
        on = live.get(t) or []
        if (prov and prov in on) or (not prov and on):
            return None
    reasons: List[str] = []
    d = d if isinstance(d, dict) else {}
    for t in tracks:
        slots = [x for x in d.get("slots") or [] if str(x.get("track")) == t
                 and (not prov or x.get("provider") == prov) and x.get("reason")]
        if slots:
            reasons.append(f"track {t}: " + "; ".join(str(x["reason"]) for x in slots))
            continue
        g = (d.get("gate") or {}).get(t)
        if isinstance(g, dict) and g.get("reason"):
            reasons.append(f"track {t}: gate {g.get('status')}: {g.get('reason')}")
        else:
            reasons.append(f"track {t}: not chosen")
    return f"not running in run {sel.get('run_id')}: " + " | ".join(reasons)


def _alert_months(con, rows) -> int:
    """Distinct (question, horizon) pairs whose outcome was an alert."""
    keys = {(str(r[0]), int(r[4])) for r in rows if len(r) > 4 and r[4] is not None}
    if not keys:
        return 0
    hits = con.execute("SELECT question_id, horizon_m FROM resolutions WHERE value >= 1").fetchall()
    return len(keys & {(str(q), int(h)) for q, h in hits})


def evaluate_entry(con, entry: Mapping[str, Any], *, today: date,
                   classify: Optional[Any] = None,
                   cache: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    eid = entry.get("id")
    status = str(entry.get("status") or "running")
    rule = entry.get("stopping_rule") or {}
    min_n = int(rule.get("min_n_per_arm") or 0)
    early = rule.get("early") or None
    review_by = rule.get("review_by")
    first = (entry.get("first_run") or {}).get("date")
    round_ym = today.strftime("%Y-%m")
    m = entry.get("measure") or {}
    row: Dict[str, Any] = {k: None for k in FOLLOWUP_COLUMNS}
    row.update({
        "id": eid, "status": status, "metric": entry.get("metric"),
        "comparison": entry.get("comparison"), "first_run": first,
        "min_n_per_arm": min_n, "review_by": review_by,
        "judged_in": m.get("judged_in"),
    })
    if m.get("kind") == "lane":
        row["live_status"] = lane_live_status(con, str(m.get("variant")), str(m.get("provider") or ""))
    if status in ("decided", "abandoned"):
        row["next_action"] = "none"
        row["note"] = (entry.get("decision") or {}).get("outcome")
        return row
    fn = MEASURES.get(str(m.get("kind")))
    res: Dict[str, Any] = {"by_arm": {}, "stamped": 0, "paired": False}
    if fn is not None:
        try:
            res = fn(con, m, cache=cache) if fn is measure_episodes else fn(con, m)
        except Exception as exc:  # noqa: BLE001
            res = {"by_arm": {}, "stamped": 0, "paired": False,
                   "reason": _plain_failure(exc, "measure"), "table_absent": _is_absent(exc)}
    if m.get("stamped_sql") and not res.get("stamped_from_sql"):
        # Forecast rows carrying the arm, resolved or not.
        try:
            res["stamped"] = int(con.execute(str(m["stamped_sql"])).fetchone()[0] or 0)
        except Exception as exc:  # noqa: BLE001
            res.setdefault("reason", _plain_failure(exc, "stamped query"))
            res["table_absent"] = res.get("table_absent") or _is_absent(exc)
    a, b = _arm_labels(entry, res)
    row["arm_a"], row["arm_b"] = a, b
    row["paired"] = bool(res.get("paired"))
    row["stamped_rows"] = res.get("stamped")
    if res.get("counts_only"):
        counts = res.get("counts") or {}
        row["n_a"] = counts.get(a)
        row["n_b"] = counts.get(b) if b else None
    else:
        by = res.get("by_arm") or {}
        row["n_a"] = len(by.get(a) or {})
        row["n_b"] = len(by.get(b) or {})
        if res.get("paired"):
            d, lo, hi = _ci_paired(res.get("paired_diffs") or {})
            if res.get("rows"):
                try:
                    row.update(_break_columns(res["rows"], classify or _BreakClassifier(con)))
                except Exception as exc:  # noqa: BLE001
                    res.setdefault("reason", f"breaks split failed: {type(exc).__name__}")
        else:
            d, lo, hi = _ci_unpaired(by.get(a) or {}, by.get(b) or {})
        row["diff"], row["lo90"], row["hi90"] = d, lo, hi
    notes = [str(res["reason"])] if res.get("reason") else []
    if m.get("kind") == "episodes" and res.get("counts") is not None:
        c = res["counts"]
        notes.append(f"episodes from {res.get('test_start')} in the months the signal covers: "
                     f"{c.get('onset', 0)} onsets, {c.get('escalation', 0)} major escalations; "
                     f"judged once the smaller reaches {min_n}")
    rounds_since = _months_between(_ym(first), round_ym) if first and _ym(first) else None
    row["rounds_since_first_run"] = max(0, rounds_since) if rounds_since is not None else None
    n_vals = [n for n in (row["n_a"], row["n_b"]) if n is not None]
    n_min = min(n_vals) if n_vals else 0

    # Rounds spent past the threshold, and the projection.
    crossed = None
    if not res.get("counts_only") and m.get("kind") != "paired_sql":
        by = res.get("by_arm") or {}
        qa, qb = list((by.get(a) or {}).keys()), list((by.get(b) or {}).keys())
        first_by_q = _first_months(con, sorted(set(qa) | set(qb)))
        crossed = _crossing_round(first_by_q, qa, qb, min_n, bool(res.get("paired")))
    if crossed:
        # Historic questions (a reference scored retroactively) can cross the
        # threshold before the experiment existed: rounds in decide count from
        # the later of the first run and the crossing month.
        fr = _ym(first)
        if fr and fr > crossed:
            crossed = fr
        row["rounds_in_decide"] = max(0, _months_between(crossed, round_ym))
    if n_min < min_n and not res.get("counts_only") and m.get("kind") != "paired_sql":
        arm_vals = [x for x in (a, b) if x] if m.get("kind") == "arm_column" else []
        pend = _pending_rounds(con, m, arm_vals)
        if m.get("kind") == "arm_column":
            n_now = {a: int(row["n_a"] or 0), b: int(row["n_b"] or 0)}
        else:
            n_now = {"paired": n_min}
        proj = project_round(
            n_now=n_now, pending=pend, rate=_scope_rate(con, entry), round_ym=round_ym,
            today=today, first_run=first, min_n=min_n,
        )
        row["projected_round"] = proj or "beyond four years at the current rate"
    elif n_min < min_n:
        row["projected_round"] = "unknown (counted in its own report)"

    started = bool(first) and str(first) <= today.isoformat()
    early_met = False
    # ``on: breaks`` (Dec 2026, prompt 10) judges the early rule on the months
    # that left the level month's bucket alone.
    on_breaks = bool(early) and str(early.get("on") or "") == "breaks"
    e_lo = row.get("lo90_breaks") if on_breaks else row.get("lo90")
    e_hi = row.get("hi90_breaks") if on_breaks else row.get("hi90")
    e_n = int(row.get("n_breaks") or 0) if on_breaks else n_min
    if early and e_lo is not None and e_hi is not None and e_n >= int(early.get("n") or 0):
        if early.get("rule") == "interval_below_zero":
            early_met = e_hi < 0
        elif early.get("rule") == "interval_above_zero":
            early_met = e_lo > 0
        else:
            early_met = e_hi < 0 or e_lo > 0
    # A watch (Dec 2026: the published conflict figure against BayesMC) is
    # decided by its early rule alone; reaching min_n is not a reason to act.
    if rule.get("watch"):
        decide = early_met
    else:
        decide = (min_n and n_min >= min_n) or early_met
    # A yes/no comparison made of quiet months alone rewards whoever says
    # zero: hold the judgement until the pairs include enough alerts.
    need_alerts = int(rule.get("min_alert_months") or 0)
    if need_alerts:
        n_alerts = _alert_months(con, res.get("rows") or [])
        if n_alerts < need_alerts:
            decide = False
            notes.append(f"{n_alerts} of the {need_alerts} alert months it needs")
    if status == "planned" or not started:
        row["next_action"] = "wait"
        notes.append(f"not started; first run {first}" if first else "not started")
    elif not res.get("stamped") and m.get("kind") == "lane" and lane_not_running_reason(con, entry):
        row["next_action"] = "not_running"
        notes.append(lane_not_running_reason(con, entry))
    elif not res.get("stamped"):
        row["next_action"] = "no_data"
        if res.get("table_absent"):
            notes.append("the rows this entry reads are not in this database, so it cannot be judged here")
        else:
            notes.append("registered as running, but no stamped rows were found")
    elif decide or status == "decide":
        row["next_action"] = "decide_now"
        if row.get("lo90") is None:
            row["rule_says"] = "threshold met; judge it in " + str(m.get("judged_in") or "its own report")
        elif row["hi90"] < 0:
            row["rule_says"] = f"interval entirely below zero: {a} scores better"
        elif row["lo90"] > 0:
            row["rule_says"] = f"interval entirely above zero: {b} scores better"
        else:
            row["rule_says"] = "interval straddles zero: no evidence either way"
        if rule.get("on_decide"):
            row["rule_says"] += "; " + str(rule["on_decide"])
        if early_met and rule.get("on_trigger"):
            row["rule_says"] += "; " + str(rule["on_trigger"])
        if (row.get("rounds_in_decide") or 0) >= 2:
            row["next_action"] = "overdue"
    else:
        row["next_action"] = "wait"
    if review_by and today.isoformat() > str(review_by) and row["next_action"] not in ("none",):
        row["next_action"] = "overdue"
        notes.append(f"past review_by {review_by}")
    if rule.get("proposed"):
        notes.append("stopping rule proposed, not yet approved")
    row["note"] = "; ".join(n for n in notes if n) or None
    return row


def unregistered_rows(con, register: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Arm values and lane/shadow model names that no entry claims."""
    out: List[Dict[str, Any]] = []
    claimed = claimed_arm_values(register)
    reg_cols = registered_columns(register)
    for table in ("forecasts_raw", "forecasts_ensemble"):
        cols = _cols(con, table)
        for col in ARM_COLUMNS:
            if col not in cols:
                continue
            try:
                vals = [r[0] for r in con.execute(
                    f"SELECT DISTINCT {col} FROM {table} WHERE {col} IS NOT NULL").fetchall()]
            except Exception:  # noqa: BLE001
                continue
            for v in vals:
                if col not in reg_cols or str(v) not in claimed.get(col, set()):
                    out.append({"id": f"unregistered:{table}.{col}={v}", "status": "unregistered",
                                "next_action": "unregistered",
                                "note": f"{table}.{col} carries '{v}', which no register entry claims"})
    if _has_table(con, "scores"):
        names = [r[0] for r in con.execute(
            "SELECT DISTINCT model_name FROM scores WHERE model_name LIKE '%\\_\\_lane\\_%' ESCAPE '\\' "
            "OR model_name LIKE '%shadow%'").fetchall()]
        model_arms = set()
        for e in register.get("experiments") or []:
            for n in ((e.get("arms") or {}).get("model_name") or []):
                model_arms.add(str(n))
        for n in names:
            n = str(n)
            if "__lane_" in n or n in model_arms:
                continue
            out.append({"id": f"unregistered:model={n}", "status": "unregistered",
                        "next_action": "unregistered",
                        "note": f"scores carry '{n}', which no register entry claims"})
    out.extend(_unregistered_lanes(con, register))
    seen = set()
    uniq = []
    for r in out:
        if r["id"] not in seen:
            seen.add(r["id"])
            uniq.append(r)
    return uniq


def claimed_lanes(register: Mapping[str, Any]) -> set:
    """``{(variant, provider, track)}`` every lane entry claims."""
    out = set()
    for e in register.get("experiments") or []:
        m = e.get("measure") or {}
        if m.get("kind") != "lane":
            continue
        provs = [str(m["provider"])] if m.get("provider") else ["anthropic", "google", "openai", ""]
        for t in _entry_tracks(e):
            for p in provs:
                out.add((str(m.get("variant")), p, t))
    return out


def _unregistered_lanes(con, register: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """A lane that runs on a (model, track) no entry claims (13 Dec 2026:
    ace_dated on claude-opus-5-5, Track 1, beside an entry for the flash model
    only). Judged per (lane, model, track), never on the lane alone. The track
    is the run's own (run_questions), else the question's."""
    if not _has_table(con, "forecasts_raw") or not _has_table(con, "questions"):
        return []
    rq = _has_table(con, "run_questions") and {"forecaster_run_id", "track"} <= _cols(con, "run_questions")
    track = "COALESCE(rq.track, q.track)" if rq else "q.track"
    join = ("LEFT JOIN (SELECT forecaster_run_id, question_id, MAX(track) AS track FROM run_questions "
            "GROUP BY 1, 2) rq ON rq.forecaster_run_id = f.run_id AND rq.question_id = f.question_id"
            if rq else "")
    rows: set = set()
    for table in ("forecasts_raw", "scores"):
        if not _has_table(con, table):
            continue
        try:
            rows |= set(con.execute(
                rf"""SELECT DISTINCT f.model_name, CAST({track} AS VARCHAR)
                    FROM {table} f JOIN questions q ON q.question_id = f.question_id {join}
                    WHERE f.model_name LIKE '%\_\_lane\_%' ESCAPE '\'
                      AND NOT COALESCE(f.is_test, FALSE)"""
            ).fetchall())
        except Exception:  # noqa: BLE001
            continue
    claimed = claimed_lanes(register)
    out = []
    for name, t in sorted(rows, key=lambda x: (str(x[0]), str(x[1]))):
        base, variant = str(name).split("__lane_", 1)
        prov = _provider_of(base)
        t = str(t) if t is not None else "?"
        if (variant, prov, t) in claimed:
            continue
        out.append({"id": f"unregistered:lane={variant}:{base}:track{t}", "status": "unregistered",
                    "next_action": "unregistered",
                    "note": f"lane {variant} runs on {base} ({prov or 'unknown provider'}) on track {t}, "
                            f"which no register entry claims"})
    return out


def _mark_budget_losses(con, rows: List[Dict[str, Any]]) -> None:
    """Say "not run, budget" where the cycle guard dropped an experiment's run,
    so an empty round is never read as a missing result."""
    from pythia.cycle_budget import NOT_RUN_BUDGET, cycle_label, experiments_not_run

    lost = experiments_not_run(con)
    for row in rows:
        cycles = lost.get(str(row.get("id")))
        if not cycles:
            continue
        row["cycles_not_run_budget"] = ", ".join(sorted(cycles))
        said = f"{NOT_RUN_BUDGET} in cycle {', '.join(sorted(cycles))}"
        row["note"] = "; ".join(x for x in (said, row.get("note")) if x)
        if row.get("next_action") in ("no_data", "not_running") or (
            row.get("next_action") == "wait" and cycle_label() in cycles
        ):
            row["next_action"] = "not_run_budget"


def followup_rows(con, register: Mapping[str, Any], *, today: Optional[date] = None) -> List[Dict[str, Any]]:
    today = today or date.today()
    classify = _BreakClassifier(con)
    cache: Dict[str, Any] = {}
    rows = [evaluate_entry(con, e, today=today, classify=classify, cache=cache)
            for e in register.get("experiments") or []]
    _mark_budget_losses(con, rows)
    for r in unregistered_rows(con, register):
        full = {k: None for k in FOLLOWUP_COLUMNS}
        full.update(r)
        rows.append(full)
    order = {"overdue": 0, "decide_now": 1, "unregistered": 2, "no_data": 3, "wait": 4,
             "not_run_budget": 5, "not_running": 5, "none": 6}
    rows.sort(key=lambda r: (order.get(str(r.get("next_action")), 9), str(r.get("id"))))
    return rows


# ---------------------------------------------------------------------------
# prompt_lanes.csv
# ---------------------------------------------------------------------------

LANE_COLUMNS = ["variant", "base_model", "track", "production_prompt", "n_questions", "n_pairs", "rps_diff", "lo90",
                "hi90", "n_pairs_vs_v2b", "rps_diff_vs_v2b", "v2b_lo90", "v2b_hi90",
                "lane_mass_on_anchor_modal", "base_mass_on_anchor_modal",
                "lane_entropy", "base_entropy", "lane_share_no_update", "base_share_no_update",
                "share_updates_citing_group_a", "n_calls", "mean_cost_usd", "mean_latency_ms",
                "live_status", "gate", "gate_reason"]

#: Every lane the code knows, so a variant with no rows still gets a line
#: saying why (kept in step with forecaster.prompt_lanes.LANE_IDS by a test).
KNOWN_LANES = ("ace_v2a", "ace_v2b", "ace_movecall", "ace_dated", "ace_hitrates", "ace_blind_numbers",
               "ace_blind_text", "ace_short", "ace_short_low", "ace_count_history", "ace_track_record",
               "ace_v3", "ace_v3_plus", "ace_legacy")


def _latest_selection(con) -> Optional[Dict[str, Any]]:
    if not _has_table(con, "prompt_lane_selection"):
        return None
    lot = "live_on_track_json" if "live_on_track_json" in _cols(con, "prompt_lane_selection") else "NULL"
    try:
        row = con.execute(
            "SELECT run_id, mode, lanes_json, opus_lanes_json, decisions_json, "
            f"{lot} FROM prompt_lane_selection "
            "WHERE NOT COALESCE(is_test, FALSE) ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    except Exception:  # noqa: BLE001
        return None
    if not row:
        return None
    return {"run_id": row[0], "mode": row[1], "lanes": json.loads(row[2] or "[]"),
            "opus_lanes": json.loads(row[3] or "[]"), "decisions": json.loads(row[4] or "{}"),
            "live_on_track": json.loads(row[5]) if row[5] else {}}


def lane_gate(con, variant: str, track: Any) -> Tuple[Optional[str], Optional[str]]:
    """The lane gate's verdict for ``variant`` on ``track`` in the newest
    production selection (prompt 10b): ``passes`` / ``fails`` /
    ``no_evidence`` against ``ref_pool_v2`` on break months, and its reason.
    ``(None, reason)`` where no selection carries a gate yet."""
    sel = _latest_selection(con)
    if not sel:
        return None, "no forecaster run has chosen lanes yet"
    g = ((sel.get("decisions") or {}).get(variant) or {}).get("gate")
    if not isinstance(g, dict):
        return None, f"run {sel.get('run_id')} chose lanes before the gate existed"
    t = str(track)
    if t not in g:
        return None, "the gate is per track (1 or 2); see the track rows"
    return g[t].get("status"), g[t].get("reason")


def lane_live_status(con, variant: str, provider: str = "", track: Any = None) -> str:
    """Whether ``variant`` ran live in the newest production forecaster run
    that chose lanes, and on which model (and track); else why not."""
    sel = _latest_selection(con)
    where = {"google": "flash", "anthropic": "Opus"}
    d = ((sel or {}).get("decisions") or {}).get(variant) or {}
    gated = isinstance(d.get("live_on_track"), dict)
    if variant in ("ace_v2a", "ace_v2b") and not gated:
        return "live (fixed lane)" if (not provider or provider == "google" or variant == "ace_v2b") else ""
    if not sel:
        return "not live: no forecaster run has chosen lanes yet (PYTHIA_PROMPT_LANES=auto)"
    if gated and track is not None and str(track) in d["live_on_track"]:
        on = d["live_on_track"][str(track)]
        if (provider and provider in on) or (not provider and on):
            return ("live on " + ", ".join(where.get(p, p) for p in (on if not provider else [provider]))
                    + f" on track {track} ({sel.get('mode')}, run {sel.get('run_id')})")
        slots = [s for s in d.get("slots") or [] if str(s.get("track")) == str(track)
                 and (not provider or s.get("provider") == provider)]
        why = "; ".join(s.get("reason") or "" for s in slots) or "not chosen"
        return f"not live on track {track}: {why} (run {sel.get('run_id')})"
    on = d.get("live_on") or []
    if provider and provider in on:
        return f"live on {where.get(provider, provider)} ({sel.get('mode')}, run {sel.get('run_id')})"
    if not provider and on:
        return "live on " + ", ".join(where.get(p, p) for p in on) + f" ({sel.get('mode')})"
    why = d.get("reason") or "not chosen"
    if provider and on and provider not in on:
        why = f"runs on {', '.join(where.get(p, p) for p in on)} only; {why}"
    return f"not live: {why} (run {sel.get('run_id')})"


def _entropy(p: Sequence[float]) -> float:
    return -sum(x * math.log(x) for x in p if x > 0)


def lane_rows(con) -> List[Dict[str, Any]]:
    """Per (lane, model, track, prompt production was sent): lane minus the same
    model's production forecast, and minus its ``ace_v2b`` answer. The two
    production prompts are never pooled."""
    from pythia.conflict_prompt import LEGACY, V2B, v2b_production_sql, v2b_reference_sql

    if not _has_table(con, "forecasts_raw") or not _has_table(con, "scores"):
        return []
    rows = con.execute(
        r"""
        SELECT sa.question_id, sa.run_id, sa.model_name, q.track, sa.value,
               COALESCE(rw.value, sb.value), pr.base_model IS NOT NULL
        FROM scores sa
        JOIN scores sb ON sb.question_id = sa.question_id AND sb.horizon_m = sa.horizon_m
             AND sb.score_type = sa.score_type
             AND COALESCE(sa.run_id, '') = COALESCE(sb.run_id, '')
             AND sb.model_name = split_part(sa.model_name, '__lane_', 1)
        JOIN questions q ON q.question_id = sa.question_id
        LEFT JOIN """ + v2b_production_sql(con) + r""" pr ON pr.run_id = sa.run_id
             AND pr.question_id = sa.question_id AND pr.base_model = sb.model_name
        LEFT JOIN scores rw ON pr.base_model IS NOT NULL AND rw.run_id = sa.run_id
             AND rw.question_id = sa.question_id AND rw.horizon_m = sa.horizon_m
             AND rw.score_type = sa.score_type AND rw.model_name = sb.model_name || '__raw'
        WHERE sa.score_type = 'crps' AND sa.model_name LIKE '%\_\_lane\_%' ESCAPE '\'
          AND NOT COALESCE(q.is_test, FALSE)
        """
    ).fetchall()
    groups: Dict[Tuple[str, str, Any, str], Dict[str, List[float]]] = {}
    keys_seen: Dict[Tuple[str, str, Any, str], set] = {}
    prompt_of: Dict[Tuple[str, str], str] = {}
    for qid, run, name, track, a, b, new in rows:
        base, variant = str(name).split("__lane_", 1)
        pp = V2B if new else LEGACY
        prompt_of[(str(run), str(qid))] = pp
        k = (variant, base, track, pp)
        groups.setdefault(k, {}).setdefault(str(qid), []).append(float(a) - float(b))
        keys_seen.setdefault(k, set()).add((str(run), str(qid)))
    if not groups:
        return _placeholder_lane_rows(con, set())
    # Paired against the same model's ace_v2b answer: its lane, or its
    # production forecast where production was sent that prompt.
    vs_rows = con.execute(
        r"""
        SELECT sa.question_id, sa.model_name, q.track, sa.value, sb.value, sa.run_id
        FROM scores sa
        JOIN """ + v2b_reference_sql(con) + r""" sb ON sb.question_id = sa.question_id AND sb.horizon_m = sa.horizon_m
             AND sb.score_type = sa.score_type
             AND COALESCE(sa.run_id, '') = COALESCE(sb.run_id, '')
             AND sb.base_model = split_part(sa.model_name, '__lane_', 1)
        JOIN questions q ON q.question_id = sa.question_id
        WHERE sa.score_type = 'crps' AND sa.model_name LIKE '%\_\_lane\_%' ESCAPE '\'
          AND sa.model_name NOT LIKE '%\_\_lane\_ace\_v2b' ESCAPE '\'
          AND NOT COALESCE(q.is_test, FALSE)
        """
    ).fetchall()
    vs_groups: Dict[Tuple[str, str, Any, str], Dict[str, List[float]]] = {}
    for qid, name, track, a, b, run in vs_rows:
        base, variant = str(name).split("__lane_", 1)
        pp = prompt_of.get((str(run), str(qid)), LEGACY)
        vs_groups.setdefault((variant, base, track, pp), {}).setdefault(str(qid), []).append(float(a) - float(b))
    calls = _lane_call_stats(con)
    # Shape: month-1 vectors and traces of every lane row and its base row.
    vecs = con.execute(
        r"""
        SELECT fr.run_id, fr.question_id, fr.model_name, fr.bucket_index, fr.probability,
               fr.reasoning_trace_json
        FROM forecasts_raw fr
        WHERE fr.month_index = 1 AND fr.probability IS NOT NULL
          AND (fr.model_name LIKE '%\_\_lane\_%' ESCAPE '\' OR EXISTS (
               SELECT 1 FROM forecasts_raw l WHERE l.run_id = fr.run_id AND l.question_id = fr.question_id
                 AND starts_with(l.model_name, fr.model_name || '__lane_')))
        """
    ).fetchall()
    shape: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for run, qid, name, b, p, trace in vecs:
        d = shape.setdefault((str(run), str(qid), str(name)), {"p": {}, "trace": trace})
        d["p"][int(b)] = float(p)
    out: List[Dict[str, Any]] = []
    for (variant, base, track, pp), by_q in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        d, lo, hi = _ci_paired(by_q)
        stats = {"lane": {"modal": [], "ent": [], "noupd": []}, "base": {"modal": [], "ent": [], "noupd": []}}
        for run, qid in keys_seen[(variant, base, track, pp)]:
            lane = shape.get((run, qid, f"{base}__lane_{variant}"))
            prod = shape.get((run, qid, base))
            if not lane or not prod:
                continue
            k = max(lane["p"]) if lane["p"] else 0
            lv = [lane["p"].get(i, 0.0) for i in range(1, k + 1)]
            pv = [prod["p"].get(i, 0.0) for i in range(1, k + 1)]
            anchor_modal = _anchor_modal(lane.get("trace"))
            for side, vec, tr in (("lane", lv, lane.get("trace")), ("base", pv, prod.get("trace"))):
                if anchor_modal is not None and anchor_modal < len(vec):
                    stats[side]["modal"].append(vec[anchor_modal])
                stats[side]["ent"].append(_entropy(vec))
                nu = _no_update(tr)
                if nu is not None:
                    stats[side]["noupd"].append(1.0 if nu else 0.0)
        mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
        vq = vs_groups.get((variant, base, track, pp)) or {}
        vd, vlo, vhi = _ci_paired(vq) if vq else (None, None, None)
        cst = calls.get((variant, base)) or {}
        cite = [0, 0]
        for run, qid in keys_seen[(variant, base, track, pp)]:
            lane = shape.get((run, qid, f"{base}__lane_{variant}"))
            chk = _lane_check(lane.get("trace")) if lane else None
            if chk and chk.get("groups") is not None:
                cite[0] += sum(1 for g in chk["groups"] if g == "A")
                cite[1] += len(chk["groups"])
        out.append({
            "variant": variant, "base_model": base, "track": track, "production_prompt": pp,
            "n_questions": len(by_q), "n_pairs": sum(len(v) for v in by_q.values()),
            "rps_diff": d, "lo90": lo, "hi90": hi,
            "n_pairs_vs_v2b": sum(len(v) for v in vq.values()) if vq else None,
            "rps_diff_vs_v2b": vd, "v2b_lo90": vlo, "v2b_hi90": vhi,
            "share_updates_citing_group_a": (cite[0] / cite[1]) if cite[1] else None,
            "n_calls": cst.get("n"), "mean_cost_usd": cst.get("cost"), "mean_latency_ms": cst.get("ms"),
            "live_status": lane_live_status(con, variant, _provider_of(base), track),
            "gate": lane_gate(con, variant, track)[0], "gate_reason": lane_gate(con, variant, track)[1],
            "lane_mass_on_anchor_modal": mean(stats["lane"]["modal"]),
            "base_mass_on_anchor_modal": mean(stats["base"]["modal"]),
            "lane_entropy": mean(stats["lane"]["ent"]), "base_entropy": mean(stats["base"]["ent"]),
            "lane_share_no_update": mean(stats["lane"]["noupd"]),
            "base_share_no_update": mean(stats["base"]["noupd"]),
        })
    return out + _placeholder_lane_rows(con, {r["variant"] for r in out})


def _placeholder_lane_rows(con, have: set) -> List[Dict[str, Any]]:
    """One line for every known lane with no scored pair yet, saying whether
    it runs live and, if not, why."""
    out = []
    calls = _lane_call_stats(con)
    for v in KNOWN_LANES:
        if v in have:
            continue
        base_calls = {b: c for (vv, b), c in calls.items() if vv == v}
        row = {k: None for k in LANE_COLUMNS}
        row.update({"variant": v, "n_questions": 0, "n_pairs": 0,
                    "n_calls": sum(c.get("n") or 0 for c in base_calls.values()) or None,
                    "live_status": lane_live_status(con, v)})
        g = ((_latest_selection(con) or {}).get("decisions") or {}).get(v, {}).get("gate")
        if isinstance(g, dict):
            row["gate"] = "; ".join(f"track {t}: {x.get('status')}" for t, x in sorted(g.items()))
            row["gate_reason"] = "; ".join(f"track {t}: {x.get('reason')}" for t, x in sorted(g.items()))
        out.append(row)
    return out


def _lane_call_stats(con) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """``{(variant, base model): {n, cost, ms}}``: mean cost and latency per
    lane call, from ``llm_calls`` (``call_type = 'spd_lane_<variant>'``)."""
    if not _has_table(con, "llm_calls"):
        return {}
    cols = _cols(con, "llm_calls")
    if "call_type" not in cols or "model_name" not in cols:
        return {}
    ms = "AVG(NULLIF(elapsed_ms, 0))" if "elapsed_ms" in cols else "NULL"
    try:
        rows = con.execute(
            f"""SELECT call_type, model_name, COUNT(*), AVG(cost_usd), {ms}
                FROM llm_calls WHERE call_type LIKE 'spd\\_lane\\_%' ESCAPE '\\'
                  AND NOT COALESCE(is_test, FALSE) AND (error_text IS NULL OR error_text = '')
                GROUP BY 1, 2"""
        ).fetchall()
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for ct, name, n, c, lat in rows:
        variant = str(ct)[len("spd_lane_"):]
        base = str(name).split("__lane_", 1)[0]
        out[(variant, base)] = {"n": int(n or 0), "cost": float(c) if c is not None else None,
                                "ms": float(lat) if lat is not None else None}
    return out


def _lane_check(trace_json: Any) -> Optional[Dict[str, Any]]:
    try:
        t = json.loads(trace_json) if isinstance(trace_json, str) else trace_json
    except Exception:  # noqa: BLE001
        return None
    return (t or {}).get("lane_check") if isinstance(t, dict) else None


def _anchor_modal(trace_json: Any) -> Optional[int]:
    """The modal bucket (0-based) of the prior the member declared, which in a
    lane is the anchor it was told to copy."""
    try:
        t = json.loads(trace_json) if isinstance(trace_json, str) else trace_json
        spd = ((t or {}).get("prior") or {}).get("spd")
        if isinstance(spd, dict):
            spd = next(iter(spd.values()), None)
        if isinstance(spd, list) and spd:
            vals = [float(x) for x in spd]
            return max(range(len(vals)), key=lambda i: vals[i])
    except Exception:  # noqa: BLE001
        return None
    return None


def _no_update(trace_json: Any) -> Optional[bool]:
    try:
        t = json.loads(trace_json) if isinstance(trace_json, str) else trace_json
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(t, dict):
        return None
    ups = t.get("updates")
    return not ups if isinstance(ups, list) else None


# ---------------------------------------------------------------------------
# Emit + digest + cycle issues
# ---------------------------------------------------------------------------

def emit(con, out_dir: Path, *, today: Optional[date] = None,
         register_path: Path | str = REGISTER_PATH) -> Dict[str, Any]:
    """Write both files; return ``{"rows": ..., "lanes": ..., "error": ...}``. Never raises."""
    result: Dict[str, Any] = {"rows": [], "lanes": [], "error": None}
    try:
        register = load_register(register_path)
        rows = followup_rows(con, register, today=today)
        write_csv(out_dir / FOLLOWUP_FILE, FOLLOWUP_COLUMNS, rows)
        result["rows"] = rows
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        write_csv(out_dir / FOLLOWUP_FILE, ["stub_reason"], [{"stub_reason": result["error"]}])
    try:
        lanes = lane_rows(con)
        write_csv(out_dir / LANES_FILE, LANE_COLUMNS, lanes)
        result["lanes"] = lanes
    except Exception as exc:  # noqa: BLE001
        write_csv(out_dir / LANES_FILE, ["stub_reason"], [{"stub_reason": f"{type(exc).__name__}: {exc}"}])
    try:
        blind = blind_rows(con)
        write_csv(out_dir / BLIND_FILE, BLIND_COLUMNS, blind)
        result["blind"] = blind
    except Exception as exc:  # noqa: BLE001
        write_csv(out_dir / BLIND_FILE, ["stub_reason"], [{"stub_reason": f"{type(exc).__name__}: {exc}"}])
    return result


def blind_rows(con) -> List[Dict[str, Any]]:
    """What the text adds, live: per lane-carrying model, numbers-only,
    text-only and their 50/50 pool against the same model's ace_v2b answer (its
    lane, or its production forecast from January 2027), paired; the correlation of signed errors between the two blind lanes and
    between that model and another production member on the same questions."""
    if not _has_table(con, "forecasts_raw") or not _has_table(con, "resolutions"):
        return []
    from forecaster.prompt_variants import BLIND_NUMBERS, BLIND_TEXT, FULL, blind_report
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    rows = con.execute(
        r"""
        SELECT fr.run_id, fr.question_id, fr.month_index, fr.model_name, fr.bucket_index, fr.probability, r.value
        FROM forecasts_raw fr
        JOIN questions q ON q.question_id = fr.question_id
        JOIN resolutions r ON r.question_id = fr.question_id AND r.horizon_m = fr.month_index
        WHERE upper(q.hazard_code) = 'ACE' AND upper(q.metric) = 'FATALITIES'
          AND NOT COALESCE(q.is_test, FALSE) AND fr.probability IS NOT NULL
        """
    ).fetchall()
    vec: Dict[Tuple[str, str, int, str], Dict[int, float]] = {}
    outcome: Dict[Tuple[str, int], int] = {}
    for run, qid, h, name, b, p, v in rows:
        vec.setdefault((str(run), str(qid), int(h), str(name)), {})[int(b)] = float(p)
        j = _bucket_index_for_value(float(v), "FATALITIES")
        if j is not None:
            outcome[(str(qid), int(h))] = j

    def _v(d: Dict[int, float]) -> List[float]:
        return [d.get(i, 0.0) for i in range(1, max(d) + 1)] if d else []

    # Where production was sent the full prompt (ace_v2b), the member's own
    # forecast, before recalibration, is that arm.
    from pythia.conflict_prompt import v2b_production_sql

    for run, qid, base in con.execute(f"SELECT * FROM {v2b_production_sql(con)}").fetchall():
        for h in range(1, 7):
            d = vec.get((str(run), str(qid), h, f"{base}__raw")) or vec.get((str(run), str(qid), h, str(base)))
            if d:
                vec.setdefault((str(run), str(qid), h, f"{base}__lane_{FULL}"), d)

    bases = {n.split("__lane_", 1)[0] for (_r, _q, _h, n) in vec if n.endswith("__lane_" + FULL)}
    members = {n for (_r, _q, _h, n) in vec if "__" not in n and not n.startswith(("ensemble", "track2"))}
    out: List[Dict[str, Any]] = []
    for base in sorted(bases):
        cells: Dict[Tuple[str, int], Dict[str, Any]] = {}
        pairs: Dict[Tuple[str, int], Any] = {}
        other = next((m for m in sorted(members) if m != base), None)
        for (run, qid, h, name), d in vec.items():
            if (qid, h) not in outcome or not name.startswith(base + "__lane_"):
                continue
            arm = name.split("__lane_", 1)[1]
            if arm in (FULL, BLIND_NUMBERS, BLIND_TEXT):
                cells.setdefault((qid, h), {})[arm] = (_v(d), outcome[(qid, h)])
            if arm == FULL and other and (run, qid, h, base) in vec and (run, qid, h, other) in vec:
                pairs[(qid, h)] = (_v(vec[(run, qid, h, base)]), _v(vec[(run, qid, h, other)]), outcome[(qid, h)])
        if not cells:
            continue
        rep = blind_report(cells, pairs)
        for k in ("numbers_minus_full", "text_minus_full", "pool_minus_full"):
            out.append({"base_model": base, "comparison": k, **rep[k]})
        ec = rep["error_corr_blind_lanes"]
        out.append({"base_model": base, "comparison": "error_corr_blind_lanes", "corr": ec["corr"], "n": ec["n"]})
        if "error_corr_full_prompt_pair" in rep:
            ep = rep["error_corr_full_prompt_pair"]
            out.append({"base_model": base, "comparison": f"error_corr_members:{base}|{other}",
                        "corr": ep["corr"], "n": ep["n"]})
    return out


def _fmt(x: Any, nd: int = 4) -> str:
    return "—" if x is None else (f"{x:+.{nd}f}" if isinstance(x, float) else str(x))


def digest_lines(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    if not rows:
        return []
    lines = [
        "",
        "## Experiments follow-up",
        "",
        "_From `docs/experiments_register.yml` (full table in `experiment_followup.csv`). "
        "Rows needing a decision come first._",
        "",
        "| experiment | next action | n (a / b) | diff [90%] | rounds since first run | projected round | note |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        diff = "—" if r.get("diff") is None else (
            f"{r['diff']:+.4f} [{_fmt(r.get('lo90'))}, {_fmt(r.get('hi90'))}]")
        note = r.get("rule_says") or r.get("note") or ""
        lines.append(
            f"| {r.get('id')} | **{r.get('next_action')}** | {_fmt(r.get('n_a'))} / {_fmt(r.get('n_b'))} "
            f"| {diff} | {_fmt(r.get('rounds_since_first_run'))} | {_fmt(r.get('projected_round'))} "
            f"| {note} |"
        )
    flips = [str(r.get("id")) for r in rows if r.get("breaks_disagree")]
    lines.append("")
    if any(r.get("id") == "sibyl_critic_shadow" for r in rows):
        lines.append("sibyl_critic_shadow is judged in `critic_comparison` (sibyl/critic.py; "
                     "`findings.critic` on the pooled Sibyl advice row): once it holds 20 scored "
                     "questions, report critic minus sibyl with its interval, beside the mean "
                     "rounds used, the convergence rate and the share of the gap each side closed.")
        lines.append("")
    if flips:
        lines.append("All months and breaks only point in opposite directions for: "
                     + ", ".join(flips) + " (see `diff_breaks` in `experiment_followup.csv`).")
    else:
        lines.append("No experiment's all-months and breaks-only verdicts point in opposite directions "
                     "(a split under ten pairs is never called).")
    return lines


def cycle_issues(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Warn issues (one per overdue / unregistered / no_data row) for the
    cycle summary. Shape matches ``resolver.diagnostics.issues``' inputs."""
    out = []
    for r in rows:
        act = r.get("next_action")
        if act in ("overdue", "unregistered", "no_data"):
            out.append({
                "id": f"experiment_{act}:{r.get('id')}",
                "severity": "degraded",
                "title": f"Experiment {r.get('id')}: {act}",
                "detail": r.get("note") or r.get("rule_says") or "",
                "owner": "pythia",
            })
    return out


# ---------------------------------------------------------------------------
# The CI guard (scripts/ai_bundle/tests/test_experiment_followup.py)
# ---------------------------------------------------------------------------

import re as _re

#: A production workflow env var that looks like an experiment switch.
EXPERIMENT_FLAG_RE = _re.compile(
    r"^\s*((?:PYTHIA|SIBYL)_[A-Z0-9_]*(?:_SHARE|_ARM|EXPERIMENT[A-Z_]*|_SHADOW[A-Z_]*|"
    r"_LANES[A-Z_]*|ANCHORED_POOL|EVENT_ANCHORED|RECALIBRATION_MODE|_GUIDANCE|CARRYOVER|_PACK_ENABLED|ESCALATION_[A-Z_]+))\s*:",
    _re.MULTILINE,
)
PRODUCTION_WORKFLOWS = (
    ".github/workflows/pythia_pipeline_stage.yml",
    ".github/workflows/run_horizon_scanner.yml",
    ".github/workflows/run_sibyl.yml",
)


def guard_problems(register: Mapping[str, Any], workflow_texts: Mapping[str, str],
                   split_keys: Sequence[str]) -> List[str]:
    """Arm columns and production experiment flags with no register entry."""
    problems: List[str] = []
    cols = registered_columns(register)
    for key in split_keys:
        if key not in cols:
            problems.append(f"arm column '{key}' (error_attribution.ROLLUP_SPLIT_KEYS) has no register entry")
    flags = registered_flags(register)
    for path, text in workflow_texts.items():
        for name in sorted(set(EXPERIMENT_FLAG_RE.findall(text))):
            if name not in flags:
                problems.append(f"experiment flag {name} set in {path} has no register entry")
    return problems
