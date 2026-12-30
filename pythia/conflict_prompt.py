# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Which prompt the Track 1 conflict-death members were sent (30 Dec 2026).

Owner decision of 29 December 2026: from the 13 January 2027 run the
``ace_v2b`` prompt, tested as a lane and in the hindcast, is what every Track 1
member is asked on ACE/FATALITIES. ``PYTHIA_ACE_T1_PROMPT`` is ``v2b`` or
``legacy`` (code default ``legacy``, which gives the earlier prompt byte for
byte). Track 2 and every other hazard and metric are untouched.

This module holds what more than one part of the system must agree on:

* the switch (:func:`configured`) and its scope (:func:`applies`);
* the per-run record (:data:`TABLE`): one row per question saying which prompt
  was sent, why the old one was kept where it was, and the TEXT of both. The
  collect stage reads it back, so a member that falls back to a synchronous
  call a day later is asked the question the others were asked; the hindcast
  reads the old prompt from it, so ``control`` keeps its meaning;
* the in-process register of questions sent the new prompt, which the stamps
  (``prompts.rc_guidance_version``, ``prompts.prior_anchor_block_version``)
  read;
* :func:`v2b_reference_sql`: the score rows that stand for "the ``ace_v2b``
  answer of this model". That is its lane until December 2026 and its
  production row, uncorrected, where production sent the new prompt.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional

LOG = logging.getLogger(__name__)

ENV = "PYTHIA_ACE_T1_PROMPT"
V2B = "ace_v2b"
LEGACY = "legacy"
HAZARD = "ACE"
METRIC = "FATALITIES"
#: ``forecasts_raw.rc_guidance`` on production rows sent the new prompt. The
#: old values are NULL and ``shift_v1``, so nothing fitted on either is taken
#: for this prompt's.
RC_GUIDANCE_V2B = "v2b_facts"
#: Text only the new prompt carries (``prompt_lanes.STEP5B_NEW``), so a logged
#: prompt says for itself which it is.
V2B_MARKER = "STEP 5b — MOVEMENT CHECK"
#: ``base_rate_block_version`` of a prompt that showed the reference pool.
REFPOOL_BLOCK_VERSION = "prior_anchor_v3_refpool"
#: One row per (run, question). Left out of the public release.
TABLE = "spd_prompt_version"

_ACTIVE: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()


def configured() -> str:
    """``ace_v2b`` or ``legacy``. An unknown value is ``legacy``, with a warning."""
    raw = os.getenv(ENV, "").strip().lower()
    if raw in ("v2b", V2B):
        return V2B
    if raw not in ("", LEGACY):
        LOG.warning("%s=%r is not v2b or legacy; sending the legacy prompt", ENV, raw)
    return LEGACY


def applies(hazard: Any, metric: Any, track: Any) -> bool:
    """Whether the switch is on and covers this question."""
    return (configured() == V2B and str(hazard or "").upper() == HAZARD
            and str(metric or "").upper() == METRIC and str(track) == "1")


# ---------------------------------------------------------------------------
# The in-process register
# ---------------------------------------------------------------------------

def set_active(question_id: Any, info: Dict[str, Any]) -> None:
    with _LOCK:
        _ACTIVE[str(question_id)] = dict(info)


def clear_active(question_id: Any = None) -> None:
    with _LOCK:
        if question_id is None:
            _ACTIVE.clear()
        else:
            _ACTIVE.pop(str(question_id), None)


def active(question_id: Any) -> Optional[Dict[str, Any]]:
    """What a question sent the new prompt in this process was shown
    (``block_version``, ``anchor_spds``), else None."""
    if not question_id:
        return None
    with _LOCK:
        return _ACTIVE.get(str(question_id))


# ---------------------------------------------------------------------------
# The stored record
# ---------------------------------------------------------------------------

COLUMNS = ("run_id", "question_id", "version", "reason", "block_version", "anchor_json", "applied_json",
           "prompt_prefix", "prompt_suffix", "legacy_prefix", "legacy_suffix", "created_at", "is_test")


def ensure_table(con) -> None:
    con.execute(
        f"""CREATE TABLE IF NOT EXISTS {TABLE} (
            run_id TEXT, question_id TEXT, version TEXT, reason TEXT, block_version TEXT,
            anchor_json TEXT, applied_json TEXT, prompt_prefix TEXT, prompt_suffix TEXT,
            legacy_prefix TEXT, legacy_suffix TEXT, created_at TIMESTAMP,
            is_test BOOLEAN DEFAULT FALSE)"""
    )


def store(con, *, run_id: str, question_id: str, version: str, reason: str = "",
          block_version: Optional[str] = None, anchor_spds: Optional[Dict[int, Any]] = None,
          applied: Any = None, prompt: tuple = ("", ""), legacy: tuple = ("", ""),
          is_test: bool = False) -> None:
    """Record what this question is sent (one row per run and question)."""
    ensure_table(con)
    con.execute(f"DELETE FROM {TABLE} WHERE run_id = ? AND question_id = ?", [run_id, question_id])
    con.execute(
        f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) VALUES ({', '.join('?' for _ in COLUMNS)})",
        [run_id, question_id, version, reason or None, block_version,
         json.dumps(anchor_spds) if anchor_spds else None, json.dumps(applied) if applied else None,
         prompt[0], prompt[1], legacy[0], legacy[1],
         datetime.now(timezone.utc).replace(tzinfo=None), bool(is_test)],
    )


def _has_table(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def load(con, run_id: str, question_id: str) -> Optional[Dict[str, Any]]:
    """The stored row as a dict (``anchor_spds`` keyed by int month), or None."""
    if not _has_table(con, TABLE):
        return None
    row = con.execute(
        f"SELECT {', '.join(COLUMNS)} FROM {TABLE} WHERE run_id = ? AND question_id = ? "
        "ORDER BY created_at DESC LIMIT 1", [run_id, question_id],
    ).fetchone()
    if not row:
        return None
    out = dict(zip(COLUMNS, row))
    out["anchor_spds"] = {int(k): list(v) for k, v in json.loads(out.pop("anchor_json") or "{}").items()}
    return out


def run_counts(con, run_id: str) -> Dict[str, Any]:
    """``{n, v2b, legacy, reasons: {question: reason}}`` for one run; ``{}``
    where the run stored nothing (the switch was off, or an older run)."""
    if not _has_table(con, TABLE):
        return {}
    rows = con.execute(
        f"SELECT question_id, version, reason FROM {TABLE} WHERE run_id = ? ORDER BY question_id", [run_id]
    ).fetchall()
    if not rows:
        return {}
    v2b = sum(1 for r in rows if r[1] == V2B)
    return {"n": len(rows), "v2b": v2b, "legacy": len(rows) - v2b,
            "reasons": {str(r[0]): str(r[2] or "") for r in rows if r[1] != V2B}}


# ---------------------------------------------------------------------------
# Reading the ace_v2b answer back
# ---------------------------------------------------------------------------

def _has_col(con, table: str, col: str) -> bool:
    try:
        return any(str(r[1]).lower() == col for r in con.execute(f"PRAGMA table_info('{table}')").fetchall())
    except Exception:  # noqa: BLE001
        return False


def v2b_production_sql(con) -> str:
    """A subquery of ``(run_id, question_id, base_model)``: the production
    member forecasts that answered the new prompt. Empty where none can."""
    if not (_has_col(con, "forecasts_raw", "rc_guidance") and _has_col(con, "forecasts_raw", "prompt_variant")):
        return ("(SELECT NULL::VARCHAR AS run_id, NULL::VARCHAR AS question_id, "
                "NULL::VARCHAR AS base_model WHERE FALSE)")
    return (
        "(SELECT DISTINCT run_id, question_id, split_part(model_name, '__', 1) AS base_model "
        f"FROM forecasts_raw WHERE rc_guidance = '{RC_GUIDANCE_V2B}' AND prompt_variant IS NULL)"
    )


def v2b_reference_sql(con) -> str:
    """A subquery of score rows ``(run_id, question_id, horizon_m, score_type,
    base_model, value)``: each model's ``ace_v2b`` answer, one per run,
    question, month and score. The lane where the lane ran; the member's own
    production forecast where production sent that prompt, read before any
    recalibration (``<model>__raw`` where one is stored)."""
    lane = (
        "SELECT run_id, question_id, horizon_m, score_type, "
        "split_part(model_name, '__lane_', 1) AS base_model, value, 0 AS pref "
        "FROM scores WHERE ends_with(model_name, '__lane_ace_v2b')"
    )
    prod = (
        "SELECT s.run_id, s.question_id, s.horizon_m, s.score_type, p.base_model, s.value, "
        "CASE WHEN ends_with(s.model_name, '__raw') THEN 1 ELSE 2 END AS pref "
        f"FROM scores s JOIN {v2b_production_sql(con)} p ON p.run_id = s.run_id "
        "AND p.question_id = s.question_id "
        "AND s.model_name IN (p.base_model, p.base_model || '__raw')"
    )
    return (
        "(SELECT run_id, question_id, horizon_m, score_type, base_model, value "
        f"FROM ({lane} UNION ALL {prod}) "
        "QUALIFY ROW_NUMBER() OVER (PARTITION BY run_id, question_id, horizon_m, score_type, base_model "
        "ORDER BY pref) = 1)"
    )
