# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

from __future__ import annotations

import json
import os
from typing import Any, Dict

from pythia.db.schema import connect


def load_hs_triage_entry(run_id: str, iso3: str, hazard_code: str) -> Dict[str, Any]:
    """Load the latest HS triage entry for a given question/hazard."""

    con = connect(read_only=True)
    params = [run_id, iso3, hazard_code]
    try:
        # Try expanded SELECT including RC fields (may not exist in older DBs)
        try:
            row = con.execute(
                """
                SELECT tier, triage_score, need_full_spd,
                       drivers_json, regime_shifts_json, data_quality_json, scenario_stub,
                       regime_change_likelihood, regime_change_magnitude,
                       regime_change_score, regime_change_level,
                       regime_change_direction, regime_change_window,
                       regime_change_json
                FROM hs_triage
                WHERE run_id = ? AND iso3 = ? AND hazard_code = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                params,
            ).fetchone()
            has_rc_columns = True
        except Exception:
            row = None
            has_rc_columns = False

        if not has_rc_columns:
            row = con.execute(
                """
                SELECT tier, triage_score, need_full_spd,
                       drivers_json, regime_shifts_json, data_quality_json, scenario_stub
                FROM hs_triage
                WHERE run_id = ? AND iso3 = ? AND hazard_code = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                params,
            ).fetchone()

        if not row:
            return {}

        result = {
            "tier": row[0],
            "triage_score": row[1],
            "need_full_spd": bool(row[2]),
            "drivers": json.loads(row[3] or "[]"),
            "regime_shifts": json.loads(row[4] or "[]"),
            "data_quality": json.loads(row[5] or "{}"),
            "scenario_stub": row[6] or "",
        }

        if has_rc_columns:
            result["regime_change_likelihood"] = row[7]
            result["regime_change_magnitude"] = row[8]
            result["regime_change_score"] = row[9]
            result["regime_change_level"] = row[10]
            result["regime_change_direction"] = row[11]
            result["regime_change_window"] = row[12]
            try:
                result["regime_change"] = json.loads(row[13]) if row[13] else {}
            except (json.JSONDecodeError, TypeError):
                result["regime_change"] = {}

        return result
    finally:
        con.close()


# --- The regime-change placeholder, and what a prompt says about it ----------
#
# A hazard the regime-change flag selects is never triaged: hs_triage stores
# triage_score 0.0 because the column takes a number, and tier "rc_promoted"
# says it is a placeholder. Prompts printed both, and members read the zero as
# a verdict: 94 of 1,720 yes/no answers over eight runs cited it, usually as a
# reason to discount the flag. The stored row is left alone; only the text a
# model is shown changes.

TRIAGE_PLACEHOLDER_TEXT = (
    "not scored, because the regime change flag had already selected this hazard "
    "for forecasting. No triage was run, so its absence says nothing about risk."
)

# Fields the placeholder row fills with defaults nobody judged.
_PLACEHOLDER_FIELDS = ("tier", "triage_score", "drivers", "regime_shifts", "scenario_stub", "data_quality")


def triage_placeholder_label_enabled() -> bool:
    """PYTHIA_TRIAGE_PLACEHOLDER_LABEL (0/1, default 0; off = prompts unchanged)."""

    return os.getenv("PYTHIA_TRIAGE_PLACEHOLDER_LABEL", "0").strip().lower() in ("1", "true", "yes")


def is_rc_promoted(entry: Dict[str, Any] | None) -> bool:
    """True when the entry's triage score is the placeholder, not a score.

    Rows written before October 2026 carry tier "quiet" with
    ``data_quality.status = "rc_promoted"``.
    """

    if not entry:
        return False
    if str(entry.get("tier") or "").lower() == "rc_promoted":
        return True
    quality = entry.get("data_quality")
    return isinstance(quality, dict) and quality.get("status") == "rc_promoted"


def triage_for_prompt(entry: Dict[str, Any] | None) -> Dict[str, Any] | None:
    """The triage entry as a prompt prints it: a placeholder is said in words.

    A scored entry, and any entry with the flag off, is returned unchanged.
    """

    if not triage_placeholder_label_enabled() or not is_rc_promoted(entry):
        return entry
    shown: Dict[str, Any] = {"triage": TRIAGE_PLACEHOLDER_TEXT}
    shown.update({k: v for k, v in entry.items() if k not in _PLACEHOLDER_FIELDS})
    return shown
