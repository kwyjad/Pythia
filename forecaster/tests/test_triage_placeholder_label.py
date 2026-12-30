# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""PYTHIA_TRIAGE_PLACEHOLDER_LABEL: a placeholder score is never shown as one.

Hazards the regime-change flag selects are never triaged; their stored
triage_score 0.0 is a placeholder that members read as "low risk".
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from forecaster import binary_prompts, hs_utils, prompts

FLAG = "PYTHIA_TRIAGE_PLACEHOLDER_LABEL"

PROMOTED = {
    "tier": "rc_promoted", "triage_score": 0.0, "need_full_spd": True,
    "drivers": [], "regime_shifts": [], "data_quality": {"status": "rc_promoted"},
    "scenario_stub": "", "regime_change_likelihood": 0.35, "regime_change_level": 2,
    "regime_change_direction": "up", "regime_change": {"likelihood": 0.35},
}
# Rows stored before October 2026 said "quiet".
LEGACY = dict(PROMOTED, tier="quiet")
SCORED = dict(PROMOTED, tier="priority", triage_score=0.62, data_quality={"status": "ok"},
              regime_change_level=0, drivers=["rains"])
# A real zero: a triage call that ran and found nothing.
SCORED_ZERO = dict(SCORED, tier="quiet", triage_score=0.0)

_Q = {"question_id": "SOM_FL_PA_2027-01", "iso3": "SOM", "hazard_code": "FL", "metric": "PA",
      "wording": "How many people?", "window_start_date": "2027-01-01", "target_month": "2027-06"}


@pytest.fixture(autouse=True)
def _no_db(monkeypatch, tmp_path):
    missing = f"duckdb:///{tmp_path / 'absent.duckdb'}"
    monkeypatch.setenv("PYTHIA_DB_URL", missing)
    monkeypatch.setenv("RESOLVER_DB_URL", missing)
    monkeypatch.delenv(FLAG, raising=False)


def _spd(entry):
    return prompts.build_spd_prompt_v2(
        question=_Q, history_summary={"source": "x"}, hs_triage_entry=entry, research_json={},
    )


def _scenario(entry):
    return prompts.build_scenario_prompt("fc_x", _Q, {"months": {}}, entry)


def _binary(entry):
    return binary_prompts.build_binary_event_prompt(
        question=dict(_Q, metric="EVENT_OCCURRENCE"), base_rate={}, current_alerts=[],
        structured_data={}, hs_triage_entry=entry, today="2026-12-30",
    )


BUILDERS = [_spd, _scenario, _binary]


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("entry", [PROMOTED, LEGACY])
def test_a_placeholder_is_said_in_words(monkeypatch, build, entry):
    before = build(dict(entry))
    assert ("score=0.0" in before) or ('"triage_score": 0.0' in before)
    assert hs_utils.TRIAGE_PLACEHOLDER_TEXT not in before
    monkeypatch.setenv(FLAG, "1")
    after = build(dict(entry))
    assert hs_utils.TRIAGE_PLACEHOLDER_TEXT in after
    assert "score=0.0" not in after and '"triage_score"' not in after
    assert "rc_promoted" not in after and '"tier"' not in after


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("entry", [SCORED, SCORED_ZERO, {}])
def test_a_scored_hazard_reads_as_before(monkeypatch, build, entry):
    before = build(dict(entry))
    monkeypatch.setenv(FLAG, "1")
    assert build(dict(entry)) == before


def test_only_the_triage_block_changes_and_the_flag_facts_stay(monkeypatch):
    before = _spd(dict(PROMOTED))
    monkeypatch.setenv(FLAG, "1")
    after = _spd(dict(PROMOTED))
    marker = "HS triage output:\n```json\n"
    b0, b1 = before.split(marker), after.split(marker)
    assert b0[0] == b1[0]
    assert b0[1].split("```", 1)[1] == b1[1].split("```", 1)[1]
    block = b1[1].split("```", 1)[0]
    assert '"regime_change_likelihood": 0.35' in block and '"regime_change_level": 2' in block


def test_the_stored_entry_is_not_changed(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    entry = dict(PROMOTED)
    hs_utils.triage_for_prompt(entry)
    assert entry == PROMOTED
    assert hs_utils.triage_for_prompt(None) is None


def test_both_production_workflows_agree():
    root = Path(__file__).resolve().parents[2] / ".github" / "workflows"
    stage = yaml.safe_load((root / "pythia_pipeline_stage.yml").read_text())["env"][FLAG]
    jobs = yaml.safe_load((root / "run_horizon_scanner.yml").read_text())["jobs"].values()
    hs = [j["env"][FLAG] for j in jobs if FLAG in (j.get("env") or {})]
    assert hs == [stage] == ["1"]
