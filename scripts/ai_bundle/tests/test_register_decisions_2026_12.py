# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""Register decisions of 14 Dec 2026 and the lane pairing they needed: a lane
judged against a run-less reference (ace_dated on Opus, Track 1, against
ref_pool_v2), and the entries the owner decided or corrected."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

from scripts.ai_bundle import experiment_followup as ef

ROOT = Path(__file__).resolve().parents[3]
TODAY = date(2026, 12, 15)
REG = ef.load_register(ROOT / "docs/experiments_register.yml")


def _entry(eid):
    return next(e for e in REG["experiments"] if e["id"] == eid)


def _db(tmp_path):
    con = duckdb.connect(str(tmp_path / "f.duckdb"))
    con.execute("CREATE TABLE questions (question_id TEXT, hazard_code TEXT, metric TEXT, track INTEGER, "
                "window_start_date DATE, is_test BOOLEAN)")
    con.execute("CREATE TABLE resolutions (question_id TEXT, horizon_m INTEGER, value DOUBLE)")
    con.execute("CREATE TABLE scores (question_id TEXT, horizon_m INTEGER, model_name TEXT, run_id TEXT, "
                "score_type TEXT, value DOUBLE, is_test BOOLEAN)")
    con.execute("CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, model_name TEXT, "
                "month_index INTEGER, bucket_index INTEGER, probability DOUBLE, is_test BOOLEAN, "
                "created_at TIMESTAMP)")
    con.execute("CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT, "
                "month_index INTEGER, bucket_index INTEGER, probability DOUBLE, prompt_variant TEXT, "
                "reasoning_trace_json TEXT, is_test BOOLEAN)")
    return con


def test_a_lane_pairs_with_a_run_less_reference_on_the_forecast_of_record(tmp_path):
    con = _db(tmp_path)
    lane = "claude-opus-5-5__lane_ace_dated"
    for i in range(3):
        qid = f"q{i}"
        con.execute("INSERT INTO questions VALUES (?, 'ACE', 'FATALITIES', 1, DATE '2027-01-01', FALSE)", [qid])
        con.execute("INSERT INTO resolutions VALUES (?, 1, 10)", [qid])
        for run in ("fc_1", "fc_2"):
            con.execute("INSERT INTO forecasts_ensemble VALUES (?, ?, 'ensemble_mean_v2', 1, 1, 1.0, FALSE, now())",
                        [run, qid])
        con.execute("INSERT INTO scores VALUES (?, 1, ?, 'fc_1', 'crps', 0.50, FALSE)", [qid, lane])
        con.execute("INSERT INTO scores VALUES (?, 1, ?, 'fc_2', 'crps', 0.10, FALSE)", [qid, lane])
        con.execute("INSERT INTO scores VALUES (?, 1, '__ext_ref_pool_v2', NULL, 'crps', 0.20, FALSE)", [qid])
        # A flash lane of the same variant must not be read as the Opus lane.
        con.execute("INSERT INTO scores VALUES (?, 1, 'track2_flash__lane_ace_dated', 'fc_2', 'crps', 0.9, FALSE)",
                    [qid])
    m = _entry("ace_dated_opus")["measure"]
    res = ef.measure_lane(con, m)
    assert len(res["paired_diffs"]) == 3
    assert all(len(v) == 1 and abs(v[0] + 0.10) < 1e-9 for v in res["paired_diffs"].values())
    assert set(res["by_arm"]) == {"lane", "__ext_ref_pool_v2"}
    # The production-pairing form is unchanged: without vs_model nothing pairs here.
    assert ef.measure_lane(con, {"kind": "lane", "variant": "ace_dated", "provider": "anthropic",
                                 "score_type": "crps"})["paired_diffs"] == {}


def test_ace_dated_on_opus_track_1_is_claimed():
    assert ("ace_dated", "anthropic", "1") in ef.claimed_lanes(REG)


def test_rc_conditional_reference_is_closed_and_still_scored():
    e = _entry("rc_conditional_reference")
    assert e["status"] == "decided"
    assert e["decision"]["outcome"] == "closed, not promoted"
    assert e["decision"]["date"] == "2026-12-14"
    assert e["measure"]["a"] == "__ext_rc_conditional"


def test_escalation_signals_are_approved_and_counted_in_episodes():
    for eid in ("escalation_acled_event_features", "escalation_neighbour_features",
                "escalation_stress_features", "escalation_cf_history", "escalation_crisiswatch_history"):
        e = _entry(eid)
        assert e["stopping_rule"]["proposed"] is False, eid
        assert e["measure"]["kind"] == "episodes", eid
        assert "year" not in str(e["measure"].get("sql") or ""), eid


def test_sibyl_is_judged_against_both_pools_at_the_january_scoring():
    for eid, b in (("sibyl_conflict_vs_reference", "__ext_ref_pool"),
                   ("sibyl_conflict_vs_ref_pool_v2", "__ext_ref_pool_v2")):
        e = _entry(eid)
        assert e["status"] == "running"
        assert e["measure"]["b"] == b and not e["measure"].get("b_any_run")
        assert e["stopping_rule"]["review_by"] == "2027-01-11"


def test_corrected_first_runs_are_not_before_the_code_ran():
    # Merged 15 Dec 2026: nothing could write these rows before the next scoring or forecast.
    for eid in ("dr_event_reference", "tc_event_reference", "phase3_proj_reference", "dr_event_ref_v3",
                "departure_weight_shadow", "event_anchored_dr_t1", "event_anchored_dr_t2",
                "event_anchored_tc_t1", "event_anchored_tc_t2", "phase3_anchored_t2",
                "nowcast_pool_reference", "nowcast_pool_vs_ref_pool_v2"):
        assert _entry(eid)["first_run"]["date"] >= "2027-01-11", eid
