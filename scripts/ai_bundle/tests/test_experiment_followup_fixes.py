# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""Seven faults in the experiments follow-up, found by a rerun against the
13 Dec 2026 release DB (Dec 2026). Each test fails against the code before the
fix."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import duckdb

from scripts.ai_bundle import experiment_followup as ef
from pythia.tools import escalation_events as ee

ROOT = Path(__file__).resolve().parents[3]
TODAY = date(2026, 12, 15)


def _register_entry(eid):
    reg = ef.load_register(ROOT / "docs/experiments_register.yml")
    return next(e for e in reg["experiments"] if e["id"] == eid)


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


def _q(con, qid, ws="2026-08-01", track=1):
    con.execute("INSERT INTO questions VALUES (?, 'ACE', 'FATALITIES', ?, CAST(? AS DATE), FALSE)",
                [qid, track, ws])
    con.execute("INSERT INTO resolutions VALUES (?, 1, 10)", [qid])


def _score(con, qid, model, run, value):
    con.execute("INSERT INTO scores VALUES (?, 1, ?, ?, 'crps', ?, FALSE)", [qid, model, run, value])


def _entry(**over):
    e = {
        "id": "x", "status": "running", "metric": "rps", "comparison": "a minus b",
        "scope": {"hazard": "ACE", "metric": "FATALITIES", "track": "both"},
        "arms": {}, "flag": {"name": None}, "first_run": {"date": "2026-07-15"},
        "stopping_rule": {"min_n_per_arm": 3, "review_by": "2030-01-01"},
        "measure": {"kind": "paired_models", "a": "__ext_new_ref", "b": "__ext_old_ref", "score_type": "crps"},
    }
    e.update(over)
    return e


# 1 -------------------------------------------------------------------------

def test_rounds_in_decide_count_from_the_first_run(tmp_path):
    """A reference scored retroactively on questions resolved in August crossed
    its threshold long before the experiment existed (first run 11 Dec): it is
    in decide for 0 rounds, not overdue (rc_conditional_reference)."""
    con = _db(tmp_path)
    for i in range(4):
        _q(con, f"q{i}")
        _score(con, f"q{i}", "__ext_new_ref", None, 0.1)
        _score(con, f"q{i}", "__ext_old_ref", None, 0.2)
    e = _entry(first_run={"date": "2026-12-11"})
    r = ef.evaluate_entry(con, e, today=TODAY, classify=lambda *a: None)
    assert r["rounds_in_decide"] == 0
    assert r["next_action"] == "decide_now"


# 2 -------------------------------------------------------------------------

def test_a_run_less_reference_pairs_with_the_forecast_of_record(tmp_path):
    con = _db(tmp_path)
    for i in range(3):
        qid = f"q{i}"
        _q(con, qid)
        for run in ("fc_1", "fc_2"):
            con.execute("INSERT INTO forecasts_ensemble VALUES (?, ?, 'ensemble_mean_v2', 1, 1, 1.0, FALSE, now())",
                        [run, qid])
        _score(con, qid, "sibyl", "fc_1", 0.50)      # an older run's Sibyl forecast
        _score(con, qid, "sibyl", "fc_2", 0.10)      # the forecast of record
        _score(con, qid, "__ext_ref_pool", None, 0.20)
    m = {"kind": "paired_models", "a": "sibyl", "b": "__ext_ref_pool", "score_type": "crps"}
    res = ef.measure_paired_models(con, m)
    assert len(res["paired_diffs"]) == 3
    # Only the record run pairs: -0.10 per question, never the fc_1 +0.30.
    assert all(abs(v + 0.10) < 1e-9 for vals in res["paired_diffs"].values() for v in vals)
    assert all(len(v) == 1 for v in res["paired_diffs"].values())
    # b_any_run still pairs every run.
    res_any = ef.measure_paired_models(con, dict(m, b_any_run=True))
    assert sum(len(v) for v in res_any["paired_diffs"].values()) == 6


# 3 -------------------------------------------------------------------------

def test_family_recalibration_reads_shadowed_groups(tmp_path):
    """Applied groups so far are DR Phase 3+ (none resolved); shadowed ACE
    groups wrote <m>__recal beside <m>. The measure reads both."""
    con = _db(tmp_path)
    for i in range(3):
        qid = f"q{i}"
        _q(con, qid)
        con.execute("INSERT INTO forecasts_raw VALUES ('fc_1', ?, 'gpt-6-luna__recal', 1, 1, 1.0, NULL, NULL, FALSE)",
                    [qid])
        _score(con, qid, "gpt-6-luna", "fc_1", 0.30)
        _score(con, qid, "gpt-6-luna__recal", "fc_1", 0.25)
        _score(con, qid, "gpt-6-luna__recal_rel", "fc_1", 0.99)   # never read
    m = dict(_register_entry("family_recalibration")["measure"])
    assert m.get("shadow_suffix") == "__recal"
    res = ef.measure_paired_suffix(con, m)
    assert len(res["paired_diffs"]) == 3
    assert all(abs(v + 0.05) < 1e-9 for vals in res["paired_diffs"].values() for v in vals)
    assert res["stamped"] == 3


# 4 -------------------------------------------------------------------------

def _selection(con, live_on_track, decisions):
    con.execute("CREATE TABLE prompt_lane_selection (run_id TEXT, mode TEXT, lanes_json TEXT, "
                "opus_lanes_json TEXT, decisions_json TEXT, live_on_track_json TEXT, "
                "created_at TIMESTAMP, is_test BOOLEAN)")
    con.execute("INSERT INTO prompt_lane_selection VALUES ('fc_9', 'gated', '[]', '[]', ?, ?, now(), FALSE)",
                [json.dumps(decisions), json.dumps(live_on_track)])


def test_a_lane_the_gate_left_out_reads_not_running(tmp_path):
    con = _db(tmp_path)
    why = "Track 1 member weights are all below 0.15"
    _selection(con, {"ace_short": {"1": [], "2": []}},
               {"ace_short": {"slots": [{"provider": "google", "track": "1", "reason": why},
                                        {"provider": "google", "track": "2", "reason": "excluded on all months"}]}})
    e = _entry(id="ace_short_flash", first_run={"date": "2026-12-13"},
               measure={"kind": "lane", "variant": "ace_short", "vs_variant": "ace_v2b",
                        "provider": "google", "score_type": "crps"})
    rows = ef.followup_rows(con, {"experiments": [e]}, today=TODAY)
    r = next(x for x in rows if x["id"] == "ace_short_flash")
    assert r["next_action"] == "not_running"
    assert why in r["note"] and "excluded on all months" in r["note"]
    assert not [i for i in ef.cycle_issues(rows) if "ace_short_flash" in i["id"]]


def test_a_lane_on_an_unregistered_model_and_track_is_reported(tmp_path):
    con = _db(tmp_path)
    _q(con, "q1", track=1)
    con.execute("INSERT INTO forecasts_raw VALUES ('fc_9', 'q1', 'claude-opus-5-5__lane_ace_dated', 1, 1, 1.0, "
                "'ace_dated', NULL, FALSE)")
    reg = {"experiments": [_entry(id="ace_dated_flash", measure={
        "kind": "lane", "variant": "ace_dated", "vs_variant": "ace_v2b", "provider": "google",
        "score_type": "crps"})]}
    un = [r for r in ef.followup_rows(con, reg, today=TODAY) if r["next_action"] == "unregistered"]
    assert any("ace_dated" in r["id"] and "claude-opus-5-5" in r["id"] and "track1" in r["id"] for r in un)


# 5 -------------------------------------------------------------------------

def test_an_absent_table_is_said_in_words(tmp_path):
    con = _db(tmp_path)
    e = _entry(measure={"kind": "count_sql", "sql": "SELECT 'a', COUNT(*) FROM local_news_signal"})
    r = ef.evaluate_entry(con, e, today=TODAY)
    assert "CatalogException" not in (r["note"] or "")
    assert "local_news_signal is not in this database" in r["note"]
    e2 = _entry(measure={"kind": "paired_sql", "a": "x", "b": "y",
                         "sql": "SELECT iso3, 1, 2 FROM escalation_outcomes"})
    r2 = ef.evaluate_entry(con, e2, today=TODAY)
    assert "CatalogException" not in (r2["note"] or "")
    assert "escalation_outcomes is not in this database" in r2["note"]


# 6 -------------------------------------------------------------------------

def _rows(n_onset, n_esc, *, before=1):
    rows = []
    for i in range(n_onset):
        rows.append(ee.Row(iso3=f"O{i:02d}", month="2024-05", region="x", onset_at_risk=True,
                           onset=True, onset_first="2024-06"))
    for i in range(n_esc):
        rows.append(ee.Row(iso3=f"E{i:02d}", month="2025-01", region="x", esc_at_risk=True,
                           escalation=True, escalation_first="2025-02"))
    for i in range(before):   # an episode before the test period never counts
        rows.append(ee.Row(iso3=f"P{i:02d}", month="2019-01", region="x", onset_at_risk=True,
                           onset=True, onset_first="2019-02"))
    return rows


def test_escalation_signals_count_episodes_and_wait_on_the_smaller(tmp_path):
    con = _db(tmp_path)
    e = _register_entry("escalation_acled_event_features")
    assert e["measure"]["kind"] == "episodes"
    e = dict(e, measure=dict(e["measure"], coverage_sql=None))
    r = ef.evaluate_entry(con, e, today=TODAY, cache={"rows": _rows(4, 9)})
    assert (r["n_a"], r["n_b"]) == (4, 9)
    assert r["next_action"] == "wait"
    r2 = ef.evaluate_entry(con, e, today=TODAY, cache={"rows": _rows(10, 12)})
    assert r2["next_action"] == "decide_now"


def test_episodes_count_only_the_months_the_signal_covers(tmp_path):
    con = _db(tmp_path)
    con.execute("CREATE TABLE feat (iso3 TEXT, ym TEXT)")
    con.execute("INSERT INTO feat VALUES ('O00', '2024-04'), ('E00', '2024-12')")
    m = {"kind": "episodes", "coverage_sql": "SELECT iso3, ym FROM feat"}
    res = ef.measure_episodes(con, m, cache={"rows": _rows(4, 9)})
    assert res["counts"] == {"onset": 1, "escalation": 1}
    res = ef.measure_episodes(con, dict(m, split="long"), cache={"rows": _rows(4, 9)})
    assert res["test_start"] == "2020-01"


# 7 -------------------------------------------------------------------------

def test_paired_sql_with_an_empty_join_reads_the_treatments_own_rows(tmp_path):
    con = _db(tmp_path)
    con.execute("CREATE TABLE escalation_screen (iso3 TEXT, month TEXT, event TEXT, probability DOUBLE)")
    con.execute("INSERT INTO escalation_screen SELECT 'AFG', '2026-12', 'onset', 0.1 FROM range(198)")
    con.execute("CREATE TABLE escalation_outcomes (iso3 TEXT, month TEXT, event TEXT, outcome INTEGER, "
                "screen_probability DOUBLE, pool_calibrated DOUBLE)")
    e = _register_entry("escalation_screen")
    r = ef.evaluate_entry(con, e, today=TODAY)
    assert r["stamped_rows"] == 198
    assert r["next_action"] == "wait"
