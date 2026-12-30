# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""The follow-up for batch 3 lanes (Dec 2026): each variant paired with
ace_v2b as well as with production, cost and latency per call, and every
known lane listed with whether it ran live and why not."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import duckdb
import pytest
import yaml

from scripts.ai_bundle import experiment_followup as ef

ROOT = Path(__file__).resolve().parents[3]
FLASH = "gemini-3.8-flash"


def _db(tmp_path):
    con = duckdb.connect(str(tmp_path / "f.duckdb"))
    con.execute("CREATE TABLE questions (question_id TEXT, hazard_code TEXT, metric TEXT, track INTEGER, "
                "window_start_date DATE, is_test BOOLEAN)")
    con.execute("CREATE TABLE resolutions (question_id TEXT, horizon_m INTEGER, value DOUBLE)")
    con.execute("CREATE TABLE scores (question_id TEXT, horizon_m INTEGER, model_name TEXT, run_id TEXT, "
                "score_type TEXT, value DOUBLE, is_test BOOLEAN)")
    con.execute("CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT, "
                "month_index INTEGER, bucket_index INTEGER, probability DOUBLE, prompt_variant TEXT, "
                "reasoning_trace_json TEXT, is_test BOOLEAN)")
    con.execute("CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, model_name TEXT, "
                "is_test BOOLEAN)")
    con.execute("CREATE TABLE llm_calls (call_type TEXT, model_name TEXT, cost_usd DOUBLE, elapsed_ms INTEGER, "
                "error_text TEXT, is_test BOOLEAN)")
    return con


def _add(con, qid, scores):
    con.execute("INSERT INTO questions VALUES (?, 'ACE', 'FATALITIES', 1, DATE '2026-12-01', FALSE)", [qid])
    con.execute("INSERT INTO resolutions VALUES (?, 1, 10)", [qid])
    for name, val in scores.items():
        con.execute("INSERT INTO scores VALUES (?, 1, ?, 'fc_1', 'crps', ?, FALSE)", [qid, name, val])
        trace = {"updates": [{"signal": "[A1] x"}], "lane_check": {"groups": ["A"]}} if "dated" in name else {}
        con.execute("INSERT INTO forecasts_raw VALUES ('fc_1', ?, ?, 1, 1, 1.0, NULL, ?, FALSE)",
                    [qid, name, json.dumps(trace)])


def test_a_variant_is_read_against_v2b_and_production(tmp_path):
    con = _db(tmp_path)
    for i in range(3):
        _add(con, f"q{i}", {FLASH: 0.30, f"{FLASH}__lane_ace_v2b": 0.20, f"{FLASH}__lane_ace_dated": 0.15})
    con.execute("INSERT INTO llm_calls VALUES ('spd_lane_ace_dated', ?, 0.01, 2000, NULL, FALSE)",
                [f"{FLASH}__lane_ace_dated"])
    m = {"kind": "lane", "variant": "ace_dated", "provider": "google", "score_type": "crps"}
    vs = ef.measure_lane(con, {**m, "vs_variant": "ace_v2b"})
    prod = ef.measure_lane(con, m)
    assert list(vs["by_arm"]) == ["lane", "ace_v2b"]
    assert sum(sum(v) for v in vs["paired_diffs"].values()) == pytest.approx(-0.15)
    assert sum(sum(v) for v in prod["paired_diffs"].values()) == pytest.approx(-0.45)
    rows = {r["variant"]: r for r in ef.lane_rows(con)}
    d = rows["ace_dated"]
    assert d["rps_diff_vs_v2b"] == pytest.approx(-0.05) and d["n_pairs_vs_v2b"] == 3
    assert d["rps_diff"] == pytest.approx(-0.15)
    assert d["share_updates_citing_group_a"] == 1.0
    assert d["mean_cost_usd"] == pytest.approx(0.01) and d["mean_latency_ms"] == pytest.approx(2000)
    # Every known lane gets a line, with or without data.
    assert set(ef.KNOWN_LANES) <= set(rows)
    assert rows["ace_blind_text"]["n_pairs"] == 0
    assert rows["ace_blind_text"]["live_status"].startswith("not live: no forecaster run")


def test_live_status_reads_the_newest_selection(tmp_path):
    con = _db(tmp_path)
    con.execute("CREATE TABLE prompt_lane_selection (run_id TEXT, mode TEXT, lanes_json TEXT, "
                "opus_lanes_json TEXT, decisions_json TEXT, hindcast_run_id TEXT, cap_usd DOUBLE, "
                "projected_usd DOUBLE, created_at TIMESTAMP, is_test BOOLEAN)")
    dec = {"ace_short": {"live_on": ["google", "anthropic"], "reason": "ok"},
           "ace_dated": {"live_on": [], "verdict": "excluded", "reason": "entirely worse than ace_v2b at 90%"},
           "ace_hitrates": {"live_on": ["google"], "reason": "ok"}}
    con.execute("INSERT INTO prompt_lane_selection VALUES ('fc_9', 'ranked', '[]', '[]', ?, NULL, 8, 6, now(), FALSE)",
                [json.dumps(dec)])
    assert ef.lane_live_status(con, "ace_short", "anthropic").startswith("live on Opus")
    assert "entirely worse" in ef.lane_live_status(con, "ace_dated", "google")
    assert ef.lane_live_status(con, "ace_hitrates", "anthropic").startswith("not live: runs on flash only")


def test_every_batch3_variant_is_registered_against_v2b():
    reg = yaml.safe_load((ROOT / "docs/experiments_register.yml").read_text(encoding="utf-8"))
    by_variant = {}
    for e in reg["experiments"]:
        m = e.get("measure") or {}
        if m.get("kind") == "lane":
            by_variant.setdefault(m["variant"], []).append(e)
    from forecaster.prompt_lanes import BATCH3_LANES

    for v in BATCH3_LANES:
        entries = by_variant.get(v)
        assert entries, v
        for e in entries:
            rule = e["stopping_rule"]
            assert rule["min_n_per_arm"] == 60 and rule["early"]["n"] == 40
            # Opus gathers 14 to 18 pairs a month: its review moved to July (owner, 30 Dec 2026).
            opus = e["measure"].get("provider") == "anthropic"
            assert rule["review_by"] == ("2027-07-15" if opus else "2027-05-15")
        assert any(e["measure"].get("vs_variant") in ("ace_v2b", "ace_short") for e in entries), v


def test_blind_rows_live(tmp_path):
    con = _db(tmp_path)
    good = [0, 0, 0, 1, 0, 0, 0]
    bad = [1, 0, 0, 0, 0, 0, 0]
    con.execute("DELETE FROM forecasts_raw")
    for i in range(4):
        qid = f"b{i}"
        con.execute("INSERT INTO questions VALUES (?, 'ACE', 'FATALITIES', 1, DATE '2026-12-01', FALSE)", [qid])
        con.execute("INSERT INTO resolutions VALUES (?, 1, 50)", [qid])  # bucket 25-<100 (index 3)
        for name, vec in ((f"{FLASH}__lane_ace_v2b", good), (f"{FLASH}__lane_ace_blind_numbers", good),
                          (f"{FLASH}__lane_ace_blind_text", bad), (FLASH, good), ("claude-opus-5-5", bad)):
            for b, p in enumerate(vec, start=1):
                con.execute("INSERT INTO forecasts_raw VALUES ('fc_1', ?, ?, 1, ?, ?, NULL, NULL, FALSE)",
                            [qid, name, b, float(p)])
    rows = {r["comparison"]: r for r in ef.blind_rows(con)}
    assert rows["numbers_minus_full"]["mean"] == pytest.approx(0.0)
    assert rows["text_minus_full"]["mean"] > 0 and rows["text_minus_full"]["n_pairs"] == 4
    assert any(k.startswith("error_corr_members:") for k in rows)


def test_prompt_lanes_reports_the_gate_per_track(tmp_path):
    con = _db(tmp_path)
    from forecaster import lane_selection as ls

    ls.ensure_tables(con)
    dec = {"ace_v2b": {"live_on": ["anthropic"], "live_on_track": {"1": ["anthropic"], "2": []},
                       "gate": {"1": {"status": "passes", "reason": "not worse"},
                                "2": {"status": "fails", "reason": "worse than ref_pool_v2 on break months"}},
                       "slots": [{"provider": "google", "track": "2", "reason": "worse than ref_pool_v2"}]}}
    con.execute("INSERT INTO prompt_lane_selection (run_id, mode, lanes_json, opus_lanes_json, decisions_json, "
                "cap_usd, projected_usd, created_at, is_test) VALUES ('fc_9', 'gated', '[]', '[]', ?, 8, 6, now(), FALSE)",
                [json.dumps(dec)])
    assert ef.lane_gate(con, "ace_v2b", 2) == ("fails", "worse than ref_pool_v2 on break months")
    # A fixed lane is no longer live unconditionally once the gate exists.
    assert ef.lane_live_status(con, "ace_v2b", "google", 2).startswith("not live on track 2")
    assert ef.lane_live_status(con, "ace_v2b", "anthropic", 1).startswith("live on Opus on track 1")
    rows = {r["variant"]: r for r in ef.lane_rows(con)}
    assert "track 2: fails" in rows["ace_v2b"]["gate"]


OPUS = "claude-opus-5-5"


def _new_prompt(con, qids):
    """Production on these questions was sent ace_v2b (Track 1 from Jan 2027)."""
    con.execute("ALTER TABLE forecasts_raw ADD COLUMN IF NOT EXISTS rc_guidance TEXT")
    for q in qids:
        con.execute("UPDATE forecasts_raw SET rc_guidance = 'v2b_facts' WHERE question_id = ? "
                    "AND NOT contains(model_name, '__lane_')", [q])


def test_the_new_prompt_is_judged_against_the_old_one_on_the_same_model(tmp_path):
    con = _db(tmp_path)
    # December: old prompt in production. January: new prompt, corrected or not.
    _add(con, "dec", {OPUS: 0.90, f"{OPUS}__lane_ace_v2b": 0.10})
    _add(con, "jan", {OPUS: 0.50, f"{OPUS}__raw": 0.20, f"{OPUS}__lane_ace_legacy": 0.30})
    _add(con, "kept_old", {OPUS: 0.70, f"{OPUS}__lane_ace_legacy": 0.70})
    _new_prompt(con, ["jan"])
    entry = {e["id"]: e for e in yaml.safe_load(
        (ROOT / "docs/experiments_register.yml").read_text(encoding="utf-8"))["experiments"]}["ace_v2b_live_t1"]
    got = ef.measure_lane(con, entry["measure"])
    # New minus old, uncorrected, and only where production was sent the new one.
    assert set(got["paired_diffs"]) == {"jan"}
    assert sum(got["paired_diffs"]["jan"]) == pytest.approx(-0.10)
    assert entry["stopping_rule"]["min_n_per_arm"] == 60 and entry["stopping_rule"]["early"]["n"] == 40


def test_a_lane_is_read_against_the_v2b_answer_wherever_it_was_given(tmp_path):
    con = _db(tmp_path)
    _add(con, "dec", {OPUS: 0.90, f"{OPUS}__lane_ace_v2b": 0.10, f"{OPUS}__lane_ace_dated": 0.15})
    _add(con, "jan", {OPUS: 0.50, f"{OPUS}__raw": 0.20, f"{OPUS}__lane_ace_dated": 0.22})
    _new_prompt(con, ["jan"])
    m = {"kind": "lane", "variant": "ace_dated", "provider": "anthropic", "score_type": "crps"}
    vs = ef.measure_lane(con, {**m, "vs_variant": "ace_v2b"})["paired_diffs"]
    assert {q: round(sum(v), 6) for q, v in vs.items()} == {"dec": 0.05, "jan": 0.02}
    # Against production, only the months production was sent the old prompt.
    assert set(ef.measure_lane(con, m)["paired_diffs"]) == {"dec"}
    # The CSV never averages the two together.
    rows = [r for r in ef.lane_rows(con) if r["variant"] == "ace_dated" and r["n_pairs"]]
    assert {r["production_prompt"] for r in rows} == {"legacy", "ace_v2b"}
