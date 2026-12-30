# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""The hindcast harness (Dec 2026): eligibility, no search, pairing, the leak flag."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime

import duckdb
import pytest

from pythia.tools import hindcast as hc


def test_first_eligible_month_is_a_month_after_the_cutoff_month():
    assert hc.first_eligible_month("2026-06") == "2026-08"
    assert hc.horizon_eligible("2026-08", "2026-06")
    assert not hc.horizon_eligible("2026-07", "2026-06")
    assert not hc.horizon_eligible("2027-01", None)


def test_cutoffs_carry_their_source():
    cuts = hc.knowledge_cutoffs()
    for model, entry in cuts.items():
        assert entry.get("cutoff") and str(entry.get("source", "")).startswith("https://"), model


def test_no_search_in_any_hindcast_call(monkeypatch):
    for k in hc.NO_SEARCH_ENV:
        monkeypatch.setenv(k, "1")
    hc.ensure_no_search()
    assert all(os.environ[k] == "0" for k in hc.NO_SEARCH_ENV)
    from forecaster.self_search import self_search_enabled

    assert not self_search_enabled()


def test_parse_probs_maps_month_labels_to_horizons():
    text = json.dumps({"spds": {"2026-12": {"probs": [0.5, 0.5]}, "2027-01": {"probs": [1, 3]}},
                       "reasoning_trace": {"prior": {"spd": [0.2, 0.8]}, "updates": []}})
    probs, trace = hc.parse_probs(text, "2026-12", 2)
    assert probs[1] == pytest.approx([0.5, 0.5]) and probs[2] == pytest.approx([0.25, 0.75])
    assert trace["updates"] == []


def _db(tmp_path):
    con = duckdb.connect(str(tmp_path / "h.duckdb"))
    con.execute("CREATE TABLE questions (question_id TEXT, iso3 TEXT, hazard_code TEXT, metric TEXT, "
                "track INTEGER, window_start_date DATE, is_test BOOLEAN)")
    con.execute("CREATE TABLE resolutions (question_id TEXT, horizon_m INTEGER, value DOUBLE)")
    con.execute("CREATE TABLE llm_calls (call_id TEXT, run_id TEXT, question_id TEXT, model_id TEXT, "
                "call_type TEXT, phase TEXT, prompt_text TEXT, error_text TEXT, timestamp TIMESTAMP, "
                "is_test BOOLEAN)")
    con.execute("CREATE TABLE scores (question_id TEXT, horizon_m INTEGER, model_name TEXT, run_id TEXT, "
                "score_type TEXT, value DOUBLE)")
    return con


def _add(con, qid, window, run="fc_2", model="claude-opus-5-5"):
    con.execute("INSERT INTO questions VALUES (?, 'SDN', 'ACE', 'FATALITIES', 1, ?, FALSE)", [qid, window])
    for h in (1, 2):
        con.execute("INSERT INTO resolutions VALUES (?, ?, 1500)", [qid, h])
    prompt = "x" * 1200 + "\n\nCALIBRATION NOTE FOR THIS MODEL (auto)\nnote"
    con.execute("INSERT INTO llm_calls VALUES (?, ?, ?, ?, 'spd_v2', 'spd_v2', ?, NULL, ?, FALSE)",
                [f"c-{qid}-{run}", run, qid, model, prompt, datetime(2026, 7, 15)])


def test_sources_take_the_latest_run_and_drop_the_member_note(tmp_path):
    con = _db(tmp_path)
    _add(con, "q1", "2026-08-01", run="fc_1")
    con.execute("INSERT INTO llm_calls VALUES ('c2', 'fc_2', 'q1', 'gpt', 'spd_v2', 'spd_v2', ?, NULL, ?, FALSE)",
                ["y" * 1200, datetime(2026, 7, 20)])
    srcs = hc.load_sources(con, hazard="ACE", metric="FATALITIES", prefer_model="claude-opus-5-5")
    assert len(srcs) == 1 and srcs[0].run_id == "fc_2"
    _add(con, "q2", "2026-08-01", run="fc_3")
    srcs = {s.question_id: s for s in hc.load_sources(con, hazard="ACE", metric="FATALITIES")}
    assert "CALIBRATION NOTE" not in srcs["q2"].prompt


def test_the_control_is_the_old_prompt_for_a_question_sent_the_new_one(tmp_path):
    # From January 2027 Track 1 members are sent ace_v2b: the control must stay
    # the old prompt, read from what the run stored, never rebuilt.
    from pythia import conflict_prompt as cp

    con = _db(tmp_path)
    _add(con, "old", "2026-08-01")
    for qid in ("new", "lost"):
        _add(con, qid, "2027-02-01", run="fc_9")
        con.execute("UPDATE llm_calls SET prompt_text = ? WHERE question_id = ?",
                    ["n" * 1200 + cp.V2B_MARKER, qid])
    cp.store(con, run_id="fc_9", question_id="new", version=cp.V2B, prompt=("N", "n"), legacy=("OLD ", "TEXT"))
    dropped = {}
    srcs = {s.question_id: s for s in hc.load_sources(con, hazard="ACE", metric="FATALITIES", dropped=dropped)}
    assert set(srcs) == {"old", "new"}
    assert srcs["old"].sent_version == "legacy" and srcs["old"].prompt.startswith("x")
    assert srcs["new"].sent_version == "ace_v2b" and srcs["new"].prompt == "OLD TEXT"
    assert sum(dropped.values()) == 1
    assert hc.source_prompt_version(json.dumps({"source_prompt_version": "ace_v2b"})) == "ace_v2b"
    assert hc.source_prompt_version(None) == hc.source_prompt_version("{}") == "legacy"


def test_plan_counts_eligible_horizons_and_skips_undocumented_models(tmp_path, monkeypatch):
    con = _db(tmp_path)
    _add(con, "q1", "2026-07-01")  # horizons 2026-07 (no) and 2026-08 (yes)
    monkeypatch.setattr(hc, "knowledge_cutoffs", lambda: {"claude-opus-5-5": {"cutoff": "2026-06", "source": "https://x"}})
    monkeypatch.setattr(hc, "variant_prompt", lambda con, src, v: (src.prompt + v, {"variant": v}))
    jobs, rep = hc.plan(con, variants=["ace_v2a"], models=["claude-opus-5-5", "gemini-3.8-flash"],
                        hazard="ACE", metric="FATALITIES")
    assert rep["models"]["claude-opus-5-5"]["eligible_question_horizons"] == 1
    assert rep["models"]["gemini-3.8-flash"]["reason"].startswith("no documented")
    assert sorted(j.variant for j in jobs) == ["ace_v2a", "control"]
    assert all(j.horizons == [2] for j in jobs)


def test_sync_run_writes_only_hindcast_rows_and_summarises(tmp_path, monkeypatch):
    con = _db(tmp_path)
    _add(con, "q1", "2026-08-01")
    con.execute("INSERT INTO scores VALUES ('q1', 1, 'claude-opus-5-5', 'fc_2', 'crps', 0.5)")
    con.execute("INSERT INTO scores VALUES ('q1', 2, 'claude-opus-5-5', 'fc_2', 'crps', 0.5)")
    monkeypatch.setattr(hc, "knowledge_cutoffs", lambda: {"claude-opus-5-5": {"cutoff": "2026-06", "source": "https://x"}})
    monkeypatch.setattr(hc, "variant_prompt", lambda con, src, v: (src.prompt + v, {"variant": v}))
    jobs, _ = hc.plan(con, variants=["ace_v2a"], models=["claude-opus-5-5"], hazard="ACE", metric="FATALITIES")

    async def fake_call(ms, prompt):
        # 1500 deaths is the top bucket; the variant is right, the control wrong.
        top = [0, 0, 0, 0, 0, 0, 1] if prompt.endswith("ace_v2a") else [1, 0, 0, 0, 0, 0, 0]
        return json.dumps({"spds": {"2026-08": {"probs": top}, "2026-09": {"probs": top}},
                           "reasoning_trace": {"prior": {"spd": top}, "updates": []}}), {"cost_usd": 0.01}, ""

    stats = asyncio.run(hc._run_sync(jobs, call=fake_call, con=con, run_id="hc_t", k=7, max_usd=1.0))
    assert stats["ok"] == 2
    assert con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'forecasts_raw'").fetchone()[0] == 0
    rows = hc.summarize(con)
    r = rows[0]
    assert r["variant"] == "ace_v2a" and r["n_eligible_pairs"] == 2
    assert r["rps_diff_vs_control"] < 0
    assert r["share_no_update"] == 1.0
    assert r["leak_flag"] == ""  # the control scored worse than the live 0.5, not better


def test_cap_stops_calls(tmp_path, monkeypatch):
    con = _db(tmp_path)
    _add(con, "q1", "2026-08-01")
    monkeypatch.setattr(hc, "knowledge_cutoffs", lambda: {"claude-opus-5-5": {"cutoff": "2026-06", "source": "https://x"}})
    monkeypatch.setattr(hc, "variant_prompt", lambda con, src, v: (src.prompt, {}))
    monkeypatch.setattr(hc, "_cost", lambda *a, **k: 5.0)
    jobs, _ = hc.plan(con, variants=["ace_v2a"], models=["claude-opus-5-5"], hazard="ACE", metric="FATALITIES")

    async def boom(ms, prompt):
        raise AssertionError("no call above the cap")

    stats = asyncio.run(hc._run_sync(jobs, call=boom, con=con, run_id="hc_t", k=7, max_usd=4.0))
    assert stats["stopped_by_cap"] == 2


def test_live_comparison_reads_the_model_that_answered_the_sent_prompt(tmp_path, monkeypatch):
    # The sent prompt was answered live by an OLDER model; the hindcast model
    # never forecast it live. The control must be compared with that live
    # forecast, and the summary must name it.
    con = _db(tmp_path)
    _add(con, "q1", "2026-08-01", model="claude-opus-5")
    for h in (1, 2):
        con.execute("INSERT INTO scores VALUES ('q1', ?, 'claude-opus-5', 'fc_2', 'crps', 0.9)", [h])
    monkeypatch.setattr(hc, "knowledge_cutoffs", lambda: {"claude-opus-5-5": {"cutoff": "2026-06", "source": "https://x"}})
    monkeypatch.setattr(hc, "variant_prompt", lambda con, src, v: (src.prompt + v, {"variant": v}))
    jobs, _ = hc.plan(con, variants=["ace_v2a"], models=["claude-opus-5-5"], hazard="ACE", metric="FATALITIES")
    top = [0, 0, 0, 0, 0, 0, 1]

    async def fake_call(ms, prompt):
        return json.dumps({"spds": {"2026-08": {"probs": top}, "2026-09": {"probs": top}}}), {"cost_usd": 0.01}, ""

    asyncio.run(hc._run_sync(jobs, call=fake_call, con=con, run_id="hc_t", k=7, max_usd=1.0))
    r = hc.summarize(con)[0]
    assert r["n_live_pairs"] == 2 and r["live_models"] == "claude-opus-5"
    assert r["control_minus_live"] < 0
    n = hc.export_rows(con, tmp_path / "rows.csv", "hc_t")
    assert n == con.execute("SELECT COUNT(*) FROM hindcast_forecasts").fetchone()[0] > 0
    assert (tmp_path / "rows.csv").read_text().startswith("hindcast_run_id")


def test_track2_live_comparison_reads_track2_flash():
    live = {("q", 1, "track2_flash", "fc_1"): 0.2}
    assert hc._live_score(live, "q", 1, "fc_1", "gemini-3.5-flash", 2) == (0.2, "track2_flash")
    assert hc._live_score(live, "q", 1, "fc_1", "gemini-3.5-flash", 1) == (None, None)
