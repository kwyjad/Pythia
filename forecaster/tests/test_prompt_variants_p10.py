# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Prompt 10 Parts D to F (Dec 2026): the count history, the track record and
ace_v3, each reading only what was known on the forecast date."""

from __future__ import annotations

import json
from datetime import date

import duckdb
import pytest

from forecaster import prompt_variants_p10 as p10


def _acled(con, iso="SDN", months=48, start=(2022, 1), value=lambda k: 30 + (k % 5) * 20):
    con.execute("CREATE TABLE IF NOT EXISTS acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities DOUBLE, "
                "updated_at TIMESTAMP)")
    y0, m0 = start
    for k in range(months):
        t = y0 * 12 + m0 - 1 + k
        y, m = t // 12, t % 12 + 1
        ny, nm = (y, m + 1) if m < 12 else (y + 1, 1)
        con.execute("INSERT INTO acled_monthly_fatalities VALUES (?, ?, ?, ?)",
                    [iso, f"{y}-{m:02d}-01", value(k), f"{ny}-{nm:02d}-20"])


def test_count_history_reads_only_settled_months_and_names_the_tally():
    con = duckdb.connect()
    _acled(con)                       # 2022-01 .. 2025-12
    block = p10.count_history_block(con, "SDN", "2024-07", date(2024, 6, 13))
    assert block and "ACLED months 2022-01 to 2024-05" in block      # May had settled by 13 June
    assert "2025" not in block                                          # nothing after the forecast date
    assert "stayed in its bucket" in block and "Typical monthly swing" in block
    assert "past months most like 2024-05" in block
    assert p10.TALLY_LINE.strip() in block


def test_analogues_end_three_months_before_the_level():
    series = {f"2023-{m:02d}": float(10 * m) for m in range(1, 13)}
    an = p10.analogues(series, {}, "2023-12")
    assert an and all(ym <= "2023-08" for ym, _v, _a in an)
    assert all(len(after) == 3 for _ym, _v, after in an)


def _scores_db():
    con = duckdb.connect()
    con.execute("CREATE TABLE questions (question_id TEXT, iso3 TEXT, hazard_code TEXT, metric TEXT, "
                "window_start_date DATE, is_test BOOLEAN)")
    con.execute("CREATE TABLE resolutions (question_id TEXT, horizon_m INTEGER, value DOUBLE)")
    con.execute("CREATE TABLE scores (question_id TEXT, horizon_m INTEGER, score_type TEXT, model_name TEXT, "
                "value DOUBLE, run_id TEXT)")
    con.execute("CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, model_name TEXT, month_index INTEGER, "
                "bucket_index INTEGER, probability DOUBLE, created_at TIMESTAMP)")
    con.execute("CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT, month_index INTEGER, "
                "bucket_index INTEGER, probability DOUBLE)")
    con.execute("CREATE TABLE baseline_scored_forecasts (question_id TEXT, horizon_m INTEGER, model_name TEXT, "
                "spd_json TEXT)")
    vec = [0.05, 0.05, 0.1, 0.6, 0.1, 0.05, 0.05]
    pool = [0.02, 0.03, 0.15, 0.5, 0.2, 0.05, 0.05]
    for i, wym in enumerate(["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-10-01"]):
        q = f"SDN_ACE_FATALITIES_{wym[:7]}"
        run = f"fc_{i}"
        con.execute("INSERT INTO questions VALUES (?, 'SDN', 'ACE', 'FATALITIES', ?, FALSE)", [q, wym])
        con.execute("INSERT INTO resolutions VALUES (?, 1, 40)", [q])
        con.execute("INSERT INTO scores VALUES (?, 1, 'crps', 'claude-opus-5-5', 0.05, ?)", [q, run])
        con.execute("INSERT INTO scores VALUES (?, 1, 'crps', '__ext_ref_pool_v2', 0.04, NULL)", [q])
        con.execute("INSERT INTO baseline_scored_forecasts VALUES (?, 1, '__ext_ref_pool_v2', ?)", [q, json.dumps(pool)])
        for b, p in enumerate(vec, start=1):
            con.execute("INSERT INTO forecasts_raw VALUES (?, ?, 'claude-opus-5-5', 1, ?, ?)", [run, q, b, p])
        y, m = int(wym[:4]), int(wym[5:7])
        con.execute("INSERT INTO forecasts_ensemble VALUES (?, ?, 'x', 1, 1, 1.0, ?)",
                    [run, q, f"{y if m > 1 else y - 1}-{(m - 1) or 12:02d}-13"])
    return con


def test_the_track_record_shows_only_forecasts_resolved_before_the_date():
    con = _scores_db()
    block = p10.track_record_block(con, "claude-opus-5-5", "SDN", date(2026, 6, 13))
    # Jan..Apr windows resolved by 11 May at the latest; the October window had not
    assert block and "YOUR TRACK RECORD ON SDN" in block
    assert block.count("Forecast of") == 4 and "2026-10" not in block
    assert "reference pool scored 0.040" in block


def test_under_three_on_the_country_the_record_is_summarised_across_questions():
    con = _scores_db()
    block = p10.track_record_block(con, "claude-opus-5-5", "SDN", date(2026, 3, 13))   # Jan, Feb settled
    assert block and "fewer than 3 resolved forecasts" in block
    assert "more probability than the reference pool" in block
    assert p10.track_record_block(con, "nobody", "SDN", date(2026, 6, 13)) is None


def test_v3_keeps_only_new_evidence_and_adds_early_signals():
    from forecaster.prompt_lanes import ANCHOR_BLOCK_END
    from forecaster.prompt_variants import METHOD_START, OUTPUT_END, OUTPUT_START

    text = ("Your task is to produce a six-month PROBABILITY DISTRIBUTION over x\n\n"
            "BASE-RATE DISTRIBUTION (your Step 1 prior):\n  Month 1: ...\n" + ANCHOR_BLOCK_END
            + METHOD_START + "old method\n" + OUTPUT_START + "old output\n" + OUTPUT_END)
    items = [{"id": "i1", "section": "grounding", "text": "Fighting in May", "start": "2026-05-03", "end": "2026-05-03",
              "confidence": "high", "kind": "event"},
             {"id": "i2", "section": "grounding", "text": "Clashes on 2 July", "start": "2026-07-02", "end": "2026-07-02",
              "confidence": "high", "kind": "event"}]
    block, ids = p10.render_new_evidence(items, "2026-05")
    assert "Clashes on 2 July" in block and "Fighting in May" not in block and ids == {"i2": "B1"}
    data = {"early_block": "EARLY SIGNALS: none.\n\n", "nowcast_line": "NOWCAST: none.\n\n", "level_ym": "2026-05"}
    applied: list = []
    out = p10.apply_v3(text, data, applied)
    assert "move_call" in out and "EARLY SIGNALS" in out and "NOWCAST" in out
    assert "v3_step_note" in applied and "v3_early_nowcast" in applied
    assert "v3_early_nowcast" in p10.expected_for("ace_v3", data)


def test_live_only_lanes_are_never_hindcast_and_gather_live_evidence():
    from forecaster import lane_selection as ls
    from pythia.tools import hindcast as hc

    assert "ace_track_record" not in hc.resolve_variants("all")
    assert "ace_v3_plus" not in hc.resolve_variants("ace_v3_plus,ace_v3")
    rows = [{"variant": "ace_v3", "model": "gemini-3.8-flash", "track": "all", "comparison": "ace_v2b",
             "n_pairs": 40, "rps_diff": -0.001, "lo90": -0.003, "hi90": 0.001}]
    sel = ls.decide(candidates=["ace_v3", "ace_track_record"], hindcast_rows=rows, live={},
                    call_usd={"google": 0.01, "anthropic": 0.05}, n_questions={}, cap_usd=10.0,
                    opus_fallback=[], live_only=["ace_track_record"], explore_cap_usd=1.0,
                    n_by_track={"google": {"1": 10, "2": 10}})
    # prompt 10b: a live-only lane has no hindcast evidence, so it runs inside
    # the explore budget only, and says why.
    d = sel["decisions"]["ace_track_record"]
    assert d["verdict"] == "explore" and "live only" in d["reason"]
    assert "ace_track_record" in sel["lanes"]


def test_the_four_lanes_are_registered_everywhere():
    from forecaster.prompt_lanes import BATCH3_LANES
    from forecaster.prompt_variants import APPLIERS, VARIANTS
    from scripts.ai_bundle.experiment_followup import KNOWN_LANES

    for v in p10.P10_LANES:
        assert v in BATCH3_LANES and v in VARIANTS and v in APPLIERS and v in KNOWN_LANES
