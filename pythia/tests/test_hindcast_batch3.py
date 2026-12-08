# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""The hindcast harness with the batch 3 variants (Dec 2026): every variant
against ace_v2b, the move-call answer composed against the anchor as of the
forecast date, the dating pass run once per source, pooled-track rows."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime

import duckdb
import pytest

from pythia.tools import hindcast as hc

ANCHOR = {h: [0.02, 0.05, 0.2, 0.5, 0.15, 0.05, 0.03] for h in range(1, 7)}


def _db(tmp_path):
    con = duckdb.connect(str(tmp_path / "h.duckdb"))
    con.execute("CREATE TABLE questions (question_id TEXT, iso3 TEXT, hazard_code TEXT, metric TEXT, "
                "track INTEGER, window_start_date DATE, is_test BOOLEAN)")
    con.execute("CREATE TABLE resolutions (question_id TEXT, horizon_m INTEGER, value DOUBLE)")
    con.execute("CREATE TABLE llm_calls (call_id TEXT, run_id TEXT, question_id TEXT, model_id TEXT, "
                "call_type TEXT, phase TEXT, prompt_text TEXT, error_text TEXT, timestamp TIMESTAMP, "
                "is_test BOOLEAN)")
    return con


def _add(con, qid, track=1):
    con.execute("INSERT INTO questions VALUES (?, 'SDN', 'ACE', 'FATALITIES', ?, '2026-08-01', FALSE)", [qid, track])
    for h in (1, 2):
        con.execute("INSERT INTO resolutions VALUES (?, ?, 50)", [qid, h])  # bucket 25-<100
    prompt = ("x" * 1200 + "\n\nNatural-language question:\n\"q\"\n\nICG CRISISWATCH (newest edition held: June 2026):\n"
              "Sudan — fighting in June 2026.\n\nEND OF QUESTION DATA.")
    con.execute("INSERT INTO llm_calls VALUES (?, 'fc_2', ?, 'claude-opus-5-5', 'spd_v2', 'spd_v2', ?, NULL, ?, FALSE)",
                [f"c-{qid}", qid, prompt, datetime(2026, 7, 15)])


def test_resolve_variants():
    from forecaster.prompt_lanes import LANE_IDS

    from forecaster.prompt_variants_p10 import hindcast_allowed

    assert hc.resolve_variants("all") == [v for v in LANE_IDS if hindcast_allowed(v)]
    assert "ace_track_record" not in hc.resolve_variants("all")      # live only (prompt 10)
    assert hc.resolve_variants("ace_short,bogus") == ["ace_v2b", "ace_short"]
    assert hc.resolve_variants("ace_v2a") == ["ace_v2a"]


def test_parse_answer_composes_a_move_call():
    text = json.dumps({"move_call": {"month_1": [0, 0.1, 0.5, 0.3, 0.1], "month_3": [0, 0.1, 0.5, 0.3, 0.1]},
                       "signals": [], "point_estimate_month_1": 60, "reason": "r"})
    probs, trace = hc.parse_answer(text, "2026-08", 7, "ace_movecall", {"anchor_spds": ANCHOR})
    assert sorted(probs) == [1, 2, 3, 4, 5, 6]
    assert probs[6] == pytest.approx(ANCHOR[6])
    assert trace["updates"] == []  # no signal named: a no-update answer
    spd, _t = hc.parse_answer(json.dumps({"spds": {"2026-08": {"probs": [1, 0, 0, 0, 0, 0, 0]}},
                                          "reasoning_trace": {"updates": [{"signal": "[A2] x"}]}}),
                              "2026-08", 7, "ace_dated")
    assert spd[1][0] == 1.0 and _t["lane_check"]["groups"] == ["A"]


def test_every_variant_is_compared_with_v2b_and_tracks_are_pooled(tmp_path, monkeypatch):
    con = _db(tmp_path)
    _add(con, "q1", track=1)
    _add(con, "q2", track=2)
    monkeypatch.setattr(hc, "knowledge_cutoffs",
                        lambda: {"claude-opus-5-5": {"cutoff": "2026-06", "source": "https://x"}})

    def fake_prompt(con, src, v, dated=None):
        return src.prompt + "|" + v, {"variant": v, "_data": {"anchor_spds": ANCHOR}}

    monkeypatch.setattr(hc, "variant_prompt", fake_prompt)
    dating_calls = []

    async def fake_dating(ms, prompt):
        dating_calls.append(prompt)
        return json.dumps({"items": [{"id": "E1", "kind": "event", "start": "2026-06-10",
                                      "confidence": "high", "quote": "June 2026"}]}), {"cost_usd": 0.002}, None

    jobs, report = hc.plan(con, variants=["ace_v2b", "ace_short", "ace_dated", "ace_movecall"],
                           models=["claude-opus-5-5"], hazard="ACE", metric="FATALITIES",
                           dating_call=fake_dating)
    assert report["dating"]["sources"] == 2 and len(dating_calls) == 2
    assert report["dating"]["cost_usd"] == pytest.approx(0.004)
    assert {j.variant for j in jobs} == {"control", "ace_v2b", "ace_short", "ace_dated", "ace_movecall"}

    async def fake_call(ms, prompt):
        v = prompt.rsplit("|", 1)[-1]
        if v == "ace_movecall":
            return json.dumps({"move_call": {"month_1": [0, 0, 1, 0, 0], "month_3": [0, 0, 1, 0, 0]},
                               "signals": []}), {"cost_usd": 0.01}, ""
        good = [0, 0, 0, 1, 0, 0, 0]
        bad = [1, 0, 0, 0, 0, 0, 0]
        vec = good if v in ("ace_short", "ace_dated") else bad
        return json.dumps({"spds": {"2026-08": {"probs": vec}, "2026-09": {"probs": vec}},
                           "reasoning_trace": {"prior": {"spd": vec}, "updates": []}}), {"cost_usd": 0.01}, ""

    stats = asyncio.run(hc._run_sync(jobs, call=fake_call, con=con, run_id="hc_b3", k=7, max_usd=10.0))
    assert stats["ok"] == len(jobs)
    rows = {(r["variant"], str(r["track"])): r for r in hc.summarize(con)}
    assert ("ace_short", "all") in rows and ("ace_short", "1") in rows and ("ace_short", "2") in rows
    pooled = rows[("ace_short", "all")]
    assert pooled["n_pairs_vs_v2b"] == 4 and pooled["rps_diff_vs_v2b"] < 0
    assert rows[("ace_v2b", "all")]["rps_diff_vs_v2b"] is None
    assert rows[("ace_movecall", "all")]["rps_diff_vs_v2b"] < 0
    assert rows[("ace_short", "all")]["mean_cost_usd"] == pytest.approx(0.01)


def test_the_summary_round_trips_into_the_selection(tmp_path):
    from forecaster import lane_selection as ls

    rows = [{"variant": "ace_short", "model": "claude-opus-5-5", "track": "all", "n_eligible_pairs": 40,
             "n_questions": 20, "rps_diff_vs_control": -0.01, "lo90": -0.02, "hi90": 0.0,
             "rps_diff_vs_v2b": -0.002, "v2b_lo90": -0.004, "v2b_hi90": 0.001, "n_pairs_vs_v2b": 40}]
    hc.write_summary(rows, tmp_path / "hindcast_summary.csv")
    con = duckdb.connect(":memory:")
    assert ls.load_hindcast_summary_file(con, str(tmp_path / "hindcast_summary.csv"), "9") == 2
    hid, got = ls.latest_hindcast(con)
    assert hid == "gh9"
    v2b = [r for r in got if r["comparison"] == "ace_v2b"][0]
    assert v2b["n_pairs"] == 40 and v2b["lo90"] == pytest.approx(-0.004)


def test_a_member_without_a_key_keeps_its_configured_thinking(monkeypatch):
    from forecaster.prompt_variants import lower_thinking

    monkeypatch.setattr(hc, "_ensemble_specs", lambda: [])
    ms = hc._model_spec("claude-opus-5-5")
    assert ms.thinking == "high" and lower_thinking(ms) == "medium"


def test_the_hindcast_cap_admits_whole_sources_at_random_with_a_fixed_seed(monkeypatch):
    """Prompt 13 Part E: every lane is compared on the same sources, and a
    binding cap keeps a seeded random sample, not the oldest sources."""
    from types import SimpleNamespace

    from pythia.tools import hindcast as hc

    monkeypatch.setattr(hc, "_cost", lambda model_id, prompt, out_tokens=4000, batch=True: float(len(prompt)))
    jobs = []
    for i in range(20):
        src = SimpleNamespace(call_id=f"c{i:02d}", question_id=f"q{i}")
        for v, n in (("control", 3), ("ace_v2b", 3), ("ace_short", 1)):
            jobs.append(SimpleNamespace(src=src, model_id="claude-opus-5-5", variant=v, prompt="x" * n))
    kept, rep = hc.cap_by_source(jobs, max_usd=7 * 8 + 3)
    by_src = {}
    for j in kept:
        by_src.setdefault(j.src.call_id, set()).add(j.variant)
    # Whole sources only: every admitted source has all three arms, and the
    # 3 dollars left over does not buy a stray cheap lane.
    assert len(by_src) == 8 and all(v == {"control", "ace_v2b", "ace_short"} for v in by_src.values())
    assert rep["sources_admitted"] == 8 and rep["sources_dropped"] == 12
    # Not the oldest eight, and the same eight every time.
    assert sorted(by_src) != [f"c{i:02d}" for i in range(8)]
    again, _ = hc.cap_by_source(jobs, max_usd=7 * 8 + 3)
    assert [id(j) for j in again] == [id(j) for j in kept]
    # The plan's order is kept among the admitted jobs.
    assert [jobs.index(j) for j in kept] == sorted(jobs.index(j) for j in kept)
