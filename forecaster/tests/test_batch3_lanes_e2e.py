# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""Batch 3 lanes through the forecaster (Dec 2026): ``PYTHIA_PROMPT_LANES=auto``
chooses the variants, each lane writes a non-member row, the move-call lane is
composed by the machine, the dated lane's evidence is dated once and its
citations are checked, the lower-effort sub-arm runs one level lower, and the
production aggregates do not move."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

import forecaster.cli as cli  # noqa: E402
from forecaster import prompt_lanes as pl  # noqa: E402
from forecaster import prompt_variants as pv  # noqa: E402
from forecaster.providers import ModelSpec  # noqa: E402
from pythia.db import schema as db_schema  # noqa: E402

MONTHS = ["2026-12", "2027-01", "2027-02", "2027-03", "2027-04", "2027-05"]
PROD = [0.05, 0.05, 0.1, 0.2, 0.3, 0.2, 0.1]
LANE = [0.01, 0.01, 0.01, 0.07, 0.6, 0.2, 0.1]
ANCHOR = {h: [0.02, 0.05, 0.2, 0.5, 0.15, 0.05, 0.03] for h in range(1, 7)}
QID = "SDN_ACE_FATALITIES_2026-12"


def _seed(db_path: Path, track: int):
    con = duckdb.connect(str(db_path))
    try:
        db_schema.ensure_schema(con)
        con.execute(
            """INSERT INTO questions (question_id, hs_run_id, scenario_ids_json, iso3, hazard_code, metric,
                target_month, window_start_date, window_end_date, wording, status, pythia_metadata_json, track)
               VALUES (?, '', '[]', 'SDN', 'ACE', 'FATALITIES', '2027-05', '2026-12-01', NULL, 'q', 'active', NULL, ?)""",
            [QID, track],
        )
        return con.execute("SELECT * FROM questions WHERE question_id = ?", [QID]).fetchone()
    finally:
        con.close()


def _data(variant):
    d = {
        "variant": variant,
        "anchor_block": pl.ANCHOR_BLOCK_START + "  Level: x\n" + pl.ANCHOR_BLOCK_END,
        "block_version": pl.LANE_BLOCK_VERSION,
        "anchor_spds": ANCHOR, "level_ym": "2026-10", "level_value": 50.0,
        "change_lines": "  Last twelve months: 2026-10 50\n",
    }
    if variant == "ace_movecall":
        d["move_classes_block"] = pv.render_move_classes(ANCHOR, MONTHS)
    return d


def _patch(monkeypatch, seen):
    monkeypatch.setenv("PYTHIA_SPD_V2_WRITE_BOTH", "1")
    monkeypatch.setenv("PYTHIA_SPD_V2_DUAL_RUN", "0")
    monkeypatch.setenv("PYTHIA_PROMPT_LANES", "auto")
    monkeypatch.setenv("PYTHIA_PROMPT_LANES_MAX_USD", "100")
    monkeypatch.setenv("PYTHIA_ANCHORED_POOL", "0")
    monkeypatch.setenv("PYTHIA_TEST_MODE", "1")
    monkeypatch.setattr(cli, "load_hs_triage_entry", lambda *a, **k: {})
    monkeypatch.setattr(cli, "_build_history_summary", lambda *a, **k: {})
    monkeypatch.setattr(cli, "_load_research_json", lambda *a, **k: {})
    monkeypatch.setattr(cli, "_load_structured_data", lambda *a, **k: {
        "crisiswatch": "ICG CRISISWATCH (newest edition held: October 2026):\nSudan — deteriorated in October 2026.",
    })
    monkeypatch.setattr(pl, "variant_data", lambda con, **k: _data(k.get("variant")))

    async def fake_dating(items, reference_date, call=None):
        seen["dating"] += 1
        dated = [dict(it, kind="event", start="2026-10-05", end="2026-10-05", confidence="high",
                      quote="October 2026", dating_status="ok") for it in items]
        return dated, {"status": "ok", "cost_usd": 0.001, "model_id": "claude-haiku-4-5-20251001",
                       "prompt": "p", "text": "{}", "usage": {"cost_usd": 0.001}}

    monkeypatch.setattr(pv, "date_items", fake_dating)

    async def fake_call(ms, prompt, **_kwargs):
        seen["calls"].append((ms.name, getattr(ms, "thinking", None), prompt))
        if ms.name.endswith(("__lane_ace_movecall", "__lane_ace_v3", "__lane_ace_v3_plus")):
            body = {"move_call": {"month_1": [0.0, 0.1, 0.5, 0.3, 0.1], "month_3": [0.0, 0.1, 0.5, 0.3, 0.1]},
                    "signals": ["s"], "point_estimate_month_1": 60, "reason": "r"}
        else:
            vec = LANE if "__lane_" in ms.name else PROD
            ups = [{"signal": "[A1] counted already"}] if ms.name.endswith("__lane_ace_dated") else []
            body = {"spds": {m: {"probs": vec} for m in MONTHS},
                    "reasoning_trace": {"prior": {"spd": vec}, "updates": ups}}
        return json.dumps(body), {"total_tokens": 10, "elapsed_ms": 5, "cost_usd": 0.001}, None, ms

    monkeypatch.setattr(cli, "_call_spd_model_for_spec", fake_call)
    flash = ModelSpec(name="gemini-3.8-flash", provider="google", model_id="gemini-3.8-flash",
                      active=True, purpose="spd_v2", thinking="low")
    opus = ModelSpec(name="claude-opus-5-5", provider="anthropic", model_id="claude-opus-5-5",
                     active=True, purpose="spd_v2", thinking="high")
    monkeypatch.setattr(cli, "DEFAULT_ENSEMBLE", [flash, opus])
    monkeypatch.setattr(cli, "SPD_ENSEMBLE", [flash, opus])
    monkeypatch.setattr(cli, "TRACK2_MODEL_SPEC", ModelSpec(
        name="track2_flash", provider="google", model_id="gemini-3.8-flash", active=True, purpose="track2_spd"))
    for k, v in {"spent_usd": 0.0, "dropped": [], "written": 0, "unfinished": 0, "skipped_no_anchor": 0,
                 "calls": 0, "by_variant": {}, "skipped": [], "dated_items": [], "dated_checks": []}.items():
        cli._LANE_STATE[k] = v
    pl.set_selection(None)


def test_auto_lanes_on_track1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "b3.duckdb"
    monkeypatch.setenv("PYTHIA_DB_URL", f"duckdb:///{db}")
    row = _seed(db, 1)
    seen = {"calls": [], "dating": 0}
    _patch(monkeypatch, seen)
    # With no hindcast there is no gate evidence (prompt 10b): every lane is
    # an explore slot. Since prompt 13 production explores only the flash
    # model on Track 2; this test is about the lane machinery, so it lets
    # every model and track explore, with a budget every lane fits.
    from forecaster import lane_selection as ls

    monkeypatch.setattr(ls, "EXPLORE_ON", ((ls.FLASH, "1"), (ls.FLASH, "2"), (ls.OPUS, "1")))
    monkeypatch.setenv("PYTHIA_PROMPT_LANES_EXPLORE_USD", "100")
    cli._init_prompt_lane_selection("fc_b3", [{"question_id": QID, "hazard_code": "ACE",
                                              "metric": "FATALITIES", "track": 1}])
    assert pl.current_selection()["mode"] == "no_gate_evidence"
    asyncio.run(cli._run_spd_for_question("fc_b3", row))
    con = duckdb.connect(str(db))
    try:
        lanes = dict(con.execute(
            "SELECT model_name, MAX(prompt_variant) FROM forecasts_raw "
            "WHERE run_id = 'fc_b3' AND model_name LIKE '%\\_\\_lane\\_%' ESCAPE '\\' GROUP BY 1").fetchall())
        # ace_legacy runs only where production sends the new prompt.
        ids = [v for v in pl.LANE_IDS if v != pl.LEGACY_LANE]
        expected = ({f"gemini-3.8-flash__lane_{v}" for v in ids}
                    | {f"claude-opus-5-5__lane_{v}" for v in ids})
        assert set(lanes) == expected
        # The move call was composed by the machine onto the anchor.
        mc = con.execute(
            "SELECT probability FROM forecasts_raw WHERE run_id = 'fc_b3' AND month_index = 6 "
            "AND model_name = 'gemini-3.8-flash__lane_ace_movecall' ORDER BY bucket_index").fetchall()
        assert [r[0] for r in mc] == pytest.approx(ANCHOR[6], abs=1e-6)
        trace = json.loads(con.execute(
            "SELECT reasoning_trace_json FROM forecasts_raw WHERE run_id = 'fc_b3' "
            "AND model_name = 'gemini-3.8-flash__lane_ace_movecall' LIMIT 1").fetchone()[0])
        assert trace["composed_by_machine"] and trace["move_call"]["month_1"]
        dtrace = json.loads(con.execute(
            "SELECT reasoning_trace_json FROM forecasts_raw WHERE run_id = 'fc_b3' "
            "AND model_name = 'gemini-3.8-flash__lane_ace_dated' LIMIT 1").fetchone()[0])
        assert dtrace["lane_check"]["groups"] == ["A"]
        # The dating pass ran once for the question and was stored.
        assert seen["dating"] == 1
        assert con.execute("SELECT COUNT(*) FROM lane_evidence_dating WHERE question_id = ?",
                           [QID]).fetchone()[0] == 1
        # No lane row is a member: the aggregates read the members alone.
        agg = con.execute(
            "SELECT probability FROM forecasts_ensemble WHERE run_id = 'fc_b3' AND model_name = 'ensemble_mean_v2' "
            "AND month_index = 1 ORDER BY bucket_index").fetchall()
        assert [r[0] for r in agg] == pytest.approx(PROD, abs=1e-6)
        assert con.execute("SELECT COUNT(*) FROM prompt_lane_selection WHERE run_id = 'fc_b3'").fetchone()[0] == 1
    finally:
        con.close()
    thinking = {name: t for name, t, _p in seen["calls"]}
    assert thinking["gemini-3.8-flash__lane_ace_short_low"] == "minimal"
    assert thinking["claude-opus-5-5__lane_ace_short_low"] == "medium"
    assert thinking["claude-opus-5-5__lane_ace_short"] == "high"
    prompts = {name: p for name, _t, p in seen["calls"]}
    assert "ICG CRISISWATCH" not in prompts["gemini-3.8-flash__lane_ace_blind_numbers"]
    assert "EVIDENCE, SORTED BY WHEN IT HAPPENED" in prompts["gemini-3.8-flash__lane_ace_dated"]
    diag = cli.lane_diagnostics()
    assert diag["dated_lane"]["share_updates_citing_group_a"] == 1.0
    # ace_movecall, ace_v3 and ace_v3_plus on both models (every lane fits the
    # explore budget at one question; prompt 10b)
    assert diag["movecall"]["composed"] == 6
    v3 = prompts["gemini-3.8-flash__lane_ace_v3"]
    assert "NEW EVIDENCE (dated after the last counted month" in v3
    assert "A. Already inside the ACLED count" not in v3


def test_lanes_off_write_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "off.duckdb"
    monkeypatch.setenv("PYTHIA_DB_URL", f"duckdb:///{db}")
    row = _seed(db, 2)
    seen = {"calls": [], "dating": 0}
    _patch(monkeypatch, seen)
    monkeypatch.setenv("PYTHIA_PROMPT_LANES", "")
    cli._init_prompt_lane_selection("fc_off", [{"question_id": QID, "hazard_code": "ACE",
                                               "metric": "FATALITIES", "track": 2}])
    asyncio.run(cli._run_track2_spd_for_question("fc_off", row))
    con = duckdb.connect(str(db))
    try:
        assert con.execute("SELECT COUNT(*) FROM forecasts_raw WHERE model_name LIKE '%lane%'").fetchone()[0] == 0
    finally:
        con.close()
    assert seen["dating"] == 0
    assert all("__lane_" not in n for n, _t, _p in seen["calls"])
