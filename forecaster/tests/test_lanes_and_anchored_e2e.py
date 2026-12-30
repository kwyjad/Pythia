# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""Flags on, test mode: an ACE/FATALITIES question writes the lane rows and the
anchored aggregate and leaves the existing aggregates unchanged (Dec 2026)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

import forecaster.cli as cli  # noqa: E402
from forecaster import prompt_lanes as pl  # noqa: E402
from forecaster.providers import ModelSpec  # noqa: E402
from pythia.db import schema as db_schema  # noqa: E402
from pythia.tools import anchored_pool as ap  # noqa: E402

MONTHS = ["2026-12", "2027-01", "2027-02", "2027-03", "2027-04", "2027-05"]
PROD = [0.05, 0.05, 0.1, 0.2, 0.3, 0.2, 0.1]
LANE = [0.01, 0.01, 0.01, 0.07, 0.6, 0.2, 0.1]
REF = [0.005, 0.005, 0.005, 0.005, 0.9, 0.075, 0.005]


def _seed(db_path: Path, qid: str, track: int):
    con = duckdb.connect(str(db_path))
    try:
        db_schema.ensure_schema(con)
        con.execute(
            """INSERT INTO questions (question_id, hs_run_id, scenario_ids_json, iso3, hazard_code, metric,
                target_month, window_start_date, window_end_date, wording, status, pythia_metadata_json, track)
               VALUES (?, '', '[]', 'SDN', 'ACE', 'FATALITIES', '2027-05', '2026-12-01', NULL, 'q', 'active', NULL, ?)""",
            [qid, track],
        )
        return con.execute("SELECT * FROM questions WHERE question_id = ?", [qid]).fetchone()
    finally:
        con.close()


def _patch(monkeypatch, lanes_on: bool, pool_on: bool):
    monkeypatch.setenv("PYTHIA_SPD_V2_WRITE_BOTH", "1")
    monkeypatch.setenv("PYTHIA_SPD_V2_DUAL_RUN", "0")
    monkeypatch.setenv("PYTHIA_PROMPT_LANES", "ace_v2a,ace_v2b" if lanes_on else "")
    monkeypatch.setenv("PYTHIA_ANCHORED_POOL", "1" if pool_on else "0")
    monkeypatch.setenv("PYTHIA_TEST_MODE", "1")
    monkeypatch.setattr(cli, "load_hs_triage_entry", lambda *a, **k: {})
    monkeypatch.setattr(cli, "_build_history_summary", lambda *a, **k: {})
    monkeypatch.setattr(cli, "_load_research_json", lambda *a, **k: {})
    monkeypatch.setattr(cli, "_load_structured_data", lambda *a, **k: {})
    data = {
        "anchor_block": pl.ANCHOR_BLOCK_START + "  Level: x\n" + pl.ANCHOR_BLOCK_END,
        "block_version": pl.LANE_BLOCK_VERSION,
    }
    monkeypatch.setattr(pl, "variant_data", lambda con, **k: dict(data, variant=k.get("variant")))
    monkeypatch.setattr(ap, "reference_pool_by_horizon", lambda con, iso3, w, k, pool="v1": {h: list(REF) for h in range(1, 7)})

    async def fake_call(ms, prompt, **_kwargs):
        vec = LANE if "__lane_" in ms.name else PROD
        body = {"spds": {m: {"probs": vec} for m in MONTHS},
                "reasoning_trace": {"prior": {"spd": vec}, "updates": []}}
        return json.dumps(body), {"total_tokens": 10, "elapsed_ms": 5, "cost_usd": 0.001}, None, ms

    monkeypatch.setattr(cli, "_call_spd_model_for_spec", fake_call)
    flash = ModelSpec(name="gemini-3.8-flash", provider="google", model_id="gemini-3.8-flash",
                      active=True, purpose="spd_v2")
    opus = ModelSpec(name="claude-opus-5-5", provider="anthropic", model_id="claude-opus-5-5",
                     active=True, purpose="spd_v2")
    monkeypatch.setattr(cli, "DEFAULT_ENSEMBLE", [flash, opus])
    monkeypatch.setattr(cli, "SPD_ENSEMBLE", [flash, opus])
    monkeypatch.setattr(cli, "TRACK2_MODEL_SPEC", ModelSpec(
        name="track2_flash", provider="google", model_id="gemini-3.8-flash", active=True, purpose="track2_spd"))
    cli._LANE_STATE.update({"spent_usd": 0.0, "dropped": [], "written": 0, "unfinished": 0,
                            "skipped_no_anchor": 0, "calls": 0})


def _vec(con, run, qid, model):
    rows = con.execute(
        "SELECT month_index, bucket_index, probability FROM forecasts_ensemble "
        "WHERE run_id = ? AND question_id = ? AND model_name = ? AND status = 'ok' ORDER BY 1, 2",
        [run, qid, model]).fetchall()
    return [(m, b, round(p, 9)) for m, b, p in rows]


def test_track1_flags_on_writes_lanes_and_anchored_and_leaves_aggregates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "e2e.duckdb"
    monkeypatch.setenv("PYTHIA_DB_URL", f"duckdb:///{db}")
    row_on = _seed(db, "SDN_ACE_FATALITIES_2026-12", 1)
    _patch(monkeypatch, True, True)
    asyncio.run(cli._run_spd_for_question("fc_on", row_on))
    _patch(monkeypatch, False, False)
    asyncio.run(cli._run_spd_for_question("fc_off", row_on))

    con = duckdb.connect(str(db))
    try:
        qid = "SDN_ACE_FATALITIES_2026-12"
        lanes = dict(con.execute(
            "SELECT model_name, MAX(prompt_variant) FROM forecasts_raw "
            "WHERE run_id = 'fc_on' AND model_name LIKE '%\\_\\_lane\\_%' ESCAPE '\\' GROUP BY 1").fetchall())
        assert lanes == {
            "gemini-3.8-flash__lane_ace_v2a": "ace_v2a",
            "gemini-3.8-flash__lane_ace_v2b": "ace_v2b",
            "claude-opus-5-5__lane_ace_v2b": "ace_v2b",
        }
        assert con.execute(
            "SELECT COUNT(*) FROM forecasts_raw WHERE run_id = 'fc_off' AND model_name LIKE '%lane%'"
        ).fetchone()[0] == 0
        for agg in ("ensemble_mean_v2", "ensemble_bayesmc_v2"):
            on = _vec(con, "fc_on", qid, agg)
            off = _vec(con, "fc_off", qid, agg)
            assert on and on == off, agg
        anch = _vec(con, "fc_on", qid, "ensemble_anchored_v1")
        assert len(anch) == 42
        assert not _vec(con, "fc_off", qid, "ensemble_anchored_v1")
        # 0.25 x member mean + 0.75 x reference, bucket 5 of month 1.
        b5 = [p for m, b, p in anch if m == 1 and b == 5][0]
        assert b5 == pytest.approx(0.25 * PROD[4] + 0.75 * REF[4], abs=1e-6)
        # The ref_pool_v2 shadow is written beside it, and only with the flag on.
        assert len(_vec(con, "fc_on", qid, "ensemble_anchored_v2")) == 42
        assert not _vec(con, "fc_off", qid, "ensemble_anchored_v2")
        # The published pool, and only it, carries the twin on the fitted
        # weight alone (pythia/member_share.py).
        assert len(_vec(con, "fc_on", qid, "ensemble_anchored_v2_earned")) == 42
        assert not _vec(con, "fc_on", qid, "ensemble_anchored_v1_earned")
        stored = json.loads(con.execute(
            "SELECT ANY_VALUE(spd_json) FROM forecasts_raw WHERE run_id = 'fc_on' "
            "AND model_name = 'ensemble_anchored_v2'").fetchone()[0])
        assert stored["anchored"]["min_member_weight"] == 0.25 and "earned" not in stored
        # Lane llm_calls are their own call type, never counted as spd_v2 members.
        assert con.execute(
            "SELECT COUNT(*) FROM llm_calls WHERE run_id = 'fc_on' AND call_type LIKE 'spd_lane_%'"
        ).fetchone()[0] == 3
    finally:
        con.close()


def test_track2_flags_on_writes_lanes_and_anchored(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "e2e2.duckdb"
    monkeypatch.setenv("PYTHIA_DB_URL", f"duckdb:///{db}")
    row = _seed(db, "SDN_ACE_FATALITIES_2026-12", 2)
    _patch(monkeypatch, True, True)
    asyncio.run(cli._run_track2_spd_for_question("fc_t2", row))
    con = duckdb.connect(str(db))
    try:
        names = {r[0] for r in con.execute(
            "SELECT DISTINCT model_name FROM forecasts_raw WHERE run_id = 'fc_t2'").fetchall()}
        assert {"track2_flash__lane_ace_v2a", "track2_flash__lane_ace_v2b", "track2_anchored_v1",
                "track2_anchored_v2", "track2_flash"} <= names
        assert not any(n.startswith("claude") for n in names)
        t2 = _vec(con, "fc_t2", "SDN_ACE_FATALITIES_2026-12", "track2_flash")
        assert [p for m, b, p in t2 if m == 1] == pytest.approx(PROD)
    finally:
        con.close()
