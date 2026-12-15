# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""/v1/interpreter/country_outlook.

Pins: the multiple of the usual level is exp(log_ev_ratio) and is left out
(null) where the usual level is too small to divide by or the forecast is
yes/no; the direction and peak month; the flag history read from stored
reports; test filtering; and the verdict rule.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
duckdb = pytest.importorskip("duckdb")

from fastapi.testclient import TestClient

from pythia import config as pythia_config
import pythia.api.app as _app_mod
from pythia.api.app import app
from pythia.api.routes.interpreter import outlook_direction
from pythia.tests.test_api_interpreter import QID_ACE, QID_FL, _make_db


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "outlook.duckdb"
    _make_db(db_path)
    con = duckdb.connect(str(db_path))
    con.execute("ALTER TABLE questions ADD COLUMN window_start_date DATE")
    con.execute("UPDATE questions SET window_start_date = DATE '2026-09-01'")
    for col in ("eiv_baserate", "p50_peak", "p90_peak", "baserate_p50_peak",
                "delta_p50", "delta_p90", "movement_threshold"):
        con.execute(f"ALTER TABLE forecast_deviation ADD COLUMN {col} DOUBLE")
    con.execute("ALTER TABLE forecast_deviation ADD COLUMN peak_horizon INTEGER")
    con.execute(
        "UPDATE forecast_deviation SET eiv_baserate = 100.0, peak_horizon = 4, "
        "p50_peak = 300, p90_peak = 900, delta_p50 = 80, delta_p90 = 200, "
        "movement_threshold = 100 WHERE question_id = ?", [QID_ACE])
    # The flood row's usual level is below the floor: no ratio.
    con.execute(
        "UPDATE forecast_deviation SET eiv_baserate = 0.2, peak_horizon = 2, "
        "delta_p50 = -60, delta_p90 = -120, movement_threshold = 50 "
        "WHERE question_id = ?", [QID_FL])
    con.close()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(f"app:\n  db_url: 'duckdb:///{db_path}'\n", encoding="utf-8")
    monkeypatch.setenv("PYTHIA_CONFIG_PATH", str(config_path))
    pythia_config.load.cache_clear()
    _app_mod._READ_CON = None
    try:
        yield TestClient(app)
    finally:
        _app_mod._READ_CON = None
        pythia_config.load.cache_clear()


def test_country_outlook_rows(client) -> None:
    body = client.get("/v1/interpreter/country_outlook", params={"iso3": "eth"}).json()
    assert body["iso3"] == "ETH"
    assert body["run_id"] == "fc_1"
    rows = {r["question_id"]: r for r in body["rows"]}
    assert set(rows) == {QID_ACE, QID_FL}
    ace = rows[QID_ACE]
    assert ace["usual_level_ratio"] == pytest.approx(math.exp(1.2))
    assert ace["direction"] == "worsen"
    assert ace["peak_month"] == "2026-12"
    assert ace["window_start"] == "2026-09" and ace["window_end"] == "2027-02"
    fl = rows[QID_FL]
    assert fl["usual_level_ratio"] is None
    assert fl["direction"] == "ease"
    assert fl["peak_month"] == "2026-10"


def test_country_outlook_flag_history_and_validation(client) -> None:
    body = client.get("/v1/interpreter/country_outlook", params={"iso3": "ETH"}).json()
    assert body["flag_history"] == [
        {"run_id": "fc_1", "hs_run_id": "hs_1", "flagged": ["ACE/FATALITIES"]}
    ]
    # The test country is invisible with the toggle off.
    assert client.get("/v1/interpreter/country_outlook", params={"iso3": "TST"}).json()["rows"] == []
    assert client.get("/v1/interpreter/country_outlook", params={"iso3": "E;T"}).status_code == 400


def test_outlook_direction_rule() -> None:
    assert outlook_direction(150, 10, 100) == "worsen"
    assert outlook_direction(10, 120, 100) == "worsen"
    assert outlook_direction(-150, -100, 100) == "ease"
    assert outlook_direction(-150, 20, 100) == "level"
    assert outlook_direction(None, None, 100) is None
    assert outlook_direction(10, 10, 0) is None


def test_track_record_carries_the_one_checked_count(tmp_path, monkeypatch) -> None:
    """The home card reads /v1/performance/track_record, the Track record
    page's own response, so both print one count (the resolution_rates sums)."""
    from pythia.tests.test_api_performance_timeseries import _make_db as _make_perf_db

    db_path = tmp_path / "perf.duckdb"
    _make_perf_db(db_path)
    cfg = tmp_path / "perf.yaml"
    cfg.write_text(f"app:\n  db_url: 'duckdb:///{db_path}'\n", encoding="utf-8")
    monkeypatch.setenv("PYTHIA_CONFIG_PATH", str(cfg))
    pythia_config.load.cache_clear()
    _app_mod._READ_CON = None
    try:
        c = TestClient(app)
        body = c.get("/v1/performance/track_record").json()
        rates = c.get("/v1/diagnostics/resolution_rates").json()["rows"]
        gone = c.get("/v1/performance/hazard_verdicts")
    finally:
        _app_mod._READ_CON = None
        pythia_config.load.cache_clear()
    assert body["n_checked"] == 7
    assert body["n_checked"] == sum(r["resolved_questions"] for r in rates)
    assert body["n_checkable"] == sum(r["total_questions"] - (r.get("pending_too_new") or 0) for r in rates)
    # The separate per-hazard verdict rule is retired.
    assert gone.status_code == 404


def test_country_outlook_without_iso3_serves_every_country(client) -> None:
    body = client.get("/v1/interpreter/country_outlook").json()
    assert body["iso3"] is None
    assert {r["iso3"] for r in body["rows"]} == {"ETH", "KEN"}
    assert body["flag_history"] == []


def test_lead_times_are_stamped_from_the_decision_calendar() -> None:
    from pythia.api.routes.interpreter import _stamp_lead_times

    content = {"attention": [
        {"hazard_code": "DR"},
        {"hazard_code": "ACE", "lead_time_months": 5},
        {"hazard_code": "TC"},
    ]}
    figures = {"extras": {"decision_calendar": {"lead_time_months": {"DR": 3, "ACE": 2}}}}
    _stamp_lead_times(content, figures)
    assert [e.get("lead_time_months") for e in content["attention"]] == [3, 5, None]
    _stamp_lead_times(content, {})  # no calendar: nothing changes, nothing raises


def test_planning_sentences_are_stamped_from_the_pack() -> None:
    from pythia.api.routes.interpreter import _stamp_lead_times

    content = {"attention": [
        {"hazard_code": "DR", "question_ids": ["Q1"]},
        {"hazard_code": "DR", "question_ids": ["Q2"], "planning_sentence": "kept"},
    ]}
    _stamp_lead_times(content, {"extras": {"planning_sentences": {"Q1": "Plan against about 3 million.", "Q2": "x"}}})
    assert [e["planning_sentence"] for e in content["attention"]] == ["Plan against about 3 million.", "kept"]


def _flag_reports_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Stored reports for Sudan hunger as the Dec 2026 release held them:
    August once, September and October twice (the 1st and the 15th/13th),
    November and December once. One unrelated flag on Afghanistan only in
    the newest two."""
    import json

    db_path = tmp_path / "flags.duckdb"
    _make_db(db_path)
    con = duckdb.connect(str(db_path))
    con.execute("DELETE FROM interpretations")
    sdn = {"iso3": "SDN", "hazard_code": "DR", "metric": "PHASE3PLUS_IN_NEED"}
    afg = {"iso3": "AFG", "hazard_code": "DR", "metric": "PHASE3PLUS_IN_NEED"}
    runs = [
        ("fc_a", "hs_20260801T025754", "2026-08-01", [sdn]),
        ("fc_b", "hs_20260901T040916", "2026-09-01", [sdn]),
        ("fc_c", "hs_20260915T130009", "2026-09-16", [sdn]),
        ("fc_d", "hs_20261001T045127", "2026-10-01", [sdn]),
        ("fc_e", "hs_20261013T041422", "2026-10-14", [sdn]),
        ("fc_f", "hs_20261113T035247", "2026-11-14", [sdn, afg]),
        ("fc_g", "hs_20261213T103429", "2026-12-13", [sdn, afg]),
    ]
    for run_id, hs, day, entries in runs:
        con.execute(
            """
            INSERT INTO interpretations
                (interpretation_id, kind, run_id, hs_run_id, scored_run_id, version,
                 template_version, model_name, thinking_level, prompt_hash, pack_hash,
                 content_json, content_md, figures_json, status, validation_json,
                 cost_usd, input_tokens, output_tokens, created_at, is_test)
            VALUES (?, 'combined', ?, ?, NULL, 1, 'v6', 'm', 'high', 'p', 'k',
                    ?, '# md', '{}', 'ok', '{}', 0, 0, 0, ?, FALSE)
            """,
            [f"int_{run_id}", run_id, hs, json.dumps({"attention": entries}),
             f"{day} 12:00:00"],
        )
    con.close()
    config_path = tmp_path / "flags.yaml"
    config_path.write_text(f"app:\n  db_url: 'duckdb:///{db_path}'\n", encoding="utf-8")
    monkeypatch.setenv("PYTHIA_CONFIG_PATH", str(config_path))
    pythia_config.load.cache_clear()
    _app_mod._READ_CON = None
    return db_path, TestClient(app)


def test_the_country_page_and_the_report_give_one_flag_count(tmp_path, monkeypatch) -> None:
    """Dec 2026: the report said Sudan was flagged five months running and the
    country page, reading its last six reports, said four. Both now count
    consecutive calendar months through interpreter.persistence.flag_streak."""
    from scripts.ai_bundle import build_current_run_bundle as bundle

    db_path, client = _flag_reports_client(tmp_path, monkeypatch)
    try:
        body = client.get("/v1/interpreter/country_outlook", params={"iso3": "SDN"}).json()
    finally:
        _app_mod._READ_CON = None
        pythia_config.load.cache_clear()
    streak = body["flag_streaks"]["DR/PHASE3PLUS_IN_NEED"]
    assert streak["months"] == 5
    assert streak["reports"] == 7
    assert streak["phrase"] == "flagged in each of the last 5 months (7 reports)"
    # The strip reaches August: no earlier flagging report is left out.
    assert [h["run_id"] for h in body["flag_history"]][0] == "fc_a"
    assert len(body["flag_history"]) == 7

    # The report's own path, run against the same stored reports.
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        all_reports = bundle._previous_reports(
            con, include_test=False, exclude_run_id="fc_g", limit=500,
        )
        block = bundle._build_persistence(
            con,
            run_id="fc_g",
            previous_run_id=None,
            attention_rows=[{
                "question_id": "SDN_DR_PHASE3PLUS_IN_NEED_2027-01", "iso3": "SDN",
                "hazard_code": "DR", "metric": "PHASE3PLUS_IN_NEED", "category": "worsening",
            }],
            previous_questions=[],
            current_questions=[],
            previous_reports=[],
            current_month="2026-12",
            all_reports=all_reports,
        )
    finally:
        con.close()
    entry = block["entry_persistence"][0]
    assert entry["consecutive_runs"] == streak["months"]
    assert entry["n_flagging_reports"] == streak["reports"]
    assert entry["persistence"] == streak["phrase"]

    afg = client.get("/v1/interpreter/country_outlook", params={"iso3": "AFG"}).json()
    _app_mod._READ_CON = None
    pythia_config.load.cache_clear()
    assert afg["flag_streaks"]["DR/PHASE3PLUS_IN_NEED"]["phrase"] == (
        "flagged in each of the last 2 months (2 reports)"
    )
