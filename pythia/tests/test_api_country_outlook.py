# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""/v1/interpreter/country_outlook and /v1/performance/hazard_verdicts.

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
from pythia.api.routes.performance import hazard_verdict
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


def test_hazard_verdict_rule() -> None:
    assert hazard_verdict(5, 0.3, None, None, 0) == "Too few checked yet"
    assert hazard_verdict(40, None, None, None, 0) == "Too few checked yet"
    assert hazard_verdict(40, 0.12, None, None, 0) == "Better than history"
    assert hazard_verdict(40, 0.01, None, None, 0) == "About the same as history"
    assert hazard_verdict(40, -0.3, -0.1, -0.5, 12) == "Worse, gap closing"
    assert hazard_verdict(40, -0.3, -0.1, -0.5, 4) == "Clearly worse"
    assert hazard_verdict(40, -0.3, -0.6, -0.2, 12) == "Clearly worse"


def test_hazard_verdicts_endpoint_without_scores(client) -> None:
    body = client.get("/v1/performance/hazard_verdicts").json()
    assert body["n_checked"] == 0
    assert body["hazards"] == []


def test_hazard_verdicts_endpoint_pairs_the_primary_with_climatology(tmp_path, monkeypatch) -> None:
    from pythia.tests.test_api_performance_timeseries import _make_db as _make_perf_db

    db_path = tmp_path / "perf.duckdb"
    _make_perf_db(db_path)
    cfg = tmp_path / "perf.yaml"
    cfg.write_text(f"app:\n  db_url: 'duckdb:///{db_path}'\n", encoding="utf-8")
    monkeypatch.setenv("PYTHIA_CONFIG_PATH", str(cfg))
    pythia_config.load.cache_clear()
    _app_mod._READ_CON = None
    try:
        body = TestClient(app).get("/v1/performance/hazard_verdicts").json()
    finally:
        _app_mod._READ_CON = None
        pythia_config.load.cache_clear()
    # One definition of "checked" (Dec 2026 review): questions with a
    # resolved month, the resolution_rates sums Track record prints. The
    # blocked hazard and the test question are not counted; the indicative
    # ACE/PA question was checked, though it is not marked, so it is.
    assert body["n_checked"] == 7
    assert body["n_checkable"] >= body["n_checked"]
    by = {h["hazard_code"]: h for h in body["hazards"]}
    assert [h["hazard_code"] for h in body["hazards"]] == ["DR", "ACE", "FL", "TC"]
    ace = by["ACE"]
    assert ace["n_questions"] == 2
    assert ace["skill"] == pytest.approx(1 - 0.15 / 0.4)
    assert ace["verdict"] == "Too few checked yet"
    assert by["DR"]["verdict"] == "Too few checked yet" and by["DR"]["skill"] is None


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
