# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""/v1/forecasts/overview, the "All forecasts" page's one read.

Pins: the expected figure is read in the deviation table's peak month; the
multiple of the usual level is exp(log_ev_ratio) only for range forecasts
with a usual level large enough to divide by; the change since the previous
run is taken from the same question concept in an earlier run; the flag
comes from that run's stored report; the verdict is computed only for a run
that is not the latest (or for one named question), on months both Fred and
the usual level were scored; test rows stay out; bad input is refused.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
duckdb = pytest.importorskip("duckdb")

from fastapi.testclient import TestClient

from pythia import config as pythia_config
import pythia.api.app as _app_mod
from pythia.api.app import app
from pythia.api.routes.forecast_overview import question_verdict

OLD, NEW, TEST = "fc_1790000000", "fc_1795000000", "fc_1796000000"
Q_OLD = "SDN_DR_PHASE3PLUS_IN_NEED_2026-11"
Q_NEW = "SDN_DR_PHASE3PLUS_IN_NEED_2027-01"
Q_BIN = "SDN_DR_EVENT_OCCURRENCE_2027-01"
Q_TEST = "ETH_ACE_FATALITIES_2027-02"


def _make_db(path: Path) -> None:
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE questions (question_id TEXT, hs_run_id TEXT, iso3 TEXT, hazard_code TEXT, "
        "metric TEXT, wording TEXT, track INTEGER, window_start_date DATE, status TEXT, is_test BOOLEAN)"
    )
    con.executemany(
        "INSERT INTO questions VALUES (?, 'hs_x', 'SDN', 'DR', ?, 'w', ?, ?, 'active', ?)",
        [(Q_OLD, "PHASE3PLUS_IN_NEED", 2, "2026-11-01", False),
         (Q_NEW, "PHASE3PLUS_IN_NEED", 2, "2027-01-01", False),
         (Q_BIN, "EVENT_OCCURRENCE", 2, "2027-01-01", False)],
    )
    con.execute("INSERT INTO questions VALUES (?, 'hs_t', 'ETH', 'ACE', 'FATALITIES', 'w', 1, "
                "DATE '2027-02-01', 'active', TRUE)", [Q_TEST])
    con.execute(
        "CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, model_name TEXT, "
        "month_index INTEGER, bucket_index INTEGER, probability DOUBLE, status TEXT, is_test BOOLEAN)"
    )
    rows = []
    # Six-bucket Phase 3+ forecast: month 1 is the deviation's peak; month 5
    # has the larger expected value, which must NOT be the one shown.
    for run, qid in ((OLD, Q_OLD), (NEW, Q_NEW)):
        for m in range(1, 7):
            probs = [0, 0, 0, 0.01, 0.04, 0.95] if m != 5 else [0, 0, 0, 0.01, 0.02, 0.97]
            for b, p in enumerate(probs, start=1):
                rows.append((run, qid, "track2_flash", m, b, p, "ok", False))
    for m in range(1, 7):
        p = 0.3 if m != 2 else 0.7
        rows += [(NEW, Q_BIN, "track2_flash", m, 1, p, "ok", False),
                 (NEW, Q_BIN, "track2_flash", m, 2, 1 - p, "ok", False)]
    for b in range(1, 8):
        rows.append((TEST, Q_TEST, "ensemble_mean_v2", 1, b, 1 / 7, "ok", True))
    con.executemany("INSERT INTO forecasts_ensemble VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute(
        "CREATE TABLE forecast_deviation (run_id TEXT, question_id TEXT, model_name TEXT, iso3 TEXT, "
        "hazard_code TEXT, metric TEXT, score_family TEXT, log_ev_ratio DOUBLE, eiv_baserate DOUBLE, "
        "p50_peak DOUBLE, peak_horizon INTEGER, is_test BOOLEAN)"
    )
    con.executemany(
        "INSERT INTO forecast_deviation VALUES (?, ?, 'track2_flash', 'SDN', 'DR', ?, ?, ?, ?, ?, 1, FALSE)",
        [(OLD, Q_OLD, "PHASE3PLUS_IN_NEED", "spd", 0.3, 2.0e7, 18_000_000.0),
         (NEW, Q_NEW, "PHASE3PLUS_IN_NEED", "spd", 0.35, 2.0e7, 20_000_000.0),
         (NEW, Q_BIN, "EVENT_OCCURRENCE", "binary", 0.1, 0.5, None)],
    )
    con.execute(
        "CREATE TABLE scores (question_id TEXT, horizon_m INTEGER, metric TEXT, score_type TEXT, "
        "model_name TEXT, value DOUBLE, run_id TEXT, is_test BOOLEAN)"
    )
    con.executemany(
        "INSERT INTO scores VALUES (?, ?, 'PHASE3PLUS_IN_NEED', 'brier', ?, ?, ?, FALSE)",
        [(Q_OLD, 1, "track2_flash", 0.10, OLD), (Q_OLD, 2, "track2_flash", 0.20, OLD),
         (Q_OLD, 1, "__ext_climatology", 0.40, None), (Q_OLD, 2, "__ext_climatology", 0.40, None),
         (Q_OLD, 3, "track2_flash", 0.90, OLD)],  # no usual-level score: not paired
    )
    con.execute(
        "CREATE TABLE interpretations (run_id TEXT, kind TEXT, status TEXT, version INTEGER, "
        "content_json TEXT, is_test BOOLEAN)"
    )
    con.execute(
        "INSERT INTO interpretations VALUES (?, 'combined', 'ok', 1, ?, FALSE)",
        [NEW, json.dumps({"attention": [{"iso3": "SDN", "hazard_code": "DR",
                                         "metric": "PHASE3PLUS_IN_NEED", "question_ids": [Q_NEW]}]})],
    )
    con.close()


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "overview.duckdb"
    _make_db(db_path)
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


def _rows(body):
    return {r["question_id"]: r for r in body["rows"]}


def test_latest_run_rows(client) -> None:
    body = client.get("/v1/forecasts/overview").json()
    assert body["run"] == NEW and body["is_latest"] is True
    assert [r["run_id"] for r in body["runs"]] == [NEW, OLD]  # the test run is hidden
    rows = _rows(body)
    assert set(rows) == {Q_NEW, Q_BIN}
    new = rows[Q_NEW]
    # Read in the deviation's peak month (1), not the larger month 5.
    assert new["peak_month"] == "2027-01"
    assert new["expected_peak"] == pytest.approx(0.01 * 2.5e6 + 0.04 * 1e7 + 0.95 * 2e7)
    assert new["usual_level_ratio"] == pytest.approx(math.exp(0.35))
    assert new["change_p50"] == pytest.approx(2_000_000.0)
    assert new["flagged"] is True
    assert new["per_1000"] is not None
    assert new["country_name"] == "Sudan"
    binary = rows[Q_BIN]
    assert binary["is_binary"] is True
    assert binary["expected_peak"] == pytest.approx(0.7) and binary["peak_month"] == "2027-02"
    assert binary["usual_level_ratio"] is None and binary["per_1000"] is None
    # No verdict on the latest run.
    assert "score" not in new


def test_past_run_carries_a_verdict_on_paired_months(client) -> None:
    body = client.get("/v1/forecasts/overview", params={"run": OLD}).json()
    assert body["is_latest"] is False
    score = _rows(body)[Q_OLD]["score"]
    assert [m["horizon_m"] for m in score["months"]] == [1, 2]
    assert score["model_error"] == pytest.approx(0.15)
    assert score["usual_error"] == pytest.approx(0.40)
    assert score["verdict"] == "better"
    assert _rows(body)[Q_OLD]["flagged"] is False


def test_all_runs_uses_the_forecast_of_record(client) -> None:
    body = client.get("/v1/forecasts/overview", params={"run": "all"}).json()
    rows = _rows(body)
    assert set(rows) == {Q_OLD, Q_NEW, Q_BIN}
    assert rows[Q_OLD]["score"]["verdict"] == "better"
    assert "score" not in rows[Q_NEW]  # its run is the latest
    with_test = _rows(client.get("/v1/forecasts/overview",
                                 params={"run": "all", "include_test": "true"}).json())
    assert Q_TEST in with_test


def test_one_question(client) -> None:
    body = client.get("/v1/forecasts/overview", params={"question_id": Q_NEW}).json()
    assert list(_rows(body)) == [Q_NEW]
    assert _rows(body)[Q_NEW]["score"]["verdict"] is None


def test_bad_input_is_refused(client) -> None:
    assert client.get("/v1/forecasts/overview", params={"run": "x;drop"}).status_code == 400
    assert client.get("/v1/forecasts/overview", params={"question_id": "a b"}).status_code == 400


def test_question_verdict() -> None:
    assert question_verdict(None, 0.4) is None
    assert question_verdict(0.1, 0.4) == "better"
    assert question_verdict(0.39, 0.40) == "close"
    assert question_verdict(0.5, 0.4) == "worse"
    assert question_verdict(0.0, 0.0) == "close"
