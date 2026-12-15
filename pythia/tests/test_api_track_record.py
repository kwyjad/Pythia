# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""/v1/performance/track_record: the sums behind the Track record page.

Pins: the dashboard's "Fred's forecast" is the simple average first
(ensemble_mean_v2 before ensemble_bayesmc_v2, then track2_flash), the
history reference and the usual level are kept as their own lines, paired
sums cover only the cells both scored, runs carry run-less references by
the question's forecast-of-record run, the usual filters apply, and a bad
score type is refused.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
duckdb = pytest.importorskip("duckdb")

from fastapi.testclient import TestClient

from pythia import config as pythia_config
import pythia.api.app as _app_mod
from pythia.api.app import app
from pythia.api.routes.track_record import DASHBOARD_CHAIN, summarise


def _make_db(db_path: Path) -> None:
    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE hs_runs (hs_run_id TEXT, generated_at TIMESTAMP, is_test BOOLEAN DEFAULT FALSE);
        CREATE TABLE run_provenance (forecaster_run_id TEXT, hs_run_id TEXT);
        CREATE TABLE questions (
          question_id TEXT, iso3 TEXT, hazard_code TEXT, metric TEXT, hs_run_id TEXT,
          track INTEGER, is_test BOOLEAN DEFAULT FALSE
        );
        CREATE TABLE forecasts_ensemble (question_id TEXT, run_id TEXT, is_test BOOLEAN DEFAULT FALSE);
        CREATE TABLE resolutions (question_id TEXT, horizon_m INTEGER, scoring_class TEXT);
        CREATE TABLE scores (
          question_id TEXT, horizon_m INTEGER, score_type TEXT, model_name TEXT,
          value DOUBLE, run_id TEXT, is_test BOOLEAN DEFAULT FALSE,
          created_at TIMESTAMP DEFAULT TIMESTAMP '2026-12-11 05:00:00'
        );
        """
    )
    con.execute("""INSERT INTO hs_runs VALUES
        ('hs_aug', TIMESTAMP '2026-08-13 01:00:00', FALSE),
        ('hs_sep', TIMESTAMP '2026-09-13 01:00:00', FALSE);""")
    con.execute("INSERT INTO run_provenance VALUES ('fc_1786600000','hs_aug'), ('fc_1789300000','hs_sep');")
    con.execute("""INSERT INTO questions VALUES
        ('SOM_ACE_FATALITIES_2026-09','SOM','ACE','FATALITIES','hs_aug',1,FALSE),
        ('ETH_ACE_FATALITIES_2026-09','ETH','ACE','FATALITIES','hs_aug',2,FALSE),
        ('KEN_FL_EVENT_OCCURRENCE_2026-10','KEN','FL','EVENT_OCCURRENCE','hs_sep',1,FALSE),
        ('TST_ACE_FATALITIES_2026-09','TST','ACE','FATALITIES','hs_aug',1,TRUE);""")
    con.execute("""INSERT INTO forecasts_ensemble VALUES
        ('SOM_ACE_FATALITIES_2026-09','fc_1786600000',FALSE),
        ('ETH_ACE_FATALITIES_2026-09','fc_1786600000',FALSE),
        ('KEN_FL_EVENT_OCCURRENCE_2026-10','fc_1789300000',FALSE),
        ('TST_ACE_FATALITIES_2026-09','fc_1786600000',TRUE);""")
    con.execute("""INSERT INTO resolutions VALUES
        ('SOM_ACE_FATALITIES_2026-09',1,NULL),('ETH_ACE_FATALITIES_2026-09',1,NULL),
        ('KEN_FL_EVENT_OCCURRENCE_2026-10',1,NULL),('TST_ACE_FATALITIES_2026-09',1,NULL);""")
    rows = [
        # SOM: Track 1 has both aggregates; the dashboard takes the average.
        ("SOM_ACE_FATALITIES_2026-09", 1, "brier", "ensemble_mean_v2", 0.4, "fc_1786600000", False),
        ("SOM_ACE_FATALITIES_2026-09", 1, "brier", "ensemble_bayesmc_v2", 0.9, "fc_1786600000", False),
        ("SOM_ACE_FATALITIES_2026-09", 1, "brier", "__ext_climatology", 0.5, None, False),
        ("SOM_ACE_FATALITIES_2026-09", 1, "brier", "__ext_ref_pool_v2", 0.3, None, False),
        # ETH: Track 2, the single model.
        ("ETH_ACE_FATALITIES_2026-09", 1, "brier", "track2_flash", 0.6, "fc_1786600000", False),
        ("ETH_ACE_FATALITIES_2026-09", 1, "brier", "__ext_climatology", 0.4, None, False),
        # KEN yes/no: no climatology row.
        ("KEN_FL_EVENT_OCCURRENCE_2026-10", 1, "brier", "ensemble_mean_v2", 0.05, "fc_1789300000", False),
        ("TST_ACE_FATALITIES_2026-09", 1, "brier", "ensemble_mean_v2", 1.9, "fc_1786600000", True),
        # Another score type, not read for brier.
        ("SOM_ACE_FATALITIES_2026-09", 1, "crps", "ensemble_mean_v2", 0.02, "fc_1786600000", False),
    ]
    con.executemany("INSERT INTO scores (question_id, horizon_m, score_type, model_name, value, run_id, is_test) VALUES (?,?,?,?,?,?,?)", rows)
    con.close()


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "tr.duckdb"
    _make_db(db_path)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"app:\n  db_url: 'duckdb:///{db_path}'\n", encoding="utf-8")
    monkeypatch.setenv("PYTHIA_CONFIG_PATH", str(cfg))
    pythia_config.load.cache_clear()
    _app_mod._READ_CON = None
    try:
        yield TestClient(app)
    finally:
        _app_mod._READ_CON = None
        pythia_config.load.cache_clear()


def test_the_dashboard_chain_puts_the_simple_average_first() -> None:
    assert DASHBOARD_CHAIN[0] == "ensemble_mean_v2"
    assert DASHBOARD_CHAIN.index("ensemble_mean_v2") < DASHBOARD_CHAIN.index("ensemble_bayesmc_v2")


def test_sums_by_month_and_run(client) -> None:
    body = client.get("/v1/performance/track_record").json()
    assert body["dashboard_chain"][0] == "ensemble_mean_v2"
    assert body["last_scored_at"] == "2026-12-11"
    ace = [r for r in body["by_month"] if r["hazard_code"] == "ACE"]
    assert len(ace) == 1
    a = ace[0]
    assert a["month"] == "2026-08"
    # Fred: SOM mean 0.4 (never BayesMC 0.9) + ETH track2 0.6; the test row out.
    assert a["fred_sum"] == pytest.approx(1.0)
    assert a["fred_cells"] == 2 and a["fred_questions"] == 2
    assert a["usual_sum"] == pytest.approx(0.9)
    assert a["history_sum"] == pytest.approx(0.3) and a["history_questions"] == 1
    assert a["paired_fred_usual_sum"] == pytest.approx(1.0)
    assert a["paired_usual_questions"] == 2
    fl = [r for r in body["by_month"] if r["hazard_code"] == "FL"][0]
    assert fl["family"] == "binary" and "paired_usual_sum" not in fl

    run = [r for r in body["by_run"] if r["run_id"] == "fc_1786600000"][0]
    assert run["fred_cells"] == 2
    # The run-less references are carried by the question's run.
    assert run["history_cells"] == 1
    assert run["paired_fred_history_sum"] == pytest.approx(0.4)
    assert {r["run_id"] for r in body["runs"]} == {"fc_1786600000", "fc_1789300000"}


def test_track_filter(client) -> None:
    body = client.get("/v1/performance/track_record", params={"track": 2}).json()
    ace = [r for r in body["by_month"] if r["hazard_code"] == "ACE"][0]
    assert ace["fred_sum"] == pytest.approx(0.6)


def test_bad_score_type_is_refused(client) -> None:
    assert client.get("/v1/performance/track_record", params={"score_type": "x"}).status_code == 400
    assert client.get("/v1/performance/track_record", params={"track": 3}).status_code == 400


def test_summarise_skips_a_question_with_no_month() -> None:
    out = summarise([
        {"question_id": "Q", "horizon_m": 1, "hazard_code": "DR", "metric": "PA",
         "model_name": "ensemble_mean_v2", "value": 0.2, "month": None, "run_id": "fc_1"},
    ])
    assert out["by_month"] == []
    assert out["by_run"][0]["fred_cells"] == 1
