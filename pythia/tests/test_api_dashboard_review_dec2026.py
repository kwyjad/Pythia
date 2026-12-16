# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The Dec 2026 dashboard review: the API-side faults, one test each.

7. the home page's forecast count is every question the run forecast, not
   the deviation rows (126 against 132 on 13 Dec 2026);
8. "forecasts checked" is one definition on the home page and Track record;
9. "Last forecasted" counts forecast runs only, never backfill or Sibyl rows;
10. the "How the forecast changed" box is generated from the report's own
    entries, with full country names;
11. All forecasts carries the expected excess and marks a usual level near
    zero, and (item 5, owner decision) reads the same aggregate as the home
    page: the simple average first.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
duckdb = pytest.importorskip("duckdb")

from fastapi.testclient import TestClient

from pythia import config as pythia_config
import pythia.api.app as _app_mod
from pythia.api.app import app

RUN, PREV = "fc_1797159083", "fc_1794543371"
PAK = "PAK_DR_PHASE3PLUS_IN_NEED_2027-01"
ECU = "ECU_FL_PA_2027-01"
NOANCHOR = "NER_ACE_FATALITIES_2027-01"


def _make_db(path: Path) -> None:
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE questions (question_id TEXT, hs_run_id TEXT, iso3 TEXT, hazard_code TEXT, "
        "metric TEXT, wording TEXT, track INTEGER, window_start_date DATE, status TEXT, is_test BOOLEAN)"
    )
    con.executemany(
        "INSERT INTO questions VALUES (?, 'hs_20261213T103429', ?, ?, ?, 'w', 1, DATE '2027-01-01', 'active', FALSE)",
        [(PAK, "PAK", "DR", "PHASE3PLUS_IN_NEED"), (ECU, "ECU", "FL", "PA"),
         (NOANCHOR, "NER", "ACE", "FATALITIES")],
    )
    con.execute(
        "CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, model_name TEXT, "
        "month_index INTEGER, bucket_index INTEGER, probability DOUBLE, status TEXT, "
        "created_at TIMESTAMP, is_test BOOLEAN)"
    )
    rows = []
    for qid in (PAK, ECU, NOANCHOR):
        for model in ("ensemble_mean_v2", "ensemble_bayesmc_v2"):
            for m in range(1, 7):
                for b in range(1, 7):
                    rows.append((RUN, qid, model, m, b, 1 / 6, "ok", "2026-12-13 11:00:00", False))
    # A backfill written on 11 Dec and Sibyl written on 14 Dec, under the run:
    # neither is the day a forecast run happened.
    rows.append((RUN, PAK, "ensemble_anchored_v2_backfill", 1, 1, 1.0, "ok", "2026-12-14 09:00:00", False))
    rows.append((RUN, PAK, "sibyl", 1, 1, 1.0, "ok", "2026-12-15 09:00:00", False))
    con.executemany("INSERT INTO forecasts_ensemble VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute(
        "CREATE TABLE forecast_deviation (run_id TEXT, question_id TEXT, model_name TEXT, iso3 TEXT, "
        "hazard_code TEXT, metric TEXT, score_family TEXT, js_vs_baserate DOUBLE, log_ev_ratio DOUBLE, "
        "eiv_nominal DOUBLE, eiv_baserate DOUBLE, excess_nominal DOUBLE, p50_peak DOUBLE, "
        "peak_horizon INTEGER, delta_p50 DOUBLE, delta_p90 DOUBLE, movement_threshold DOUBLE, is_test BOOLEAN)"
    )
    con.executemany(
        "INSERT INTO forecast_deviation VALUES (?, ?, ?, ?, ?, ?, 'spd', 0.1, ?, 1, ?, ?, 1, 1, 1, 1, ?, FALSE)",
        [
            (RUN, PAK, "ensemble_mean_v2", "PAK", "DR", "PHASE3PLUS_IN_NEED", 0.6945, 1.1e7, 11_219_190.0, 1e6),
            (RUN, PAK, "ensemble_bayesmc_v2", "PAK", "DR", "PHASE3PLUS_IN_NEED", 0.6170, 1.1e7, 9_000_000.0, 1e6),
            (RUN, ECU, "ensemble_mean_v2", "ECU", "FL", "PA", 3.97, 7560.0, 392_888.0, 50_000.0),
            (RUN, ECU, "ensemble_bayesmc_v2", "ECU", "FL", "PA", 3.94, 7560.0, 382_660.0, 50_000.0),
        ],
    )
    con.execute("CREATE TABLE hs_triage (run_id TEXT, iso3 TEXT, hazard_code TEXT, is_test BOOLEAN)")
    con.executemany(
        "INSERT INTO hs_triage VALUES (?, ?, 'FL', ?)",
        [("hs_20261213T103429", c, False) for c in ("PAK", "ECU", "SOM", "AFG")]
        + [("hs_20261213T103429", "TST", True), ("hs_20261113T035247", "OLD", False)],
    )
    con.execute(
        "CREATE TABLE interpretations (interpretation_id TEXT, run_id TEXT, hs_run_id TEXT, kind TEXT, "
        "status TEXT, version INTEGER, content_json TEXT, figures_json TEXT, validation_json TEXT, "
        "created_at TIMESTAMP, is_test BOOLEAN)"
    )

    def _report(run, hs, entries, when):
        return (f"int_{run}", run, hs, "combined", "ok", 1, json.dumps({"attention": entries}),
                "{}", "{}", when, False)

    con.executemany(
        "INSERT INTO interpretations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            _report(PREV, "hs_20261113T035247", [
                {"iso3": "PAK", "hazard_code": "DR", "metric": "PHASE3PLUS_IN_NEED"},
                {"iso3": "COG", "hazard_code": "FL", "metric": "EVENT_OCCURRENCE"},
            ], "2026-11-14 00:00:00"),
            _report(RUN, "hs_20261213T103429", [
                {"iso3": "PAK", "hazard_code": "DR", "metric": "PHASE3PLUS_IN_NEED", "question_ids": [PAK]},
                {"iso3": "ECU", "hazard_code": "FL", "metric": "PA", "question_ids": [ECU]},
            ], "2026-12-14 00:00:00"),
        ],
    )
    con.close()


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    p = tmp_path / "review.duckdb"
    _make_db(p)
    return p


@pytest.fixture()
def client(db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


def test_7_the_map_reports_every_question_the_run_forecast(client) -> None:
    body = client.get("/v1/interpreter/attention_map").json()
    # Two questions carry a deviation row; the third has no anchor but was
    # still forecast, so the run's count is three.
    assert sum(r["n_questions"] for r in body["rows"]) == 2
    assert body["n_forecasts"] == 3
    assert body["n_countries_forecast"] == 3


def test_the_map_reports_how_many_countries_the_scan_looked_at(client) -> None:
    # The home page's first sentence: "Fred looked at N countries".
    body = client.get("/v1/interpreter/attention_map").json()
    assert body["n_countries_scanned"] == 4


def test_10_entry_changes_describe_the_report_list(client) -> None:
    body = client.get("/v1/interpreter/latest", params={"kind": "combined"}).json()
    ch = body["entry_changes"]
    assert [e["iso3"] for e in ch["entered"]] == ["ECU"]
    assert [e["iso3"] for e in ch["stayed"]] == ["PAK"]
    assert [e["iso3"] for e in ch["left"]] == ["COG"]
    # A full name, never the ambiguous short form "Congo".
    assert ch["left"][0]["country_name"] == "Republic of the Congo"
    assert ch["previous_run_id"] == PREV


def test_11_and_5_overview_reads_the_mean_and_the_excess(client) -> None:
    rows = {r["question_id"]: r for r in client.get("/v1/forecasts/overview").json()["rows"]}
    pak, ecu = rows[PAK], rows[ECU]
    # The simple average first, as the home page and report (owner decision).
    assert pak["model"] == "ensemble_mean_v2"
    assert pak["expected_excess"] == pytest.approx(11_219_190.0)
    assert pak["usual_level_small"] is False
    # Ecuador's 52x rests on a usual level of 7,560 people: marked.
    assert ecu["usual_level_small"] is True


def test_9_last_forecasted_ignores_backfill_and_sibyl(db_path: Path) -> None:
    from resolver.query.countries_index import compute_countries_index

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = {r["iso3"]: r for r in compute_countries_index(con)}
    finally:
        con.close()
    assert rows["PAK"]["last_forecasted"] == "2026-12-13"
    assert rows["PAK"]["n_forecasted"] == 1


def test_8_checked_counts_are_the_resolution_rate_sums(client) -> None:
    body = client.get("/v1/performance/track_record").json()
    rates = client.get("/v1/diagnostics/resolution_rates").json()["rows"]
    assert body["n_checked"] == sum(r["resolved_questions"] for r in rates)
    assert body["n_checkable"] == sum(
        r["total_questions"] - (r.get("pending_too_new") or 0) for r in rates
    )
