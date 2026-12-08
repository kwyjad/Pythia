# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""Drought and cyclone event references, the Phase 3+ reference, the event
anchored aggregates, the dated primary override and the all-hazard scorecard
(prompt 11 Parts C to H, Dec 2026)."""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path

import duckdb
import pytest

from pythia import primary_aggregate as pa
from pythia.tools import anchored_events as ae
from pythia.tools import anchored_pool as ap
from pythia.tools import event_reference as er
from pythia.tools import phase3_reference as p3

ROOT = Path(__file__).resolve().parents[2]


def _facts(con):
    con.execute(
        "CREATE TABLE facts_resolved (ym VARCHAR, iso3 VARCHAR, hazard_code VARCHAR, metric VARCHAR, "
        "value DOUBLE, alertlevel VARCHAR, publisher VARCHAR, created_at TIMESTAMP)")


def _drought_db(tmp_path, *, late_row: bool = False):
    """Country AAA in drought every other year for six months; BBB never."""
    con = duckdb.connect(str(tmp_path / "d.duckdb"))
    _facts(con)
    early = datetime(2018, 1, 1)
    for y in range(2017, 2026):
        for m in range(1, 13):
            ym = f"{y}-{m:02d}"
            alert = (y % 2 == 0) and 3 <= m <= 8
            con.execute("INSERT INTO facts_resolved VALUES (?, 'AAA', 'DR', 'event_occurrence', ?, ?, 'GDACS', ?)",
                        [ym, 1.0 if alert else 0.0, "Orange" if alert else "Green", early])
            con.execute("INSERT INTO facts_resolved VALUES (?, 'BBB', 'DR', 'event_occurrence', 0, 'Green', "
                        "'GDACS', ?)", [ym, early])
    if late_row:
        con.execute("INSERT INTO facts_resolved VALUES ('2025-03', 'BBB', 'DR', 'event_occurrence', 1, "
                    "'Orange', 'GDACS', TIMESTAMP '2025-06-01')")
    return con


def test_the_panel_never_holds_the_month_in_progress_and_reads_as_of(tmp_path):
    con = _drought_db(tmp_path, late_row=True)
    panel = er.load_panel(con, "DR", countries=["AAA", "BBB"], today=date(2025, 6, 20))
    assert panel.end == "2025-05"
    assert panel.rank("BBB", "2025-03") == 2
    before = er.load_panel(con, "DR", countries=["AAA", "BBB"], today=date(2025, 4, 13),
                           written_before=datetime(2025, 4, 13))
    assert before.rank("BBB", "2025-03") == 0  # written after the forecast date


def test_rows_carry_the_level_state_and_the_outcome(tmp_path):
    con = _drought_db(tmp_path)
    panel = er.load_panel(con, "DR", countries=["AAA", "BBB"], today=date(2026, 1, 20))
    rows = er.build_rows(panel, first_month="2024-05", last_month="2024-05")
    aaa = {r["h"]: r for r in rows if r["iso3"] == "AAA"}
    names = er.feature_names("DR", 1)
    assert aaa[1]["x"][names.index("state_orange")] == 1.0     # April 2024 in alert
    assert aaa[1]["target"] == "2024-06" and aaa[1]["y"] == 1
    assert aaa[4]["target"] == "2024-09" and aaa[4]["y"] == 0
    assert aaa[1]["persistence"] == 1.0


def test_the_split_moves_back_until_the_test_period_holds_enough_events():
    rows = [{"y": 1, "h": 1, "target": f"{y}-06"} for y in range(2015, 2027) for _ in range(20)]
    sp = er.choose_split(rows, "2015-01")
    assert sp["test_from"] <= "2024-01" and sp["test_alert_months_h1"] >= er.MIN_TEST_EVENTS


def test_the_fitted_reference_learns_persistence(tmp_path):
    con = _drought_db(tmp_path)
    panel = er.load_panel(con, "DR", countries=["AAA", "BBB"], today=date(2026, 1, 20))
    rows = er.build_rows(panel, last_month="2025-11")
    model = er.fit_model(rows, hazard="DR", version=1, train_end="2022-12", val_end="2023-12")
    assert model is not None
    test = [r for r in rows if r["month"] == "2024-05" and r["h"] == 1]
    p = dict(zip([r["iso3"] for r in test], model.predict(test)))
    assert p["AAA"] > 0.5 > p["BBB"]
    assert all(er.PROB_FLOOR <= v <= 1 - er.PROB_FLOOR for v in p.values())


def test_reference_probs_reads_six_horizons_and_never_its_own_outcome(tmp_path):
    con = _drought_db(tmp_path)
    er.reset_cache()
    probs = er.reference_probs(con, "AAA", "DR", "2024-06")
    assert sorted(probs) == [1, 2, 3, 4, 5, 6]
    model = er.model_as_of(con, "DR", "2024-05")
    assert model is not None and model.val_end <= "2024-04"


def test_reliability_bins_and_the_under_ten_percent_share():
    rows = [{"iso3": "A", "y": 1}, {"iso3": "A", "y": 0}, {"iso3": "B", "y": 1}]
    ev = er.evaluate(rows, {"climatology": [0.5, 0.5, 0.5], "reference": [0.05, 0.02, 0.9]})
    assert ev["forecasts"]["reference"]["alert_months_under_10pct"] == pytest.approx(0.5)
    assert [b["n"] for b in ev["forecasts"]["reference"]["reliability"]] == [1, 1, 0, 0, 1]


# ---------------------------------------------------------------------------
# Phase 3+
# ---------------------------------------------------------------------------

def test_a_projection_counts_only_once_assumed_known():
    assert p3.projection_known("2026-08", "2026-05")
    assert not p3.projection_known("2026-09", "2026-05")


def test_point_forecasts_take_the_projection_then_persistence():
    cur = {"2026-03": 2_000_000.0}
    proj = {"2026-06": 6_000_000.0, "2026-10": 6_000_000.0}
    pts = p3.point_forecasts(cur, proj, "2026-05", ["2026-06", "2026-10"])
    assert pts["2026-06"]["kind"] == "projection"
    assert pts["2026-10"]["kind"] == "persistence"
    vec = p3.spread(pts["2026-06"]["bucket"], "projection", 1, {}, 6)
    assert sum(vec) == pytest.approx(1.0) and max(vec) == vec[pts["2026-06"]["bucket"]]


# ---------------------------------------------------------------------------
# Anchored aggregates
# ---------------------------------------------------------------------------

def test_two_band_rps_is_the_brier_score():
    for p_yes, outcome in ((0.3, 0), (0.3, 1), (0.9, 0)):
        assert ap.rps([p_yes, 1 - p_yes], outcome) == pytest.approx(ae._brier_yes(p_yes, outcome))


def _bin_samples(n, member_p, ref_p, yes, month="2026-08", h=1):
    return [ap.Sample(f"q{i}{month}", "r", h, [member_p, 1 - member_p], [ref_p, 1 - ref_p],
                      0 if yes else 1, month, None) for i in range(n)]


def test_a_reference_that_is_right_takes_the_weight_from_the_models():
    s = _bin_samples(30, 0.05, 0.9, True) + _bin_samples(30, 0.05, 0.9, True, month="2026-09")
    res = ae.fit_group(s, "DR", "EVENT_OCCURRENCE", 1)
    assert {f.group: f.w for f in res.fits}["1"] == 0.0
    assert res.loo["linear"] is not None


def test_binary_rows_follow_the_binary_convention_in_both_tables(tmp_path):
    con = duckdb.connect(str(tmp_path / "w.duckdb"))
    con.execute("CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT, month_index INT, "
                "bucket_index INT, probability DOUBLE, ok BOOLEAN, status TEXT, spd_json TEXT, horizon_m INT, "
                "class_bin TEXT, p DOUBLE, is_test BOOLEAN)")
    con.execute("CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, iso3 TEXT, hazard_code TEXT, "
                "metric TEXT, model_name TEXT, month_index INT, bucket_index INT, probability DOUBLE, "
                "ev_value DOUBLE, weights_profile TEXT, created_at TIMESTAMP, status TEXT, "
                "human_explanation TEXT, is_test BOOLEAN)")
    q = {"question_id": "AAA_DR_EVENT_OCCURRENCE_2027-01", "iso3": "AAA", "hazard_code": "DR",
         "metric": "EVENT_OCCURRENCE"}
    ae.write_rows(con, "fc_1", q, ae.BIN_T1, {1: [0.3, 0.7]}, {"x": 1}, False)
    for table in ("forecasts_raw", "forecasts_ensemble"):
        rows = con.execute(f"SELECT bucket_index, probability FROM {table} ORDER BY 1").fetchall()
        assert rows == [(1, 0.3), (2, 0.7), (3, 0.0), (4, 0.0), (5, 0.0)]


def test_the_new_aggregates_are_never_members():
    from pythia.forecast_names import is_non_member

    for n in (ae.BIN_T1, ae.BIN_T2, ae.P3_T1, ae.P3_T2, ae.backfill_name("EVENT_OCCURRENCE", 1)):
        assert is_non_member(n)


def test_the_flag_is_held_equal_in_config_and_both_workflows():
    from pythia.config import load

    assert load()["forecaster"]["event_anchored"] is True
    for wf in ("pythia_pipeline_stage.yml", "run_horizon_scanner.yml"):
        text = (ROOT / ".github" / "workflows" / wf).read_text()
        assert re.search(r'PYTHIA_EVENT_ANCHORED:\s*"1"', text), wf


# ---------------------------------------------------------------------------
# The dated override
# ---------------------------------------------------------------------------

def test_the_phase3_switch_waits_for_its_window():
    have = ["ensemble_bayesmc_v2", "ensemble_mean_v2", ae.P3_T1]
    assert pa.choose("DR", "PHASE3PLUS_IN_NEED", 1, have, window="2027-01") == "ensemble_bayesmc_v2"
    assert pa.choose("DR", "PHASE3PLUS_IN_NEED", 1, have, window="2027-02") == ae.P3_T1
    assert pa.choose("DR", "PHASE3PLUS_IN_NEED", 2, have + ["track2_flash"], window="2027-03") != ae.P3_T1
    assert pa.choose("DR", "EVENT_OCCURRENCE", 1, have + [ae.BIN_T1], window="2027-03") == "ensemble_bayesmc_v2"
    d = pa.describe()
    assert "DR/PHASE3PLUS_IN_NEED/1" in d["scheduled"] or "DR/PHASE3PLUS_IN_NEED/1" in d["overrides"]


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------

def test_the_scorecard_compares_every_candidate_with_the_reference_and_the_published(tmp_path):
    from pythia.tools import scorecard

    con = duckdb.connect(str(tmp_path / "s.duckdb"))
    con.execute("CREATE TABLE questions (question_id TEXT, iso3 TEXT, hazard_code TEXT, metric TEXT, "
                "window_start_date DATE, track INT, is_test BOOLEAN)")
    con.execute("CREATE TABLE resolutions (question_id TEXT, horizon_m INT, value DOUBLE)")
    con.execute("CREATE TABLE scores (question_id TEXT, horizon_m INT, metric TEXT, score_type TEXT, "
                "model_name TEXT, value DOUBLE, run_id TEXT, is_test BOOLEAN)")
    con.execute("CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, model_name TEXT, is_test BOOLEAN)")
    for i in range(12):
        q = f"C{i:02d}_TC_EVENT_OCCURRENCE_2026-10"
        con.execute("INSERT INTO questions VALUES (?, ?, 'TC', 'EVENT_OCCURRENCE', DATE '2026-10-01', 1, FALSE)",
                    [q, f"C{i:02d}"])
        con.execute("INSERT INTO resolutions VALUES (?, 1, ?)", [q, 1.0 if i < 3 else 0.0])
        con.execute("INSERT INTO forecasts_ensemble VALUES ('fc_9', ?, 'ensemble_bayesmc_v2', FALSE)", [q])
        for model, val, run in (("ensemble_bayesmc_v2", 0.30, "fc_9"), ("__ext_climatology", 0.10, None),
                                ("__ext_tc_event_ref", 0.05, None)):
            con.execute("INSERT INTO scores VALUES (?, 1, 'EVENT_OCCURRENCE', 'brier', ?, ?, ?, FALSE)",
                        [q, model, val + i * 0.001, run])
    res = scorecard.build(con)
    rows = {(r["candidate"], r["class"]): r for r in res["rows"]}
    ref = rows[("__ext_tc_event_ref", "all")]
    assert ref["diff_vs_reference"] == pytest.approx(-0.05)
    assert ref["diff_vs_primary"] == pytest.approx(-0.25) and ref["prim_verdict"] == "better"
    assert rows[("__ext_tc_event_ref", "alert")]["n_pairs"] == 3
    assert rows[("published_primary", "all")]["prim_verdict"] == "-"
    out = scorecard.write_outputs(res, tmp_path / "o")
    assert out["csv"].read_text().startswith("hazard_code,metric")
