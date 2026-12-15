# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The conflict scorecard (Dec 2026, prompt 10 Part G): one yardstick, five
classes, verdicts that say when the sample cannot judge."""

from __future__ import annotations

import json

import duckdb
import pytest

from pythia.tools import conflict_scorecard as cs


def test_rps_matches_compute_scores():
    from pythia.tools.compute_scores import _rps

    p = [0.1, 0.2, 0.3, 0.2, 0.1, 0.05, 0.05]
    for j in range(7):
        assert cs.rps(p, j) == pytest.approx(_rps(p, j))


def test_cannot_judge_is_not_no_difference():
    mdd, _ = cs.power(-0.02, 0.02, 40, 0.01)
    assert mdd > cs.CANNOT_JUDGE_MDD
    assert cs.verdict(0.0, -0.02, 0.02, 40, mdd) == "cannot yet judge"
    mdd2, _ = cs.power(-0.001, 0.001, 400, 0.002)
    assert cs.verdict(0.0, -0.001, 0.001, 400, mdd2) == "no difference detectable"
    assert cs.verdict(-0.01, -0.02, -0.005, 40, mdd) == "better"
    assert cs.verdict(0.01, 0.005, 0.02, 40, mdd) == "worse"
    assert cs.verdict(-0.01, -0.02, -0.005, 9, mdd) == "too few"


def test_more_pairs_scale_with_the_square_of_the_gap():
    mdd, need = cs.power(-0.004, 0.004, 100, 0.002)
    # se = 0.008 / 3.29, mdd = 2.49 se ~ 0.00604; (0.00604/0.002)^2 ~ 9.1x
    assert mdd == pytest.approx((cs.Z90 + cs.Z80) * 0.008 / (2 * cs.Z90))
    assert 800 <= need <= 820


def _db(tmp_path):
    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    con.execute("""CREATE TABLE questions (question_id TEXT, iso3 TEXT, hazard_code TEXT, metric TEXT,
                   window_start_date DATE, track INTEGER, is_test BOOLEAN)""")
    con.execute("""CREATE TABLE resolutions (question_id TEXT, horizon_m INTEGER, value DOUBLE)""")
    con.execute("""CREATE TABLE scores (question_id TEXT, horizon_m INTEGER, metric TEXT, score_type TEXT,
                   model_name TEXT, value DOUBLE, run_id TEXT, is_test BOOLEAN)""")
    con.execute("""CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, iso3 TEXT,
                   hazard_code TEXT, metric TEXT, model_name TEXT, month_index INTEGER,
                   bucket_index INTEGER, probability DOUBLE, created_at TIMESTAMP, is_test BOOLEAN)""")
    con.execute("""CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT,
                   month_index INTEGER, bucket_index INTEGER, probability DOUBLE)""")
    con.execute("""CREATE TABLE baseline_scored_forecasts (question_id TEXT, horizon_m INTEGER,
                   model_name TEXT, metric TEXT, spd_json TEXT)""")
    con.execute("""CREATE TABLE acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities DOUBLE,
                   updated_at TIMESTAMP)""")
    return con


def _fill(con, n_countries=12):
    # 24 quiet-ish months at 30 deaths (bucket 3, 25-<100) for each country.
    for i in range(n_countries):
        iso = f"C{i:02d}"
        for k in range(24):
            y, m = 2024 + (k // 12), k % 12 + 1
            con.execute("INSERT INTO acled_monthly_fatalities VALUES (?, ?, 30, ?)",
                        [iso, f"{y}-{m:02d}-01", f"{y + (m == 12)}-{(m % 12) + 1:02d}-20"])
        qid = f"{iso}_ACE_FATALITIES_2026-01"
        con.execute("INSERT INTO questions VALUES (?, ?, 'ACE', 'FATALITIES', '2026-01-01', 1, FALSE)",
                    [qid, iso])
        outcome = 30 if i % 2 == 0 else 150   # stay, or one bucket up
        con.execute("INSERT INTO resolutions VALUES (?, 1, ?)", [qid, outcome])
        good = [0.01, 0.01, 0.01, 0.94, 0.01, 0.01, 0.01]
        bad = [0.30, 0.30, 0.10, 0.10, 0.10, 0.05, 0.05]
        realised = 3 if outcome == 30 else 4
        for b, (pg, pb) in enumerate(zip(good, bad), start=1):
            for model, p in (("ensemble_mean_v2", pb), ("ensemble_bayesmc_v2", pg)):
                con.execute("INSERT INTO forecasts_ensemble VALUES ('fc_1', ?, ?, 'ACE', 'FATALITIES', ?, 1, ?, ?, "
                            "'2025-12-13', FALSE)", [qid, iso, model, b, p])
        con.execute("INSERT INTO forecasts_raw VALUES ('fc_1', ?, 'member_x', 1, 1, 1.0)", [qid])
        con.execute("INSERT INTO baseline_scored_forecasts VALUES (?, 1, '__ext_ref_pool_v2', 'FATALITIES', ?)",
                    [qid, json.dumps(good)])
        for model, vec, run in (("ensemble_mean_v2", bad, "fc_1"), ("ensemble_bayesmc_v2", good, "fc_1"),
                                ("__ext_ref_pool_v2", good, None)):
            con.execute("INSERT INTO scores VALUES (?, 1, 'FATALITIES', 'crps', ?, ?, ?, FALSE)",
                        [qid, model, cs.rps(vec, realised), run])


def test_build_on_a_small_db(tmp_path, monkeypatch):
    con = _db(tmp_path)
    _fill(con)
    res = cs.build(con)
    assert res["n_pairs"] == 12 and res["n_countries"] == 12
    assert res["class_counts"]["stay"] == 6 and res["class_counts"]["break1"] == 6
    by = {(r["candidate"], r["outcome_class"]): r for r in res["rows"]}
    # the published primary is the default chain's head, the simple average
    # since 15 Dec 2026 (the bad vector here)
    prim = by[(cs.PRIMARY, "all")]
    assert prim["mean_rps"] == pytest.approx(by[("ensemble_mean_v2", "all")]["mean_rps"])
    assert prim["verdict_vs_ref_pool_v2"] == "worse"
    ref = by[(cs.REF, "all")]
    assert ref["verdict_vs_ref_pool_v2"] == "self"
    assert ref["mean_p_realised"] == pytest.approx((0.94 + 0.01) / 2)
    assert by[("ensemble_mean_v2", "stay")]["n_pairs"] == 6
    # every row carries every field the report reads
    paths = cs.write_outputs(res, tmp_path / "out")
    header = paths["csv"].read_text().splitlines()[0].split(",")
    assert tuple(header) == cs.FIELDS
    assert "Conflict scorecard" in paths["md"].read_text()
    assert json.loads(paths["json"].read_text())["fields"] == list(cs.FIELDS)


def test_test_questions_are_left_out(tmp_path):
    con = _db(tmp_path)
    _fill(con, n_countries=3)
    con.execute("UPDATE questions SET is_test = TRUE WHERE iso3 = 'C00'")
    assert cs.build(con)["n_pairs"] == 2


def test_case_review_takes_the_month_before():
    pairs = {
        ("q1", 1): {"iso3": "YEM", "target_ym": "2026-09", "outcome_bucket": 6, "level_bucket": 4,
                    "event": ("escalation", "2026-09")},
        ("q0", 3): {"iso3": "YEM", "target_ym": "2026-09", "outcome_bucket": 6, "level_bucket": 4,
                    "event": ("escalation", "2026-09")},
    }
    cands = {cs.REF: {("q1", 1): {"rps": 0.1, "probs": [0, 0, 0, 0, 0.5, 0.3, 0.2]},
                      ("q0", 3): {"rps": 0.2, "probs": [0, 0, 0, 0, 1.0, 0, 0]}}}
    rows = cs.case_review(pairs, cands)
    assert len(rows) == 1 and rows[0]["horizon_m"] == 1
    assert rows[0]["p_realised"] == pytest.approx(0.2)
    assert rows[0]["mass_up2"] == pytest.approx(0.2)
