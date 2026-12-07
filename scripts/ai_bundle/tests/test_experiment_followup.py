# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""The experiments register, its follow-up statuses and the CI guard (Dec 2026)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pytest
import yaml

from scripts.ai_bundle import experiment_followup as ef
from scripts.ai_bundle.error_attribution import ROLLUP_SPLIT_KEYS

ROOT = Path(__file__).resolve().parents[3]


def test_every_arm_column_and_production_flag_is_registered():
    texts = {p: (ROOT / p).read_text(encoding="utf-8") for p in ef.PRODUCTION_WORKFLOWS}
    problems = ef.guard_problems(ef.load_register(ROOT / "docs/experiments_register.yml"), texts,
                                 ROLLUP_SPLIT_KEYS)
    assert problems == [], "\n".join(problems)


def test_the_guard_fails_on_an_unregistered_flag_and_column():
    reg = ef.load_register(ROOT / "docs/experiments_register.yml")
    texts = {"wf.yml": "env:\n  PYTHIA_NEW_IDEA_SHARE: \"0.5\"\n"}
    problems = ef.guard_problems(reg, texts, list(ROLLUP_SPLIT_KEYS) + ["brand_new_arm"])
    assert any("PYTHIA_NEW_IDEA_SHARE" in p for p in problems)
    assert any("brand_new_arm" in p for p in problems)


def test_register_entries_carry_the_required_fields():
    reg = yaml.safe_load((ROOT / "docs/experiments_register.yml").read_text(encoding="utf-8"))
    ids = set()
    for e in reg["experiments"]:
        for k in ("id", "title", "status", "hypothesis", "origin", "scope", "unit", "arms",
                  "flag", "first_run", "metric", "comparison", "stopping_rule", "decision", "measure"):
            assert k in e, (e.get("id"), k)
        assert e["status"] in ("planned", "running", "decide", "decided", "abandoned")
        assert e["measure"]["kind"] in ef.MEASURES
        assert e["stopping_rule"].get("review_by")
        assert e["id"] not in ids
        ids.add(e["id"])
    for needed in ("anchored_pool_t1", "anchored_pool_t2", "ace_v2a_flash", "ace_v2b_flash",
                   "ace_v2b_opus", "adversarial_withheld_arm"):
        assert needed in ids


# ---------------------------------------------------------------------------
# A small DB exercising every next_action
# ---------------------------------------------------------------------------

def _db(tmp_path):
    con = duckdb.connect(str(tmp_path / "f.duckdb"))
    con.execute("CREATE TABLE questions (question_id TEXT, hazard_code TEXT, metric TEXT, track INTEGER, "
                "window_start_date DATE, is_test BOOLEAN)")
    con.execute("CREATE TABLE resolutions (question_id TEXT, horizon_m INTEGER, value DOUBLE)")
    con.execute("CREATE TABLE scores (question_id TEXT, horizon_m INTEGER, model_name TEXT, run_id TEXT, "
                "score_type TEXT, value DOUBLE, is_test BOOLEAN)")
    con.execute("CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, model_name TEXT, "
                "month_index INTEGER, bucket_index INTEGER, probability DOUBLE, advice_arm TEXT, "
                "is_test BOOLEAN, created_at TIMESTAMP)")
    con.execute("CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT, "
                "month_index INTEGER, bucket_index INTEGER, probability DOUBLE, prompt_variant TEXT, "
                "reasoning_trace_json TEXT, is_test BOOLEAN)")
    return con


def _add_question(con, qid, arm, a_score, b_score, *, run="fc_1"):
    con.execute("INSERT INTO questions VALUES (?, 'ACE', 'FATALITIES', 1, DATE '2026-08-01', FALSE)", [qid])
    con.execute("INSERT INTO resolutions VALUES (?, 1, 10)", [qid])
    con.execute("INSERT INTO forecasts_ensemble VALUES (?, ?, 'ensemble_bayesmc_v2', 1, 1, 1.0, ?, FALSE, now())",
                [run, qid, arm])
    con.execute("INSERT INTO scores VALUES (?, 1, 'ensemble_bayesmc_v2', ?, 'crps', ?, FALSE)",
                [qid, run, a_score if arm == "advice" else b_score])
    con.execute("INSERT INTO scores VALUES (?, 1, 'ensemble_anchored_v1', ?, 'crps', ?, FALSE)",
                [qid, run, a_score - 0.05])


def _reg(**over):
    entry = {
        "id": "advice", "status": "running", "metric": "rps", "comparison": "advice minus no_advice",
        "arms": {"column": "advice_arm", "values": ["advice", "no_advice"]},
        "flag": {"name": "X", "production": "0.5"},
        "first_run": {"date": "2026-07-15"},
        "stopping_rule": {"min_n_per_arm": 3, "review_by": "2030-01-01"},
        "measure": {"kind": "arm_column", "column": "advice_arm", "a": "advice", "b": "no_advice",
                    "score_family": "spd"},
    }
    entry.update(over)
    return {"experiments": [entry], "not_experiments": {}}


def test_wait_with_a_projection(tmp_path):
    con = _db(tmp_path)
    _add_question(con, "q1", "advice", 0.1, 0.2)
    _add_question(con, "q2", "no_advice", 0.1, 0.2)
    rows = ef.followup_rows(con, _reg(), today=date(2026, 9, 20))
    r = rows[0]
    assert r["next_action"] == "wait"
    assert r["n_a"] == 1 and r["n_b"] == 1
    assert r["projected_round"]


def test_decide_now_then_overdue(tmp_path):
    con = _db(tmp_path)
    for i in range(3):
        _add_question(con, f"a{i}", "advice", 0.1 + i * 0.01, 0.0)
        _add_question(con, f"b{i}", "no_advice", 0.0, 0.3 + i * 0.01)
    r = ef.followup_rows(con, _reg(), today=date(2026, 9, 20))[0]
    assert r["next_action"] == "decide_now"
    assert "below zero" in (r["rule_says"] or "")
    # Two rounds later, still in decide: overdue.
    r2 = ef.followup_rows(con, _reg(), today=date(2026, 11, 20))[0]
    assert r2["next_action"] == "overdue"
    assert r2["rounds_in_decide"] >= 2


def test_overdue_past_review_by(tmp_path):
    con = _db(tmp_path)
    _add_question(con, "q1", "advice", 0.1, 0.2)
    reg = _reg(stopping_rule={"min_n_per_arm": 50, "review_by": "2026-09-01"})
    r = ef.followup_rows(con, reg, today=date(2026, 9, 20))[0]
    assert r["next_action"] == "overdue"


def test_no_data_and_not_started(tmp_path):
    con = _db(tmp_path)
    reg = _reg(measure={"kind": "paired_models", "a": "ensemble_anchored_v1", "b": "ensemble_bayesmc_v2",
                        "score_type": "crps"})
    assert ef.followup_rows(con, reg, today=date(2026, 9, 20))[0]["next_action"] == "no_data"
    reg2 = _reg(first_run={"date": "2026-12-13"})
    assert ef.followup_rows(con, reg2, today=date(2026, 9, 20))[0]["next_action"] == "wait"


def test_decided_is_none(tmp_path):
    con = _db(tmp_path)
    r = ef.followup_rows(con, _reg(status="decided"), today=date(2026, 9, 20))[0]
    assert r["next_action"] == "none"


def test_unregistered_arm_value_and_lane(tmp_path):
    con = _db(tmp_path)
    _add_question(con, "q1", "mystery_arm", 0.1, 0.2)
    con.execute("INSERT INTO scores VALUES ('q1', 1, 'gemini-3.8-flash__lane_ace_v9', 'fc_1', 'crps', 0.1, FALSE)")
    rows = ef.followup_rows(con, _reg(), today=date(2026, 9, 20))
    un = [r for r in rows if r["next_action"] == "unregistered"]
    assert any("mystery_arm" in r["id"] for r in un)
    assert any("ace_v9" in r["id"] for r in un)
    issues = ef.cycle_issues(rows)
    assert all(i["severity"] == "degraded" for i in issues) and issues


def test_paired_models_measure(tmp_path):
    con = _db(tmp_path)
    for i in range(4):
        _add_question(con, f"q{i}", "advice", 0.2, 0.0)
    reg = _reg(stopping_rule={"min_n_per_arm": 3, "review_by": "2030-01-01"},
               measure={"kind": "paired_models", "a": "ensemble_anchored_v1", "b": "ensemble_bayesmc_v2",
                        "score_type": "crps"})
    r = ef.followup_rows(con, reg, today=date(2026, 9, 20))[0]
    assert r["paired"] is True and r["n_a"] == 4
    assert r["diff"] == pytest.approx(-0.05)


def test_digest_lines_list_decide_now_first(tmp_path):
    rows = [{"id": "x", "next_action": "wait"}, {"id": "y", "next_action": "decide_now"}]
    ordered = sorted(rows, key=lambda r: {"decide_now": 1, "wait": 4}[r["next_action"]])
    text = "\n".join(ef.digest_lines(ordered))
    assert text.index("| y |") < text.index("| x |")


def test_paired_rows_carry_breaks_and_stays(tmp_path):
    """Part D (Dec 2026): the paired comparison on the months that moved."""
    con = _db(tmp_path)
    for i in range(14):
        _add_question(con, f"q{i}", "advice", 0.2, 0.0)
    reg = _reg(stopping_rule={"min_n_per_arm": 3, "review_by": "2030-01-01"},
               measure={"kind": "paired_models", "a": "ensemble_anchored_v1", "b": "ensemble_bayesmc_v2",
                        "score_type": "crps"})
    # q0..q11 broke, q12..q13 stayed (an injected classifier; the real one
    # reads the level month through conflict_breaks).
    classify = lambda qid, h, run: "break" if int(str(qid)[1:]) < 12 else "stay"  # noqa: E731
    r = ef.evaluate_entry(con, reg["experiments"][0], today=date(2026, 9, 20), classify=classify)
    assert r["n_breaks"] == 12 and r["n_stays"] == 2
    assert r["diff_breaks"] == pytest.approx(-0.05)
    assert r["breaks_disagree"] is False
    lines = ef.digest_lines([r])
    assert any("opposite directions" in ln for ln in lines)


def test_breaks_columns_are_in_the_csv_header():
    for c in ("diff_breaks", "n_breaks", "diff_stays", "n_stays", "breaks_disagree"):
        assert c in ef.FOLLOWUP_COLUMNS


def test_a_watch_acts_only_on_its_early_rule(tmp_path):
    # Dec 2026: the published anchored figure against BayesMC. Reaching the
    # pair count is no reason to act; an interval entirely above zero (the
    # published figure worse) is, and the row says to revert.
    con = _db(tmp_path)
    for i in range(4):
        _add_question(con, f"q{i}", "advice", 0.2 + i * 0.01, 0.0)
    watch = {"min_n_per_arm": 3, "review_by": "2030-01-01", "watch": True,
             "early": {"n": 3, "rule": "interval_above_zero"},
             "on_trigger": "propose reverting the published figure to BayesMC"}
    reg = _reg(stopping_rule=watch, measure={"kind": "paired_models", "a": "ensemble_anchored_v1",
                                              "b": "ensemble_bayesmc_v2", "score_type": "crps"})
    # anchored is 0.05 better on every pair: the watch waits.
    assert ef.followup_rows(con, reg, today=date(2026, 9, 20))[0]["next_action"] == "wait"
    con.execute("UPDATE scores SET value = value + 0.1 WHERE model_name = 'ensemble_anchored_v1'")
    r = ef.followup_rows(con, reg, today=date(2026, 9, 20))[0]
    assert r["next_action"] == "decide_now"
    assert "revert" in r["rule_says"]


def test_the_published_conflict_figure_is_watched_and_the_ace_adversarial_arm_closed():
    reg = ef.load_register(ROOT / "docs/experiments_register.yml")
    by = {e["id"]: e for e in reg["experiments"]}
    for t in ("t1", "t2"):
        w = by[f"anchored_primary_live_{t}"]
        assert w["status"] == "running" and w["stopping_rule"]["watch"] is True
        assert w["stopping_rule"]["early"] == {"n": 40, "rule": "interval_above_zero"}
        assert by[f"anchored_pool_{t}"]["status"] == "decided"
    assert by["adversarial_withheld_arm"]["status"] == "decided"
    assert by["adversarial_withheld_arm_other"]["status"] == "running"


def test_an_early_rule_on_breaks_reads_the_break_months(tmp_path):
    """Prompt 10 (Dec 2026): ``early: {on: breaks}`` decides on break months
    alone. Here the candidate is better on every pair, but the stays outnumber
    the breaks; the rule fires once there are enough breaks, not before."""
    con = _db(tmp_path)
    for i in range(14):
        _add_question(con, f"q{i}", "advice", 0.2 + i * 0.001, 0.0)
    rule = {"min_n_per_arm": 60, "review_by": "2030-01-01", "watch": True,
            "early": {"n": 10, "rule": "interval_below_zero", "on": "breaks"},
            "on_trigger": "propose using the nowcast pool"}
    reg = _reg(stopping_rule=rule, measure={"kind": "paired_models", "a": "ensemble_anchored_v1",
                                             "b": "ensemble_bayesmc_v2", "score_type": "crps"})
    few = lambda qid, h, run: "break" if int(str(qid)[1:]) < 4 else "stay"  # noqa: E731
    r = ef.evaluate_entry(con, reg["experiments"][0], today=date(2026, 9, 20), classify=few)
    assert r["n_breaks"] == 4 and r["next_action"] == "wait"
    many = lambda qid, h, run: "break" if int(str(qid)[1:]) < 12 else "stay"  # noqa: E731
    r = ef.evaluate_entry(con, reg["experiments"][0], today=date(2026, 9, 20), classify=many)
    assert r["n_breaks"] == 12 and r["next_action"] == "decide_now"
    assert "nowcast" in r["rule_says"]
