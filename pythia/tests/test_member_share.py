# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""The minimum model share, the panel of four and the cancelled cyclone switch
(prompt 14 A1, owner decisions of 29 December 2026)."""

from __future__ import annotations

import json
from datetime import date, datetime

import duckdb
import pytest

from interpreter import packs, render
from pythia import llm_profiles, member_share as ms, primary_aggregate as pa
from pythia.config import load as load_config
from pythia.forecast_names import EARNED_AGGREGATES, is_non_member
from pythia.tools import anchored_events as ae
from pythia.tools import anchored_pool as ap
from scripts.ai_bundle import experiment_followup as ef

JAN = "2027-02"  # the window the 13 January 2027 run opens
ZERO = {"1": 0.0, "2": 0.1, "3-6": 0.4}


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    for k in (ms.ENV, "PYTHIA_PRIMARY_AGGREGATE_ACE_FATALITIES_T1", "PYTHIA_PRIMARY_AGGREGATE_ACE_FATALITIES_T2"):
        monkeypatch.delenv(k, raising=False)


# --- the setting ------------------------------------------------------------

def test_the_shipped_minimum_is_a_quarter_everywhere():
    assert ms.validate_config(load_config()) == {"default": 0.25}
    assert ms.minimum_for("ACE", "FATALITIES", 1) == 0.25


@pytest.mark.parametrize("bad", [-0.1, 1.1, "a lot", True, float("nan"), None])
def test_a_share_outside_zero_to_one_fails_at_load(bad, tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        ms.validate_config({"forecaster": {"min_member_weight": {"default": bad}}})
    with pytest.raises(ValueError):
        ms.validate_config({"forecaster": {"min_member_weight": {"ACE/FATALITIES": 0.2}}})
    cfg = tmp_path / "c.yaml"
    cfg.write_text("forecaster:\n  min_member_weight:\n    default: 1.5\n")
    monkeypatch.setenv("PYTHIA_CONFIG_PATH", str(cfg))
    load_config.cache_clear()
    try:
        with pytest.raises(ValueError):
            load_config()
    finally:
        monkeypatch.undo()
        load_config.cache_clear()


def test_env_wins_and_a_group_entry_beats_the_default(monkeypatch):
    shares = {"forecaster": {"min_member_weight": {"default": 0.25, "ACE/FATALITIES/1": 0.1}}}
    monkeypatch.setattr("pythia.config.load", lambda: shares)
    assert ms.minimum_for("ACE", "FATALITIES", 1) == 0.1 and ms.minimum_for("ACE", "FATALITIES", 2) == 0.25
    monkeypatch.setenv(ms.ENV, "0.4")
    assert ms.minimum_for("ACE", "FATALITIES", 1) == 0.4
    monkeypatch.setenv(ms.ENV, "2")
    with pytest.raises(ValueError):
        ms.minimum_for("ACE", "FATALITIES", 1)


# --- where it applies -------------------------------------------------------

def test_the_minimum_lifts_only_the_groups_below_it():
    a = ms.apply("ensemble_anchored_v2", ZERO, hazard="ACE", metric="FATALITIES", track=1, window=JAN)
    assert a.used == {"1": 0.25, "2": 0.25, "3-6": 0.4}
    assert a.binding == {"1": True, "2": True, "3-6": False}
    p = a.payload()
    assert p["fitted_weights"] == ZERO and p["min_member_weight"] == 0.25 and p["weights"] == a.used


@pytest.mark.parametrize("name,hz,met,track,window,applies", [
    ("ensemble_anchored_v2", "ACE", "FATALITIES", 1, JAN, True),
    ("track2_anchored_v2", "ACE", "FATALITIES", 2, JAN, True),
    ("ensemble_anchored_v1", "ACE", "FATALITIES", 1, JAN, False),
    ("track2_anchored_v1", "ACE", "FATALITIES", 2, JAN, False),
    ("ensemble_anchored_p3_v1", "DR", "PHASE3PLUS_IN_NEED", 1, JAN, True),
    ("ensemble_anchored_p3_v1", "DR", "PHASE3PLUS_IN_NEED", 1, "2027-01", False),  # the override starts in 2027-02
    ("track2_anchored_p3_v1", "DR", "PHASE3PLUS_IN_NEED", 2, JAN, False),
    ("ensemble_anchored_bin_v1", "TC", "EVENT_OCCURRENCE", 1, JAN, False),
    ("ensemble_anchored_bin_v1", "DR", "EVENT_OCCURRENCE", 1, JAN, False),
])
def test_only_a_published_aggregate_gets_the_minimum(name, hz, met, track, window, applies):
    a = ms.apply(name, {"1": 0.0}, hazard=hz, metric=met, track=track, window=window)
    assert a.used["1"] == (0.25 if applies else 0.0)
    assert a.writes_twin is applies


def test_zero_restores_the_fitted_weights_and_writes_no_twin(monkeypatch):
    monkeypatch.setenv(ms.ENV, "0")
    a = ms.apply("ensemble_anchored_v2", ZERO, hazard="ACE", metric="FATALITIES", track=1, window=JAN)
    assert a.used == ZERO and not a.writes_twin


def test_the_live_conflict_row_and_its_twin(monkeypatch):
    monkeypatch.setenv("PYTHIA_ANCHORED_POOL", "1")
    ref = {h: [0.9, 0.1, 0, 0, 0, 0, 0] for h in range(1, 7)}
    monkeypatch.setattr(ap, "reference_pool_by_horizon", lambda *a, **k: ref)
    monkeypatch.setattr(ap, "load_weight_details", lambda con, t, pool="v1": {
        g: {"w": 0.0, "source": "fitted"} for g, _ in ap.HORIZON_GROUPS})
    q = {"question_id": "Q", "iso3": "SDN", "hazard_code": "ACE", "metric": "FATALITIES", "window_start_date": "2027-02-01"}
    member = {f"2027-{m:02d}": [0, 0, 0, 0, 0, 0, 1.0] for m in range(2, 8)}
    obj = ap.anchored_for_question(None, question=q, member_by_label=member, track=1, pool="v2")
    assert obj["spds"]["2027-02"]["probs"] == pytest.approx([0.675, 0.075, 0, 0, 0, 0, 0.25])
    assert obj["anchored"]["min_binding"]["1"] is True
    assert obj["earned"]["spds"]["2027-02"]["probs"] == pytest.approx(ref[1])
    assert obj["earned"]["anchored"]["weights"]["1"] == 0.0
    v1 = ap.anchored_for_question(None, question=q, member_by_label=member, track=1, pool="v1")
    assert "earned" not in v1 and "min_member_weight" not in v1["anchored"]


def test_the_live_phase3_row_and_its_twin(monkeypatch):
    monkeypatch.setenv("PYTHIA_EVENT_ANCHORED", "1")
    monkeypatch.setattr(ae, "reference_vectors", lambda *a, **k: {h: [1.0, 0, 0, 0, 0, 0] for h in range(1, 7)})
    monkeypatch.setattr(ae, "load_fit", lambda *a: {"weights": {"1": 0.35, "2": 0.1, "3-6": 0.1}, "form": "linear",
                                                    "beta": (0.0, 1.0), "as_of_month": "2027-01"})
    q = {"question_id": "Q", "iso3": "SOM", "hazard_code": "DR", "metric": "PHASE3PLUS_IN_NEED",
         "window_start_date": "2027-02-01"}
    obj = ae.anchored_for_question(None, question=q, member_by_h={h: [0, 0, 0, 0, 0, 1.0] for h in range(1, 7)}, track=1)
    assert obj["vectors"][1][5] == pytest.approx(0.35) and obj["vectors"][2][5] == pytest.approx(0.25)
    assert obj["earned"]["name"] == "ensemble_anchored_p3_v1_earned"
    assert obj["earned"]["vectors"][2][5] == pytest.approx(0.1)
    assert obj["payload"]["anchored_event"]["min_binding"] == {"1": False, "2": True, "3-6": True}


def test_the_twins_are_never_members_and_never_published():
    for n in ("ensemble_anchored_v2_earned", "track2_anchored_v2_earned", "ensemble_anchored_p3_v1_earned"):
        assert n in EARNED_AGGREGATES and is_non_member(n)
        assert n not in pa._allowed() and f"'{n}'" in pa.sql_choice("m", "h", "x", "t")
    from pythia.tools.compute_calibration_pythia import AGGREGATE_MODEL_NAMES
    from pythia.tools.compute_deviation import DEVIATION_MODEL_NAMES
    from scripts.ai_bundle.error_attribution import AGGREGATES

    assert EARNED_AGGREGATES <= set(AGGREGATE_MODEL_NAMES) and not EARNED_AGGREGATES & DEVIATION_MODEL_NAMES
    assert EARNED_AGGREGATES <= AGGREGATES


# --- the cyclone switch -----------------------------------------------------

def test_published_cyclone_events_stay_on_the_simple_average():
    names = ["ensemble_mean_v2", "ensemble_bayesmc_v2", "ensemble_anchored_bin_v1"]
    for window in ("2027-02", "2027-09"):
        assert pa.choose("TC", "EVENT_OCCURRENCE", 1, names, window=window) == "ensemble_mean_v2"


def test_the_monthly_rule_says_the_owner_cancelled_the_switch(monkeypatch):
    monkeypatch.setattr(ae, "GROUPS", (("TC", "EVENT_OCCURRENCE"),))
    monkeypatch.setattr(ae, "_outcomes", lambda con, met: {(f"q{i}", 1): 1 for i in range(20)})
    pairs = [ae.Pair("fc_1", f"q{i}", 1, "TC", "EVENT_OCCURRENCE", 1, [0.0, 1.0], [0.4, 0.6], [0.0, 1.0], "m")
             for i in range(20)]
    r = ae.rule(duckdb.connect(), pairs, {"TC/EVENT_OCCURRENCE": True})
    row = r["TC/EVENT_OCCURRENCE/1"]
    assert row["passes_rule"] is True and row["switch"] is False
    assert "passes the rule, but the owner cancelled this switch" in ae.render(r, {})


# --- the panel --------------------------------------------------------------

OLD = ["claude-opus-5", "gemini-3.1-pro-preview", "gemini-3.5-flash", "gpt-5.6-luna", "gpt-5.6-sol"]


def test_the_panel_is_four_and_luna_keeps_its_other_jobs():
    assert llm_profiles.voting_ensemble_model_ids() == [
        "gpt-6.1-sol", "claude-opus-5-5", "gemini-4-argon", "gemini-3.8-flash"]
    assert llm_profiles.get_role_model("grounding_openai_fallback") == "openai:gpt-6-luna"
    assert llm_profiles.model_family("gpt-6-luna") == "gpt_mini"
    assert "gpt-6-luna" not in {m["model_name"] for m in llm_profiles.active_scored_models()}


def test_a_run_is_held_to_its_own_lineup():
    current = llm_profiles.voting_ensemble_model_ids()
    assert llm_profiles.lineup_for_run(current) == current
    assert llm_profiles.lineup_for_run(current[:3]) == current          # a short run still reads short
    assert llm_profiles.lineup_for_run([]) == current
    assert sorted(llm_profiles.lineup_for_run(OLD)) == OLD               # five of five
    assert len(llm_profiles.lineup_for_run(OLD[1:])) == 5                # the old run that lost Claude
    december = current + ["gpt-6-luna"]
    assert sorted(llm_profiles.lineup_for_run(december)) == sorted(december)


def _rows(models):
    return [(m, 1, b, p) for m, vec in models.items() for b, p in enumerate(vec, 1)]


def test_the_fit_reads_the_present_panel_for_past_runs_too():
    rows = _rows({"gpt-5.6-sol": [1, 0], "claude-opus-5": [1, 0], "gpt-5.6-luna": [0, 1], "gpt-5.6-luna__raw": [0, 1]})
    assert ap._member_vectors_t1(rows, 2, ap.panel_families())[1] == [1, 0]
    assert ap._member_vectors_t1(rows, 2)[1][1] == pytest.approx(1 / 3)  # the backfill keeps every member


def test_the_phase3_fit_rebuilds_the_mean_where_member_rows_exist(monkeypatch):
    con = duckdb.connect()
    con.execute("CREATE TABLE questions (question_id TEXT, metric TEXT, track INTEGER)")
    con.execute("INSERT INTO questions VALUES ('A','PHASE3PLUS_IN_NEED',1),('B','PHASE3PLUS_IN_NEED',1)")
    con.execute("CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT, month_index INT, "
                "bucket_index INT, probability DOUBLE, is_test BOOLEAN)")
    for m, b in (("claude-opus-5", 1), ("gpt-5.6-luna", 6)):
        con.execute("INSERT INTO forecasts_raw VALUES ('fc_1','A',?,1,?,1.0,FALSE)", [m, b])
    pooled = [0.5, 0, 0, 0, 0, 0.5]
    monkeypatch.setattr(ae, "_primary_rows", lambda *a: {
        ("fc_1", q): {"iso3": "SOM", "window": "2026-08", "member": {1: list(pooled)}, "source": "ensemble_mean_v2"}
        for q in "AB"})
    monkeypatch.setattr(ae, "_outcomes", lambda *a: {("A", 1): 0, ("B", 1): 0})
    monkeypatch.setattr(ae, "reference_vectors", lambda *a, **k: {1: [1.0, 0, 0, 0, 0, 0]})
    monkeypatch.setattr(ap, "_forecast_dates", lambda *a: {})
    got = {s.question_id: s for s in ae.load_samples(con, "DR", "PHASE3PLUS_IN_NEED", 1, panel=ap.panel_families())}
    assert got["A"].member[0] == 1.0 and got["A"].extra["source"] == "members"
    assert got["B"].member == pooled and got["B"].extra["source"] == "ensemble_mean_v2"
    assert all(s.member == pooled for s in ae.load_samples(con, "DR", "PHASE3PLUS_IN_NEED", 1))


# --- what the report says ---------------------------------------------------

ROW = {"question_id": "SDN_ACE_FATALITIES_2027-02", "hazard_code": "ACE", "metric": "FATALITIES",
       "anchored_member_weight": 0.25, "anchored_fitted_weight": 0.0, "anchored_min_weight": 0.25,
       "anchored_min_binding": "True"}


def test_a_binding_minimum_is_said_and_no_credit_is_claimed():
    note = packs.blend_note(ROW)
    assert note == (
        "The published figure blends the historical pattern of this country's monthly conflict deaths with the "
        "forecasting models' view. The models carry a quarter of it. That is a minimum share set by design; on "
        "past questions of this kind, the historical pattern alone has scored better.")
    # A fitted weight above zero: the pattern alone did NOT score better.
    assert "a smaller share for the models has scored better" in packs.blend_note(
        {**ROW, "anchored_fitted_weight": "0.15"})
    free = packs.blend_note({**ROW, "metric": "PHASE3PLUS_IN_NEED", "hazard_code": "DR",
                             "anchored_member_weight": 0.35, "anchored_min_binding": "False"})
    assert "minimum" not in free and "about a third" in free


def test_an_old_report_keeps_its_method_note():
    content = {"kind": "current", "headline": "H", "attention": []}
    res = render.FigureResolver({}, {}, spd_by_question={})
    old = render.render_markdown(content, res, extras={"blend_notes": {"q": "n"}})
    assert "### How the conflict-death figures are made" in old and packs.BLEND_METHOD_NOTE_FITTED in old
    new = render.render_markdown(content, res, extras={"blend_notes": {"q": "n"},
                                                       "blend_method_note": packs.BLEND_METHOD_NOTE})
    assert "### How the blended figures are made" in new and "minimum set by design" in new


def test_the_bundle_carries_the_four_figures():
    from scripts.ai_bundle.build_current_run_bundle import _stamp_anchored_blend

    con = duckdb.connect()
    con.execute("CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT, spd_json TEXT)")
    block = ms.apply("ensemble_anchored_v2", {"1": 0.0, "2": 0.0, "3-6": 0.0}, hazard="ACE", metric="FATALITIES",
                     track=1, window=JAN).payload()
    con.execute("INSERT INTO forecasts_raw VALUES ('fc','q','ensemble_anchored_v2',?)", [json.dumps({"anchored": block})])
    rows = [{"question_id": "q", "deviation_model": "ensemble_anchored_v2", "peak_horizon": 4}]
    _stamp_anchored_blend(con, "fc", rows)
    r = rows[0]
    assert (r["anchored_member_weight"], r["anchored_fitted_weight"], r["anchored_min_weight"],
            r["anchored_min_binding"]) == (0.25, 0.0, 0.25, True)


# --- the register -----------------------------------------------------------

def _followup_db(n_alerts: int):
    con = duckdb.connect()
    con.execute("CREATE TABLE questions (question_id TEXT, iso3 TEXT, hazard_code TEXT, metric TEXT, track INT, "
                "window_start_date DATE, is_test BOOLEAN)")
    con.execute("CREATE TABLE resolutions (question_id TEXT, horizon_m INT, value DOUBLE, observed_month TEXT)")
    con.execute("CREATE TABLE scores (question_id TEXT, horizon_m INT, score_type TEXT, model_name TEXT, "
                "value DOUBLE, run_id TEXT, is_test BOOLEAN)")
    con.execute("CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, model_name TEXT, created_at TIMESTAMP, "
                "is_test BOOLEAN)")
    for i in range(45):
        q = f"q{i}"
        con.execute("INSERT INTO questions VALUES (?, 'PHL', 'TC', 'EVENT_OCCURRENCE', 1, DATE '2027-02-01', FALSE)", [q])
        con.execute("INSERT INTO resolutions VALUES (?, 1, ?, '2027-02')", [q, 1.0 if i < n_alerts else 0.0])
        con.execute("INSERT INTO forecasts_ensemble VALUES ('fc_1', ?, 'ensemble_mean_v2', ?, FALSE)",
                    [q, datetime(2027, 1, 13)])
        con.execute("INSERT INTO scores VALUES (?, 1, 'brier', 'ensemble_mean_v2', 0.10, 'fc_1', FALSE), "
                    "(?, 1, 'brier', '__ext_tc_event_ref', 0.05, NULL, FALSE)", [q, q])
    return con


def test_the_cyclone_watch_waits_for_alert_months():
    entry = next(e for e in ef.load_register()["experiments"] if e["id"] == "tc_event_mean_vs_reference_t1")
    today = date(2027, 4, 11)
    few = ef.evaluate_entry(_followup_db(2), entry, today=today)
    assert few["next_action"] == "wait" and "2 of the 5 alert months" in few["note"]
    enough = ef.evaluate_entry(_followup_db(6), entry, today=today)
    assert enough["next_action"] == "decide_now" and "does not trigger a switch" in enough["rule_says"]


def test_the_register_records_the_owner_decisions():
    by = {e["id"]: e for e in ef.load_register()["experiments"]}
    closed = by["tc_anchored_primary_live_t1"]
    assert closed["status"] == "abandoned" and "cancelled by the owner before its first run" in closed["decision"]["outcome"]
    for k in ("ace_t1", "ace_t2", "p3_t1"):
        e = by[f"min_member_share_25_{k}"]
        assert e["stopping_rule"]["min_n_per_arm"] == 60 and "no revert is proposed" in e["stopping_rule"]["on_decide"]
        assert e["measure"]["b"] == e["measure"]["a"] + "_earned"
