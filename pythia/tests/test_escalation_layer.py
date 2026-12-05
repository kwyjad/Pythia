# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The escalation layer (prompt 9): the screen, the precursor coder, the
judge, the follow-up, the flags and the two uses that are built."""

from __future__ import annotations

import json
import math
import re
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pytest
import yaml

from pythia import escalation_flags
from pythia.tools import escalation_events as ee
from pythia.tools import escalation_followup as ef
from pythia.tools import escalation_judge as ej
from pythia.tools import escalation_precursors as ep
from pythia.tools import escalation_screen as sc

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# A synthetic frame: one feature carries the signal, the pool does not
# ---------------------------------------------------------------------------

def _frame(signal: bool, seed: int = 7, n_countries: int = 120):
    rng = np.random.default_rng(seed)
    months = ee.months_between("2019-01", "2026-07")
    frame = []
    for iso_i in range(n_countries):
        iso = f"C{iso_i:02d}"
        for m in months:
            x = float(rng.normal())
            pool = float(rng.uniform(0.005, 0.03))
            z = -4.2 + (1.8 * x if signal else 0.0)
            ev = bool(rng.uniform() < 1 / (1 + math.exp(-z)))
            frame.append({
                "iso3": iso, "month": m, "region": "R", "onset_at_risk": True, "esc_at_risk": False,
                "onset": ev, "escalation": False, "asked": False, "base_bucket": 0,
                "episode": {"onset": (iso, "onset", m) if ev else None, "escalation": None, "combined": None},
                "first": {}, "p_onset": pool, "acled:x": x, "mass": float(rng.uniform()),
                "edge": float(rng.uniform()), "vol": float(rng.uniform()),
            })
    return frame


def test_the_screen_finds_a_real_signal_and_beats_the_pool():
    rep = sc.backtest_kind(_frame(signal=True), ee.ONSET)
    assert rep["status"] == "ok"
    assert "acled:x" in rep["selection"]["features"]
    assert rep["test"]["brier_minus_pool"] < 0
    assert rep["test"]["beats_pool"] is True
    assert rep["learner"]["chosen"] in ("logistic", "gbt")


def test_the_screen_does_not_pass_on_noise():
    rep = sc.backtest_kind(_frame(signal=False), ee.ONSET)
    assert rep["status"] == "ok"
    assert rep["test"]["beats_pool"] is False


def test_too_few_events_is_not_fitted():
    frame = [dict(d, onset=False) for d in _frame(signal=False, n_countries=10)]
    rep = sc.backtest_kind(frame, ee.ONSET)
    assert rep["status"] == "not_fitted"


def test_calibration_choice_and_isotonic():
    assert sc.calibration_choice(5) == "platt"
    assert sc.calibration_choice(sc.ISOTONIC_MIN_EVENTS) == "isotonic"
    z = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    y = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    bp = sc.isotonic(z, y)
    assert list(bp[1]) == sorted(bp[1])          # monotone
    p = sc.apply_isotonic(bp, np.array([0.05, 0.65]))
    assert p[0] <= p[1]


def test_v1_leaves_out_coded_precursors():
    frame = [{"cw:count": 1.0, "acled:x": 2.0}]
    assert "cw:count" not in sc.candidate_features(frame)
    assert "cw:count" in sc.candidate_features(frame, sc.FEATURE_PREFIXES)


def _series(by_iso):
    last = max(ym for d in by_iso.values() for ym in d)
    first = min(ym for d in by_iso.values() for ym in d)
    return ee.Series(by_iso=by_iso, coverage_start={k: first for k in by_iso},
                     region_start={"R": first}, last_month=last)


def test_current_rows_classify_risk_without_targets():
    months = ee.months_between("2025-01", "2026-10")
    s = _series({"QUI": {m: 0.0 for m in months}, "ESC": {m: 30.0 for m in months},
                 "MID": {m: 2.0 if i % 2 else 8.0 for i, m in enumerate(months)}})
    rows = {r.iso3: r for r in sc.current_rows(s, "2026-11")}
    assert rows["QUI"].onset_at_risk and not rows["QUI"].esc_at_risk
    assert rows["ESC"].esc_at_risk and rows["ESC"].esc_threshold is not None
    assert rows["QUI"].targets == []


def test_production_fit_score_store_and_read(tmp_path):
    frame = _frame(signal=True)
    choices = {"events": {ee.ONSET: sc.backtest_kind(frame, ee.ONSET)}}
    model = sc.fit_production(frame, choices)
    assert ee.ONSET in model["events"] and ee.ONSET in model["baseline"]
    cur = [dict(d, month="2026-11") for d in frame if d["month"] == "2026-07"]
    rows = sc.score_frame(model, cur, "2026-11", date(2026, 11, 13))
    assert rows and all(0 <= r["probability"] <= 1 for r in rows)
    assert sorted(r["rank"] for r in rows) == list(range(1, len(rows) + 1))
    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    sc.store(con, rows, model, {"passes": True})
    got = sc.latest(con)
    assert len(got) == len(rows) and got[0]["probability"] >= got[-1]["probability"]
    assert sc.model_passes(con) is True
    top = sc.top_countries(got, 3)
    assert len(top) == 3 and top[0] == got[0]["iso3"]
    # the main reasons favour the signal feature for the top country
    assert any(t["feature"] == "acled:x" for t in got[0]["top_features"])


def test_latest_reads_nothing_without_the_table(tmp_path):
    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    assert sc.latest(con) == []
    assert sc.model_passes(con) is False


# ---------------------------------------------------------------------------
# Part B: the precursor coder
# ---------------------------------------------------------------------------

SOURCE = ("Fighting intensified. On 12 March rebels of the new Northern Front seized the town of X. "
          "Government suspended the ceasefire.")


def test_a_yes_needs_the_quote_in_the_source():
    ok, why = ep.verify({"quote": "rebels stormed the capital", "date": date(2026, 3, 12)}, SOURCE, "2026-03", True)
    assert not ok and why == "quote_not_in_source"


def test_a_yes_needs_a_date_inside_the_month():
    ok, why = ep.verify({"quote": "seized the town of X", "date": date(2026, 4, 2)}, SOURCE, "2026-03", True)
    assert not ok and why == "stated_date_outside_month"


def test_a_dated_quote_must_name_a_day_in_the_month():
    it = {"quote": "On 12 March rebels of the new Northern Front seized the town of X", "date": date(2026, 3, 12)}
    assert ep.verify(it, SOURCE, "2026-03", False) == (True, "quote_dated")
    assert ep.verify(dict(it, date=date(2026, 5, 12)), SOURCE, "2026-05", True)[1] in (
        "quote_dated_outside_month", "quote_not_in_source")


def test_an_undated_quote_stands_only_in_a_source_dated_to_the_month():
    it = {"quote": "Government suspended the ceasefire", "date": date(2026, 3, 1)}
    assert ep.verify(it, SOURCE, "2026-03", True) == (True, "source_dated_to_month")
    assert ep.verify(it, SOURCE, "2026-03", False) == (False, "no_date_in_quote_or_source")


def _fake_coder(answers):
    def call(prompt):
        items = {k: {"answer": "no", "quote": "", "date": ""} for k in ep.CHECKLIST}
        items.update(answers)
        return json.dumps({"items": items}), {"cost_usd": 0.001}, ""
    return call


def _cw_db(tmp_path):
    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    con.execute("CREATE TABLE crisiswatch_entries (iso3 TEXT, month INTEGER, year INTEGER, arrow TEXT, "
                "alert_type TEXT, summary TEXT, country_name TEXT)")
    con.execute("INSERT INTO crisiswatch_entries VALUES ('AAA', 3, 2026, 'deteriorated', NULL, ?, 'A')", [SOURCE])
    return con


def test_coding_stores_failed_checks_as_not_stated(tmp_path):
    con = _cw_db(tmp_path)
    call = _fake_coder({
        "territory_seized": {"answer": "yes", "quote": "seized the town of X", "date": "2026-03-12"},
        "capital_attack": {"answer": "yes", "quote": "the capital was bombed", "date": "2026-03-05"},
    })
    rep = ep.run(con, call=call, max_usd=1.0)
    assert rep["coded"] == 1
    rows = dict(con.execute("SELECT item, answer FROM escalation_precursors").fetchall())
    assert rows["territory_seized"] == "yes"
    assert rows["capital_attack"] == "not_stated"          # quote not in the source
    reason = con.execute("SELECT verify_reason FROM escalation_precursors WHERE item='capital_attack'").fetchone()[0]
    assert reason == "quote_not_in_source"
    # a coded document is never coded again
    assert ep.run(con, call=call, max_usd=1.0)["cached"] == 1


def test_coded_precursors_become_features_known_from_the_10th(tmp_path):
    from pythia.tools import escalation_features as ef_

    con = _cw_db(tmp_path)
    ep.run(con, call=_fake_coder({"territory_seized": {"answer": "yes", "quote": "seized the town of X",
                                                        "date": "2026-03-12"}}))
    frame = [{"iso3": "AAA", "month": "2026-04"}, {"iso3": "AAA", "month": "2026-05"}]
    labels = ef_.precursors_group(con, frame)
    assert "cw:count" in labels
    assert frame[0]["cw:territory_seized"] == 1.0 and frame[0]["cw:count"] == 1.0
    assert "cw:count" not in frame[1]                       # April was not coded: no value, not zero


def test_agreement_counts_items(tmp_path):
    con = _cw_db(tmp_path)
    ep.run(con, call=_fake_coder({"territory_seized": {"answer": "yes", "quote": "seized the town of X",
                                                        "date": "2026-03-12"}}))
    rep = ep.agreement(con, n_items=5, call=_fake_coder({}))
    assert rep["documents"] == 1 and rep["items_compared"] == len(ep.CHECKLIST)
    assert rep["per_item"]["territory_seized"]["agree"] == 0
    assert rep["agreement"] == pytest.approx((len(ep.CHECKLIST) - 1) / len(ep.CHECKLIST))
    assert rep["stopped_by"] is None                        # ran out of documents, not of time
    assert ep.agreement(con, n_items=5, call=_fake_coder({}), max_docs=0, max_minutes=1e-9)["documents"] == 0


def test_contamination_needs_episodes_on_both_sides():
    frame = [{"iso3": "A", "month": "2025-03", "onset_at_risk": True, "esc_at_risk": False, "onset": False,
              "escalation": False, "cw:count": 1.0, "episode": {"onset": None}}]
    rep = ep.contamination(frame, "2025-07")
    assert rep["events"]["onset"]["verdict"].startswith("cannot be judged")
    assert ep.contamination(frame, None)["status"] == "no_cutoff"


def test_the_coders_training_cutoff_is_documented():
    assert ep.training_cutoff("claude-haiku-4-5-20251001") == "2025-07"


# ---------------------------------------------------------------------------
# Part C: the judge
# ---------------------------------------------------------------------------

def test_judge_parses_a_share_a_percent_and_dated_reasons():
    p, r = ej.parse("PROBABILITY: 0.35\nREASONS:\n1. Troops massed on the border (OCHA, 2026-11-20)\n2. x\n3. y\n4. z")
    assert p == pytest.approx(0.35) and len(r) == 3
    assert r[0]["date"] == "2026-11-20" and r[0]["source"] == "OCHA"
    assert ej.parse("PROBABILITY: 40%")[0] == pytest.approx(0.40)
    assert ej.parse("no number here")[0] is None


def _screen_db(tmp_path):
    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    sc.ensure_tables(con)
    for i, iso in enumerate(("AAA", "BBB", "CCC")):
        con.execute("INSERT INTO escalation_screen (iso3, month, event, probability, rank, rank_any, "
                    "pool_probability, pool_calibrated, top_features_json, model_version, known_at) "
                    "VALUES (?, '2026-11', 'escalation', ?, ?, ?, 0.1, 0.05, '[]', 'screen_v1_2026-07', DATE '2026-11-13')",
                    [iso, 0.3 - 0.1 * i, i + 1, i + 1])
    return con


def test_judge_asks_both_roles_for_the_top_n_and_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHIA_TEST_MODE", "0")
    con = _screen_db(tmp_path)
    calls = []

    def call(role, prompt):
        calls.append((role, prompt))
        return "PROBABILITY: 0.2\nREASONS:\n1. something (ACLED, 2026-11-01)", {"cost_usd": 0.01}, ""

    rep = ej.run(con, top_n=2, call=call)
    assert rep["asked"] == 4 and rep["countries"] == 2
    assert {c[0] for c in calls} == set(ej.ROLES)
    assert "Is there evidence that the escalation has started" in calls[0][1]
    n = con.execute("SELECT COUNT(*) FROM escalation_judgements WHERE probability = 0.2").fetchone()[0]
    assert n == 4


# ---------------------------------------------------------------------------
# Part E: the follow-up
# ---------------------------------------------------------------------------

def _acled_db(tmp_path):
    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    con.execute("CREATE TABLE acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities DOUBLE)")
    months = ee.months_between("2024-01", "2026-10")
    for m in months:
        con.execute("INSERT INTO acled_monthly_fatalities VALUES ('ESC', ?, ?)",
                    [f"{m}-01", 300.0 if m in ("2026-08", "2026-09") else 10.0])
        con.execute("INSERT INTO acled_monthly_fatalities VALUES ('CAL', ?, 10.0)", [f"{m}-01"])
    return con


def test_outcomes_and_the_round_section(tmp_path):
    con = _acled_db(tmp_path)
    sc.ensure_tables(con)
    for iso, rank in (("ESC", 30), ("CAL", 1)):
        con.execute("INSERT INTO escalation_screen (iso3, month, event, probability, rank, rank_any, "
                    "pool_probability, pool_calibrated, top_features_json, model_version, known_at) "
                    "VALUES (?, '2026-07', 'escalation', 0.1, ?, ?, 0.1, 0.05, '[]', 'v', DATE '2026-07-13')",
                    [iso, rank, rank])
    out = ef.build_outcomes(con)
    assert out["rows"] == 2
    got = dict(con.execute("SELECT iso3, outcome FROM escalation_outcomes").fetchall())
    assert got == {"ESC": 1, "CAL": 0}
    sec = ef.round_section(con, watch_published=False)
    ev = [e for e in sec["events_last_12_months"] if e["iso3"] == "ESC"]
    assert ev and ev[0]["first_event_month"] == "2026-08"
    assert ev[0]["screen_rank_before"] == 30 and ev[0]["missed"] is True


def test_the_watch_list_is_off_until_the_flag_and_the_screen_allow(tmp_path, monkeypatch):
    con = _screen_db(tmp_path)
    monkeypatch.setenv("PYTHIA_ESCALATION_WATCH", "off")
    assert ef.watch_list(con)["active"] is False
    monkeypatch.setenv("PYTHIA_ESCALATION_WATCH", "on")
    assert ef.watch_list(con)["active"] is False           # no passing model stored
    con.execute("INSERT INTO escalation_screen_models (model_version, passes, backtest_json) "
                "VALUES ('screen_v1_2026-07', TRUE, ?)",
                [json.dumps({"events": {"escalation": {"test": {"reliability": [
                    {"bin": "0.1-0.3", "n": 26, "observed": 0.12}, {"bin": "0.3-1", "n": 2, "observed": 0.5}]}}}})])
    w = ef.watch_list(con)
    assert w["active"] and w["entries"][0]["iso3"] == "AAA"
    assert w["entries"][0]["hit_rate_at_level"]["n"] == 2


# ---------------------------------------------------------------------------
# Flags, the registered promotion rules, and the questions hook
# ---------------------------------------------------------------------------

def test_flags_default_off_and_env_wins(monkeypatch):
    for n in escalation_flags.FLAGS:
        monkeypatch.delenv(f"PYTHIA_ESCALATION_{n.upper()}", raising=False)
    monkeypatch.setattr(escalation_flags, "_config", lambda: {})
    assert all(escalation_flags.flag(n) == "off" for n in escalation_flags.FLAGS)
    monkeypatch.setenv("PYTHIA_ESCALATION_QUESTIONS", "1")
    assert escalation_flags.flag("questions") == "on"
    monkeypatch.setenv("PYTHIA_ESCALATION_QUESTIONS", "nonsense")
    assert escalation_flags.flag("questions") == "off"
    assert escalation_flags.active("questions", None) is False


def test_workflows_and_config_set_the_flags_in_lockstep():
    cfg = yaml.safe_load((ROOT / "pythia/config.yaml").read_text())["forecaster"]["escalation"]
    for wf in ("pythia_pipeline_stage.yml", "run_horizon_scanner.yml"):
        text = (ROOT / ".github/workflows" / wf).read_text()
        for name in escalation_flags.FLAGS:
            m = re.search(rf"PYTHIA_ESCALATION_{name.upper()}:\s*\"([a-z]+)\"", text)
            assert m, f"{wf} does not set PYTHIA_ESCALATION_{name.upper()}"
            assert m.group(1) == str(cfg[name]), (wf, name)
    assert cfg["questions"] == "off" and cfg["watch"] == "off" and cfg["judge"] == "shadow"


def test_every_escalation_flag_has_a_register_entry():
    reg = yaml.safe_load((ROOT / "docs/experiments_register.yml").read_text())
    names = {str((e.get("flag") or {}).get("name")) for e in reg["experiments"]}
    for n in ("PYTHIA_ESCALATION_QUESTIONS", "PYTHIA_ESCALATION_WATCH", "PYTHIA_ESCALATION_JUDGE"):
        assert n in names
    ids = {e["id"] for e in reg["experiments"]}
    assert {"escalation_screen", "escalation_judge_shadow", "escalation_routing", "escalation_tail"} <= ids


def test_paired_sql_measure_reads_the_promotion_rule(tmp_path):
    from scripts.ai_bundle import experiment_followup as efu

    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    con.execute(ef.DDL)
    for i in range(70):
        con.execute("INSERT INTO escalation_outcomes (iso3, month, event, outcome, screen_probability, "
                    "pool_calibrated) VALUES (?, '2026-07', 'escalation', ?, ?, 0.5)",
                    [f"C{i:02d}", i % 2, 0.9 if i % 2 else 0.1])
    reg = yaml.safe_load((ROOT / "docs/experiments_register.yml").read_text())
    entry = next(e for e in reg["experiments"] if e["id"] == "escalation_screen")
    row = efu.evaluate_entry(con, entry, today=date(2027, 4, 15))
    assert row["n_a"] == 70 and row["hi90"] < 0
    assert row["next_action"] == "decide_now"
    assert "propose switching PYTHIA_ESCALATION_QUESTIONS" in row["rule_says"]


def test_escalation_questions_act_only_when_active(tmp_path, monkeypatch):
    from scripts import create_questions_from_triage as cq

    con = _screen_db(tmp_path)
    from pythia.db.schema import ensure_schema

    ensure_schema(con)
    monkeypatch.setenv("PYTHIA_DIAGNOSTICS_DIR", str(tmp_path))
    kw = dict(run_id="hs_x", triaged_ace=["BBB"], epoch_label="2026-12", target_month="2027-05",
              opening=date(2026, 12, 1), closing=date(2027, 5, 31), is_test=False, today=date(2026, 11, 13))
    monkeypatch.setenv("PYTHIA_ESCALATION_QUESTIONS", "off")
    assert cq._add_escalation_questions(con, **kw)["active"] is False
    monkeypatch.setenv("PYTHIA_ESCALATION_QUESTIONS", "on")
    monkeypatch.setenv("PYTHIA_ESCALATION_QUESTIONS_TOP_N", "2")
    assert cq._add_escalation_questions(con, **kw)["reason"].startswith("the newest screen model")
    con.execute("INSERT INTO escalation_screen_models (model_version, passes) VALUES ('screen_v1_2026-07', TRUE)")
    rep = cq._add_escalation_questions(con, **kw)
    assert [a["iso3"] for a in rep["added"]] == ["AAA"]      # BBB already asked; top 2 per event
    q = con.execute("SELECT track, pythia_metadata_json FROM questions WHERE question_id = "
                    "'AAA_ACE_FATALITIES_2026-12'").fetchone()
    assert q[0] == 2 and json.loads(q[1])["source"] == "escalation_screen"
    assert (tmp_path / "escalation_questions__hs_x.json").exists()


def test_the_interpreter_renders_the_watch_list():
    from interpreter import packs

    lines = packs._escalation_watch_lines({"active": True, "entries": [
        {"iso3": "SDN", "event": "escalation", "targets": ["2027-01", "2027-02", "2027-03"],
         "probability": 0.12, "hit_rate_at_level": {"observed": 0.1, "n": 26},
         "reasons": ["ACLED actors"], "model_reading": None}]})
    assert lines[0]["country"] != "SDN" and lines[0]["event"] == "major escalation"
    assert packs._escalation_watch_lines({"active": False}) == []
