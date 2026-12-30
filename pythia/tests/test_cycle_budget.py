"""The cycle guard (pythia/cycle_budget.py): one monthly cycle under USD 100.

The December 2026 cycle is replayed from ``data/cycle_2026_12_llm_calls.csv``,
the public release's ``llm_calls`` rows summed by run and call type.
"""

from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path

import duckdb
import pytest

from pythia import cycle_budget as cb

DEC = datetime(2026, 12, 13, 6)
JAN = datetime(2027, 1, 13, 6)
DATA = Path(__file__).parent / "data" / "cycle_2026_12_llm_calls.csv"
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _production(monkeypatch):
    for name in ("PYTHIA_TEST_MODE", "PYTHIA_ONE_OFF", "PYTHIA_CYCLE_BUDGET_USD", "PYTHIA_CYCLE_WARN_USD"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture()
def con():
    c = duckdb.connect(":memory:")
    c.execute(
        "CREATE TABLE llm_calls (phase TEXT, call_type TEXT, model_id TEXT, run_id TEXT, question_id TEXT, "
        "is_shadow BOOLEAN, one_off TEXT, is_test BOOLEAN, usage_json TEXT, cost_usd DOUBLE, "
        "prompt_tokens BIGINT, completion_tokens BIGINT, timestamp TIMESTAMP)")
    c.execute("CREATE TABLE sibyl_forecasts (sibyl_run_id TEXT, question_id TEXT, selection_pass TEXT, "
              "status TEXT, is_test BOOLEAN, created_at TIMESTAMP)")
    c.execute("CREATE TABLE llm_batch_requests (family TEXT, model_id TEXT, status TEXT, "
              "request_body_json TEXT, created_at TIMESTAMP, is_test BOOLEAN)")
    yield c
    c.close()


def _call(c, phase, usd, when, *, call_type="x", model="m", run_id="r", shadow=False, one_off=None, test=False):
    c.execute("INSERT INTO llm_calls VALUES (?, ?, ?, ?, NULL, ?, ?, ?, '{}', ?, 0, 0, ?)",
              [phase, call_type, model, run_id, shadow, one_off, test, usd, when])


def _december(c):
    """The stored December cycle, one row per run, call type, model and tier."""
    n = 0
    for r in csv.DictReader(DATA.open()):
        qid = f"q{n}"
        n += 1
        if r["is_control"] == "True":
            c.execute("INSERT INTO sibyl_forecasts VALUES (?, ?, 'control', 'ok', FALSE, ?)",
                      [r["run_id"], qid, r["ts"]])
        usage = '{"service_tier": "%s"}' % r["tier"] if r["tier"] else "{}"
        c.execute("INSERT INTO llm_calls VALUES (?, ?, ?, ?, ?, ?, NULL, FALSE, ?, ?, ?, ?, ?)",
                  [r["phase"], r["call_type"], r["model_id"], r["run_id"], qid, r["is_shadow"] == "True",
                   usage, float(r["usd"]), int(r["p"]), int(r["o"]), r["ts"]])


def _state(**kw) -> cb.State:
    st = cb.State(cycle="2027-01", budget=100.0, warn=80.0, estimate_from="2026-12")
    st.estimate = {"outcomes": 2.0, "scored_report": 3.0, "scan": 8.0, "second_reader": 4.0, "ensemble": 12.0,
                   "lanes": 8.0, "lanes_no_evidence": 1.5, "scenarios": 1.0, "sibyl_controls": 2.0,
                   "sibyl_picks": 24.0, "critic": 6.0, "judge_second": 1.0, "combined_report": 3.0}
    for k, v in kw.items():
        setattr(st, k, v)
    return st


OPTIONAL = [k for k, p in cb.PARTS.items() if p.kind == cb.OPTIONAL and k != "evidence_desks"]


def _kept(state) -> set:
    """Play the chain: each part asks when its stage comes, and spends."""
    kept = set()
    for key, part in cb.PARTS.items():  # in the order they run
        if key == "evidence_desks":
            continue
        if cb.decide(state, key).run:
            state.spent[key] = state.estimate.get(key, 0.0)
            kept.add(key)
        else:
            state.dropped += (key,)
    return kept & set(OPTIONAL)


# --- the calendar -----------------------------------------------------------

def test_a_cycle_runs_from_the_11th_to_the_11th():
    assert cb.cycle_bounds(datetime(2027, 1, 10, 23, 59))[0] == datetime(2026, 12, 11)
    assert cb.cycle_bounds(datetime(2027, 1, 11)) == (datetime(2027, 1, 11), datetime(2027, 2, 11))
    assert cb.cycle_label(DEC) == "2026-12"


# --- the order --------------------------------------------------------------

def test_under_budget_everything_runs():
    assert _kept(_state()) == set(OPTIONAL)


def test_over_budget_parts_go_in_the_stated_order():
    """Tighten the budget from a full cycle to nothing. Each part must go
    only after every part ranked before it has gone."""
    gone: list[str] = []
    for budget in range(100, -1, -1):
        kept = _kept(_state(budget=float(budget)))
        gone += [k for k in OPTIONAL if k not in kept and k not in gone]
        ranks = [cb.PARTS[k].drop_rank for k in OPTIONAL if k not in kept]
        still = [cb.PARTS[k].drop_rank for k in kept]
        assert not ranks or not still or max(ranks) <= min(still), (budget, kept)
    ranks = [cb.PARTS[k].drop_rank for k in gone]
    assert ranks == sorted(ranks) and set(gone) == set(OPTIONAL)
    assert set(gone[:2]) == {"second_reader", "judge_second"} and gone[-1] == "sibyl_picks"


def test_the_ensemble_and_the_other_required_parts_always_run():
    st = _state(budget=1.0, spent={"scan": 500.0})
    for key, part in cb.PARTS.items():
        assert cb.decide(st, key).run is (part.kind != cb.OPTIONAL), key


def test_no_production_code_asks_about_a_required_part():
    """The ensemble is never cut to save money: nothing may even ask."""
    asked = set()
    for folder in ("forecaster", "horizon_scanner", "interpreter", "pythia", "sibyl", "scripts"):
        for path in (REPO / folder).rglob("*.py"):
            if "tests" in path.parts or path.name == "cycle_budget.py":
                continue
            asked |= set(re.findall(r"cycle_budget\.ask\(\s*[\"'](\w+)[\"']", path.read_text(encoding="utf-8")))
    assert asked and all(cb.PARTS[k].kind == cb.OPTIONAL for k in asked), asked


def test_a_decision_leaves_room_for_the_required_work_after_it():
    st = _state(budget=100.0, spent={"outcomes": 2.0, "scan": 90.0})
    d = cb.decide(st, "scenarios")
    assert not d.run and d.reason.startswith("not run, budget")
    # 92 spent + 2 controls + 3 combined + 24 picks ranked above + 1 its own
    assert d.required_left_usd == pytest.approx(5.0) and d.reserved_usd == pytest.approx(24.0)


# --- reading the database ---------------------------------------------------

def test_batch_spend_is_counted_once(con):
    _call(con, "spd_v2", 10.0, datetime(2026, 12, 13), model="gpt")
    con.execute("INSERT INTO llm_batch_requests VALUES ('spd_v2', 'gpt', 'submitted', 'x', ?, FALSE)", [JAN])
    st = cb.read_state(con, now=JAN)
    assert st.pending == {"ensemble": 10.0} and st.spent == {}
    # Collected: the request leaves the queue and its call is stored.
    con.execute("UPDATE llm_batch_requests SET status = 'succeeded'")
    _call(con, "spd_v2", 9.0, JAN, model="gpt")
    st = cb.read_state(con, now=JAN)
    assert st.pending == {} and st.total == pytest.approx(9.0)


def test_one_off_work_during_the_cycle_drops_nothing(con):
    _december(con)
    _call(con, "hazard_extraction", 95.0, JAN, one_off="recalibration backfill")
    _call(con, "hazard_extraction", 95.0, JAN, run_id="hazres_2024-09_x")
    st = cb.read_state(con, now=JAN)
    assert st.total == 0.0
    assert st.one_off == {"recalibration backfill": 95.0, "re-extraction of old months": 95.0}
    assert cb.ask("second_reader", con=con, now=JAN).run
    report = cb.cycle_report(con, now=JAN)
    assert report["one_off_usd"] == 190.0 and "recalibration backfill" in cb.render(report)


def test_test_runs_are_left_out(con):
    _call(con, "spd_v2", 50.0, DEC, test=True)
    assert cb.read_state(con, now=DEC).total == 0.0


def test_an_unreadable_database_stops_nothing(monkeypatch, capsys):
    empty = duckdb.connect(":memory:")
    d = cb.ask("sibyl_picks", con=empty, now=JAN)
    assert d.run and not d.checked and d.allowance_usd == float("inf")
    assert "own cap" in capsys.readouterr().out

    def _broken(*a, **k):
        raise OSError("disk gone")

    monkeypatch.setattr("pythia.db.schema.connect", _broken)
    assert cb.ask("scenarios", now=JAN).run
    assert "error" in cb.cycle_report(empty, now=JAN)
    assert "could not be read" in cb.render(cb.cycle_report(empty, now=JAN))


def test_no_earlier_cycle_means_own_caps(con):
    d = cb.ask("second_reader", con=con, now=JAN)
    assert d.run and not d.checked


def test_an_answer_stands_when_the_stage_resumes(con, monkeypatch):
    _december(con)
    monkeypatch.setenv("PYTHIA_CYCLE_BUDGET_USD", "20")
    assert not cb.ask("second_reader", con=con, run_id="hs_1", now=JAN).run
    monkeypatch.setenv("PYTHIA_CYCLE_BUDGET_USD", "1000")
    assert not cb.ask("second_reader", con=con, run_id="hs_1", now=JAN).run
    assert cb.ask("second_reader", con=con, run_id="hs_2", now=JAN).run


def test_december_replays_to_about_66(con):
    _december(con)
    report = cb.cycle_report(con, now=DEC)
    assert report["total_usd"] + report["one_off_usd"] == pytest.approx(65.4, abs=1.0)
    assert report["total_usd"] == pytest.approx(58.7, abs=0.2) and report["status"] == "ok"
    by = {p["part"]: p["spent_usd"] for p in report["parts"]}
    assert by["sibyl_controls"] + by["sibyl_picks"] + by["sibyl_shadow"] == pytest.approx(24.2, abs=0.3)
    assert "other" not in by, "a paid call no part claims"


def test_after_december_january_drops_nothing(con, monkeypatch):
    monkeypatch.setenv("PYTHIA_PRICING_DATE", "2027-01-13")
    _december(con)
    st = cb.read_state(con, now=JAN)
    assert st.estimate_from == "2026-12" and 60 < sum(st.estimate.values()) < 100
    assert _kept(st) == set(OPTIONAL)


# --- the record -------------------------------------------------------------

def test_a_dropped_experiment_is_named_not_missing(con, monkeypatch):
    _december(con)
    monkeypatch.setenv("PYTHIA_CYCLE_BUDGET_USD", "4")
    cb.ask("critic", con=con, run_id="hs_1", now=JAN)
    cb.record_partial(con, "lanes", dropped=["ace_v2a_opus"], reason="no room", now=JAN)
    lost = cb.experiments_not_run(con)
    assert lost == {"sibyl_critic_shadow": ["2027-01"], "ace_v2a_opus": ["2027-01"]}

    from scripts.ai_bundle import experiment_followup as ef

    rows = [{"id": "sibyl_critic_shadow", "next_action": "no_data", "note": None},
            {"id": "elsewhere", "next_action": "no_data", "note": None}]
    ef._mark_budget_losses(con, rows)
    assert rows[0]["next_action"] == "not_run_budget" and "not run, budget" in rows[0]["note"]
    assert rows[1]["next_action"] == "no_data"


def test_every_experiment_the_guard_names_is_registered():
    import yaml

    reg = yaml.safe_load((REPO / "docs" / "experiments_register.yml").read_text(encoding="utf-8"))
    ids = {e["id"] for e in reg["experiments"]}
    named = {x for xs in cb.PART_EXPERIMENTS.values() for x in xs}
    assert named <= ids, named - ids


def test_a_writer_stamps_one_off_work(monkeypatch):
    assert cb.one_off_stamp() is None
    monkeypatch.setenv("PYTHIA_ONE_OFF", "hindcast")
    assert cb.one_off_stamp() == "hindcast"


# --- the parts that ask -----------------------------------------------------

def test_lanes_fit_the_cycle_and_the_old_prompt_always_runs():
    from forecaster import lane_selection as ls

    kw = dict(candidates=["ace_legacy", "ace_v2a", "ace_v2b"], hindcast_rows=[], live={},
              call_usd={"google": 0.004, "anthropic": 0.02},
              n_questions={"google": 100, "anthropic": 50}, cap_usd=8.0)
    free = ls.decide(**kw)
    tight = ls.decide(**kw, cycle_allowance_usd=0.0)
    on = lambda s, v: any(x.get("admitted") for x in s["decisions"][v]["slots"])  # noqa: E731
    assert on(free, "ace_legacy") and on(tight, "ace_legacy")
    others = [v for v in ("ace_v2a", "ace_v2b") if on(free, v)]
    assert others and not any(on(tight, v) for v in others)
    assert sum(ls.lost_to_budget(tight).values(), []) and not sum(ls.lost_to_budget(free).values(), [])


def test_sibyl_drops_the_lowest_scores_first_and_never_a_control(con, monkeypatch):
    from types import SimpleNamespace

    from sibyl import run as sr

    qs = [SimpleNamespace(question_id=f"q{i}", volatility_score=i / 10, is_control=False) for i in range(10)]
    qs.append(SimpleNamespace(question_id="ctl", volatility_score=0.0, is_control=True))
    state = _state(n_picks_last=10)  # 24 USD for 10 questions
    monkeypatch.setattr(cb, "read_state", lambda *a, **k: state)
    assert sr.cycle_picks_to_drop(con, qs, "hs_1") == set()
    state.spent = {"scan": 85.0}     # 100 - 85 - 2 controls - 3 report = 10 left
    assert sr.cycle_picks_to_drop(con, qs, "hs_2") == {f"q{i}" for i in range(6)}
    assert cb.dropped_in(con)[0]["detail"]["dropped"]


def test_the_second_reader_records_why_it_did_not_run(monkeypatch):
    from horizon_scanner import rc_shadow

    said = []
    rc_shadow.reset()
    monkeypatch.setattr(rc_shadow, "enabled", lambda: True)
    monkeypatch.setattr(cb, "ask", lambda *a, **k: cb.Decision("second_reader", False, "x", True))
    monkeypatch.setattr(rc_shadow, "record_skipped", lambda *a: said.append(a[3]))
    monkeypatch.setattr(rc_shadow, "_enqueue", lambda *a, **k: pytest.fail("submitted a dropped call"))
    rc_shadow.run_for_hazard("p", hs_run_id="hs", iso3="KEN", hazard_code="FL", mode="submit")
    rc_shadow.reset()
    assert said == ["skipped_budget"]


def test_the_costs_page_reads_the_cycle(con, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException

    from pythia.api.routes import costs

    monkeypatch.setattr(costs, "_con", lambda: con)
    costs._COSTS_CACHE.clear()
    body = costs.costs_cycle()
    assert body["budget_usd"] == 100.0 and body["dropped"] == []
    costs._COSTS_CACHE.clear()
    monkeypatch.setattr(costs, "_con", lambda: duckdb.connect(":memory:"))
    with pytest.raises(HTTPException):  # an error, never an empty table
        costs.costs_cycle()
    costs._COSTS_CACHE.clear()
