# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The Sibyl critic loop (Dec 2026, shadow only, sibyl/critic.py).

Every model call is a fake; nothing reaches the network. The tests pin:
when the loop runs and why not (every status); the stop rule, by
convergence and by the round limit; that a later critic sees no earlier
critic's text; the search limit; the spend limit and the headroom rule;
the order by RC level; that the critic series never reaches a published
table and production stands when the critic raises; and the scoring of
``__ext_sibyl_critic`` with its "not yet" gate.
"""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

import sibyl.agent as sibyl_agent
import sibyl.config as sibyl_config
import sibyl.run as sibyl_run
import sibyl.tools as sibyl_tools
from sibyl import critic as cr
from sibyl import score_variants as sv
from sibyl.cost import COST_KIND_CRITIC, CostTracker
from sibyl.select_questions import SibylQuestion
from sibyl.tools import ToolResult
from tests.sibyl_test_utils import (
    HS_RUN_ID,
    Q1,
    disable_submit_gate,
    make_search_response,
    make_submit_response,
    seed_db,
    stub_reference,
)

pytestmark = pytest.mark.db

FAR = {"month_1": {"p_zero": 0.02, "quantiles_positive": {"0.05": 400, "0.25": 900, "0.5": 1500,
                                                          "0.75": 2500, "0.95": 5000}},
       "month_6": {"p_zero": 0.02, "quantiles_positive": {"0.05": 400, "0.25": 900, "0.5": 1500,
                                                          "0.75": 2500, "0.95": 5000}}}
OBJECTION = {"point": "Clashes doubled in November; the defender misses them",
             "evidence": "[E1] https://news.example.com/r"}


@pytest.fixture(autouse=True)
def _in_window(monkeypatch):
    # The loop is dated to 2027-01..2027-06; these tests run it today.
    monkeypatch.setattr(sibyl_config, "CRITIC_FROM", "2026-01")
    monkeypatch.setattr(sibyl_config, "CRITIC_UNTIL", "2030-12")
    monkeypatch.setattr(sibyl_config, "CRITIC_MAX_ROUNDS", 3)
    monkeypatch.setattr(sibyl_config, "CRITIC_MAX_SEARCHES", 2)
    monkeypatch.setattr(sibyl_config, "CRITIC_STOP_JSD", 0.05)
    monkeypatch.setattr(sibyl_config, "CRITIC_MAX_USD", 6.0)


# --- 1. whether the loop runs ---------------------------------------------------------

def _fake(prompt):
    return "", {}, ""


@pytest.mark.parametrize("env, kwargs, expect", [
    ({"CRITIC_MODEL": "off"}, {}, "off"),
    ({}, {"backtest": True}, "backtest"),
    ({"CRITIC_FROM": "2027-01"}, {"today": date(2026, 12, 11)}, "not_started"),
    ({"CRITIC_UNTIL": "2027-06"}, {"today": date(2027, 7, 1)}, "expired"),
    ({"CRITIC_MODEL": "no_such_alias"}, {}, "unknown_model"),
    ({"CRITIC_MODEL": "anthropic:claude-opus-5-5"}, {}, "unsupported_provider"),
    ({}, {"model_call_injected": True}, "off"),
])
def test_the_loop_states_why_it_does_not_run(monkeypatch, env, kwargs, expect):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    for k, v in env.items():
        monkeypatch.setattr(sibyl_config, k, v)
    kwargs.setdefault("today", date(2027, 2, 1))
    kwargs.setdefault("backtest", False)
    assert cr.critic_setup(**kwargs).status == expect


def test_the_shipped_window_leaves_the_december_run_alone(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(sibyl_config, "CRITIC_FROM", "2027-01")
    monkeypatch.setattr(sibyl_config, "CRITIC_UNTIL", "2027-06")
    assert cr.critic_setup(today=date(2026, 12, 13), backtest=False).status == "not_started"
    on = cr.critic_setup(today=date(2027, 1, 13), backtest=False)
    assert on.status == "on" and (on.provider, on.model_id) == ("openai", "gpt-6.1-sol")
    assert cr.critic_setup(today=date(2027, 6, 30), backtest=False).status == "on"
    assert cr.critic_setup(today=date(2027, 7, 1), backtest=False).status == "expired"


def test_a_missing_key_skips_the_loop(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert cr.critic_setup(today=date(2027, 2, 1), backtest=False).status == "no_key"


def test_the_shipped_defaults(monkeypatch):
    import importlib

    for name in ("SIBYL_CRITIC_MODEL", "SIBYL_CRITIC_EFFORT", "SIBYL_CRITIC_MAX_SEARCHES",
                 "SIBYL_CRITIC_STOP_JSD", "SIBYL_CRITIC_MAX_ROUNDS", "SIBYL_CRITIC_MAX_USD",
                 "SIBYL_CRITIC_FROM", "SIBYL_CRITIC_UNTIL", "SIBYL_CRITIC_MIN_QUESTIONS"):
        monkeypatch.delenv(name, raising=False)
    fresh = importlib.reload(sibyl_config)
    try:
        assert (fresh.CRITIC_MODEL, fresh.CRITIC_EFFORT) == ("gpt", "high")
        assert fresh.CRITIC_MAX_SEARCHES == 2 and fresh.CRITIC_MAX_ROUNDS == 2
        assert fresh.CRITIC_STOP_JSD == 0.05 and fresh.CRITIC_MAX_USD == 6.0
        assert (fresh.CRITIC_FROM, fresh.CRITIC_UNTIL) == ("2027-01", "2027-06")
        assert fresh.CRITIC_MIN_QUESTIONS == 20
    finally:
        importlib.reload(sibyl_config)


def test_the_default_critic_goes_to_call_openai_at_high_effort(monkeypatch):
    import forecaster.providers as providers

    seen = {}

    def fake_call_openai(prompt, model, temperature, *, reasoning_effort=None,
                         prompt_cache_key=None):
        seen.update(model=model, effort=reasoning_effort, key=prompt_cache_key)
        return SimpleNamespace(text="{}", usage={"prompt_tokens": 1000, "completion_tokens": 100},
                               error=None)

    monkeypatch.setattr(providers, "call_openai", fake_call_openai)
    text, usage, err = cr.openai_critic_call("gpt-6.1-sol")("hello")
    assert seen == {"model": "gpt-6.1-sol", "effort": "high", "key": "pythia:sibyl:critic"}
    assert usage["cost_usd"] > 0


# --- 2. the loop on its own -----------------------------------------------------------

def _ctx(qid="Q_ACE", rc=2) -> cr.CriticContext:
    ref = stub_reference().by_month
    q = SibylQuestion(question_id=qid, hs_run_id=HS_RUN_ID, iso3="ETH", hazard_code="ACE",
                      metric="FATALITIES", window_start_date=date(2027, 2, 1),
                      target_month="2027-07", wording="How many conflict deaths?",
                      volatility_score=0.5, triage_score=0.0, rc_level=rc)
    trial = SimpleNamespace(lane="A", trial_index=0, ledger=[
        {"url": "https://news.example.com/r", "date": "2026-12-01", "tier": 3,
         "kind": "measurement", "quote": "12 killed in clashes", "direction": "higher"}])
    return cr.CriticContext(
        question=q, forecast_months=[f"2027-0{m}" for m in range(2, 8)], country_name="Ethiopia",
        as_of=date(2027, 1, 13), metric="FATALITIES", trials=[trial],
        pool_vectors={m: list(v) for m, v in ref.items()},
        final_vectors={m: list(v) for m, v in ref.items()},
        reference=ref, weight=0.5, rc_level=rc,
    )


def _spend(ctx, tracker=None, log=None):
    return cr._Spend(tracker or CostTracker(run_hard_cap_usd=100.0), "sr", ctx.question,
                     log, "openai", "gpt-6.1-sol")


def _setup(critic, defender):
    return cr.CriticSetup("on", "openai", "gpt-6.1-sol", critic, defender)


def _critic_far(prompts: List[str], cost=0.1, objection=OBJECTION):
    def call(prompt):
        prompts.append(prompt)
        return json.dumps({"forecast": FAR, "objections": [objection]}), {"cost_usd": cost}, ""
    return call


def _defender_keep(prompts: List[str], cost=0.05):
    def call(prompt):
        prompts.append(prompt)
        return json.dumps({"decision": "keep", "responses": [
            {"objection": 1, "accept": False, "why": "already in the pool"}]}), {"cost_usd": cost}, ""
    return call


def _defender_moves_to(target: Dict[str, Any], prompts: List[str], cost=0.05):
    def call(prompt):
        prompts.append(prompt)
        return json.dumps({"decision": "revise", "forecast": target, "responses": [
            {"objection": 1, "accept": True, "why": "the November figures are new"}]}), \
            {"cost_usd": cost}, ""
    return call


def test_a_critic_that_agrees_stops_the_loop_before_the_defender_is_asked():
    ctx = _ctx()
    start = cr.forecast_dict(cr.start_forecast(ctx))
    crit, defn = [], []

    def agreeing(prompt):
        crit.append(prompt)
        return json.dumps({"forecast": start, "objections": []}), {"cost_usd": 0.1}, ""

    out = cr.run_loop(ctx, _setup(agreeing, _defender_keep(defn)), _spend(ctx),
                      round_allowed=lambda: None)
    assert out["converged"] and out["rounds_used"] == 1 and out["stop_reason"] == "converged"
    assert out["rounds"][0]["defender_asked"] is False and defn == []
    assert out["status"] == "ok" and out["revised"] is False


def test_the_loop_stops_by_convergence_after_the_defender_revises():
    ctx = _ctx()
    crit, defn = [], []
    out = cr.run_loop(ctx, _setup(_critic_far(crit), _defender_moves_to(FAR, defn)), _spend(ctx),
                      round_allowed=lambda: None)
    assert out["converged"] and out["rounds_used"] == 1 and len(crit) == 1 and len(defn) == 1
    r = out["rounds"][0]
    assert r["defender_revised"] and r["objections_accepted"] == [1]
    assert r["jsd_before_defender"] > 0.05 >= r["jsd_month1"]
    # The defender closed the whole gap and the critic none of it.
    assert out["gap"]["share_closed_by_defender"] == pytest.approx(1.0, abs=0.05)
    assert out["gap"]["share_closed_by_critic"] == pytest.approx(0.0)
    assert out["revised"] is True and out["final_by_month"]["1"] != ctx.final_vectors[1]


def test_the_loop_stops_at_the_round_limit_when_nobody_moves():
    ctx = _ctx()
    crit, defn = [], []
    out = cr.run_loop(ctx, _setup(_critic_far(crit), _defender_keep(defn)), _spend(ctx),
                      round_allowed=lambda: None)
    assert out["rounds_used"] == 3 and not out["converged"] and out["stop_reason"] == "max_rounds"
    assert len(crit) == 3 and len(defn) == 3
    assert out["gap"]["share_closed_by_defender"] == 0.0


def test_an_unrevised_defender_leaves_the_published_pool_exactly():
    ctx = _ctx()
    out = cr.run_loop(ctx, _setup(_critic_far([]), _defender_keep([])), _spend(ctx),
                      round_allowed=lambda: None)
    assert out["final_by_month"] == {str(m): v for m, v in ctx.final_vectors.items()}


def test_a_later_critic_sees_no_earlier_critic_text():
    ctx = _ctx()
    crit, defn = [], []
    secret = {"point": "ROUND-ONE-ONLY argument about a ceasefire",
              "evidence": "ROUND-ONE-ONLY https://example.org/x"}
    calls = {"n": 0}

    def critic(prompt):
        calls["n"] += 1
        crit.append(prompt)
        obj = secret if calls["n"] == 1 else OBJECTION
        return json.dumps({"forecast": FAR, "objections": [obj]}), {"cost_usd": 0.1}, ""

    cr.run_loop(ctx, _setup(critic, _defender_keep(defn)), _spend(ctx), round_allowed=lambda: None)
    assert len(crit) == 3
    assert "ROUND-ONE-ONLY" in defn[0]  # the defender of round 1 saw it
    assert all("ROUND-ONE-ONLY" not in p for p in crit[1:])
    assert all("ROUND-ONE-ONLY" not in p for p in defn[1:])


def test_the_critic_sees_the_question_as_the_trials_did_and_the_ledger():
    ctx = _ctx()
    crit = []
    cr.run_loop(ctx, _setup(_critic_far(crit), _defender_keep([])), _spend(ctx),
                round_allowed=lambda: None)
    from sibyl.agent import question_text

    assert question_text(ctx.question, ctx.forecast_months, ctx.country_name) in crit[0]
    assert "=== QUESTION ===" in crit[0] and "=== HOW THIS RESOLVES ===" in crit[0]
    assert "12 killed in clashes" in crit[0]
    assert "month 1: p_zero" in crit[0]


def test_the_critic_may_search_at_most_the_limit(monkeypatch):
    ctx = _ctx()
    executed = []

    def fake_tool(tcall, as_of, *, question, terms):
        executed.append(tcall.action_input)
        return ToolResult(tool="brave_search", ok=True, text=f"result for {tcall.action_input}",
                          cost_usd=0.005)

    monkeypatch.setattr(sibyl_agent, "_execute_tool", fake_tool)
    prompts = []

    def greedy(prompt):  # asks for two searches every time it may
        prompts.append(prompt)
        if "(0 left)" in prompt:
            return json.dumps({"forecast": FAR, "objections": [OBJECTION]}), {"cost_usd": 0.1}, ""
        return json.dumps({"actions": [
            {"action": "brave_search", "action_input": {"query": f"q{len(prompts)}a"}},
            {"action": "brave_search", "action_input": {"query": f"q{len(prompts)}b"}},
            {"action": "brave_search", "action_input": {"query": f"q{len(prompts)}c"}},
        ]}), {"cost_usd": 0.1}, ""

    tracker = CostTracker(run_hard_cap_usd=100.0)
    turn = cr.run_critic(ctx, cr.start_forecast(ctx), "ledger", greedy, _spend(ctx, tracker),
                         round_no=1)
    assert executed == ["q1a", "q1b"] and turn.n_tool_calls == 2
    assert turn.forecast is not None and turn.n_calls == 2
    assert "result for q1a" in prompts[1]
    # Searches, critic calls: all under the critic's own cost kind.
    assert tracker.run_breakdown().critic_usd == pytest.approx(0.2 + 0.01)
    assert tracker.run_breakdown().opus_usd == 0.0


def test_the_defender_is_shown_what_the_critic_read_and_may_not_search(monkeypatch):
    ctx = _ctx()
    monkeypatch.setattr(sibyl_agent, "_execute_tool", lambda tcall, *a, **k: ToolResult(
        tool="fetch_url", ok=True, text="DOC: 40 killed on 2 December"))
    step = {"n": 0}

    def critic(prompt):
        step["n"] += 1
        if step["n"] == 1:
            return json.dumps({"actions": [{"action": "fetch_url", "action_input": {
                "url": "https://news.example.com/d"}}]}), {"cost_usd": 0.1}, ""
        return json.dumps({"forecast": FAR, "objections": [OBJECTION]}), {"cost_usd": 0.1}, ""

    defn = []
    cr.run_loop(ctx, _setup(critic, _defender_keep(defn)), _spend(ctx),
                round_allowed=lambda: None)
    assert "DOC: 40 killed on 2 December" in defn[0]
    assert "You may not search" in defn[0]


def test_an_objection_with_no_evidence_is_dropped():
    objs, dropped = cr.parse_objections([OBJECTION, {"point": "vibes", "evidence": ""}, "x"])
    assert objs == [OBJECTION] and dropped == 2


def test_a_critic_that_never_forecasts_gives_no_series():
    ctx = _ctx()

    def broken(prompt):
        return "not json at all", {"cost_usd": 0.1}, ""

    out = cr.run_loop(ctx, _setup(broken, _defender_keep([])), _spend(ctx),
                      round_allowed=lambda: None)
    assert out["status"] == "critic_failed" and "final_by_month" not in out


def test_calls_are_logged_with_their_purpose():
    ctx = _ctx()
    rows = []
    cr.run_loop(ctx, _setup(_critic_far([]), _defender_moves_to(FAR, [])),
                _spend(ctx, log=lambda **kw: rows.append(kw)), round_allowed=lambda: None)
    kinds = [(r["call_type"], r["provider"]) for r in rows]
    assert kinds == [("sibyl_critic_r1_critic1", "openai"),
                     ("sibyl_critic_r1_defender", "anthropic")]


# --- 3. the phase: limits, headroom, order, errors -------------------------------------

class _Con:
    """Captures the UPDATE that stores critic_json."""

    def __init__(self):
        self.stored: Dict[str, Dict[str, Any]] = {}

    def execute(self, sql, params=None):
        if "critic_json" in sql:
            self.stored[params[3]] = json.loads(params[0])
        return self


def test_the_phase_runs_highest_rc_first():
    order = []

    def critic(prompt):
        order.append("Q_LOW" if "Q_LOW" in prompt else "Q_HIGH")
        return json.dumps({"forecast": FAR, "objections": [OBJECTION]}), {"cost_usd": 0.01}, ""

    # The question id rides in the wording so the critic can tell them apart.
    low, high = _ctx("Q_LOW", rc=1), _ctx("Q_HIGH", rc=3)
    low.question.wording, high.question.wording = "Q_LOW deaths?", "Q_HIGH deaths?"
    con = _Con()
    counts = cr.run_critic_phase(con, [low, high], _setup(critic, _defender_moves_to(FAR, [])),
                                 sibyl_run_id="sr", tracker=CostTracker(run_hard_cap_usd=100.0),
                                 minutes_left=lambda: 999.0)
    assert order == ["Q_HIGH", "Q_LOW"]
    assert counts.status == "ok" and counts.n_series == 2
    assert set(con.stored) == {"Q_LOW", "Q_HIGH"}


def test_the_critic_spend_limit_skips_and_says_cap(monkeypatch):
    monkeypatch.setattr(cr, "projected_round_usd", lambda *a, **k: 0.5)
    monkeypatch.setattr(sibyl_config, "CRITIC_MAX_USD", 1.0)
    con = _Con()
    tracker = CostTracker(run_hard_cap_usd=100.0)
    counts = cr.run_critic_phase(
        con, [_ctx("Q1", 3), _ctx("Q2", 2)],
        _setup(_critic_far([], cost=0.3), _defender_keep([], cost=0.2)),
        sibyl_run_id="sr", tracker=tracker, minutes_left=lambda: 999.0)
    assert counts.status == "cap"
    # Q1 ran two rounds ($0.5 each, reaching $1.0); a third would pass it.
    assert con.stored["Q1"]["status"] == "ok" and con.stored["Q1"]["rounds_used"] == 2
    assert con.stored["Q1"]["stop_reason"] == "critic spend limit"
    assert con.stored["Q2"] == {"status": "skipped", "reason": "critic spend limit",
                                "model": "openai:gpt-6.1-sol", "cost_usd": 0.0}
    assert counts.n_skipped == 1
    assert counts.skip_reasons == {"critic spend limit": 2}
    assert tracker.run_breakdown().critic_usd == pytest.approx(1.0)


def test_near_the_run_cap_or_time_cap_no_loop_starts(monkeypatch):
    monkeypatch.setattr(sibyl_config, "SHADOW_HEADROOM_USD", 2.0)
    monkeypatch.setattr(cr, "projected_round_usd", lambda *a, **k: 0.3)
    tracker = CostTracker(run_hard_cap_usd=25.0)
    tracker.add("prod", "opus", 22.8)  # 22.8 + 2.0 + 0.3 >= 25
    calls = []
    con = _Con()
    counts = cr.run_critic_phase(con, [_ctx()], _setup(_critic_far(calls), _defender_keep([])),
                                 sibyl_run_id="sr", tracker=tracker, minutes_left=lambda: 999.0)
    assert calls == [] and counts.status == "cap"
    assert counts.skip_reasons == {"run budget headroom": 1}
    con = _Con()
    counts = cr.run_critic_phase(con, [_ctx()], _setup(_critic_far(calls), _defender_keep([])),
                                 sibyl_run_id="sr", tracker=CostTracker(run_hard_cap_usd=25.0),
                                 minutes_left=lambda: 5.0)
    assert calls == [] and counts.skip_reasons == {"run time headroom": 1}


def test_a_critic_that_raises_sets_error_and_the_phase_returns():
    def boom(prompt):
        raise RuntimeError("critic exploded")

    con = _Con()
    counts = cr.run_critic_phase(con, [_ctx()], _setup(boom, _defender_keep([])),
                                 sibyl_run_id="sr", tracker=CostTracker(run_hard_cap_usd=100.0),
                                 minutes_left=lambda: 999.0)
    assert counts.status == "error"
    assert con.stored["Q_ACE"]["status"] == "error"


def test_a_setup_that_is_not_on_runs_nothing():
    for status in ("off", "backtest", "not_started", "expired", "unknown_model",
                   "unsupported_provider", "no_key", "budget"):
        counts = cr.run_critic_phase(None, [_ctx()], cr.CriticSetup(status), sibyl_run_id="sr",
                                     tracker=None, minutes_left=lambda: 999.0)
        assert counts.status == status and counts.n_series == 0
    assert set(cr.CRITIC_STATUSES) == {"ok", "off", "backtest", "not_started", "expired",
                                       "unknown_model", "unsupported_provider", "no_key",
                                       "cap", "error", "budget"}


# --- 4. a whole run -------------------------------------------------------------------

def _setup_run(tmp_path, monkeypatch):
    from pythia.web_research.types import EvidencePack, EvidenceSource

    def _ok_pack(query, **kwargs):
        pack = EvidencePack(query=query, backend="brave", grounded=True)
        pack.sources = [EvidenceSource(title="R", url="https://news.example.com/r",
                                       summary="Clashes reported.", date="2026-09-20")]
        pack.debug = {"usage": {"cost_usd": 0.005}, "status_code": 200}
        return pack

    seed_db(tmp_path, monkeypatch)
    monkeypatch.setattr(sibyl_config, "MIN_SEARCH_OK", 1)
    monkeypatch.setattr(sibyl_config, "MIN_DOCS_READ", 0)
    monkeypatch.setattr(sibyl_config, "SHADOW_MODEL", "off")
    disable_submit_gate(monkeypatch)
    monkeypatch.setattr(sibyl_agent, "log_sibyl_call", lambda **kw: None)
    monkeypatch.setattr(sibyl_tools, "_sleep", lambda s: None)
    monkeypatch.setattr(sibyl_tools, "fetch_via_brave_search", _ok_pack)
    monkeypatch.setattr(sibyl_run, "build_reference", stub_reference)
    monkeypatch.setattr(sibyl_config, "TRIAL_WORKERS", 1)
    sibyl_tools.reset_run_state()


def _researching(calls: List[str]):
    def call(prompt):
        calls.append("claude")
        searched = "=== STEP 1: YOUR RESPONSE ===" in prompt
        return (make_submit_response() if searched else make_search_response("eth clashes")), \
            {"cost_usd": 0.1}, ""
    return call


def _db():
    from pythia.db.schema import connect

    return connect(read_only=False)


def test_a_run_stores_the_critic_series_and_publishes_only_sibyl(tmp_path, monkeypatch):
    _setup_run(tmp_path, monkeypatch)
    calls: List[str] = []
    summary = sibyl_run.run_sibyl(
        HS_RUN_ID, n_questions=1, model_call=_researching(calls),
        critic_call=_critic_far([], cost=0.2), defender_call=_defender_moves_to(FAR, [], cost=0.1),
    )
    assert summary["n_forecast"] == 1
    assert summary["critic_status"] == "ok" and summary["n_critic_series"] == 1
    assert summary["critic_cost_usd"] == pytest.approx(0.3)
    con = _db()
    try:
        models = {r[0] for r in con.execute(
            "SELECT DISTINCT model_name FROM forecasts_raw").fetchall()}
        models |= {r[0] for r in con.execute(
            "SELECT DISTINCT model_name FROM forecasts_ensemble WHERE model_name LIKE 'sib%' "
            "OR model_name LIKE '%critic%'").fetchall()}
        assert models == {"sibyl"}
        cj, ccost, cost, final = con.execute(
            "SELECT critic_json, critic_cost_usd, cost_usd, final_by_month_json "
            "FROM sibyl_forecasts WHERE question_id = ?", [Q1]).fetchone()
        payload = json.loads(cj)
        assert payload["status"] == "ok" and payload["converged"]
        assert payload["final_by_month"]["1"] != json.loads(final)["1"]
        assert ccost == pytest.approx(0.3)
        assert cost == pytest.approx(2 * (0.2 + 0.005))  # production only: two trials
        # The published ensemble row is production's, not the critic's.
        ens = con.execute("SELECT probability FROM forecasts_ensemble WHERE model_name = 'sibyl' "
                          "AND question_id = ? AND month_index = 1 ORDER BY bucket_index",
                          [Q1]).fetchall()
        assert [round(p[0], 6) for p in ens] == [round(x, 6) for x in json.loads(final)["1"]]
        run = con.execute("SELECT critic_status, critic_model, n_critic_series, critic_cost_usd "
                          "FROM sibyl_runs").fetchone()
        assert run[:3] == ("ok", "openai:gpt-6.1-sol", 1)
        assert run[3] == pytest.approx(0.3)
    finally:
        con.close()
    sibyl_tools.reset_run_state()


def test_a_critic_that_raises_leaves_production_published(tmp_path, monkeypatch):
    _setup_run(tmp_path, monkeypatch)

    def boom(prompt):
        raise RuntimeError("critic exploded")

    summary = sibyl_run.run_sibyl(HS_RUN_ID, n_questions=1, model_call=_researching([]),
                                  critic_call=boom)
    assert summary["n_forecast"] == 1 and summary["critic_status"] == "error"
    con = _db()
    try:
        assert con.execute("SELECT COUNT(*) FROM forecasts_ensemble WHERE model_name = 'sibyl'"
                           ).fetchone()[0] > 0
        assert con.execute("SELECT critic_status FROM sibyl_runs").fetchone()[0] == "error"
    finally:
        con.close()
    sibyl_tools.reset_run_state()


def test_the_phase_failing_outright_leaves_production_published(tmp_path, monkeypatch):
    _setup_run(tmp_path, monkeypatch)

    def explode(*a, **k):
        raise RuntimeError("phase exploded")

    monkeypatch.setattr(sibyl_run, "run_critic_phase", explode)
    summary = sibyl_run.run_sibyl(HS_RUN_ID, n_questions=1, model_call=_researching([]),
                                  critic_call=_critic_far([]))
    assert summary["n_forecast"] == 1 and summary["critic_status"] == "error"
    sibyl_tools.reset_run_state()


def test_before_the_window_the_run_is_unchanged(tmp_path, monkeypatch):
    _setup_run(tmp_path, monkeypatch)
    monkeypatch.setattr(sibyl_config, "CRITIC_FROM", "2099-01")
    crit = []
    summary = sibyl_run.run_sibyl(HS_RUN_ID, n_questions=1, model_call=_researching([]),
                                  critic_call=_critic_far(crit))
    assert crit == [] and summary["critic_status"] == "not_started"
    assert summary["critic_cost_usd"] == 0.0
    con = _db()
    try:
        assert con.execute("SELECT critic_json FROM sibyl_forecasts").fetchone()[0] is None
    finally:
        con.close()
    sibyl_tools.reset_run_state()


# --- 5. scores and the comparison -----------------------------------------------------

GOOD = [0.05, 0.05, 0.1, 0.6, 0.1, 0.05, 0.05]   # mass on bucket 3 (25 to <100)
POOR = [0.6, 0.2, 0.1, 0.04, 0.03, 0.02, 0.01]


def _seed_scored(tmp_path, monkeypatch, n_questions: int):
    seed_db(tmp_path, monkeypatch)
    con = _db()
    from pythia.tools.score_baselines import ensure_baseline_tables

    ensure_baseline_tables(con)
    con.execute("CREATE TABLE IF NOT EXISTS resolutions (question_id TEXT, horizon_m INTEGER, "
                "value DOUBLE, is_test BOOLEAN DEFAULT FALSE)")
    by_m = lambda v: {str(m): v for m in range(1, 7)}  # noqa: E731
    for i in range(n_questions):
        qid = f"X{i:02d}_ACE_FATALITIES_2026-08"
        con.execute(
            "INSERT INTO questions (question_id, hs_run_id, iso3, hazard_code, metric, "
            "target_month, window_start_date, wording, status, track) VALUES "
            "(?, ?, 'ETH', 'ACE', 'FATALITIES', '2027-01', DATE '2026-08-01', 'w', 'active', 1)",
            [qid, HS_RUN_ID])
        critic = {"status": "ok", "model": "openai:gpt-6.1-sol", "final_by_month": by_m(GOOD),
                  "rounds_used": 2, "converged": i % 2 == 0,
                  "gap": {"share_closed_by_defender": 0.6, "share_closed_by_critic": 0.2}}
        con.execute(
            "INSERT INTO sibyl_forecasts (sibyl_run_id, run_id, question_id, hazard_code, "
            "metric, status, raw_by_month_json, reference_json, final_by_month_json, "
            "evidence_ok, critic_json, created_at) VALUES ('sr1', 'fc', ?, 'ACE', "
            "'FATALITIES', 'ok', ?, ?, ?, TRUE, ?, CURRENT_TIMESTAMP)",
            [qid, json.dumps({"vectors": by_m(POOR)}), json.dumps({"by_month": by_m(POOR)}),
             json.dumps(by_m(POOR)), json.dumps(critic)])
        con.execute("INSERT INTO resolutions (question_id, horizon_m, value) VALUES (?, 1, 50)",
                    [qid])
        for st, v in sv.score_vector(POOR, 3).items():
            con.execute("INSERT INTO scores (question_id, horizon_m, metric, score_type, "
                        "model_name, value, run_id, created_at, is_test) VALUES "
                        "(?, 1, 'FATALITIES', ?, 'sibyl', ?, 'fc', CURRENT_TIMESTAMP, FALSE)",
                        [qid, st, v])
    return con


def test_the_critic_series_is_scored_like_the_shadow(tmp_path, monkeypatch):
    con = _seed_scored(tmp_path, monkeypatch, 2)
    try:
        counters = sv.score_variants(con, as_of_month="2026-12")
        assert counters["scored_critic"] == 2
        rows = con.execute("SELECT score_type, value FROM scores WHERE model_name = ? "
                           "AND run_id IS NULL ORDER BY question_id, score_type",
                           [cr.CRITIC_MODEL_NAME]).fetchall()
        want = sv.score_vector(GOOD, 3)
        assert rows[:3] == [(st, pytest.approx(want[st])) for st in sorted(want)]
        assert sv.CRITIC_MODEL_NAME == cr.CRITIC_MODEL_NAME
        sv.score_variants(con, as_of_month="2026-12")
        assert con.execute("SELECT COUNT(*) FROM scores WHERE model_name = ?",
                           [cr.CRITIC_MODEL_NAME]).fetchone()[0] == 6
        con.execute("UPDATE sibyl_forecasts SET critic_json = NULL")
        sv.score_variants(con, as_of_month="2026-12")
        assert con.execute("SELECT COUNT(*) FROM scores WHERE model_name = ?",
                           [cr.CRITIC_MODEL_NAME]).fetchone()[0] == 0
    finally:
        con.close()


def test_the_comparison_says_not_yet_below_twenty_questions(tmp_path, monkeypatch):
    con = _seed_scored(tmp_path, monkeypatch, 3)
    try:
        sv.score_variants(con, as_of_month="2026-12")
        got = cr.critic_comparison(con)
        assert got["min_questions"] == 20 and got["model"] == "openai:gpt-6.1-sol"
        assert got["series"]["brier"] == {"status": "not_yet", "n_questions": 3,
                                          "min_questions": 20}
        assert got["loop"] == {"n_loops": 3, "mean_rounds_used": 2.0,
                               "convergence_rate": pytest.approx(0.6667),
                               "mean_share_closed_by_defender": 0.6,
                               "mean_share_closed_by_critic": 0.2}
        got = cr.critic_comparison(con, min_questions=3)
        b = got["series"]["brier"]
        assert b["status"] == "ok" and b["n_questions"] == 3
        assert b["mean_diff"] < 0 and b["lo"] <= b["mean_diff"] <= b["hi"]  # critic better
    finally:
        con.close()


def test_the_comparison_on_an_old_database_is_empty_not_an_error(tmp_path, monkeypatch):
    seed_db(tmp_path, monkeypatch)
    con = _db()
    try:
        con.execute("ALTER TABLE sibyl_forecasts DROP COLUMN critic_json")
        got = cr.critic_comparison(con)
        assert got["series"]["brier"]["status"] == "not_yet" and got["loop"]["n_loops"] == 0
    finally:
        con.close()


def test_the_advice_findings_carry_the_comparison(tmp_path, monkeypatch):
    from sibyl import advice

    con = _seed_scored(tmp_path, monkeypatch, 3)
    try:
        sv.score_variants(con, as_of_month="2026-12")
        rows = advice.generate(con, as_of_month="2026-12")
        pooled = next(r for r in rows if r["scope"] == "pooled")
        assert pooled["findings"]["critic"]["series"]["brier"]["status"] == "not_yet"
        assert "critic" not in pooled["advice"].lower()
    finally:
        con.close()


def test_critic_cost_is_its_own_kind():
    t = CostTracker(run_hard_cap_usd=10.0)
    t.add("q", COST_KIND_CRITIC, 1.5)
    b = t.run_breakdown()
    assert b.critic_usd == 1.5 and b.opus_usd == 0.0 and b.total_usd == 1.5
    assert t.question_breakdown("q").critic_usd == 1.5
