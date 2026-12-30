# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The second flood and cyclone wording: stored beside the first, never used
until it has answered well enough."""

from __future__ import annotations

import json
from datetime import date

import pytest

from horizon_scanner import horizon_scanner as hs
from horizon_scanner import hs_batch, triage_shadow
from horizon_scanner import triage as triage_mod
from horizon_scanner.hs_triage_prompts import build_triage_prompt
from horizon_scanner.tests.test_hs_stages import _run_triage, staged_env  # noqa: F401
from pythia import llm_batch, triage_settings

LINE = "FORECAST WINDOW: March 2027 to August 2027.\nPAST ALERTS (GDACS): an Orange or Red alert in 4 of 10."


@pytest.fixture()
def month(monkeypatch):
    def _set(window):
        monkeypatch.setattr(triage_settings, "current_window", lambda today=None: window)
        triage_shadow.reset()
    yield _set
    triage_shadow.reset()


def _prompt(hz, **kw):
    return build_triage_prompt(hz, country_name="Bangladesh", iso3="BGD", resolver_features={}, rc_result={
        "likelihood": 0.02, "magnitude": 0.1, "direction": "up", "window": "", "rationale_bullets": ["x"]}, **kw)


@pytest.mark.parametrize("v3", ["0", "1"])
@pytest.mark.parametrize("hz", ["FL", "TC"])
def test_the_new_wording_scores_the_window_and_the_old_is_unchanged(monkeypatch, hz, v3):
    monkeypatch.setenv("PYTHIA_PROMPT_V3_ORDER", v3)
    old, new = _prompt(hz), _prompt(hz, window_context=LINE)
    assert old == _prompt(hz, window_context=None)
    for mark in ("FORECAST WINDOW", "PAST ALERTS", "at least as likely as not"):
        assert mark not in old and mark in new, mark
    assert LINE in new and "CHANCE of a serious event" in new
    assert "Focus triage on current/chronic conditions" in old
    assert "Focus triage on current/chronic conditions" not in new
    # Either wording asks for the same answer, so one parser reads both.
    assert old[old.index("OUTPUT:"):][:400] == new[new.index("OUTPUT:"):][:400]


def test_modes_follow_the_calendar(month, monkeypatch):
    month("2027-02")
    assert triage_shadow.mode("FL") == "off"
    month("2027-03")
    assert triage_shadow.mode("FL") == triage_shadow.mode("TC") == "shadow"
    assert triage_shadow.mode("ACE") == triage_shadow.mode("DR") == "off"


def _seed(n_ok, n_high, n_bad=0, is_test=False, run="hs_a"):
    con = hs_batch.batch_con()
    triage_shadow.ensure_table(con)
    for i in range(n_ok + n_bad):
        con.execute(
            "INSERT INTO hs_triage_shadow (hs_run_id, iso3, hazard_code, status, triage_score, is_test) "
            "VALUES (?, ?, 'FL', ?, ?, ?)",
            [run, f"{i:03d}", "ok" if i < n_ok else "parse_error", 0.6 if i < n_high else 0.2, is_test])


@pytest.mark.parametrize("seed, want", [
    (None, "shadow"), ((60, 12), "live"), ((30, 5), "shadow"), ((60, 12, 20), "shadow"), ((60, 40), "shadow"),
    ((60, 12, 0, True), "shadow"),
])
def test_it_goes_live_only_after_a_good_shadow(staged_env, month, seed, want, capsys):  # noqa: F811
    if seed:
        _seed(*seed)
    month("2027-04")
    assert triage_shadow.mode("FL") == want
    assert ("held back" in capsys.readouterr().out) == (want == "shadow")


def _rows():
    return dict(hs_batch.batch_con().execute(
        "SELECT family, request_body_json FROM llm_batch_requests").fetchall())


def test_the_shadow_is_queued_apart_and_changes_nothing(staged_env, month, monkeypatch):  # noqa: F811
    hs_batch.set_stage("hs_rc_collect", "pl_test")
    month("2027-02")
    before, sent_before = _run_triage(monkeypatch), _rows()
    hs_batch.batch_con().execute("DELETE FROM llm_batch_requests")
    month("2027-03")
    after, sent = _run_triage(monkeypatch), _rows()
    assert before == after and set(sent_before) == {"hs_triage"}
    assert set(sent) == {"hs_triage", "hs_triage_shadow"} and sent["hs_triage"] == sent_before["hs_triage"]
    assert "hs_triage_shadow" in llm_batch.NON_BLOCKING_FAMILIES

    def _boom(*a, **k):
        raise RuntimeError("no")

    monkeypatch.setattr(hs_batch, "enqueue_hazard_call", _boom)
    triage_shadow.enqueue(lambda: "p", run_id="r", iso3="BGD", hazard_code="FL", spec=None)  # never raises


def test_collect_stores_the_answer_and_the_last_stage_says_what_is_missing(staged_env, month, monkeypatch):  # noqa: F811
    month("2027-03")
    hs_batch.set_stage("hs_rc_collect", "pl_test")
    con = hs_batch.batch_con()
    spec = triage_mod._triage_model_spec(1)
    for iso in ("BGD", "PER", "KEN"):
        triage_shadow.enqueue(lambda: "WINDOW PROMPT", run_id="hs_x", iso3=iso, hazard_code="FL", spec=spec)
    answers = {"BGD": '{"triage_score": 0.62, "drivers": ["monsoon"]}', "PER": "no json here"}
    for iso, text in answers.items():
        con.execute("UPDATE llm_batch_requests SET status='succeeded', response_text=?, usage_json=? WHERE iso3=?",
                    [text, json.dumps({"prompt_tokens": 9000, "completion_tokens": 900}), iso])
    logged = []
    import horizon_scanner.llm_logging as ll

    monkeypatch.setattr(ll, "log_hs_llm_call", lambda **k: logged.append(k))
    assert triage_shadow.collect(con, "pl_test", "hs_x") == {"ok": 1, "failed": 1, "unfinished": 0}
    assert triage_shadow.collect(con, "pl_test", "hs_x", final=True) == {"ok": 0, "failed": 0, "unfinished": 1}
    got = {r[0]: r[1:] for r in con.execute(
        "SELECT iso3, status, triage_score, prompt_version, cost_usd FROM hs_triage_shadow").fetchall()}
    assert got["BGD"][:3] == ("ok", 0.62, "window_v2") and got["BGD"][3] > 0
    assert got["PER"][0] == "parse_error" and got["KEN"][0] == "unfinished"
    assert len(logged) == 2 and all(k["is_shadow"] and k["call_type"] == "triage_shadow" for k in logged)
    assert logged[0]["prompt_text"] == "WINDOW PROMPT"
    from pythia.cycle_budget import classify

    assert classify({"phase": "hs_triage", "call_type": "triage_shadow", "is_shadow": True}) == "scan"


def test_unread_alerts_are_said_not_shown_as_none(staged_env, month):  # noqa: F811
    month("2027-03")
    text = triage_shadow.window_context("BGD", "FL")
    assert text.startswith("FORECAST WINDOW: March 2027 to August 2027.")
    assert "not a zero" in text and "in 0 of" not in text


def test_a_conflict_pair_left_to_the_rule_is_stored_as_unscored(month, monkeypatch):
    month("2027-04")
    monkeypatch.setattr(triage_mod, "_CONFLICT_CALL_RETIRED", {"2027-04": True})
    assert triage_mod._conflict_call_retired(date(2027, 3, 13))
    assert triage_mod._scored_hazards(["ACE", "FL"], {"ACE", "FL"}, set(), False, True) == ["FL"]
    assert hs._stored_tier(dict(triage_mod._RULE_ONLY_DEFAULTS), {"status": "rule_only"}, 0.0) == "rule_only"
