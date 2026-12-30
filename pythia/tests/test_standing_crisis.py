# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Standing-crisis rules: who qualifies, what is asked, and that it is forecast."""

from __future__ import annotations

import json
from datetime import date

import duckdb
import pytest

from pythia import triage_settings as ts
from pythia.db.schema import ensure_schema
from pythia.tools import standing_crisis as sc
from pythia.tools import triage_scorecard as card
from scripts import create_questions_from_triage as cq

W = "2027-03"          # the February 2027 scan
TODAY = date(2027, 2, 13)


def _facts(con, rows):
    con.execute("CREATE TABLE IF NOT EXISTS facts_resolved (ym TEXT, iso3 TEXT, hazard_code TEXT, metric TEXT, "
                "value DOUBLE, publisher TEXT, series_semantics TEXT DEFAULT '')")
    for ym, iso, hz, metric, v in rows:
        con.execute("INSERT INTO facts_resolved (ym, iso3, hazard_code, metric, value, publisher) "
                    "VALUES (?, ?, ?, ?, ?, 'FEWS NET')", [ym, iso, hz, metric, v])


def _deaths(con, rows):
    con.execute("CREATE TABLE IF NOT EXISTS acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities DOUBLE)")
    for iso, ym, v in rows:
        con.execute("INSERT INTO acled_monthly_fatalities (iso3, month, fatalities) VALUES (?, CAST(? AS DATE), ?)",
                    [iso, f"{ym}-01", v])


def _food(iso, v, ym="2026-12"):
    return (ym, iso, "DR", "phase3plus_in_need", v)


def _alert(iso, ym, hz="FL", v=1):
    return (ym, iso, hz, "event_occurrence", v)


# --- the gates ---------------------------------------------------------------


def test_the_january_scan_is_untouched_and_february_is_not():
    for name in ts.GATES:
        assert not ts.reached(name, "2027-02"), name
    assert ts.reached("standing_crisis_from", W) and ts.reached("seasonal_anchors_shadow_from", W)
    assert not ts.reached("conflict_call_off_from", W) and not ts.reached("seasonal_anchors_live_from", W)
    assert ts.reached("conflict_call_off_from", "2027-04") and ts.reached("seasonal_anchors_live_from", "2027-04")
    assert ts.current_window(date(2027, 1, 13)) == "2027-02"
    assert ts.current_window(date(2027, 12, 13)) == "2028-01"


def test_a_gate_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("PYTHIA_TRIAGE_STANDING_CRISIS_FROM", "off")
    assert not ts.reached("standing_crisis_from", "2030-01")


# --- who qualifies -------------------------------------------------------------


def test_each_side_of_each_threshold():
    con = duckdb.connect()
    _facts(con, [_food("NGA", 1_000_000), _food("KEN", 999_999), _food("ETH", 9e6, "2025-10")]
           + [_alert("BGD", m) for m in ("2025-05", "2026-04")]     # two past seasons
           + [_alert("PER", m) for m in ("2026-04", "2026-05")]     # one season, two alerts
           + [_alert("CHL", m) for m in ("2024-11", "2025-11")]     # outside the window's months
           + [_alert("AAA", "2016-01", v=0), _alert("AAA", "2027-01", v=0)])
    months = [sc._add("2027-01", -k) for k in range(12)]
    _deaths(con, [("SDN", m, 500 / 12) for m in months] + [("MLI", m, 499 / 12) for m in months]
            + [("HTI", "2026-11", 100), ("ECU", "2026-10", 100), ("ZMB", "2027-02", 900)])
    r = sc.select(con, W)
    assert {k: v["status"] for k, v in r.items()} == {"FOOD": "read", "ACE": "read", "FL": "read", "TC": "unread"}
    assert set(r["FOOD"]["qualifying"]) == {"NGA"}            # ETH's figure is too old to grade
    assert set(r["ACE"]["qualifying"]) == {"SDN", "HTI"}      # ECU's month is the 4th back; ZMB's is not over
    assert set(r["FL"]["qualifying"]) == {"BGD"}
    assert "2 of the last 10 years" in r["FL"]["qualifying"]["BGD"]["why"]


def test_a_source_that_is_missing_or_stale_is_unread_not_empty():
    con = duckdb.connect()
    assert {v["status"] for v in sc.select(con, W).values()} == {"unread"}
    _deaths(con, [("SDN", "2026-11", 900)])
    r = sc.select(con, W)["ACE"]
    assert r["status"] == "unread" and "2026-11" in r["reason"]


def test_a_rule_that_names_half_the_world_is_refused():
    con = duckdb.connect()
    _deaths(con, [(f"X{i:02d}", "2027-01", 900) for i in range(sc.MAX_COUNTRIES + 1)])
    r = sc.select(con, W)["ACE"]
    assert r["status"] == "unread" and not r["qualifying"]


# --- what is asked ---------------------------------------------------------------


class _Feb(date):
    @classmethod
    def today(cls):
        return cls(2027, 2, 13)


class _Jan(date):
    @classmethod
    def today(cls):
        return cls(2027, 1, 13)


def _db(tmp_path, monkeypatch, today=_Feb):
    path = tmp_path / "rules.duckdb"
    con = duckdb.connect(str(path))
    ensure_schema(con)
    con.execute("INSERT INTO hs_runs (hs_run_id) VALUES ('hs_20270213T100000')")
    triage = [
        ("NGA", "DR", "quiet", 0.2, False, None, "ok"), ("NGA", "ACE", "priority", 0.8, True, 2, "ok"),
        ("SDN", "ACE", "quiet", 0.0, False, None, "error"),         # the Brave gate's empty row
        ("BGD", "FL", "quiet", 0.0, False, None, "seasonal_skip"), ("KEN", "FL", "quiet", 0.1, False, None, "ok"),
    ]
    for iso, hz, tier, score, need, track, status in triage:
        con.execute("INSERT INTO hs_triage (run_id, iso3, hazard_code, tier, triage_score, need_full_spd, track, "
                    "data_quality_json) VALUES ('hs_20270213T100000', ?, ?, ?, ?, ?, ?, ?)",
                    [iso, hz, tier, score, need, track, json.dumps({"status": status})])
    _facts(con, [_food("NGA", 25e6), _food("COD", 25e6)] + [_alert("BGD", m) for m in ("2025-05", "2026-04")]
           + [_alert("AAA", m, v=0) for m in ("2016-01", "2027-01")])
    _deaths(con, [(i, "2027-01", 900) for i in ("NGA", "SDN")])
    con.close()
    monkeypatch.setattr(cq, "date", today)
    monkeypatch.setenv("PYTHIA_DB_URL", f"duckdb:///{path}")
    monkeypatch.delenv("PYTHIA_TEST_MODE", raising=False)
    monkeypatch.setattr(cq, "_is_food_security_country", lambda *a, **k: True)
    return f"duckdb:///{path}"


def _questions(url):
    con = duckdb.connect(url.replace("duckdb:///", ""))
    try:
        return {r[0]: (r[1], json.loads(r[2])) for r in con.execute(
            "SELECT question_id, track, pythia_metadata_json FROM questions").fetchall()}
    finally:
        con.close()


def test_the_rules_add_questions_and_remove_none(tmp_path, monkeypatch):
    url = _db(tmp_path, monkeypatch)
    cq.create_questions_from_triage(url)
    q = _questions(url)
    ids = {i.rsplit("_", 1)[0] for i in q}
    assert "NGA_ACE_FATALITIES" in ids                                  # triage's own
    assert {i for i in ids if i.startswith("NGA_DR")} == {"NGA_DR_PHASE3PLUS_IN_NEED"}  # no drought alert question
    assert "SDN_ACE_FATALITIES" in ids and {i for i in ids if i.startswith("BGD_FL")}
    assert not {i for i in ids if i[:3] in ("COD", "KEN")}              # not scanned; does not qualify
    _track, meta = q[f"SDN_ACE_FATALITIES_{W}"]
    assert meta["source"] == "standing_crisis" and meta["triage_score"] is None and "900" in meta["selected_because"]
    assert q[f"NGA_DR_PHASE3PLUS_IN_NEED_{W}"][0] == 2
    assert q[f"NGA_ACE_FATALITIES_{W}"][1]["source"] == "hs_triage"
    con = duckdb.connect(url.replace("duckdb:///", ""))
    row = con.execute(f"SELECT added_json, already_asked_json, is_test, decided_at FROM {sc.TABLE}").fetchone()
    assert json.loads(row[0]) == ["BGD_FL", "NGA_FOOD", "SDN_ACE"] and json.loads(row[1]) == ["NGA_ACE"]
    assert row[2] is False and row[3] is not None
    con.close()


def test_before_the_gate_nothing_changes(tmp_path, monkeypatch):
    url = _db(tmp_path, monkeypatch, _Jan)
    cq.create_questions_from_triage(url)
    assert {i[:7] for i in _questions(url)} == {"NGA_ACE"}
    con = duckdb.connect(url.replace("duckdb:///", ""))
    assert not con.execute("SELECT 1 FROM information_schema.tables WHERE table_name = ?", [sc.TABLE]).fetchone()
    con.close()


def test_a_broken_rule_leaves_triages_questions(tmp_path, monkeypatch, capsys):
    url = _db(tmp_path, monkeypatch)

    def _boom(*a, **k):
        raise RuntimeError("no")

    monkeypatch.setattr(sc, "select", _boom)
    cq.create_questions_from_triage(url)
    assert {i[:7] for i in _questions(url)} == {"NGA_ACE"}
    assert "Standing-crisis rules failed" in capsys.readouterr().out


# --- the forecaster forecasts them, and says why they were asked ------------------


def test_the_forecaster_does_not_skip_a_rule_question(tmp_path, monkeypatch):
    from forecaster import cli, hs_utils

    url = _db(tmp_path, monkeypatch)
    cq.create_questions_from_triage(url)
    run = "hs_20270213T100000"
    con = duckdb.connect(url.replace("duckdb:///", ""))
    con.execute("INSERT INTO questions (question_id, hs_run_id, iso3, hazard_code, metric) "
                f"VALUES ('KEN_FL_PA_{W}', '{run}', 'KEN', 'FL', 'PA')")
    cur = con.execute("SELECT * FROM questions")
    names = [d[0] for d in cur.description]
    rows = [dict(zip(names, r)) for r in cur.fetchall()]
    con.close()

    class Row(dict):
        def keys(self):
            return super().keys()

    need = {r["question_id"].rsplit("_", 1)[0]: cli._question_needs_spd("fc", Row(r)) for r in rows}
    assert need["SDN_ACE_FATALITIES"] and need["NGA_DR_PHASE3PLUS_IN_NEED"] and need["NGA_ACE_FATALITIES"]
    assert not need["KEN_FL_PA"]             # triage said no, and no rule asked
    entry = hs_utils.mark_rule_selection({"tier": "quiet", "triage_score": 0.0, "regime_change_level": 0},
                                         run, f"SDN_ACE_FATALITIES_{W}")
    shown = hs_utils.triage_for_prompt(entry)
    assert "900 conflict deaths" in shown["triage"] and "triage_score" not in shown and "tier" not in shown
    plain = {"tier": "priority", "triage_score": 0.8}
    assert hs_utils.mark_rule_selection(plain, run, f"NGA_ACE_FATALITIES_{W}") is plain


# --- when the conflict call stops ---------------------------------------------------


def test_the_conflict_call_stops_only_when_the_rule_can_stand_in():
    con = duckdb.connect()
    _deaths(con, [("SDN", "2027-02", 900)])
    nxt = "2027-04"
    assert not sc.conflict_call_retired(con, nxt)                    # no month beside the rule yet
    rules = {"ACE": {"status": "read", "qualifying": {}, "reason": ""}}
    kw = dict(added=[], already_asked=[], model_only=[])
    sc.record(con, rules, hs_run_id="t", window_start=W, is_test=True, **kw)
    assert not sc.conflict_call_retired(con, nxt)                    # a test run is not a month
    sc.record(con, rules, hs_run_id="p", window_start=W, is_test=False, **kw)
    assert sc.conflict_call_retired(con, nxt)
    assert not sc.conflict_call_retired(con, W)                      # not in February
    con.execute("DELETE FROM acled_monthly_fatalities")
    assert not sc.conflict_call_retired(con, nxt)                    # ACLED unread: keep the call


# --- the scorecard ------------------------------------------------------------------


def test_the_scorecard_names_what_was_missed_and_what_the_rule_would_catch(monkeypatch):
    con = duckdb.connect()
    ensure_schema(con)
    monkeypatch.setattr(card, "MIN_SCANNED", 3)
    run = "hs_20260813T100000"                                       # window 2026-09
    for iso, tier, score, status, level in (("SDN", "rc_promoted", 0.0, "rc_promoted", 2),
                                            ("MLI", "quiet", 0.4, "ok", 0), ("KEN", "quiet", 0.1, "ok", 0)):
        con.execute("INSERT INTO hs_triage (run_id, iso3, hazard_code, tier, triage_score, regime_change_level, "
                    "data_quality_json, need_full_spd) VALUES (?, ?, 'ACE', ?, ?, ?, ?, FALSE)",
                    [run, iso, tier, score, level, json.dumps({"status": status})])
    con.execute("INSERT INTO questions (question_id, hs_run_id, iso3, hazard_code, metric) "
                "VALUES ('SDN_ACE_FATALITIES_2026-09', ?, 'SDN', 'ACE', 'FATALITIES')", [run])
    _deaths(con, [("MLI", "2026-07", 700), ("MLI", "2026-09", 150), ("SDN", "2026-09", 400),
                  ("KEN", "2026-09", 99), ("GTM", "2026-09", 800)])
    rows, summary = card.build(con, date(2026, 11, 20))
    by = {r["iso3"]: r for r in rows if r["measure"] == "deaths"}
    assert set(by) == {"MLI", "SDN"}                                 # GTM was not scanned
    assert by["SDN"]["asked_by"] == "flag" and by["SDN"]["triage_score"] is None
    assert not by["MLI"]["asked"] and by["MLI"]["rule_names_it"] and by["MLI"]["rule_basis"] == "recomputed today"
    tot = next(s for s in summary if s["window"] == "all" and s["measure"] == "deaths")
    assert (tot["large_outcomes"], tot["missed"], tot["rule_alone_would_catch"]) == (2, 1, 1)
    assert "too few to judge" in tot["verdict"]
    flood = next(s for s in summary if s["window"] == "2026-09" and s["measure"] == "fl_affected")
    assert flood["months_read"] == 0 and "could not be read" in flood["verdict"]
    assert "MLI (deaths)" in "\n".join(card.digest_lines(rows, summary))


def test_a_drought_alert_already_running_is_not_a_new_crisis(monkeypatch):
    con = duckdb.connect()
    ensure_schema(con)
    monkeypatch.setattr(card, "MIN_SCANNED", 1)
    for iso in ("KEN", "ZMB"):
        con.execute("INSERT INTO hs_triage (run_id, iso3, hazard_code, tier, triage_score, need_full_spd) "
                    "VALUES ('hs_20260113T100000', ?, 'DR', 'quiet', 0.1, FALSE)", [iso])
    _facts(con, [_alert("KEN", m, "DR") for m in ("2026-01", "2026-02", "2026-03")] + [_alert("ZMB", "2026-03", "DR")])
    rows, _ = card.build(con, date(2026, 12, 30))
    assert [r["iso3"] for r in rows if r["measure"] == "dr_alert"] == ["ZMB"]
