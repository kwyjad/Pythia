# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""worst_miss_checks: every flag fires on its own fixture, the class order,
the unflagged default, the stub, the missed block and the scale-jump rule."""

from __future__ import annotations

import json

import duckdb
import pytest

from scripts.ai_bundle import monthly_report_inputs as mri
from scripts.ai_bundle import worst_miss_checks as wmc
from scripts.ai_bundle.tests.test_monthly_report_inputs import _ctx

QID = "SOM_ACE_FATALITIES_2026-10"
MEMBERS = ["claude-opus-5-5", "gpt-6.1-sol"]


def _good_vec(top=0.5):
    return [top, 1 - top, 0.0, 0.0, 0.0, 0.0, 0.0]


def _record(**over):
    """A clean Track 1 ACE/FATALITIES record: nothing should fire."""
    rec = {
        "question": {"iso3": "SOM", "hs_run_id": "hs_1"},
        "lineup": {"members": [{"model_name": m} for m in MEMBERS]},
        "members": [
            {"model_name": m, "status": "ok", "ok": True, "spd": {"parse_mode": "ok"},
             "response_text": json.dumps({"spds": {"2026-10": {"probs": _good_vec()}}})}
            for m in MEMBERS
        ],
        "ensemble": {"ensemble_bayesmc_v2": {
            "months": {str(h): {str(b + 1): p for b, p in enumerate(_good_vec())} for h in range(1, 7)},
            "status": "ok"}},
        "grounding": [{"kind": "rc_grounding", "grounded": True, "sources": [{"url": "x"}]}],
        "triage": {"tier": "rc_promoted"},
        "inject_status": {"enso": {"available": True}, "gdacs_history": {"applicable": False},
                          "crisiswatch": {"applicable": True, "available": True, "stale": False}},
        "base_rate_shown": {"acled": {"source_table": "acled_monthly_fatalities", "months": [
            {"month": "2026-08", "value": 40, "updated_after_forecast": False},
            {"month": "2026-09", "value": 50, "updated_after_forecast": False}]}},
        "outcome": {"resolutions": [{"horizon_m": 1, "value": 60, "realized_bucket": 2}]},
    }
    rec.update(over)
    return rec


def _cand(**over):
    c = {"question_id": QID, "horizon_m": 1, "hazard_code": "ACE", "metric": "FATALITIES",
         "track": 1, "primary_model": "ensemble_bayesmc_v2", "excess_over_climatology": 0.2,
         "resolved_value": 60, "source_desc": "acled_monthly_fatalities:all_event_types",
         "resolution_reading": "first"}
    c.update(over)
    return c


def _run(record=None, cand=None, dates=None, con=None, facts_over=None):
    rec = record or _record()
    facts = {QID: {**mri.question_facts(rec), **(facts_over or {})}}
    c = cand or _cand()
    cands = {"by_family": {"spd" if c["metric"] != "EVENT_OCCURRENCE" else "binary":
                           {"worst": [c], "best": []}}}
    out = wmc.build_worst_miss_checks(con, cands, facts, dates or {})
    fam = next(iter(out["by_family"].values()))
    return fam["worst"][0], out


def _codes(row):
    return {f["code"] for f in row["flags"]}


def test_a_clean_record_is_reasoning_unflagged_with_a_note():
    row, out = _run()
    assert row["flags"] == [] and row["suggested_class"] == "reasoning_unflagged"
    assert "suggestion" in out["note"] and "not a finding" in out["note"]


def test_member_missing_fires_on_a_lost_member_and_on_a_repaired_one():
    rec = _record()
    rec["members"][1]["status"] = "no_forecast"
    row, _ = _run(rec)
    assert "member_missing" in _codes(row) and row["suggested_class"] == "pipeline"
    rec = _record()
    rec["members"][0]["spd"]["parse_mode"] = "salvaged"
    row, _ = _run(rec)
    assert any("salvaged" in f["evidence"] for f in row["flags"] if f["code"] == "member_missing")


def test_forecast_missing_fires_on_an_absent_horizon():
    rec = _record()
    del rec["ensemble"]["ensemble_bayesmc_v2"]["months"]["4"]
    row, _ = _run(rec)
    f = next(f for f in row["flags"] if f["code"] == "forecast_missing")
    assert "[4]" in f["evidence"]


def test_format_or_bucket_fires_on_a_bad_sum_and_a_wrong_bucket_count():
    rec = _record()
    rec["members"][0]["response_text"] = json.dumps({"spds": {"2026-10": [0.5, 0.2, 0, 0, 0, 0, 0]}})
    row, _ = _run(rec)
    assert any("summed to 0.7" in f["evidence"] for f in row["flags"])
    rec = _record()
    rec["members"][0]["response_text"] = json.dumps({"spds": {"2026-10": [0.5, 0.5, 0, 0, 0]}})
    row, _ = _run(rec)
    assert any("gave 5 buckets, scored on 7" in f["evidence"] for f in row["flags"])


def test_grounding_empty_fires_on_an_empty_pack_and_on_a_breaker_sentinel(tmp_path):
    rec = _record(grounding=[{"kind": "triage_grounding", "grounded": False, "sources": []}])
    row, _ = _run(rec)
    assert "grounding_empty" in _codes(row)
    con = duckdb.connect(str(tmp_path / "g.duckdb"))
    con.execute("CREATE TABLE llm_calls (hs_run_id VARCHAR, iso3 VARCHAR, hazard_code VARCHAR, "
                "model_id VARCHAR)")
    con.execute("INSERT INTO llm_calls VALUES ('hs_1', 'SOM', 'GROUNDING_ACE', "
                "'grounding-breaker-tripped')")
    row, _ = _run(con=con)
    f = next(f for f in row["flags"] if f["code"] == "grounding_empty")
    assert "grounding-breaker-tripped" in f["evidence"]


def test_data_input_flags_fire():
    rec = _record()
    rec["inject_status"]["crisiswatch"]["stale"] = True
    rec["base_rate_shown"]["acled"]["months"][0]["updated_after_forecast"] = True
    row, _ = _run(rec, facts_over={"gdacs_block": {"repeated_months": ["2026-08"]}})
    assert {"inject_stale_or_missing", "base_rate_rewritten", "prompt_block_issue"} <= _codes(row)
    assert row["suggested_class"] == "data_input"


def test_resolution_flags_fire():
    row, _ = _run(cand=_cand(resolved_value=900), record=_record(
        outcome={"resolutions": [{"horizon_m": 1, "value": 900, "realized_bucket": 6}]}),
        dates={(QID, 1): {"first_value": 300.0, "value": 900.0, "first_recorded": "2026-11-11"}})
    codes = _codes(row)
    assert {"scale_jump", "rewritten_after_first_record"} <= codes
    sj = next(f for f in row["flags"] if f["code"] == "scale_jump")
    assert "900" in sj["evidence"] and "50" in sj["evidence"] and "not proof" in sj["evidence"]
    row, _ = _run(cand=_cand(metric="PA", source_desc="dtm_conflict:idp_stock_increase:displaced_lower_bound",
                             resolved_value=60))
    assert "fallback_source" in _codes(row)
    row, _ = _run(cand=_cand(resolved_value=0, source_desc="zero_default"))
    assert "zero_vs_no_data" in _codes(row) and row["suggested_class"] == "resolution"


def test_scale_jump_ignores_a_zero_on_either_side():
    row, _ = _run(cand=_cand(resolved_value=0, source_desc="acled_monthly_fatalities:all_event_types"))
    assert "scale_jump" not in _codes(row)
    rec = _record()
    rec["base_rate_shown"]["acled"]["months"][-1]["value"] = 0
    row, _ = _run(rec, cand=_cand(resolved_value=5000))
    assert "scale_jump" not in _codes(row)


def test_overconfident_fires_for_spd_and_binary():
    rec = _record()
    rec["ensemble"]["ensemble_bayesmc_v2"]["months"]["1"] = {str(b + 1): p for b, p in
                                                              enumerate(_good_vec(0.95))}
    row, _ = _run(rec)
    assert _codes(row) == {"overconfident"} and row["suggested_class"] == "judgement"
    rec = _record(members=[], lineup={"members": []}, ensemble={"ensemble_mean_v2": {
        "months": {str(h): {"1": 0.02, "2": 0.98} for h in range(1, 7)}}})
    row, _ = _run(rec, cand=_cand(metric="EVENT_OCCURRENCE", hazard_code="FL", resolved_value=1,
                                  primary_model="ensemble_mean_v2", source_desc="facts_resolved:GDACS:x"))
    assert "overconfident" in _codes(row)


def test_the_first_class_in_order_wins():
    rec = _record()
    rec["members"][1]["status"] = "no_forecast"           # pipeline
    rec["inject_status"]["crisiswatch"]["stale"] = True    # data_input
    rec["ensemble"]["ensemble_bayesmc_v2"]["months"]["1"] = {str(b + 1): p for b, p in
                                                              enumerate(_good_vec(0.95))}
    row, _ = _run(rec, cand=_cand(resolved_value=0, source_desc="zero_default"))
    classes = {f["class"] for f in row["flags"]}
    assert classes == {"pipeline", "data_input", "resolution", "judgement"}
    assert row["suggested_class"] == "pipeline"
    assert wmc.suggested_class([{"class": "judgement"}, {"class": "resolution"}]) == "resolution"


def test_a_stub_candidate_set_stubs_the_section():
    out = wmc.build_worst_miss_checks(None, {"stub": True, "reason": "x"}, {}, {})
    assert out["stub"] is True and "case_candidates unavailable" in out["reason"]


def _missed_db(tmp_path):
    con = duckdb.connect(str(tmp_path / "m.duckdb"))
    con.execute("CREATE TABLE questions (question_id VARCHAR, hazard_code VARCHAR, metric VARCHAR, "
                "track INTEGER)")
    con.execute("CREATE TABLE forecasts_ensemble (run_id VARCHAR, question_id VARCHAR, model_name VARCHAR, "
                "month_index INTEGER, bucket_index INTEGER, probability DOUBLE, status VARCHAR)")
    ins = "INSERT INTO forecasts_ensemble VALUES ('fc_1', ?, ?, ?, 1, ?, 'ok')"
    for q, hz, m, t in (("Q1", "ACE", "FATALITIES", 1), ("Q2", "FL", "PA", 2),
                        ("Q3", "DR", "EVENT_OCCURRENCE", 1)):
        con.execute("INSERT INTO questions VALUES (?, ?, ?, ?)", [q, hz, m, t])
    for h in range(1, 7):
        con.execute(ins, ["Q1", "ensemble_bayesmc_v2", h, 1.0])
    for h in (1, 2, 3):
        con.execute(ins, ["Q2", "track2_flash", h, 1.0])
    con.execute("INSERT INTO forecasts_ensemble VALUES ('fc_1', 'Q3', 'ensemble_mean_v2', 1, 1, NULL, "
                "'no_forecast')")
    return con


def test_missed_counts_questions_with_a_missing_primary_horizon(tmp_path):
    out = wmc.build_missed(_missed_db(tmp_path), ["fc_1"])
    qs = {r["question_id"]: r for r in out["questions"]}
    assert set(qs) == {"Q2", "Q3"} and out["n_questions_missed"] == 2
    assert qs["Q2"]["missing_horizons"] == [4, 5, 6]
    assert qs["Q3"]["missing_horizons"] == [1, 2, 3, 4, 5, 6] and qs["Q3"]["primary_model"] is None
    assert out["by_hazard"] == {"DR": 1, "FL": 1} and out["by_track"] == {"1": 1, "2": 1}
    ace = next(g for g in out["groups"] if g["hazard_code"] == "ACE")
    assert ace == {"hazard_code": "ACE", "metric": "FATALITIES", "track": "1",
                   "questions_asked": 1, "questions_missed": 0, "horizons_missed": 0}
    assert wmc.build_missed(_missed_db(tmp_path / ".."), [])["stub"] is True


def test_build_writes_the_section_beside_the_others(tmp_path):
    con = duckdb.connect(str(tmp_path / "e.duckdb"))
    staging = tmp_path / "st"
    staging.mkdir()
    doc = mri.build(con, _ctx(con), {}, staging)
    # No round date: candidates stub, so the section stubs but still carries missed.
    assert doc["worst_miss_checks"]["stub"] is True
    assert "missed" in doc["worst_miss_checks"]
    assert doc["section_status"]["worst_miss_checks"] == "stub"
    doc = mri.build(con, None, {}, staging, ctx_error="boom")
    assert doc["worst_miss_checks"]["stub"] is True and "boom" in doc["worst_miss_checks"]["reason"]


@pytest.mark.parametrize("code", sorted(wmc.FLAG_CLASS))
def test_every_flag_has_a_known_class(code):
    assert wmc.FLAG_CLASS[code] in wmc.CLASS_ORDER
