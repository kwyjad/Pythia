# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""The anchored pool (Dec 2026): mixing, the fit, the flag and the exclusions."""

from __future__ import annotations

import duckdb
import pytest

from pythia import forecast_names as fn
from pythia.tools import anchored_pool as ap


def test_mix_and_rps():
    out = ap.mix([1, 0, 0], [0, 0, 1], 0.25)
    assert out == pytest.approx([0.25, 0, 0.75])
    assert ap.rps([1, 0, 0], 0) == 0.0
    assert ap.rps([0, 0, 1], 0) == pytest.approx(1.0)


def test_horizon_groups():
    assert [ap.group_for_horizon(h) for h in range(1, 7)] == ["1", "2", "3-6", "3-6", "3-6", "3-6"]


def _samples(n_q, member, ref, outcome, h=1, month="2026-08"):
    return [ap.Sample(question_id=f"q{i}", run_id="r", horizon=h, member=list(member), ref=list(ref),
                      outcome=outcome, target_ym=month, forecast_date=None) for i in range(n_q)]


def test_fit_prefers_the_reference_when_it_is_right_and_shrinks():
    s = _samples(40, [0, 0, 1], [1, 0, 0], 0)
    fits = {f.group: f for f in ap.fit_groups(s)}
    assert fits["1"].w_best == 0.0
    # (40 * 0 + 20 * 0.25) / 60 = 0.083, snapped to 0.1
    assert fits["1"].w == pytest.approx(0.1)
    assert fits["1"].status == "fitted"
    assert fits["1"].rps_ref_pool < fits["1"].rps_member_mean


def test_a_group_under_twenty_takes_the_shorter_groups_weight():
    s = _samples(40, [0, 0, 1], [1, 0, 0], 0) + _samples(5, [1, 0, 0], [0, 0, 1], 0, h=2)
    fits = {f.group: f for f in ap.fit_groups(s)}
    assert fits["2"].status.startswith("too_few")
    assert fits["2"].w == fits["1"].w
    few = {f.group: f for f in ap.fit_groups(_samples(5, [1, 0, 0], [0, 0, 1], 0))}
    assert few["1"].w == ap.DEFAULT_WEIGHT


def test_loo_month_uses_other_months():
    s = _samples(25, [0, 0, 1], [1, 0, 0], 0, month="2026-08") + [
        ap.Sample(f"z{i}", "r", 1, [0, 0, 1], [1, 0, 0], 0, "2026-09", None) for i in range(25)]
    f = {x.group: x for x in ap.fit_groups(s)}["1"]
    assert f.loo_month_rps is not None


def test_anchored_vectors_skip_missing_reference():
    mixed, missing = ap.anchored_vectors({1: [0.5, 0.5], 2: [0.5, 0.5]}, {1: [1.0, 0.0]},
                                         {"1": 0.5, "2": 0.5, "3-6": 0.5})
    assert set(mixed) == {1} and missing == [2]
    assert mixed[1] == pytest.approx([0.75, 0.25])


def test_weights_default_and_newest(tmp_path):
    con = duckdb.connect(str(tmp_path / "w.duckdb"))
    assert ap.load_weights(con, 1) == {"1": 0.25, "2": 0.25, "3-6": 0.25}
    ap.write_fits(con, 1, [ap.GroupFit("1", 0.1, 0.0, 30, 0.1, 0.2, 0.1, None, "fitted")], "2026-11")
    ap.write_fits(con, 1, [ap.GroupFit("1", 0.4, 0.4, 30, 0.1, 0.2, 0.1, None, "fitted")], "2026-12")
    assert ap.load_weights(con, 1)["1"] == 0.4
    assert ap.load_weights(con, 2)["1"] == 0.25


def test_flag_off_writes_nothing(monkeypatch):
    monkeypatch.delenv("PYTHIA_ANCHORED_POOL", raising=False)
    q = {"question_id": "q", "hazard_code": "ACE", "metric": "FATALITIES", "iso3": "SDN",
         "window_start_date": "2026-12-01"}
    assert ap.anchored_for_question(None, question=q, member_by_label={"2026-12": [1.0]}, track=1) is None


def test_flag_on_other_hazards_write_nothing(monkeypatch):
    monkeypatch.setenv("PYTHIA_ANCHORED_POOL", "1")
    q = {"question_id": "q", "hazard_code": "FL", "metric": "PA", "iso3": "SDN",
         "window_start_date": "2026-12-01"}
    assert ap.anchored_for_question(None, question=q, member_by_label={"2026-12": [1.0]}, track=1) is None


def _weights(w):
    return {g: {"w": w, "source": "fitted", "status": "fitted", "as_of_month": "2026-12"}
            for g in ("1", "2", "3-6")}


def test_flag_on_mixes_by_label(monkeypatch):
    monkeypatch.setenv("PYTHIA_ANCHORED_POOL", "1")
    monkeypatch.setattr(ap, "reference_pool_by_horizon",
                        lambda con, iso3, w, k, pool="v1": {1: [1.0, 0.0], 3: [1.0, 0.0]})
    monkeypatch.setattr(ap, "load_weight_details", lambda con, t, pool="v1": _weights(0.5))
    q = {"question_id": "q", "hazard_code": "ACE", "metric": "FATALITIES", "iso3": "SDN",
         "window_start_date": "2026-12-01"}
    obj = ap.anchored_for_question(None, question=q, track=1,
                                   member_by_label={"2026-12": [0.0, 1.0], "2027-02": [0.0, 1.0]})
    assert obj["spds"]["2026-12"]["probs"] == pytest.approx([0.5, 0.5])
    assert obj["spds"]["2027-02"]["probs"] == pytest.approx([0.5, 0.5])
    assert obj["anchored"]["missing_horizons"] == []
    assert obj["anchored"]["weight_sources"] == {"1": "fitted", "2": "fitted", "3-6": "fitted"}


def test_a_question_missing_a_horizon_gets_no_row_and_falls_back(monkeypatch):
    # Since the anchored pool is published (Dec 2026) a question is written
    # whole or not at all; with no row the default chain answers.
    monkeypatch.setenv("PYTHIA_ANCHORED_POOL", "1")
    monkeypatch.setattr(ap, "reference_pool_by_horizon",
                        lambda con, iso3, w, k, pool="v1": {1: [1.0, 0.0], 2: [1.0, 0.0]})
    monkeypatch.setattr(ap, "load_weight_details", lambda con, t, pool="v1": _weights(0.5))
    q = {"question_id": "q", "hazard_code": "ACE", "metric": "FATALITIES", "iso3": "SDN",
         "window_start_date": "2026-12-01"}
    assert ap.anchored_for_question(None, question=q, track=1,
                                    member_by_label={"2026-12": [0.0, 1.0], "2027-02": [0.0, 1.0]}) is None


def test_new_names_are_never_members():
    for name in ("ensemble_anchored_v1", "track2_anchored_v1", "ensemble_anchored_v1_backfill",
                 "gemini-3.8-flash__lane_ace_v2a", "claude-opus-5-5__lane_ace_v2b"):
        assert fn.is_non_member(name), name
    assert not fn.is_non_member("gemini-3.8-flash")
    from pythia.tools.compute_calibration_pythia import AGGREGATE_MODEL_NAMES
    from pythia.tools.family_recalibration import _NEVER_MEMBERS, is_derived_name
    from pythia.tools.compute_deviation import DEVIATION_MODEL_NAMES

    assert {"ensemble_anchored_v1", "track2_anchored_v1"} <= set(AGGREGATE_MODEL_NAMES)
    assert {"ensemble_anchored_v1", "track2_anchored_v1"} <= set(_NEVER_MEMBERS)
    assert is_derived_name("gemini-3.8-flash__lane_ace_v2a")
    assert not ({"ensemble_anchored_v1", "track2_anchored_v1"} & set(DEVIATION_MODEL_NAMES))


def test_calibration_weights_skip_lanes_and_anchored():
    from pythia.tools.compute_calibration_pythia import Sample, _compute_weights_for_group

    def s(model, q, v):
        return Sample(question_key=q, hazard_code="ACE", metric="FATALITIES", model_name=model,
                      score_type="brier", value=v, observed_month="2026-08")

    samples = []
    for i in range(25):
        for m, v in (("m1", 0.5), ("m2", 0.4), ("m1__lane_ace_v2a", 0.1), ("ensemble_anchored_v1", 0.05)):
            samples.append(s(m, f"q{i}", v))
    rows, _ = _compute_weights_for_group("2026-11", samples, current_members=["m1", "m2"])
    names = {r["model_name"] for r in rows}
    assert "m1__lane_ace_v2a" not in names and "ensemble_anchored_v1" not in names


def test_conflict_change_context_has_no_line_below_the_pool_floor(tmp_path):
    from pythia.tools import base_rate_spd as brs

    con = duckdb.connect(str(tmp_path / "a.duckdb"))
    con.execute("CREATE TABLE acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities DOUBLE, "
                "updated_at TIMESTAMP, created_at TIMESTAMP)")
    import datetime as dt

    for i in range(20):
        y, m = 2024 + ((i + 10) // 12), (i + 10) % 12 + 1
        con.execute("INSERT INTO acled_monthly_fatalities VALUES ('AAA', ?, ?, ?, ?)",
                    [dt.date(y, m, 1), 10 + i, dt.datetime(2027, 1, 1), dt.datetime(2027, 1, 1)])
    ctx = brs.conflict_change_context(con, "AAA", "2026-06", known_at="2026-05-20")
    assert ctx["available"] is True
    assert len(ctx["values"]) == 12
    assert ctx["pooled_n"] < 30 and ctx["pooled_continuation_share"] is None


# --- pre-13 December follow-up: the ref_pool_v2 shadow and the backfill report ---


def test_v2_names_are_aggregates_never_members_and_not_deviation():
    from pythia.forecast_names import ANCHORED_V2_T1, ANCHORED_V2_T2, is_non_member
    from pythia.tools.compute_calibration_pythia import AGGREGATE_MODEL_NAMES

    for name in (ANCHORED_V2_T1, ANCHORED_V2_T2, ANCHORED_V2_T1 + "_backfill", ANCHORED_V2_T2 + "_backfill"):
        assert is_non_member(name)
        assert name in AGGREGATE_MODEL_NAMES
    assert ap.aggregate_name(1, "v2") == "ensemble_anchored_v2"
    assert ap.backfill_name(2, "v2") == "track2_anchored_v2_backfill"


def test_weights_are_kept_per_pool(tmp_path):
    import duckdb

    con = duckdb.connect(str(tmp_path / "w.duckdb"))
    fits = [ap.GroupFit(g, 0.6 if g == "1" else 0.4, 0.6, 30, 0.1, 0.1, 0.1, 0.1, "fitted")
            for g, _ in ap.HORIZON_GROUPS]
    ap.write_fits(con, 1, fits, "2026-12", pool="v2")
    assert ap.load_weights(con, 1, pool="v1") == {"1": 0.25, "2": 0.25, "3-6": 0.25}
    assert ap.load_weights(con, 1, pool="v2")["1"] == 0.6
    # A legacy v1 row with no pool_version is read as v1.
    con.execute(f"UPDATE {ap.TABLE} SET pool_version = NULL")
    assert ap.load_weights(con, 1, pool="v1")["1"] == 0.6


def test_weight_sources_name_default_inherited_fitted():
    fits = [ap.GroupFit("1", 0.25, 0.0, 5, None, None, None, None, "too_few:default"),
            ap.GroupFit("2", 0.25, 0.0, 5, None, None, None, None, "too_few:shorter_group"),
            ap.GroupFit("3-6", 0.25, 0.0, 5, None, None, None, None, "too_few:shorter_group")]
    assert set(ap._weight_sources(fits).values()) == {"default"}
    fits[0].status = "fitted"
    assert ap._weight_sources(fits) == {"1": "fitted", "2": "inherited", "3-6": "inherited"}


def test_weight_reading_says_members_add_nothing_at_zero():
    lines = ap._weight_reading({"v1": [{"group": "1", "w": 0.25, "w_best": 0.0, "n_questions": 16,
                                        "status": "too_few:default"}]})
    assert "add nothing" in lines[0]
