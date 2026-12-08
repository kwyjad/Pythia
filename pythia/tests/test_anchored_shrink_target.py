# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""Track 1 conflict: the anchored weight may reach zero (prompt 11 Part B, Dec 2026)."""

from __future__ import annotations

import pytest

from interpreter import packs
from pythia.config import load as load_config
from pythia.tools import anchored_pool as ap


def _samples(n_q, member, ref, outcome, h=1, month="2026-08"):
    return [ap.Sample(question_id=f"q{i}{month}", run_id="r", horizon=h, member=list(member),
                      ref=list(ref), outcome=outcome, target_ym=month, forecast_date=None)
            for i in range(n_q)]


def test_config_and_constant_agree():
    cfg = load_config()["forecaster"]["anchored_pool"]["shrink_target"]
    assert float(cfg["track1"]) == ap.SHRINK_TARGET_BY_TRACK[1] == 0.0
    assert float(cfg["track2"]) == ap.SHRINK_TARGET_BY_TRACK[2] == 0.25
    assert ap.shrink_target(1) == 0.0 and ap.shrink_target(2) == 0.25


def test_a_zero_target_lets_the_weight_reach_zero():
    s = _samples(40, [0, 0, 1], [1, 0, 0], 0)
    old = {f.group: f for f in ap.fit_groups(s, 0.25)}["1"]
    new = {f.group: f for f in ap.fit_groups(s, 0.0)}["1"]
    assert old.w == pytest.approx(0.1)  # the pre-change behaviour
    assert new.w == 0.0 and new.w_best == 0.0
    # A first group with too few questions takes the target.
    few = {f.group: f for f in ap.fit_groups(_samples(5, [1, 0, 0], [0, 0, 1], 0), 0.0)}
    assert few["1"].w == 0.0


def test_at_zero_the_anchored_aggregate_is_the_reference_pool():
    ref = {1: [0.6, 0.3, 0.1], 2: [0.5, 0.4, 0.1]}
    mixed, missing = ap.anchored_vectors({1: [0, 0, 1], 2: [0, 1, 0]}, ref, {"1": 0.0, "2": 0.0, "3-6": 0.0})
    assert not missing
    assert mixed[1] == pytest.approx(ref[1]) and mixed[2] == pytest.approx(ref[2])


def test_the_target_comparison_reads_leave_one_month_out_and_breaks():
    # Members wrong, reference right: target 0 is better everywhere.
    s = (_samples(25, [0, 0, 1], [1, 0, 0], 0, month="2026-08")
         + _samples(25, [0, 0, 1], [1, 0, 0], 0, month="2026-09"))
    for i, x in enumerate(s):
        x.extra = {"class": "break" if i % 2 else "stay"}
    rep = ap.target_comparison(None, new_targets={1: 0.0, 2: 0.25}, samples_by_track={1: s, 2: s})
    t1 = rep["tracks"]["1"]
    assert t1["loo_rps_new"]["all"] < t1["loo_rps_old"]["all"]
    assert t1["new_minus_old"]["break"]["n_pairs"] == 25
    assert t1["adopt_new_target"] is True
    assert rep["tracks"]["2"]["adopt_new_target"] is None  # unchanged target
    assert "Shrinkage target" in ap.render_target_comparison(rep)


def test_the_interpreter_says_no_weight_at_zero_and_keeps_its_wording_above():
    assert "given no weight" in packs.blend_note({"anchored_member_weight": 0.0})
    assert "(5 per cent)" in packs.blend_note({"anchored_member_weight": 0.05})
    assert "blends" in packs.blend_note({"anchored_member_weight": 0.4})
    # The published figure still carries the aggregate's name at zero.
    assert ap.aggregate_name(1, "v2") == "ensemble_anchored_v2"
