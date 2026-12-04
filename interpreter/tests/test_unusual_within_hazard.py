# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The "unusual" cut and the watchlist cap are per hazard (Dec 2026).

A run-wide percentile coupled hazards: changing the published conflict figures
on 4 December 2026 moved the cut from 0.1045 to 0.0871 and four flood tags with
it, although no flood forecast had changed. These tests change every conflict
forecast in a run and require every other hazard's tags, gates and watchlist
lines to stay as they were.
"""

from __future__ import annotations

import copy
import random

from interpreter import gating
from interpreter.packs import _watchlist

PCT = 0.80
MINPROB = 0.25


def _row(qid, hz, metric, js, movement, threshold, exceed):
    return {
        "question_id": qid, "iso3": qid[:3], "hazard_code": hz, "metric": metric,
        "js_vs_baserate": js, "exceedances": exceed,
        "excess_nominal": movement, "baserate_n_obs": 36,
        "delta_p50": movement, "delta_p90": movement * 1.5,
        "movement_threshold": threshold,
    }


def _run(seed: int = 7):
    rnd = random.Random(seed)
    rows = []
    layout = (("ACE", "FATALITIES", 39, 100.0), ("ACE", "PA", 9, 50_000.0),
              ("FL", "PA", 18, 50_000.0), ("FL", "EVENT_OCCURRENCE", 18, 0.25),
              ("DR", "PHASE3PLUS_IN_NEED", 20, 1_000_000.0),
              ("DR", "EVENT_OCCURRENCE", 35, 0.25),
              ("TC", "PA", 5, 50_000.0), ("TC", "EVENT_OCCURRENCE", 2, 0.25))
    for hz, metric, n, thr in layout:
        for i in range(n):
            rows.append(_row(
                f"C{i:02d}_{hz}_{metric}", hz, metric,
                js=rnd.uniform(0.0, 0.4),
                movement=rnd.uniform(-0.5, 2.0) * thr,
                threshold=thr,
                exceed=[rnd.uniform(0.0, 0.6) for _ in range(6)],
            ))
    return rows


def _gate(rows):
    rows = copy.deepcopy(rows)
    counts = gating.gate_rows(rows, unusual_percentile=PCT, min_probability=MINPROB,
                              thin_min_obs=12)
    return rows, counts


def _non_ace(rows):
    keep = ("passed_unusual", "passed_material", "passed_worsening", "gate", "unusual_cut")
    return {r["question_id"]: tuple(r.get(k) for k in keep)
            for r in rows if r["hazard_code"] != "ACE"}


def _shift_ace(rows, factor, seed=11):
    rnd = random.Random(seed)
    out = copy.deepcopy(rows)
    for r in out:
        if r["hazard_code"] == "ACE":
            r["js_vs_baserate"] = r["js_vs_baserate"] * factor + rnd.uniform(0, 0.2)
            r["delta_p50"] = r["delta_p50"] * -factor
            r["delta_p90"] = r["delta_p90"] * factor
            r["excess_nominal"] = r["delta_p50"]
            r["exceedances"] = [min(1.0, e * factor) for e in r["exceedances"]]
    return out


def test_changing_every_conflict_forecast_moves_no_other_hazards_tags():
    base = _run()
    before, _ = _gate(base)
    for factor in (0.1, 0.5, 3.0, 10.0):
        after, _ = _gate(_shift_ace(base, factor))
        assert _non_ace(after) == _non_ace(before)


def test_changing_every_conflict_forecast_moves_no_other_hazards_watchlist_line():
    base = _run()
    before, _ = _gate(base)
    lines_before = [w for w in _watchlist(before, 4) if w["hazard"] not in ("ACE",)]
    for factor in (0.1, 3.0, 10.0):
        after, _ = _gate(_shift_ace(base, factor))
        lines_after = [w for w in _watchlist(after, 4) if w["hazard"] not in ("ACE",)]
        assert lines_after == lines_before


def test_a_run_wide_cut_would_have_coupled_the_hazards():
    # The old behaviour, reproduced: one percentile over every row. Pinned so
    # the property above is not true merely because the fixture is inert.
    base = _run()
    def run_wide(rows):
        cut = gating.percentile([r["js_vs_baserate"] for r in rows], PCT)
        return {r["question_id"]: r["js_vs_baserate"] >= cut
                for r in rows if r["hazard_code"] != "ACE"}
    assert run_wide(base) != run_wide(_shift_ace(base, 10.0))


def test_each_group_has_its_own_cut_and_basis():
    rows, counts = _gate(_run())
    cuts = counts["unusual_cuts"]
    assert cuts["FL/PA"]["basis"] == "hazard_metric" and cuts["FL/PA"]["n"] == 18
    # Two TC event questions: measured against the hazard's seven.
    assert cuts["TC/EVENT_OCCURRENCE"]["basis"] == "hazard"
    assert cuts["TC/EVENT_OCCURRENCE"]["n"] == 7
    for r in rows:
        key = f"{r['hazard_code']}/{r['metric']}"
        assert r["unusual_cut"] == cuts[key]["cut"]


def test_a_lone_hazard_forecast_is_measured_against_itself_only():
    # One TC forecast and a run of conflict forecasts: the TC cut is set by
    # the TC forecast alone, so no conflict value can move it.
    rows = [_row("A_TC", "TC", "PA", 0.05, 0.0, 50_000.0, [0.0] * 6)]
    rows += [_row(f"C{i}_ACE", "ACE", "FATALITIES", 0.5 + i / 10, 0.0, 100.0, [0.0] * 6)
             for i in range(10)]
    counts = gating.gate_rows(rows, unusual_percentile=PCT, min_probability=MINPROB,
                              thin_min_obs=12)
    assert counts["unusual_cuts"]["TC/PA"] == {"cut": 0.05, "basis": "hazard", "n": 1}
    assert rows[0]["passed_unusual"] is True


def test_the_watchlist_is_capped_per_hazard():
    rows = []
    for hz in ("ACE", "FL"):
        for i in range(8):
            r = _row(f"Q{i}_{hz}", hz, "PA", 0.5, float(i), 50_000.0, [0.0] * 6)
            r["gate"] = gating.GATE_WATCHLIST
            r["material_movement"] = float(i)
            rows.append(r)
    lines = _watchlist(rows, 3)
    assert [w["hazard"] for w in lines] == ["ACE"] * 3 + ["FL"] * 3
