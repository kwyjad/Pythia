# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Breaks and stays (Dec 2026): the split never calls fewer than ten pairs."""

from __future__ import annotations

from pythia.tools import conflict_breaks as cb


def _ci(by_q):
    vals = [v for vs in by_q.values() for v in vs]
    m = sum(vals) / len(vals)
    return m, m - 0.01, m + 0.01


def test_classify():
    assert cb.classify(2, 2) == cb.STAY
    assert cb.classify(2, 3) == cb.BREAK
    assert cb.classify(None, 3) is None


def test_split_counts_and_never_calls_under_ten():
    tagged = {f"q{i}": [(-0.05, cb.BREAK if i < 5 else cb.STAY)] for i in range(30)}
    out = cb.split_paired(tagged, ci=_ci)
    assert out["all"]["n_pairs"] == 30 and out[cb.BREAK]["n_pairs"] == 5 and out[cb.STAY]["n_pairs"] == 25
    assert out[cb.BREAK]["verdict"] == "too few"
    assert out[cb.STAY]["verdict"] == "first better"
    assert "too few to call" in cb.format_split(out[cb.BREAK])


def test_opposite_directions_needs_both_called():
    split = {"all": {"verdict": "first better"}, cb.BREAK: {"verdict": "first worse"}}
    assert cb.opposite_directions(split)
    split[cb.BREAK]["verdict"] = "too few"
    assert not cb.opposite_directions(split)


def test_flatten_names_columns():
    out = cb.split_paired({"q": [(0.1, cb.BREAK)]}, ci=_ci)
    row = cb.flatten("vs_x", out)
    assert row["vs_x_breaks_n"] == 1 and row["vs_x_stays_n"] == 0
