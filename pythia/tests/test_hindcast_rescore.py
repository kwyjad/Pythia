# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Hindcast rescore (Dec 2026, pre-13 December follow-up): the leak verdict,
the leave-one-month-out anchored lane, the row import and the merge."""

from __future__ import annotations

import csv
import json

import duckdb
import pytest

from pythia.tools import hindcast_rescore as hr


def _cell(n, mean, lo, hi):
    return {"n": n, "n_questions": n, "mean": mean, "lo90": lo, "hi90": hi}


def test_small_cells_are_never_called():
    classes = {"stayed": _cell(30, -0.02, -0.03, -0.01), "moved_any": _cell(9, -0.05, -0.08, -0.02)}
    v, why = hr.leak_verdict(classes, {}, {"control": 0.5, "live": 0.2, "anchor": 0.1})
    assert v == hr.VERDICT_SMALL
    assert "n=9" in why


def test_gain_concentrated_in_moved_months_with_unsupported_mass_reads_leakage():
    classes = {"stayed": _cell(40, -0.001, -0.004, 0.002), "moved_any": _cell(20, -0.04, -0.06, -0.02)}
    contrasts = {"moved_minus_stayed": {"mean": -0.039, "lo90": -0.06, "hi90": -0.02}}
    v, _ = hr.leak_verdict(classes, {}, {"control": 0.6, "live": 0.2, "anchor": 0.15}, contrasts)
    assert v == hr.VERDICT_LEAK


def test_a_gain_that_fades_away_from_the_cutoff_is_not_blocked_but_growing_far_is():
    classes = {"stayed": _cell(40, -0.001, -0.004, 0.002), "moved_any": _cell(20, -0.04, -0.06, -0.02)}
    base = {"moved_minus_stayed": {"mean": -0.039, "lo90": -0.06, "hi90": -0.02}}
    p = {"control": 0.6, "live": 0.2, "anchor": 0.15}
    grows_far = dict(base, near_minus_far={"mean": 0.02, "lo90": 0.01, "hi90": 0.03, "near": "n", "far": "f"})
    assert hr.leak_verdict(classes, {}, p, grows_far)[0] == hr.VERDICT_UNCLEAR


def test_gain_where_the_anchor_was_right_reads_model_gain():
    classes = {"stayed": _cell(140, -0.015, -0.02, -0.01), "moved_any": _cell(70, -0.016, -0.027, -0.005)}
    contrasts = {"moved_minus_stayed": {"mean": -0.001, "lo90": -0.014, "hi90": 0.012}}
    v, _ = hr.leak_verdict(classes, {}, {"control": 0.37, "live": 0.30, "anchor": 0.22}, contrasts)
    assert v == hr.VERDICT_GAIN


def test_move_class_and_distance_band():
    assert hr._move_class(3, 3) == "stayed"
    assert hr._move_class(3, 4) == "moved_one"
    assert hr._move_class(3, 1) == "moved_two_plus"
    assert hr._move_class(None, 1) is None
    assert hr._distance_band("2026-06", "2026-08") == "near (2-3)"
    assert hr._distance_band("2026-06", "2026-11") == "mid (4-5)"
    assert hr._distance_band("2026-06", "2027-01") == "far (6+)"


def test_diff_of_cells_resamples_questions():
    recs = [{"qid": f"q{i}", "cls": "stayed" if i % 2 else "moved_one", "diff": -0.01 if i % 2 else -0.03}
            for i in range(40)]
    d = hr.diff_of_cells(recs, lambda r: r["cls"] != "stayed", lambda r: r["cls"] == "stayed")
    assert d["mean"] == pytest.approx(-0.02)
    assert d["n_a"] == 20 and d["n_b"] == 20


def test_anchored_lane_never_uses_the_month_it_scores():
    # Month A: the lane is right and the pool wrong; month B: the reverse. Fitting
    # on the other month must pick the WRONG weight for each, which a fit that
    # saw the test month would not.
    lane_right = {"h": 1, "target_ym": "2026-08", "j": 0, "p": [1.0, 0.0], "ref_pool": [0.0, 1.0]}
    pool_right = {"h": 1, "target_ym": "2026-09", "j": 0, "p": [0.0, 1.0], "ref_pool": [1.0, 0.0]}
    out, ws = hr.anchored_loo([lane_right, pool_right], "ref_pool")
    assert ws["1"] == [0.0, 1.0]
    assert out[0] == pytest.approx(1.0) and out[1] == pytest.approx(1.0)


def test_import_rows_replaces_the_run(tmp_path):
    path = tmp_path / "rows.csv"
    cols = ["hindcast_run_id", "question_id", "horizon_m", "model_id", "variant", "probs_json",
            "source_call_id", "source_run_id", "source_model_id", "forecast_date", "cutoff_used",
            "eligible", "cost_usd", "no_update", "anchor_modal", "applied_json", "created_at", "is_test"]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerow(["hc_1", "Q", 1, "m", "control", json.dumps([0.5, 0.5]), "c", "r", "sm", "2026-07-15",
                    "2026-06", "True", "0.0", "", "", "{}", "", "False"])
    con = duckdb.connect(str(tmp_path / "db.duckdb"))
    assert hr.import_rows(con, path) == 1
    assert hr.import_rows(con, path) == 1
    assert con.execute("SELECT COUNT(*) FROM hindcast_forecasts").fetchone()[0] == 1


def test_merge_adds_control_rows_and_replaces_the_flag():
    summary = [{"variant": "ace_v2b", "model": "m", "track": 1, "leak_flag": "possibly leaked: old text"}]
    groups = {("ace_v2b", "m", 1): {"rps_variant": 0.04, "minus_ref_pool": -0.001},
              ("control", "m", 1): {"rps_variant": 0.05}}
    leaks = {("m", 1): {"verdict": hr.VERDICT_GAIN, "why": "numbers"}}
    rows = hr.merge_into_summary(summary, groups, leaks)
    assert {r["variant"] for r in rows} == {"ace_v2b", "control"}
    v2b = [r for r in rows if r["variant"] == "ace_v2b"][0]
    assert v2b["leak_verdict"] == hr.VERDICT_GAIN
    assert v2b["leak_flag"].startswith(hr.VERDICT_GAIN)
    assert "possibly leaked" not in v2b["leak_flag"]


def test_summary_columns_carry_the_rescore_columns():
    from pythia.tools.hindcast import SUMMARY_COLUMNS

    for c in ("rps_ref_pool", "minus_ref_pool_v2", "anchored_v1_minus_ref_pool", "vs_control_breaks",
              "leak_verdict"):
        assert c in SUMMARY_COLUMNS
    for c in ("vs_ref_pool_v2_breaks", "vs_ref_pool_v2_breaks_lo90", "vs_ref_pool_v2_stays_n",
              "anchored_v2_vs_ref_pool_v2_breaks", "anchored_v2_vs_ref_pool_v2_stays"):
        assert c in SUMMARY_COLUMNS


class _FakeRefs:
    """Level bucket 0 everywhere: an outcome in bucket 0 is a stay, in bucket
    3 a break. ref_pool puts its mass on the outcome; ref_pool_v2 too."""

    def pools(self, iso3, window, fdate):
        return {"ref_pool": {1: [0.25, 0.25, 0.25, 0.25]}, "ref_pool_v2": {1: [0.25, 0.25, 0.25, 0.25]}}

    def level_bucket(self, iso3, window, fdate):
        return 0

    def live(self, *a):
        return None


def test_breaks_are_measured_against_ref_pool_v2_too():
    from datetime import date

    cells = {}
    for i in range(24):
        j = 3 if i % 2 else 0  # half breaks, half stays
        # The lane puts everything on bucket 0: right on stays, badly wrong on breaks.
        cells[(f"q{i}", 1, "m", "r", 1, "sm")] = {
            "qid": f"q{i}", "h": 1, "model": "m", "run": "r", "track": 1, "src_model": "sm", "j": j,
            "fdate": date(2026, 7, 15), "cutoff": "2026-06", "iso3": "AAA", "window": f"2026-{(i % 4) + 8:02d}",
            "p": {"control": [0.25, 0.25, 0.25, 0.25], "ace_v2b": [1.0, 0.0, 0.0, 0.0]}}
    out = hr.rescore_groups(None, cells, refs=_FakeRefs())
    g = out[("ace_v2b", "m", 1)]
    assert g["vs_ref_pool_v2_breaks_n"] == 12 and g["vs_ref_pool_v2_stays_n"] == 12
    assert g["vs_ref_pool_v2_breaks"] > 0 and g["vs_ref_pool_v2_breaks_lo90"] > 0
    assert g["vs_ref_pool_v2_stays"] < 0
    assert g["anchored_v2_vs_ref_pool_v2_breaks_n"] == 12
    md = hr.render_md([{"variant": "ace_v2b", "model": "m", "track": 1, **g}], {})
    assert "lane - ref pool v2, breaks" in md
