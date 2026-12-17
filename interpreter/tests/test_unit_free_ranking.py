# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Unit-free ranking and per-hazard highlights (Dec 2026).

The December 2026 report was five hunger entries: ranked by raw people, a
hunger movement in millions outranks every flood movement in thousands and
every conflict movement in deaths by construction. Dividing each by the size
that would call for action for its own kind of hazard puts them on one scale.
"""

from __future__ import annotations

import pytest

from interpreter import gating, selection


def _row(qid, hz, metric, *, gate=None, movement=None, threshold=None,
         eiv=None, thin=False, family=None, category=None):
    return {
        "question_id": qid,
        "iso3": qid[:3],
        "hazard_code": hz,
        "metric": metric,
        "score_family": family or ("binary" if metric == "EVENT_OCCURRENCE" else "spd"),
        "gate": gate,
        "material_movement": movement,
        "movement_threshold": threshold,
        "eiv_nominal": eiv,
        "baserate_thin": thin,
        "category": category,
    }


def _mixed_run():
    """A run mixing hunger, flood, storm and conflict, shaped on December."""
    return [
        # Hunger: the largest raw movement by far, 6.5x its action size.
        _row("SDN_h", "DR", "PHASE3PLUS_IN_NEED", gate=gating.GATE_WORSENING,
             movement=6_500_000.0, threshold=1_000_000.0, eiv=29_000_000.0),
        # Flood: a raw movement 1/9th the size, 14x its action size.
        _row("PER_f", "FL", "PA", gate=gating.GATE_WORSENING,
             movement=700_000.0, threshold=50_000.0, eiv=239_000.0),
        # Conflict: 850 deaths, 8.5x a hundred deaths.
        _row("IRN_c", "ACE", "FATALITIES", gate=gating.GATE_WORSENING,
             movement=850.0, threshold=100.0, eiv=560.0),
        # Storm: smaller than the others even as a multiple.
        _row("PHL_s", "TC", "PA", gate=gating.GATE_WORSENING,
             movement=60_000.0, threshold=50_000.0, eiv=80_000.0),
    ]


class TestMultiples:
    def test_movement_multiple_divides_by_the_threshold(self):
        row = _row("x", "FL", "PA", movement=100_000.0, threshold=50_000.0)
        assert gating.movement_multiple(row) == pytest.approx(2.0)

    def test_movement_multiple_for_a_binary_is_points_over_points(self):
        row = _row("x", "DR", "EVENT_OCCURRENCE", movement=0.45, threshold=0.25)
        assert gating.movement_multiple(row) == pytest.approx(1.8)

    def test_movement_multiple_is_none_when_anything_is_missing(self):
        assert gating.movement_multiple(_row("x", "FL", "PA", movement=None, threshold=1.0)) is None
        assert gating.movement_multiple(_row("x", "FL", "PA", movement=5.0, threshold=None)) is None
        assert gating.movement_multiple(_row("x", "FL", "PA", movement=5.0, threshold=0.0)) is None

    def test_burden_multiple_uses_the_level_threshold(self):
        row = _row("x", "DR", "PHASE3PLUS_IN_NEED", eiv=16_700_000.0, threshold=1_000_000.0)
        assert gating.level_threshold(row) == pytest.approx(1_000_000.0)
        assert gating.burden_multiple(row) == pytest.approx(16.7)

    def test_a_small_state_is_measured_against_its_own_share(self):
        # The level threshold is min(absolute, share x population), carried
        # on the row; a row that states it keeps it.
        row = _row("x", "TC", "PA", eiv=6_000.0, threshold=3_000.0)
        row["level_threshold"] = 3_000.0
        assert gating.burden_multiple(row) == pytest.approx(2.0)

    def test_burden_multiple_is_none_for_binaries_and_missing_eiv(self):
        assert gating.burden_multiple(
            _row("x", "DR", "EVENT_OCCURRENCE", eiv=None, threshold=0.25)) is None
        assert gating.burden_multiple(_row("x", "FL", "PA", eiv=None, threshold=50_000.0)) is None

    def test_gate_rows_stamps_the_multiples_and_changes_no_gate(self):
        rows = [
            {**_row("a", "FL", "PA", threshold=50_000.0, eiv=100_000.0),
             "delta_p50": 120_000.0, "delta_p90": 90_000.0,
             "js_vs_baserate": 0.5, "exceedances": [0.9]},
            {**_row("b", "DR", "EVENT_OCCURRENCE", threshold=0.25),
             "delta_p50": 0.3, "delta_p90": None,
             "js_vs_baserate": 0.1, "exceedances": [0.4]},
        ]
        gating.gate_rows(rows, unusual_percentile=0.5, min_probability=0.25,
                         thin_min_obs=12)
        assert rows[0]["level_threshold"] == pytest.approx(50_000.0)
        assert rows[0]["movement_multiple"] == pytest.approx(2.4)
        assert rows[0]["burden_multiple"] == pytest.approx(2.0)
        assert rows[1]["level_threshold"] is None
        assert rows[1]["movement_multiple"] == pytest.approx(1.2)
        assert rows[1]["burden_multiple"] is None


class TestMainList:
    def test_a_flood_with_a_larger_multiple_outranks_a_larger_raw_hunger_movement(self):
        picked = selection.select_worsening(_mixed_run(), max_entries=6)
        assert [r["question_id"] for r in picked] == ["PER_f", "IRN_c", "SDN_h", "PHL_s"]

    def test_raw_mode_reproduces_the_old_order(self):
        rows = _mixed_run()
        old = sorted(
            [r for r in rows if r["gate"] == gating.GATE_WORSENING],
            key=lambda r: (1 if r.get("baserate_thin") else 0,
                           -float(r["material_movement"]), r["question_id"]),
        )
        picked = selection.select_worsening(rows, max_entries=6, rank_mode="raw")
        assert [r["question_id"] for r in picked] == [r["question_id"] for r in old]
        assert picked[0]["question_id"] == "SDN_h"

    def test_raw_mode_reproduces_the_old_heavy_burden_order(self):
        rows = [
            _row("AFG_h", "DR", "PHASE3PLUS_IN_NEED", gate=gating.GATE_MAJOR,
                 eiv=16_700_000.0, threshold=1_000_000.0),
            _row("YEM_c", "ACE", "FATALITIES", gate=gating.GATE_MAJOR,
                 eiv=1_240.0, threshold=100.0),
            _row("UGA_d", "DR", "EVENT_OCCURRENCE", gate=gating.GATE_MAJOR,
                 threshold=0.25),
        ]
        raw = selection.select_stable_major(
            rows, exclude_question_ids=set(), max_entries=6, rank_mode="raw")
        assert [r["question_id"] for r in raw] == ["AFG_h", "YEM_c", "UGA_d"]
        new = selection.select_stable_major(
            rows, exclude_question_ids=set(), max_entries=6)
        # 16.7x against 12.4x; the binary sorts after the ranked rows.
        assert [r["question_id"] for r in new] == ["AFG_h", "YEM_c", "UGA_d"]
        rows[1]["eiv_nominal"] = 2_000.0  # 20x
        new = selection.select_stable_major(
            rows, exclude_question_ids=set(), max_entries=6)
        assert [r["question_id"] for r in new] == ["YEM_c", "AFG_h", "UGA_d"]

    def test_thin_anchors_are_still_demoted(self):
        rows = _mixed_run()
        rows[1]["baserate_thin"] = True  # the flood
        picked = selection.select_worsening(rows, max_entries=6)
        assert picked[-1]["question_id"] == "PER_f"

    def test_binaries_rank_by_their_own_multiple(self):
        rows = [
            _row("PHL_d", "DR", "EVENT_OCCURRENCE", gate=gating.GATE_WORSENING,
                 movement=0.45, threshold=0.25),  # 1.8x
            _row("IDN_f", "FL", "PA", gate=gating.GATE_WORSENING,
                 movement=450_000.0, threshold=50_000.0),  # 9x
        ]
        picked = selection.select_worsening(rows, max_entries=6)
        assert [r["question_id"] for r in picked] == ["IDN_f", "PHL_d"]

    def test_membership_and_the_budget_do_not_change(self):
        rows = _mixed_run() + [
            _row("AFG_h", "DR", "PHASE3PLUS_IN_NEED", gate=gating.GATE_MAJOR,
                 eiv=16_700_000.0, threshold=1_000_000.0),
        ]
        raw = [dict(r) for r in rows]
        selection.assign_categories(rows, max_entries=3)
        selection.assign_categories(raw, max_entries=3, rank_mode="raw")
        for cat in (selection.CATEGORY_WORSENING, selection.CATEGORY_STABLE_MAJOR):
            assert sum(1 for r in rows if r.get("category") == cat) == sum(
                1 for r in raw if r.get("category") == cat)

    def test_headings_state_the_ordering_in_force(self):
        assert "action size" in selection.category_ordering(selection.CATEGORY_WORSENING)
        assert "action size" in selection.category_ordering(selection.CATEGORY_STABLE_MAJOR)
        assert "people affected" in selection.category_ordering(
            selection.CATEGORY_STABLE_MAJOR, "raw")


class TestHazardHighlights:
    def _slots(self, out):
        return {e["slot"]: e for e in out}

    def test_a_hunger_heavy_run_still_yields_every_other_hazard(self):
        rows = [
            _row(f"H{i:02d}_h", "DR", "PHASE3PLUS_IN_NEED", gate=gating.GATE_WORSENING,
                 movement=(10 - i) * 1_000_000.0, threshold=1_000_000.0,
                 category="worsening")
            for i in range(5)
        ] + [
            _row("IRN_c", "ACE", "FATALITIES", gate=gating.GATE_WORSENING,
                 movement=850.0, threshold=100.0),
            _row("PER_f", "FL", "PA", gate=gating.GATE_WORSENING,
                 movement=700_000.0, threshold=50_000.0),
            _row("PHL_s", "TC", "PA", gate=gating.GATE_WATCHLIST,
                 movement=-1_000.0, threshold=50_000.0),
        ]
        out = selection.select_hazard_highlights(rows)
        assert [e["slot"] for e in out] == ["hunger", "conflict", "flood", "storm"]
        s = self._slots(out)
        assert s["hunger"]["question_id"] == "H00_h"
        assert s["hunger"]["in_main_list"] is True
        assert s["conflict"]["question_id"] == "IRN_c"
        assert s["conflict"]["score"] == pytest.approx(8.5)
        assert s["conflict"]["in_main_list"] is False
        assert s["flood"]["question_id"] == "PER_f"
        assert s["storm"]["question_id"] == "PHL_s"
        assert s["storm"]["gate"] == gating.GATE_WATCHLIST

    def test_tier_beats_score(self):
        rows = [
            _row("YEM_c", "ACE", "FATALITIES", gate=gating.GATE_MAJOR,
                 eiv=5_000.0, threshold=100.0),  # 50x burden
            _row("IRN_c", "ACE", "FATALITIES", gate=gating.GATE_WORSENING,
                 movement=150.0, threshold=100.0),  # 1.5x movement
        ]
        s = self._slots(selection.select_hazard_highlights(rows))
        assert s["conflict"]["question_id"] == "IRN_c"
        assert s["conflict"]["score_kind"] == "movement_multiple"

    def test_heavy_burden_reads_the_burden_multiple(self):
        rows = [
            _row("YEM_c", "ACE", "FATALITIES", gate=gating.GATE_MAJOR,
                 eiv=1_240.0, threshold=100.0, movement=570.0),
            _row("SDN_c", "ACE", "FATALITIES", gate=gating.GATE_MAJOR,
                 eiv=1_660.0, threshold=100.0, movement=521.0),
        ]
        s = self._slots(selection.select_hazard_highlights(rows))
        assert s["conflict"]["question_id"] == "SDN_c"
        assert s["conflict"]["score"] == pytest.approx(16.6)
        assert s["conflict"]["score_kind"] == "burden_multiple"

    def test_conflict_falls_back_to_displacement(self):
        rows = [
            _row("MOZ_c", "ACE", "FATALITIES", movement=91.0, threshold=100.0),
            _row("UKR_p", "ACE", "PA", gate=gating.GATE_WORSENING,
                 movement=139_000.0, threshold=50_000.0),
        ]
        s = self._slots(selection.select_hazard_highlights(rows))
        assert s["conflict"]["question_id"] == "UKR_p"

    def test_flood_falls_back_to_the_alert_question(self):
        rows = [
            _row("ECU_f", "FL", "PA", movement=10.0, threshold=50_000.0),
            _row("COG_a", "FL", "EVENT_OCCURRENCE", gate=gating.GATE_WATCHLIST,
                 movement=-0.4, threshold=0.25),
        ]
        s = self._slots(selection.select_hazard_highlights(rows))
        assert s["flood"]["question_id"] == "COG_a"

    def test_an_ungated_slot_shows_the_row_furthest_above_its_usual_level(self):
        rows = [
            _row("MOZ_c", "ACE", "FATALITIES", movement=91.0, threshold=100.0),
            _row("KEN_c", "ACE", "FATALITIES", movement=63.0, threshold=100.0),
        ]
        s = self._slots(selection.select_hazard_highlights(rows))
        assert s["conflict"]["status"] == "none"
        assert s["conflict"]["question_id"] == "MOZ_c"
        assert s["conflict"]["gate"] is None

    def test_an_empty_slot_says_so(self):
        s = self._slots(selection.select_hazard_highlights([]))
        assert s["storm"]["status"] == "no_forecast"
        assert s["storm"]["question_id"] is None
        assert "drought" not in s

    def test_drought_appears_only_with_other_dr_rows(self):
        rows = [
            _row("SDN_h", "DR", "PHASE3PLUS_IN_NEED", gate=gating.GATE_MAJOR,
                 eiv=29_000_000.0, threshold=1_000_000.0),
        ]
        assert "drought" not in self._slots(selection.select_hazard_highlights(rows))
        rows.append(_row("PHL_d", "DR", "EVENT_OCCURRENCE", gate=gating.GATE_WORSENING,
                         movement=0.45, threshold=0.25))
        s = self._slots(selection.select_hazard_highlights(rows))
        assert s["drought"]["question_id"] == "PHL_d"
        assert s["hunger"]["question_id"] == "SDN_h"

    def test_thin_anchors_are_demoted_within_a_tier(self):
        rows = [
            _row("A_f", "FL", "PA", gate=gating.GATE_WORSENING, movement=900_000.0,
                 threshold=50_000.0, thin=True),
            _row("B_f", "FL", "PA", gate=gating.GATE_WORSENING, movement=60_000.0,
                 threshold=50_000.0),
        ]
        s = self._slots(selection.select_hazard_highlights(rows))
        assert s["flood"]["question_id"] == "B_f"
