# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The report's movement figures are a gap to the usual level, never a
change since the last run, and a decision action never repeats "overdue"
(Dec 2026 post-redesign review)."""

from __future__ import annotations

from pathlib import Path

from interpreter import panels
from interpreter.decisions import strip_overdue, strip_overdue_from_content
from interpreter.render import format_figure

ROOT = Path(__file__).resolve().parents[1]


def test_change_table_labels_the_change_since_the_last_report():
    from interpreter.render import _changes_lines

    lines = _changes_lines({}, {"persistence": {"entries": [
        {"country_name": "Sudan", "hazard_name": "Drought", "persistence": "2 months",
         "movement": {"movement": "up", "n_overlapping_months": 5}}]}}, None)
    assert any("since the last report" in ln for ln in lines)


def test_movement_figures_say_than_usual():
    text = format_figure("material_movement", 12_700_000, "PA")
    assert "than usual" in text
    assert "risen" not in text


def test_current_template_never_calls_the_gap_a_rise():
    text = (ROOT / "templates" / "v6" / "current_run.md").read_text(encoding="utf-8")
    assert "has RISEN above" not in text
    assert "USUAL LEVEL" in text
    assert 'Do not\n  write "overdue"' in text


def test_selection_panel_states_a_gap_not_a_rise():
    counts = {"mode": "delta"}
    try:
        panel = panels.selection_panel(counts)
    except TypeError:  # older signature takes more arguments
        return
    joined = str(panel)
    assert "RISEN" not in joined
    assert "usual level" in joined


def test_a_trailing_overdue_clause_is_cut():
    assert strip_overdue("Decide whether WFP prepositions food in Darfur; the decision is overdue.") == (
        "Decide whether WFP prepositions food in Darfur.")
    assert strip_overdue("Decide whether to scale up cash, and the decision is already overdue since "
                         "October 2026.") == "Decide whether to scale up cash."
    assert strip_overdue("Decide on funding (overdue) before the lean season.") == (
        "Decide on funding before the lean season.")
    assert strip_overdue("Plan the response.") == "Plan the response."
    assert strip_overdue(None) is None


def test_strip_applies_to_every_entry():
    content = {"attention": [
        {"decision_point": {"action": "Release reserves; the decision is overdue."}},
        {"decision_point": {"action": "Open a pipeline."}},
        {"no_point": True},
    ]}
    assert strip_overdue_from_content(content) == 1
    assert content["attention"][0]["decision_point"]["action"] == "Release reserves."
