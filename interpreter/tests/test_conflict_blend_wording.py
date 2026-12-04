# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""What the report says about a blended conflict-death figure (Dec 2026, Part C).

Since the 13 December 2026 run the published ACE/FATALITIES figure is the
anchored pool: the reference pool blended with the members by a fitted weight.
Under 0.15 the entry says the figure follows the historical pattern and labels
what the models reacted to as their argument; at 0.15 or more it gives the
share in words. Every report with such an entry explains the method once.
"""

from __future__ import annotations

from interpreter import packs, render

QID_LOW = "SDN_ACE_FATALITIES_2027-01"
QID_HIGH = "MLI_ACE_FATALITIES_2027-01"


def _content(qid: str, iso3: str) -> dict:
    return {
        "kind": "current",
        "headline": "A headline.",
        "attention": [{
            "rank": 1, "iso3": iso3, "hazard_code": "ACE", "metric": "FATALITIES",
            "category": "worsening", "hazard_family": "conflict",
            "question_ids": [qid],
            "why_it_stands_out": "Deaths rose in the last three months.",
            "what_the_model_was_reacting_to": "reports of a new offensive",
        }],
    }


def _extras(rows: list[dict]) -> dict:
    return {
        "blend_notes": {r["question_id"]: n for r in rows for n in [packs.blend_note(r)] if n},
        "blend_low": sorted(r["question_id"] for r in rows
                            if packs.blend_weight(r) is not None
                            and packs.blend_weight(r) < packs.BLEND_LOW_WEIGHT),
    }


def _md(qid, iso3, weight):
    resolver = render.FigureResolver({}, {}, spd_by_question={})
    rows = [{"question_id": qid, "anchored_member_weight": weight}]
    return render.render_markdown(_content(qid, iso3), resolver, extras=_extras(rows))


def test_below_the_cut_the_figure_follows_the_pattern_and_the_models_argued():
    md = _md(QID_LOW, "SDN", 0.05)
    assert "follows the historical pattern" in md
    assert "little weight (5 per cent)" in md
    assert "no movement in the figure comes from what the models argued" in md
    assert "What the models argued (given little weight in the published figure):" in md
    assert "What the system was reacting to:" not in md
    assert "How the conflict-death figures are made" in md


def test_at_or_above_the_cut_the_figure_is_a_blend_with_the_share_in_words():
    md = _md(QID_HIGH, "MLI", 0.5)
    assert "blends the historical pattern" in md
    assert "about half of it (50 per cent)" in md
    assert "What the system was reacting to:" in md
    assert "given little weight" not in md
    assert "How the conflict-death figures are made" in md
    assert packs.blend_note({"anchored_member_weight": 0.15}).startswith("The published figure blends")
    assert "little weight" in packs.blend_note({"anchored_member_weight": 0.149})


def test_no_weight_no_note_and_no_method_section():
    assert packs.blend_note({"anchored_member_weight": None}) is None
    assert packs.blend_note({"anchored_member_weight": ""}) is None
    resolver = render.FigureResolver({}, {}, spd_by_question={})
    md = render.render_markdown(_content(QID_LOW, "SDN"), resolver, extras={})
    assert "How this figure is made" not in md
    assert "How the conflict-death figures are made" not in md
    assert "What the system was reacting to:" in md


def test_share_words():
    assert packs.share_words(0.2) == "about a fifth"
    assert packs.share_words(0.25) == "about a quarter"
    assert packs.share_words(0.3) == "about a third"
    assert packs.share_words(0.5) == "about half"
    assert packs.share_words(0.7) == "about three quarters"
    assert packs.share_words(0.9) == "most"
