# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The scored report's model gets a summary, and the limit covers every section."""

from pathlib import Path

from interpreter import config, packs, scored_input


def _row(model, n=10, mean=0.4, clim=0.5, **over):
    row = {
        "hazard_code": "ACE", "metric": "FATALITIES", "score_family": "spd", "track": "1",
        "horizon_m": "1", "model_name": model, "score_type": "brier", "n_samples": str(n),
        "mean_value": str(mean), "n_paired": str(n), "paired_model_mean": str(mean),
        "climatology_mean": str(clim), "skill_vs_climatology": str(1 - mean / clim),
    }
    row.update(over)
    return row


ROWS = [
    _row("ensemble_mean_v2", 10, 0.4, 0.5, lineup_id="a"),
    _row("ensemble_mean_v2", 30, 0.2, 0.001, lineup_id="b"),
    _row("ensemble_mean_v2", 40, 0.05, 0.1, score_type="crps"),
    _row("__ext_climatology", 40, 0.12), _row("gpt-6-sol__recal"), _row("__ext_sibyl_w25"),
    _row("gemini-3.6-flash__lane_ace_v3"), _row("ensemble_anchored_v1_backfill"),
]


def _pack(**files):
    return packs.Pack(kind="scored", path=Path("x"), manifest={"n_scored_questions": 5},
                      files={"digest.md": "# digest", "rollups.csv": "unused", **files}, rollups=ROWS)


def _tokens(text):
    return config.estimate_tokens(text, "scored")


def test_one_row_per_forecaster_pooled_over_arms():
    rows, left_out = scored_input.summarise_rollups(ROWS)
    assert [r["forecaster"] for r in rows] == ["__ext_climatology", "ensemble_mean_v2"]
    mean = rows[1]
    assert mean["n"] == 40 and float(mean["brier"]) == 0.25
    # The ratio of the pooled means, not the mean of one good and one absurd skill.
    assert abs(float(mean["brier_skill"]) - (1 - 0.25 / ((5 + 0.03) / 40))) < 0.01
    assert left_out == ["__ext_sibyl_w25", "ensemble_anchored_v1_backfill",
                        "gemini-3.6-flash__lane_ace_v3", "gpt-6-sol__recal"]


def test_the_figures_come_from_the_whole_table():
    text, stats = packs.assemble_input_text(_pack(), budget_tokens=100_000, estimate_tokens=_tokens)
    for key in packs.performance_figures(_pack()):
        assert f'"{key}"' in text
    assert "gpt-6-sol__recal" in text, "what is left out is named"
    assert stats["sections_cut"] == []


def test_the_index_keeps_only_what_the_report_reads():
    out = scored_input.index_section(
        "question_id,iso3,mean_brier,spd_prompt_missing,record_path\nA_1,ETH,0.123456789,True,x.json\n")
    assert out == "question_id,mean_brier\nA_1,0.1235\n"


def test_the_limit_covers_every_section_and_names_what_it_cut():
    advice = "\n".join(f"advice line {i}" for i in range(5000))
    pack = _pack(**{"calibration_advice.md": advice, "briefing/02_case_studies.md": "case one"})
    text, stats = packs.assemble_input_text(pack, budget_tokens=5_000, estimate_tokens=_tokens)
    assert _tokens(text) <= 5_000
    (cut,) = stats["sections_cut"]
    assert cut["section"] == "CALIBRATION ADVICE" and 0 < cut["lines_kept"] < 5000
    assert "SECTION TRUNCATION NOTICE" in text and "CALIBRATION ADVICE (" in text
    assert "case one" in text and "advice line 0\n" in text


def test_a_record_loses_its_prompt_copies_and_says_so():
    member = {"model_name": "m", "spd": [1], "sent_prompt_override": "p" * 9000}
    pack = packs.Pack(kind="current", path=Path("x"), manifest={}, files={},
                      attention_rows=[{"question_id": "Q"}], records={"Q": {"members": [member] * 6}})
    text, stats = packs.assemble_input_text(pack, budget_tokens=4_000, estimate_tokens=_tokens)
    assert stats["records_kept"] == ["Q"] and "pppp" not in text
    assert "sent_prompt_override" in text and pack.records["Q"]["members"][0]["sent_prompt_override"]


def test_the_estimate_does_not_undercount_a_scored_pack():
    # 11 December 2026: 1,364,171 characters were 743,732 tokens.
    assert config.estimate_tokens("x" * 1_364_171, "scored") >= 743_732
    # 13 December 2026: 813,394 characters were 347,593.
    assert config.estimate_tokens("x" * 813_394, "combined") >= 347_593
