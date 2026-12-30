# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""Paired prompt lanes (Dec 2026): production untouched, every anchor found."""

from __future__ import annotations

import pytest

from forecaster import prompt_lanes as pl
from forecaster.prompts import build_spd_prompt_v2

Q = {
    "question_id": "SDN_ACE_FATALITIES_2026-12", "iso3": "SDN", "hazard_code": "ACE",
    "metric": "FATALITIES", "resolution_source": "ACLED", "wording": "How many conflict deaths?",
    "window_start_date": "2026-12-01", "target_months": "2027-05",
}
HS = {"regime_change_level": 1, "regime_change_score": 0.2, "regime_change_likelihood": 0.4,
      "regime_change_direction": "up", "regime_change_magnitude": 0.5, "regime_change_window": "month_1-3"}
HIST = {
    "type": "conflict_trajectory", "source": "ACLED", "as_of_ym": "2026-11",
    "fatalities": {"source": "ACLED", "last_month": {"ym": "2026-10", "value": 1207},
                   "trailing_3m_avg": 948, "prior_3m_avg": 698, "trend_pct": 35.8,
                   "trend_direction": "escalating",
                   "last_6m": [{"ym": f"2026-{m:02d}", "value": 800} for m in range(5, 11)]},
    "displacements": {"source": "IDMC", "last_month": None, "note": "none"},
}
DATA = {
    "anchor_block": pl.ANCHOR_BLOCK_START + "  Level: x\n  Spread: y\n  Month 1: z\n  Month 6: z\n"
    + pl.ANCHOR_BLOCK_END,
    "change_lines": "  Last twelve months: 2026-10 1,207\n",
    "block_version": pl.LANE_BLOCK_VERSION,
}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("PYTHIA_PRIOR_ANCHOR_SPD", "PYTHIA_RC_SHIFT_SHARE", "PYTHIA_RC_SHIFT_GUIDANCE",
              "PYTHIA_ADVICE_EXPERIMENT_SHARE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PYTHIA_PROMPT_V3_ORDER", "1")
    monkeypatch.setenv("PYTHIA_ADVERSARIAL_WITHHELD_SHARE", "0")
    import forecaster.prompts as prompts

    monkeypatch.setattr(prompts, "_load_calibration_advice_for_hazard", lambda *a, **k: "")
    monkeypatch.setattr(prompts, "_load_haz_base_rate_block", lambda *a, **k: "")


def _build(track=1):
    return build_spd_prompt_v2(Q, HIST, HS, {}, {}, track=track, return_parts=True)


def test_lanes_flag_leaves_production_prompts_byte_identical(monkeypatch):
    monkeypatch.delenv("PYTHIA_PROMPT_LANES", raising=False)
    off = [_build(1), _build(2)]
    monkeypatch.setenv("PYTHIA_PROMPT_LANES", "ace_v2a,ace_v2b")
    on = [_build(1), _build(2)]
    assert off == on


@pytest.mark.parametrize("track", [1, 2])
def test_every_production_anchor_is_present(track):
    prefix, suffix = _build(track)
    text = prefix + suffix
    for name, anchor in pl.PRODUCTION_ANCHORS.items():
        if name == "trace_updates_t1" and track == 2:
            continue
        assert anchor in text, name
    assert pl.HAZARD_BLOCK_RE.search(text)
    assert pl.STEP5B_RE.search(text)
    assert pl.RC_BLOCK_RE.search(text)
    assert pl.TREND_LINE_RE.search(text)
    assert pl.DERIVE_PRIOR_RE.search(text)


@pytest.mark.parametrize("track", [1, 2])
def test_v2b_applies_every_section_and_v2a_only_the_anchor(track):
    prefix, suffix = _build(track)
    p2, s2, rep = pl.build_variant_prompt(prefix, suffix, "ace_v2b", DATA)
    assert rep["missing"] == []
    text = p2 + s2
    assert "Escalation dynamics matter more than levels" not in text
    assert "STEP 2 — IDENTIFY UPDATE SIGNALS (ZERO TO THREE)" in text
    assert "Guidance by RC level" not in text
    assert "11 to 17%" in text
    assert "Trend: escalating" not in text and "Last twelve months" in text
    assert pl.ANCHOR_BLOCK_START in text
    a_p, a_s, rep_a = pl.build_variant_prompt(prefix, suffix, "ace_v2a", DATA)
    assert rep_a["missing"] == []
    # With no production anchor block the lane inserts one and its Step 1
    # tells the member to copy it; nothing else in the static half moves.
    assert "copied exactly" in a_p and a_p != prefix
    assert a_p.replace(a_p[a_p.index("Your prior MUST"):a_p.index("Write out the prior")], "") == \
        prefix.replace(prefix[prefix.index("Derive this prior"):prefix.index("Write out the prior")], "")
    assert "Escalation dynamics matter more than levels" in a_p + a_s


def test_variant_without_reference_pool_changes_nothing():
    prefix, suffix = _build(1)
    p2, s2, rep = pl.build_variant_prompt(prefix, suffix, "ace_v2a", {})
    assert (p2, s2) == (prefix, suffix) and rep["applied"] == []


def test_lane_specs_and_cap_order():
    from forecaster.providers import ModelSpec

    flash = ModelSpec(name="gemini-3.8-flash", provider="google", model_id="gemini-3.8-flash")
    opus = ModelSpec(name="claude-opus-5-5", provider="anthropic", model_id="claude-opus-5-5")
    gpt = ModelSpec(name="gpt-6.1-sol", provider="openai", model_id="gpt-6.1-sol")
    t1 = pl.lane_specs([gpt, opus, flash], 1, ["ace_v2a", "ace_v2b"])
    assert [(m.model_id, v) for m, v in t1] == [("gemini-3.8-flash", "ace_v2a"),
                                                ("gemini-3.8-flash", "ace_v2b"),
                                                ("claude-opus-5-5", "ace_v2b")]
    t2 = pl.lane_specs([flash], 2, ["ace_v2a", "ace_v2b"])
    assert all(m.model_id == "gemini-3.8-flash" for m, _ in t2) and len(t2) == 2
    ordered = pl.order_for_cap(list(reversed(t1)))
    assert ordered[-1][0].provider == "anthropic"


def test_configured_lanes(monkeypatch):
    monkeypatch.setenv("PYTHIA_PROMPT_LANES", "ace_v2b, bogus ,ace_v2a")
    assert pl.configured_lanes() == ["ace_v2b", "ace_v2a"]
    monkeypatch.setenv("PYTHIA_PROMPT_LANES", "")
    assert pl.configured_lanes() == []


def test_lane_batch_keys_differ_from_the_member():
    from dataclasses import replace

    from forecaster.cli import _batch_model_key
    from forecaster.providers import ModelSpec
    from pythia.forecast_names import lane_name

    ms = ModelSpec(name="gemini-3.8-flash", provider="google", model_id="gemini-3.8-flash")
    keys = {_batch_model_key(ms),
            _batch_model_key(replace(ms, name=lane_name(ms.name, "ace_v2a"))),
            _batch_model_key(replace(ms, name=lane_name(ms.name, "ace_v2b")))}
    assert len(keys) == 3


@pytest.mark.parametrize("base", ["claude-opus-5-5", "gemini-3.8-flash"])
def test_every_lane_has_its_own_batch_request(base):
    """Cut to 8 characters, ace_short and ace_short_low were one request: the
    December 2026 test run submitted 12 Claude lanes of 14."""
    from forecaster.cli import _batch_model_key
    from forecaster.prompt_variants import VARIANTS
    from forecaster.providers import ModelSpec
    from pythia import llm_batch
    from pythia.forecast_names import lane_name

    names = [base] + [lane_name(base, v) for v in VARIANTS]
    ids = {
        llm_batch.make_custom_id(
            "spd_lane", question_id="q", pipeline_id="p",
            model_key=_batch_model_key(ModelSpec(name=n, provider="x", model_id=base)))
        for n in names
    }
    assert len(ids) == len(names)


def test_lane_family_is_non_blocking():
    from pythia import llm_batch

    assert "spd_lane" in llm_batch.NON_BLOCKING_FAMILIES
    assert llm_batch.make_custom_id("spd_lane", question_id="q", model_key="k", pipeline_id="p")


def test_empty_updates_keep_full_trace_quality():
    from forecaster.trace_validation import validate_reasoning_traces

    trace = {"prior": {"spd": [0.1, 0.2, 0.3, 0.2, 0.1, 0.05, 0.05], "rationale": "r"},
             "updates": [], "rc_assessment": "rebutted"}
    res = validate_reasoning_traces(
        raw_calls=[{"reasoning_trace": trace, "model_spec": None}],
        base_rate_summary={}, hazard_code="ACE", metric="FATALITIES",
    )
    assert res[0]["delta_arithmetic"]["score"] == 1.0
    assert res[0]["magnitude_consistency"]["score"] == 1.0
