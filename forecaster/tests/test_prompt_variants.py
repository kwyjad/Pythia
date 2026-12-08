# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""Batch 3 prompt variants (Dec 2026): transforms, move-call composition,
the dating pass, hit rates, thinking levels and the lane selection rule."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest

from forecaster import lane_selection as ls
from forecaster import prompt_lanes as pl
from forecaster import prompt_variants as pv
from forecaster.prompts import build_spd_prompt_v2

Q = {
    "question_id": "SDN_ACE_FATALITIES_2026-12", "iso3": "SDN", "hazard_code": "ACE",
    "metric": "FATALITIES", "resolution_source": "ACLED", "wording": "How many conflict deaths in Sudan?",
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
SD = {
    "adversarial_check": {"net_assessment": "moderate_counter", "summary": "Talks under way.",
                          "counter_evidence": [{"strength": "moderate", "claim": "Truce talks in Jeddah on 3 Nov 2026",
                                                "source": "Reuters"}],
                          "historical_analogs": [{"analog": "Darfur 2004", "outcome": "fighting resumed"}],
                          "stabilizing_factors": ["rainy season"]},
    "crisiswatch": "ICG CRISISWATCH (newest edition held: October 2026):\nSudan — deteriorated. "
                   "Fighting intensified in El Fasher in October 2026.",
    "hazard_grounding": {"report_markdown": "### Sources\n1. RSF shelled El Fasher (12 Oct 2026) — Reuters\n"
                                            "2. Army offensive in Kordofan planned for December — AFP"},
    "conflict_forecasts": "QUANTITATIVE CONFLICT FORECASTS:\n\n### VIEWS fatalities003 ensemble (issued 2026-10-01)\n"
                          "| Lead month | Predicted fatalities |\n|---|---|\n| 1 | 900 |",
    "gdelt_conflict_indicators": "## GDELT Media Conflict Indicators (Sudan, 2026-08-01 to 2026-10-30)\n"
                                 "- Events monitored: 500",
    "acled_political_events": [{"event_date": "2026-10-20", "event_type": "Protests",
                                "sub_event_type": "Peaceful protest", "notes": "Protest in Khartoum",
                                "fatalities": 0, "admin1": "Khartoum"}],
}
KEYS = ["2026-12", "2027-01", "2027-02", "2027-03", "2027-04", "2027-05"]
ANCHOR = {h: [0.02, 0.05, 0.2, 0.5, 0.15, 0.05, 0.03] for h in range(1, 7)}
TEXT_HEADERS = ("HS triage output", "REGIME CHANGE GUIDANCE", "ICG CRISISWATCH", "HS GROUNDING EVIDENCE",
                "QUANTITATIVE CONFLICT FORECASTS", "ADVERSARIAL EVIDENCE CHECK", "KEY POLITICAL EVENTS",
                "GDELT", "El Fasher", "Jeddah")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("PYTHIA_PRIOR_ANCHOR_SPD", "PYTHIA_RC_SHIFT_SHARE", "PYTHIA_RC_SHIFT_GUIDANCE",
              "PYTHIA_ADVICE_EXPERIMENT_SHARE", "PYTHIA_PROMPT_LANES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PYTHIA_PROMPT_V3_ORDER", "1")
    monkeypatch.setenv("PYTHIA_ADVERSARIAL_WITHHELD_SHARE", "0")
    import forecaster.prompts as prompts

    monkeypatch.setattr(prompts, "_load_calibration_advice_for_hazard", lambda *a, **k: "")
    monkeypatch.setattr(prompts, "_load_haz_base_rate_block", lambda *a, **k: "")
    pl.set_selection(None)
    pv._HIT_CACHE.clear()
    yield
    pl.set_selection(None)


def _build(track=1):
    return build_spd_prompt_v2(Q, HIST, HS, {}, SD, track=track, return_parts=True)


def _data(extra=None):
    d = {
        "anchor_block": pl.ANCHOR_BLOCK_START + "  Level: 1,207 deaths in October 2026 (bucket 100-<500)\n"
        "  Spread: s\n  Month 1 (2026-12): x\n  Month 6 (2027-05): x\n" + pl.ANCHOR_BLOCK_END,
        "anchor_spds": ANCHOR, "level_ym": "2026-10", "level_value": 1207.0,
        "change_lines": "  Last twelve months: 2025-11 700, 2026-10 1,207\n",
        "move_classes_block": pv.render_move_classes(ANCHOR, KEYS),
        "block_version": pl.LANE_BLOCK_VERSION,
    }
    d.update(extra or {})
    return d


# ---------------------------------------------------------------------------
# Production untouched
# ---------------------------------------------------------------------------

def test_flags_leave_production_prompts_byte_identical(monkeypatch):
    off = [_build(1), _build(2)]
    for value in ("auto", ",".join(pl.LANE_IDS)):
        monkeypatch.setenv("PYTHIA_PROMPT_LANES", value)
        assert [_build(1), _build(2)] == off


def test_registry_and_lane_ids_agree():
    assert set(pv.VARIANTS) == set(pl.BATCH3_LANES)
    assert pl.LANE_IDS == pl.BATCH1_LANES + pl.BATCH3_LANES
    from scripts.ai_bundle.experiment_followup import KNOWN_LANES

    assert tuple(KNOWN_LANES) == pl.LANE_IDS


@pytest.mark.parametrize("track", [1, 2])
@pytest.mark.parametrize("variant", pl.BATCH3_LANES)
def test_every_variant_finds_its_anchors(variant, track):
    prefix, suffix = _build(track)
    items = pv.parse_dating(json.dumps({"items": []}), pv.extract_items(suffix))
    data = pl.attach_dating(_data(), items)
    p2, s2, rep = pl.build_variant_prompt(prefix, suffix, variant, data)
    missing = [m for m in rep["missing"] if not (track == 2 and m == "trace_updates_t1")]
    assert missing == [], (variant, track, rep)
    assert (p2, s2) != (prefix, suffix)


def test_the_full_sent_prompt_form_builds_too():
    prefix, suffix = _build(1)
    for v in pl.BATCH3_LANES:
        data = pl.attach_dating(_data(), pv.parse_dating("{}", pv.extract_items(suffix)))
        _p, text, rep = pl.build_variant_prompt("", prefix + suffix, v, data)
        assert rep["missing"] == [], (v, rep)


# ---------------------------------------------------------------------------
# Blind lanes
# ---------------------------------------------------------------------------

def test_blind_numbers_carries_no_text_evidence():
    prefix, suffix = _build(1)
    p2, s2, _ = pl.build_variant_prompt(prefix, suffix, "ace_blind_numbers", _data())
    q = s2[s2.index(pv.Q_START):]
    for h in TEXT_HEADERS:
        assert h not in q, h
    assert "Last twelve months" in q and pl.ANCHOR_BLOCK_START in q
    assert "NO TEXT EVIDENCE IN THIS PROMPT" in q
    assert "Sudan" in q  # the country is named


def test_blind_text_carries_no_counts():
    prefix, suffix = _build(1)
    p2, s2, _ = pl.build_variant_prompt(prefix, suffix, "ace_blind_text", _data())
    text = p2 + s2
    q = s2[s2.index(pv.Q_START):]
    for gone in ("BASE RATE:", "Last month (", "Last twelve months", "3-month avg", "1,207",
                 pl.ANCHOR_BLOCK_START, "BASE-RATE DISTRIBUTION"):
        assert gone not in text, gone
    assert 'BASE-RATE BUCKET: from this country\'s recent record, the most likely bucket for month 1 is "25-<100"' in q
    for kept in ("ICG CRISISWATCH", "HS GROUNDING EVIDENCE", "ADVERSARIAL EVIDENCE CHECK", "HS triage output"):
        assert kept in q, kept


# ---------------------------------------------------------------------------
# Move call
# ---------------------------------------------------------------------------

def _classes(vec):
    return pv.class_masses(vec, pv.modal(vec))


def test_the_anchors_own_call_returns_the_anchor():
    for vec in (ANCHOR[1], [0.7, 0.2, 0.05, 0.02, 0.01, 0.01, 0.01], [0.01, 0.01, 0.01, 0.02, 0.05, 0.2, 0.7]):
        call = [x or 0.0 for x in _classes(vec)]
        assert pv.compose_from_call(vec, call) == pytest.approx(vec)


def test_classes_at_the_ends_of_the_bucket_range():
    top = [0.01, 0.01, 0.01, 0.02, 0.05, 0.2, 0.7]
    cm = _classes(top)
    assert cm[3] is None and cm[4] is None  # nothing above the top bucket
    # All mass on "two or more above" from the top bucket returns the anchor.
    assert pv.compose_from_call(top, [0, 0, 0, 0, 1]) == pytest.approx(top)
    bottom = [0.7, 0.2, 0.05, 0.02, 0.01, 0.01, 0.01]
    assert _classes(bottom)[0] is None and _classes(bottom)[1] is None
    assert pv.compose_from_call(bottom, [1, 0, 0, 0, 0]) == pytest.approx(bottom)
    # Mass on an empty class is dropped and the rest renormalised.
    out = pv.compose_from_call(top, [0, 0.5, 0.5, 0, 0.5])
    assert sum(out) == pytest.approx(1.0)
    assert out[6] == pytest.approx(0.5) and out[5] == pytest.approx(0.5)
    assert out[:5] == pytest.approx([0.0] * 5)


def test_a_move_keeps_the_anchors_shape_inside_a_class():
    vec = ANCHOR[1]
    out = pv.compose_from_call(vec, [0.1, 0.1, 0.4, 0.3, 0.1])
    assert sum(out) == pytest.approx(1.0)
    assert out[3] == pytest.approx(0.4)
    assert out[4] == pytest.approx(0.3)
    assert out[5] / out[6] == pytest.approx(vec[5] / vec[6])
    assert out[0] / out[1] == pytest.approx(vec[0] / vec[1])


def test_six_months_from_two_calls():
    anchor = {h: list(ANCHOR[1]) for h in range(1, 7)}
    call = [0.0, 0.1, 0.4, 0.3, 0.2]
    by = pv.compose_six_months(anchor, call, call)
    assert by[6] == pytest.approx(anchor[6])
    assert by[2] == pytest.approx([(a + b) / 2 for a, b in zip(by[1], by[3])])
    assert by[4] == pytest.approx([2 / 3 * a + 1 / 3 * b for a, b in zip(by[3], anchor[4])])
    for h in range(1, 7):
        assert sum(by[h]) == pytest.approx(1.0)
    same = pv.compose_six_months(anchor, [x or 0 for x in _classes(anchor[1])],
                                 [x or 0 for x in _classes(anchor[3])])
    for h in range(1, 7):
        assert same[h] == pytest.approx(anchor[h])


def test_move_call_answer_and_point_estimate_flag():
    text = json.dumps({"move_call": {"month_1": {"two_or_more_below": 0, "one_below": 0.1, "same": 0.6,
                                                 "one_above": 0.3, "two_or_more_above": 0},
                                     "month_3": [0, 0.1, 0.5, 0.3, 0.1]},
                       "signals": ["[B1] offensive"], "point_estimate_month_1": 5000, "reason": "r"})
    spds, trace = pv.compose_lane_answer(text, ANCHOR, KEYS)
    assert set(spds) == set(KEYS)
    mc = trace["move_call"]
    assert mc["point_estimate_bucket"] == 6 and mc["point_outside_most_likely_class"] is True
    assert trace["prior"]["spd"] == ANCHOR[1] and len(trace["updates"]) == 1
    assert pv.compose_lane_answer("not json", ANCHOR, KEYS) == ({}, None)


# ---------------------------------------------------------------------------
# Dating
# ---------------------------------------------------------------------------

def test_items_groups_and_citations():
    _p, suffix = _build(1)
    items = pv.extract_items(suffix)
    sections = {i["section"] for i in items}
    assert sections == {"political", "adversarial", "crisiswatch", "grounding"}
    by_text = {i["text"]: i["id"] for i in items}
    shelled = next(k for k in by_text if k.startswith("RSF shelled"))
    talks = next(k for k in by_text if "Jeddah" in k)
    plan = next(k for k in by_text if "planned for December" in k)
    answer = {"items": [
        {"id": by_text[shelled], "kind": "event", "start": "2026-10-12", "end": "2026-10-12",
         "confidence": "high", "quote": "12 Oct 2026"},
        {"id": by_text[talks], "kind": "event", "start": "2026-11-03", "confidence": "high",
         "quote": "3 Nov 2026"},
        {"id": by_text[plan], "kind": "forward", "quote": "planned for December"},
    ]}
    dated = pv.parse_dating(json.dumps(answer), items)
    groups = {it["text"]: pv.group_of(it, "2026-10-31") for it in dated}
    assert groups[shelled] == "A" and groups[talks] == "B" and groups[plan] == "C"
    block, ids = pv.render_dated(dated, "2026-10")
    assert "A. Already inside the ACLED count (events up to 31 October 2026):" in block
    assert ids[by_text[talks]] == "B1"
    trace = {"updates": [{"signal": "[B1] talks"}, {"signal": "[A1] shelling"}, {"signal": "no id"}]}
    chk = pv.cited_groups(trace)
    assert chk["groups"] == ["B", "A", None] and chk["share_citing_a"] == pytest.approx(1 / 3)


def test_dated_lane_regroups_the_evidence():
    prefix, suffix = _build(1)
    items = pv.extract_items(suffix)
    dated = pv.parse_dating(json.dumps({"items": [{"id": "E1", "kind": "event", "start": "2026-10-20",
                                                   "confidence": "high", "quote": "2026-10-20"}]}), items)
    data = pl.attach_dating(_data(), dated)
    p2, s2, rep = pl.build_variant_prompt(prefix, suffix, "ace_dated", data)
    assert rep["missing"] == []
    q = s2[s2.index(pv.Q_START):]
    assert "EVIDENCE, SORTED BY WHEN IT HAPPENED" in q
    for gone in ("ICG CRISISWATCH", "HS GROUNDING EVIDENCE", "KEY POLITICAL EVENTS", "ADVERSARIAL EVIDENCE CHECK"):
        assert gone not in q
    assert "QUANTITATIVE CONFLICT FORECASTS" in q  # undated sections stay as they were
    assert "must cite one item from group B or C" in p2 + s2


def test_the_dating_check():
    ok = {"kind": "event", "start": "2026-10-12", "end": "2026-10-12", "quote": "12 Oct 2026",
          "text": "RSF shelled El Fasher (12 Oct 2026)"}
    assert pv.check_item(ok) == (True, "ok")
    assert pv.check_item({**ok, "quote": "13 Oct 2026"})[1] == "quote_not_in_item"
    assert pv.check_item({**ok, "start": "2026-09-01", "end": "2026-09-30"})[1] == "date_disagrees_with_quote"
    assert pv.check_item({**ok, "quote": "RSF shelled"})[1] == "quote_states_no_date"
    assert pv.check_item({"kind": "none", "text": "fighting in October 2026", "quote": ""})[1] == \
        "undated_but_text_names_a_month"
    res = pv.check_sample([dict(ok, dating_status="ok") for _ in range(80)], 50)
    assert res["n_checked"] == 50 and res["error_rate"] == 0


def test_date_items_uses_the_injected_call_and_survives_an_error():
    items = [{"id": "E1", "section": "grounding", "text": "x happened on 1 Oct 2026"}]

    async def good(ms, prompt):
        assert "E1 (HS grounding)" in prompt
        return json.dumps({"items": [{"id": "E1", "kind": "event", "start": "2026-10-01", "quote": "1 Oct 2026",
                                      "confidence": "high"}]}), {"cost_usd": 0.002}, None

    async def bad(ms, prompt):
        return "", {}, "HTTP 500"

    dated, meta = asyncio.run(pv.date_items(items, "2026-12-13", call=good))
    assert dated[0]["start"] == "2026-10-01" and meta["cost_usd"] == pytest.approx(0.002)
    dated, meta = asyncio.run(pv.date_items(items, "2026-12-13", call=bad))
    assert meta["status"] == "error" and dated[0]["dating_status"] == "missing"


# ---------------------------------------------------------------------------
# Hit rates
# ---------------------------------------------------------------------------

def _hit_db(n_cases):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE crisiswatch_entries (iso3 TEXT, year INT, month INT, arrow TEXT, alert_type TEXT)")
    con.execute("CREATE TABLE acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities DOUBLE, "
                "updated_at TIMESTAMP)")
    months = [f"2024-{m:02d}" for m in range(1, 13)] + [f"2025-{m:02d}" for m in range(1, 13)]
    for i in range(2 * n_cases):
        iso = f"C{i:02d}"
        tagged = i < n_cases
        for k, ym in enumerate(months):
            # Tagged countries rise from 25-<100 to 100-<500 in 2025; untagged stay flat.
            v = 300.0 if (tagged and k >= 12) else 50.0
            con.execute("INSERT INTO acled_monthly_fatalities VALUES (?, ?, ?, ?)",
                        [iso, f"{ym}-01", v, f"{ym[:4]}-12-31"])
        if tagged:
            con.execute("INSERT INTO crisiswatch_entries VALUES (?, 2024, 11, 'deteriorated', NULL)", [iso])
        else:
            con.execute("INSERT INTO crisiswatch_entries VALUES (?, 2024, 11, NULL, NULL)", [iso])
    con.execute("INSERT INTO crisiswatch_entries VALUES ('SDN', 2026, 10, 'deteriorated', NULL)")
    return con


def test_hit_rate_line_reads_only_what_was_knowable(monkeypatch):
    from pythia.tools import base_rate_spd as brs

    monkeypatch.setattr(brs, "acled_complete_month_clause", lambda con, table="x": "TRUE")
    con = _hit_db(35)
    from datetime import date

    line = pv.hitrate_line(con, iso3="SDN", known_at=date(2026, 11, 13), level_ym="2025-12", level_value=50)
    assert line and "deteriorated" in line and "in 100% of 35 cases, against 0% of 35" in line
    pv._HIT_CACHE.clear()
    # Before the outcomes were complete nothing qualifies, so nothing prints.
    assert pv.hitrate_line(con, iso3="SDN", known_at=date(2026, 11, 13), level_ym="2024-12",
                           level_value=50) is None
    pv._HIT_CACHE.clear()
    small = _hit_db(10)
    assert pv.hitrate_line(small, iso3="SDN", known_at=date(2026, 11, 13), level_ym="2025-12",
                           level_value=50) is None


def test_hitrates_transform():
    prefix, suffix = _build(1)
    data = _data({"hitrate_line": "What this tag has meant: x", "relative_forecasts": ""})
    p2, s2, rep = pl.build_variant_prompt(prefix, suffix, "ace_hitrates", data)
    q = s2[s2.index(pv.Q_START):]
    assert "QUANTITATIVE CONFLICT FORECASTS" not in q and "none current" in q
    assert q.index("What this tag has meant") > q.index("ICG CRISISWATCH")
    assert q.index("finding some is expected and is weak evidence") < q.index("ADVERSARIAL EVIDENCE CHECK")
    assert "ADVERSARIAL EVIDENCE CHECK" in q  # the arm's block is kept as shown


# ---------------------------------------------------------------------------
# Thinking and lane specs
# ---------------------------------------------------------------------------

def test_lower_thinking_and_lane_specs(monkeypatch):
    from forecaster.providers import ModelSpec

    flash = ModelSpec(name="gemini-3.8-flash", provider="google", model_id="gemini-3.8-flash", thinking="low")
    opus = ModelSpec(name="claude-opus-5-5", provider="anthropic", model_id="claude-opus-5-5", thinking="high")
    argon = ModelSpec(name="gemini-4-argon", provider="google", model_id="gemini-4-argon", thinking="low")
    assert pv.lower_thinking(flash) == "minimal"
    assert pv.lower_thinking(opus) == "medium"
    assert pv.lower_thinking(argon) is None
    t2 = ModelSpec(name="track2_flash", provider="google", model_id="gemini-3.8-flash")
    assert pv.lower_thinking(t2) == "minimal"
    skipped = []
    pairs = pl.lane_specs([opus, flash], 1, ["ace_v2b", "ace_short", "ace_short_low", "ace_dated"], skipped=skipped)
    got = [(m.model_id, v, m.thinking) for m, v in pairs]
    assert ("gemini-3.8-flash", "ace_short_low", "minimal") in got
    assert ("claude-opus-5-5", "ace_short_low", "medium") in got
    assert ("claude-opus-5-5", "ace_dated", "high") not in got  # not an Opus fallback lane
    assert skipped == []
    # Under auto the Opus member carries only what the selection admitted.
    monkeypatch.setenv("PYTHIA_PROMPT_LANES", "auto")
    pl.set_selection({"lanes": ["ace_v2a", "ace_v2b", "ace_dated"], "opus_lanes": ["ace_v2b"], "decisions": {}})
    assert pl.configured_lanes() == ["ace_v2a", "ace_v2b", "ace_dated"]
    pairs = pl.lane_specs([opus, flash], 1, pl.configured_lanes())
    assert [(m.provider, v) for m, v in pairs if m.provider == "anthropic"] == [("anthropic", "ace_v2b")]


def test_auto_before_a_selection_is_batch_one():
    import os

    os.environ["PYTHIA_PROMPT_LANES"] = "auto"
    try:
        assert pl.configured_lanes() == ["ace_v2a", "ace_v2b"]
    finally:
        del os.environ["PYTHIA_PROMPT_LANES"]


def test_batch3_lane_rows_are_never_members():
    from pythia.forecast_names import is_non_member, lane_name, lane_parts

    for v in pl.LANE_IDS:
        name = lane_name("gemini-3.8-flash", v)
        assert is_non_member(name)
        assert lane_parts(name) == ("gemini-3.8-flash", v)


# ---------------------------------------------------------------------------
# The selection rule
# ---------------------------------------------------------------------------

FB = ["ace_movecall", "ace_short", "ace_short_low"]
N_Q = {"google": 60, "anthropic": 30}
NBT = {"google": {"1": 30, "2": 30}, "anthropic": {"1": 30}}
COST = {"google": 0.01, "anthropic": 0.05}
OPUS_ID = "claude-opus-5-5"


def _hrow(v, model, mean, lo, hi, n=40):
    return {"variant": v, "model": model, "track": "all", "comparison": "ace_v2b", "n_pairs": n,
            "rps_diff": mean, "lo90": lo, "hi90": hi}


def _grow(v, track, mean, lo, hi, n=20, model=OPUS_ID):
    """The gate's evidence: lane minus ref_pool_v2 on break months, one track."""
    return {"variant": v, "model": model, "track": str(track), "comparison": ls.GATE_COMPARISON,
            "n_pairs": n, "rps_diff": mean, "lo90": lo, "hi90": hi}


def _arow(v, track, mean, lo, hi, n=100, model=OPUS_ID):
    """The gate's other half (prompt 13): lane minus ref_pool_v2 on all months."""
    return {"variant": v, "model": model, "track": str(track), "comparison": ls.GATE_ALL_COMPARISON,
            "n_pairs": n, "rps_diff": mean, "lo90": lo, "hi90": hi}


def _decide(rows, live=None, cap=100, explore=1.5, track1_restricted=False, auto_all=True):
    # Tests written for the break-month gate get a passing all-months half for
    # each (variant, track) they gate, unless they supply one (prompt 13).
    rows = list(rows)
    if auto_all:
        have = {(r["variant"], r["track"]) for r in rows if r.get("comparison") == ls.GATE_ALL_COMPARISON}
        rows += [_arow(r["variant"], r["track"], 0.0, -0.002, 0.002, model=r.get("model", OPUS_ID))
                 for r in list(rows) if r.get("comparison") == ls.GATE_COMPARISON
                 and (r["variant"], r["track"]) not in have]
    return ls.decide(candidates=list(pl.BATCH3_LANES), hindcast_rows=rows, live=live or {}, call_usd=COST,
                     n_questions=N_Q, cap_usd=cap, opus_fallback=FB, explore_cap_usd=explore,
                     n_by_track=NBT, live_only=["ace_track_record", "ace_v3_plus"],
                     track1_restricted=track1_restricted)


def test_a_lane_worse_than_ref_pool_v2_on_breaks_is_excluded_whatever_its_rank():
    # ace_movecall is the best lane against ace_v2b by far, and worse than
    # what Fred publishes on break months on Track 1 with the interval clear
    # of zero: it does not run on Track 1 on any model.
    rows = [_hrow("ace_movecall", OPUS_ID, -0.05, -0.06, -0.04),
            _hrow("ace_short", OPUS_ID, 0.002, -0.001, 0.005),
            _grow("ace_movecall", 1, 0.006, 0.002, 0.011),
            _grow("ace_short", 1, 0.002, -0.004, 0.008),
            _grow("ace_v2b", 1, 0.003, -0.002, 0.008)]
    sel = _decide(rows, explore=100)
    d = sel["decisions"]
    assert sel["mode"] == "gated"
    assert d["ace_movecall"]["gate"]["1"]["status"] == "fails"
    assert sel["live_on_track"]["ace_movecall"]["1"] == []
    for s in d["ace_movecall"]["slots"]:
        if s["track"] == "1":
            assert s["pool"] == "excluded" and not s["admitted"]
    # The lanes that pass run on Opus out of the main budget.
    assert "anthropic" in sel["live_on_track"]["ace_short"]["1"]
    assert "anthropic" in sel["live_on_track"]["ace_v2b"]["1"]
    assert "ace_movecall" not in sel["opus_lanes"]


def test_the_fixed_lanes_are_gated_too():
    rows = [_grow("ace_v2a", 1, 0.009, 0.003, 0.015), _grow("ace_v2b", 1, 0.009, 0.003, 0.015),
            _grow("ace_v2a", 2, 0.009, 0.003, 0.015), _grow("ace_v2b", 2, 0.009, 0.003, 0.015)]
    sel = _decide(rows, explore=100)
    for v in ("ace_v2a", "ace_v2b"):
        assert sel["decisions"][v]["verdict"] == "excluded"
        assert v not in sel["lanes"]
    assert "ace_v2b" not in sel["opus_lanes"]


def test_a_lane_with_no_evidence_runs_only_inside_the_explore_budget_cheapest_first():
    # No gate row at all: only the flash model on Track 2 may explore (prompt
    # 13). 30 flash questions at 0.01 = 0.30 a lane; a 1.5 budget buys five.
    sel = _decide([], explore=1.5)
    assert sel["mode"] == "no_gate_evidence"
    admitted = [(v, s["provider"], s["track"]) for v, d in sel["decisions"].items()
                for s in d["slots"] if s.get("admitted")]
    assert len(admitted) == 5 and all((p, t) == ("google", "2") for _v, p, t in admitted)
    assert sel["explore_usd"] <= 1.5 and sel["main_usd"] == 0
    for d in sel["decisions"].values():
        for s in d["slots"]:
            assert s["pool"] == ("explore" if (s["provider"], s["track"]) == ("google", "2") else "no_evidence")
    assert "explore budget is spent" in sel["decisions"]["ace_v3_plus"]["reason"]


def test_lanes_that_passed_elsewhere_are_explored_before_lanes_with_no_evidence():
    rows = [_grow("ace_short", 2, -0.001, -0.004, 0.002), _hrow("ace_short", OPUS_ID, -0.002, -0.004, 0.0)]
    sel = _decide(rows, cap=0, explore=0.3)
    # ace_short passed the gate on Opus on Track 2, where only the flash model
    # carries lanes: the explore budget's one flash slot goes to it first.
    s = [x for x in sel["decisions"]["ace_short"]["slots"] if x["provider"] == "google" and x["track"] == "2"][0]
    assert s["pool"] == "explore" and s["admitted"]
    assert sel["decisions"]["ace_short"]["live_on_track"]["2"] == ["google"]


def test_the_main_cap_admits_gated_lanes_best_first_against_ace_v2b():
    rows = [_hrow("ace_short", OPUS_ID, -0.02, -0.03, -0.01), _hrow("ace_dated", OPUS_ID, -0.01, -0.02, 0.0)]
    rows += [_grow(v, 1, 0.0, -0.003, 0.003) for v in ("ace_short", "ace_dated", "ace_v2b")]
    # Each Opus Track 1 slot costs 30 x 0.05 = 1.5. A 3.2 cap admits ace_short
    # (-0.02) then ace_dated (-0.01); ace_v2b (0.0) is dropped by the cap.
    sel = _decide(rows, cap=3.2, explore=0)
    d = sel["decisions"]
    assert d["ace_short"]["rank"] == 1 and d["ace_dated"]["rank"] == 2 and d["ace_v2b"]["rank"] == 3
    assert sel["opus_lanes"] == ["ace_dated", "ace_short"]
    assert "cap" in [s for s in d["ace_v2b"]["slots"] if s["provider"] == "anthropic"][0]["reason"]
    assert sel["main_usd"] == pytest.approx(3.0)


def test_live_evidence_against_ace_v2b_overrides_the_hindcast_in_the_ranking():
    rows = [_hrow("ace_movecall", OPUS_ID, -0.01, -0.02, 0.0), _hrow("ace_short", OPUS_ID, -0.02, -0.03, -0.01)]
    rows += [_grow(v, 1, 0.0, -0.003, 0.003) for v in ("ace_movecall", "ace_short")]
    live = {("ace_movecall", "anthropic"): {"mean": -0.05, "lo90": -0.06, "hi90": -0.04, "n_pairs": 50}}
    sel = _decide(rows, live=live, explore=0)
    d = sel["decisions"]
    assert d["ace_movecall"]["evidence"]["anthropic"]["source"] == "live"
    assert d["ace_movecall"]["rank"] == 1 and d["ace_short"]["rank"] == 2


def test_a_lane_worse_than_ref_pool_v2_on_all_months_is_excluded_whatever_its_break_result():
    # Prompt 13: ace_movecall is the best lane against ace_v2b and well inside
    # the break-month gate, but worse than ref_pool_v2 on all months with the
    # interval clear of zero on Track 2: it runs on no model there.
    rows = [_hrow("ace_movecall", OPUS_ID, -0.05, -0.06, -0.04),
            _grow("ace_movecall", 2, -0.01, -0.03, 0.01),
            _arow("ace_movecall", 2, 0.004, 0.001, 0.007),
            _grow("ace_movecall", 1, -0.01, -0.03, 0.01),
            _arow("ace_movecall", 1, 0.001, -0.001, 0.003)]
    sel = _decide(rows, explore=100, auto_all=False)
    g2 = sel["decisions"]["ace_movecall"]["gate"]["2"]
    assert g2["status"] == "fails" and g2["breaks"]["status"] == "passes"
    assert g2["all_months"]["status"] == "fails" and "all months" in g2["reason"]
    assert sel["live_on_track"]["ace_movecall"]["2"] == []
    assert all(s["pool"] == "excluded" for s in sel["decisions"]["ace_movecall"]["slots"] if s["track"] == "2")
    # Track 1: the all-months interval reaches zero, so both halves pass.
    assert sel["decisions"]["ace_movecall"]["gate"]["1"]["status"] == "passes"
    assert "anthropic" in sel["live_on_track"]["ace_movecall"]["1"]
    # The fixed lanes are gated the same way.
    sel = _decide([_grow("ace_v2b", 1, -0.01, -0.03, 0.01), _arow("ace_v2b", 1, 0.003, 0.001, 0.005)],
                  explore=100, auto_all=False)
    assert sel["decisions"]["ace_v2b"]["gate"]["1"]["status"] == "fails"
    assert "anthropic" not in sel["live_on_track"]["ace_v2b"]["1"]


def test_a_missing_all_months_half_is_no_evidence_not_a_pass():
    sel = _decide([_grow("ace_short", 1, -0.01, -0.03, 0.01)], explore=0, auto_all=False)
    g = sel["decisions"]["ace_short"]["gate"]["1"]
    assert g["status"] == "no_evidence" and g["breaks"]["status"] == "passes"
    assert "anthropic" not in sel["live_on_track"]["ace_short"]["1"]


def test_with_track1_weights_below_the_floor_at_most_two_track1_lanes_run():
    # Every lane passes both halves on Track 1 and the budgets are unlimited:
    # with the restriction on, only ace_dated and ace_v2b run there, on Opus.
    rows = []
    for v in pl.LANE_IDS:
        rows += [_hrow(v, OPUS_ID, -0.01, -0.02, 0.0), _grow(v, 1, 0.0, -0.003, 0.003)]
    sel = _decide(rows, cap=1000, explore=1000, track1_restricted=True)
    on_t1 = {v: ps for v, on in sel["live_on_track"].items() for t, ps in on.items() if t == "1" and ps}
    assert set(on_t1) == {"ace_dated", "ace_v2b"} and len(on_t1) <= 2
    assert all(ps == ["anthropic"] for ps in on_t1.values())
    assert sel["track1_restricted"] is True
    blocked = [s for s in sel["decisions"]["ace_movecall"]["slots"] if s["track"] == "1"]
    assert blocked and all(s["pool"] == "restricted" and not s["admitted"] for s in blocked)
    # The restricted lanes are still gated: ace_dated failing on all months
    # leaves ace_v2b alone on Track 1.
    rows += [_arow("ace_dated", 1, 0.004, 0.002, 0.006)]
    sel = _decide(rows, cap=1000, explore=1000, track1_restricted=True)
    on_t1 = {v for v, on in sel["live_on_track"].items() if on.get("1")}
    assert on_t1 == {"ace_v2b"}
    # Off: the normal rule, more than two lanes on Track 1.
    sel = _decide(rows[:-1], cap=1000, explore=1000, track1_restricted=False)
    assert len({v for v, on in sel["live_on_track"].items() if on.get("1")}) > 2


def test_track1_weights_reader_restricts_only_when_every_group_is_below_the_floor(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect(str(tmp_path / "w.duckdb"))
    assert ls.track1_weights(con)["restricted"] is False
    con.execute("""CREATE TABLE anchored_pool_weights (hazard_code TEXT, metric TEXT, track INTEGER,
                   horizon_group TEXT, w DOUBLE, as_of_month TEXT, is_test BOOLEAN, pool_version TEXT)""")
    for g, w1, w2 in (("1", 0.05, 0.40), ("2", 0.10, 0.40), ("3-6", 0.10, 0.40)):
        con.execute("INSERT INTO anchored_pool_weights VALUES ('ACE','FATALITIES',1,?,?,'2026-12',FALSE,'v2')",
                    [g, w1])
        con.execute("INSERT INTO anchored_pool_weights VALUES ('ACE','FATALITIES',1,?,?,'2026-12',FALSE,'v1')",
                    [g, w2])
    t1 = ls.track1_weights(con)
    assert t1["restricted"] is True and t1["pool_version"] == "v2"
    # A newer month where one group reaches the floor: the normal rule again.
    for g, w in (("1", 0.05), ("2", 0.15), ("3-6", 0.10)):
        con.execute("INSERT INTO anchored_pool_weights VALUES ('ACE','FATALITIES',1,?,?,'2027-01',FALSE,'v2')",
                    [g, w])
    assert ls.track1_weights(con)["restricted"] is False
    con.close()


def test_the_13_december_selection_on_the_pinned_hindcast_costs_three_dollars_or_less():
    # Prompt 13 Part A: November's question counts (18 Track 1, 21 Track 2
    # ACE/FATALITIES), Track 1 weights below 0.15, November's call prices.
    sel = ls.simulate(db=None, hindcast_path="pythia/data/hindcast_pinned/hindcast_summary.csv",
                      n_t1=18, n_t2=21, cap_usd=3.0, explore_cap_usd=0.5, track1_restricted=True)
    on_t1 = {v for v, on in sel["live_on_track"].items() if on.get("1")}
    assert on_t1 <= {"ace_dated", "ace_v2b"}
    assert all(ps in ([], ["google"]) for on in sel["live_on_track"].values() for t, ps in on.items() if t == "2")
    assert sel["projected_usd"] <= 3.0
    for v in ("ace_dated", "ace_short", "ace_short_low", "ace_v3", "ace_blind_text"):
        assert sel["decisions"][v]["gate"]["2"]["status"] == "fails"


def test_lane_specs_follow_the_per_track_decision(monkeypatch):
    from forecaster.providers import ModelSpec

    monkeypatch.setenv("PYTHIA_PROMPT_LANES", "auto")
    flash = ModelSpec(name="f", provider="google", model_id="gemini-3.8-flash")
    opus = ModelSpec(name="o", provider="anthropic", model_id="claude-opus-5-5")
    pl.set_selection({"lanes": ["ace_v2b", "ace_short"], "opus_lanes": ["ace_short"],
                      "live_on_track": {"ace_v2b": {"1": [], "2": ["google"]},
                                        "ace_short": {"1": ["anthropic"], "2": []}}})
    try:
        t1 = [(m.provider, v) for m, v in pl.lane_specs([flash, opus], 1, pl.configured_lanes())]
        t2 = [(m.provider, v) for m, v in pl.lane_specs([flash, opus], 2, pl.configured_lanes())]
    finally:
        pl.set_selection(None)
    assert t1 == [("anthropic", "ace_short")]
    assert t2 == [("google", "ace_v2b")]


def test_select_for_run_stores_and_reuses_the_decision(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect(str(tmp_path / "s.duckdb"))
    csv_path = tmp_path / "hindcast_summary.csv"
    csv_path.write_text(
        "variant,model,track,n_eligible_pairs,n_questions,rps_diff_vs_control,lo90,hi90,rps_diff_vs_v2b,"
        "v2b_lo90,v2b_hi90,n_pairs_vs_v2b,vs_ref_pool_v2_breaks,vs_ref_pool_v2_breaks_lo90,"
        "vs_ref_pool_v2_breaks_hi90,vs_ref_pool_v2_breaks_n,minus_ref_pool_v2,minus_ref_pool_v2_lo90,"
        "minus_ref_pool_v2_hi90,n_ref_pairs\n"
        "ace_short,claude-opus-5-5,all,60,30,-0.01,-0.02,0.0,-0.004,-0.008,0.001,60,,,,,,,,\n"
        "ace_short,claude-opus-5-5,1,30,15,-0.01,-0.02,0.0,,,,,-0.001,-0.004,0.003,12,0.0,-0.002,0.002,30\n"
        "ace_v3,claude-opus-5-5,1,30,15,-0.01,-0.02,0.0,,,,,0.006,0.002,0.011,12,0.0,-0.002,0.002,30\n",
        encoding="utf-8")
    (tmp_path / "source.json").write_text(json.dumps({"gh_run_id": "123"}), encoding="utf-8")
    sel = ls.select_for_run(con, run_id="fc_1", n_questions=N_Q, cap_usd=50,
                            candidates=list(pl.BATCH3_LANES), opus_fallback=FB, hindcast_path=str(csv_path),
                            explore_cap_usd=0.5, n_by_track=NBT)
    assert sel["mode"] == "gated" and "ace_short" in sel["opus_lanes"]
    assert sel["decisions"]["ace_v3"]["gate"]["1"]["status"] == "fails"
    assert sel["hindcast_run_id"] == "gh123"
    again = ls.select_for_run(con, run_id="fc_1", n_questions=N_Q, cap_usd=50,
                              candidates=list(pl.BATCH3_LANES), opus_fallback=FB, hindcast_path=None)
    assert again["reused"] and again["lanes"] == sel["lanes"]
    assert again["live_on_track"] == sel["live_on_track"]
    assert again["gate"]["ace_v3"]["1"]["status"] == "fails"
    # The hindcast summary stays in the DB for later runs.
    later = ls.select_for_run(con, run_id="fc_2", n_questions=N_Q, cap_usd=50,
                              candidates=list(pl.BATCH3_LANES), opus_fallback=FB, hindcast_path=None,
                              explore_cap_usd=0.5, n_by_track=NBT)
    assert later["lanes"] == sel["lanes"]
    con.close()


def test_order_for_cap_follows_the_rank(monkeypatch):
    from forecaster.providers import ModelSpec

    flash = ModelSpec(name="f", provider="google", model_id="gemini-3.8-flash")
    opus = ModelSpec(name="o", provider="anthropic", model_id="claude-opus-5-5")
    pl.set_selection({"decisions": {"ace_short": {"rank": 1}, "ace_movecall": {"rank": 2}}})
    pairs = [(opus, "ace_v2b"), (flash, "ace_movecall"), (flash, "ace_short"), (flash, "ace_v2a")]
    assert [(p[0].provider, p[1]) for p in pl.order_for_cap(pairs)] == [
        ("google", "ace_v2a"), ("google", "ace_short"), ("google", "ace_movecall"), ("anthropic", "ace_v2b")]


def test_fetch_hindcast_summary_trusts_only_our_own_main_runs():
    from scripts.ci.fetch_hindcast_summary import trusted_runs

    runs = [
        {"id": 1, "event": "pull_request", "head_branch": "main", "conclusion": "success",
         "created_at": "2026-12-02", "head_repository": {"full_name": "fork/pythia"}},
        {"id": 2, "event": "workflow_dispatch", "head_branch": "main", "conclusion": "success",
         "created_at": "2026-12-01", "head_repository": {"full_name": "kwyjad/pythia"}},
        {"id": 3, "event": "workflow_dispatch", "head_branch": "other", "conclusion": "success",
         "created_at": "2026-12-03", "head_repository": {"full_name": "kwyjad/pythia"}},
        {"id": 4, "event": "workflow_dispatch", "head_branch": "main", "conclusion": "failure",
         "created_at": "2026-12-04", "head_repository": {"full_name": "kwyjad/pythia"}},
    ]
    assert [r["id"] for r in trusted_runs(runs, "kwyjad/pythia")] == [2]


def test_fetch_hindcast_summary_falls_back_to_the_pinned_copy(tmp_path, monkeypatch):
    """With no artifact the committed copy is used, and the selection records
    that it read it. Since 8 Dec 2026 the copy is the rescored merge of runs
    47839033146 (7 Dec) and 46430691859 (30 Nov)."""
    from scripts.ci import fetch_hindcast_summary as fh
    from forecaster.lane_selection import _hindcast_source

    monkeypatch.setattr(fh, "fetch", lambda repo, out: {"found": False, "reason": "expired"})
    out = tmp_path / "latest"
    assert fh.main(["--repo", "kwyjad/pythia", "--out-dir", str(out)]) == 0
    assert fh.summary_has_rows(out / "hindcast_summary.csv")
    src = _hindcast_source(str(out / "hindcast_summary.csv"))
    assert src == {"source": "pinned", "gh_run_id": "47839033146"}
    assert _hindcast_source(None) == {"source": "db_only"}


def test_the_pinned_summary_carries_the_columns_the_selection_reads():
    import csv

    from scripts.ci.fetch_hindcast_summary import PINNED_DIR

    rows = list(csv.DictReader((PINNED_DIR / "hindcast_summary.csv").open(encoding="utf-8")))
    assert rows and {"variant", "model", "track", "rps_diff_vs_v2b", "v2b_lo90", "v2b_hi90",
                     "n_pairs_vs_v2b", "n_questions", "vs_ref_pool_v2_breaks", "vs_ref_pool_v2_breaks_lo90",
                     "vs_ref_pool_v2_breaks_hi90", "vs_ref_pool_v2_breaks_n"} <= set(rows[0])
    # Every lane the hindcast can judge has gate evidence on both tracks.
    have = {(r["variant"], r["track"]) for r in rows if r.get("vs_ref_pool_v2_breaks_n")}
    for v in ("ace_v2a", "ace_v2b", "ace_movecall", "ace_dated", "ace_hitrates", "ace_short",
              "ace_short_low", "ace_count_history", "ace_v3"):
        assert (v, "1") in have and (v, "2") in have, v


def test_blind_report_pairs_against_the_full_prompt():
    good = [0, 0, 0, 1, 0, 0, 0]
    bad = [1, 0, 0, 0, 0, 0, 0]
    cells = {(f"q{i}", 1): {"ace_v2b": (good, 3), "ace_blind_numbers": (good, 3), "ace_blind_text": (bad, 3)}
             for i in range(5)}
    rep = pv.blind_report(cells)
    assert rep["numbers_minus_full"]["mean"] == pytest.approx(0.0)
    assert rep["text_minus_full"]["mean"] > 0
    assert 0 < rep["pool_minus_full"]["mean"] < rep["text_minus_full"]["mean"]
    assert rep["numbers_minus_full"]["n_pairs"] == 5
    assert rep["error_corr_blind_lanes"]["n"] == 5


def test_a_call_with_tokens_and_no_price_is_priced_from_its_tokens():
    # A batch replay or a call_chat_ms result carries tokens and no cost_usd;
    # read as free, the 30 Nov 2026 hindcast stored $0 on every row.
    from forecaster.prompt_variants import usage_cost

    u = {"prompt_tokens": 10_000, "completion_tokens": 2_000}
    priced = usage_cost("claude-opus-5-5", u)
    assert priced > 0
    assert usage_cost("claude-opus-5-5", {**u, "service_tier": "batch"}) == pytest.approx(priced / 2)
    assert usage_cost("claude-opus-5-5", {**u, "cost_usd": 0.5}) == 0.5
    assert usage_cost("claude-opus-5-5", None) == 0.0


def test_a_partial_newest_hindcast_keeps_older_evidence_for_other_lanes(tmp_path):
    import csv as _csv

    from scripts.ci import fetch_hindcast_summary as fh

    def write(d, rows):
        d.mkdir(parents=True, exist_ok=True)
        with (d / "hindcast_summary.csv").open("w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    new, old = tmp_path / "new", tmp_path / "old"
    write(new, [{"variant": "ace_v3", "model": "m", "track": "all", "rps_diff_vs_v2b": "0.001"},
                {"variant": "ace_v2b", "model": "m", "track": "all", "rps_diff_vs_v2b": ""}])
    write(old, [{"variant": "ace_movecall", "model": "m", "track": "all", "rps_diff_vs_v2b": "-0.002"},
                {"variant": "ace_v2b", "model": "m", "track": "all", "rps_diff_vs_v2b": "x"}])
    assert fh.merge_older(new, old) == 1
    rows = list(_csv.DictReader((new / "hindcast_summary.csv").open()))
    assert {r["variant"] for r in rows} == {"ace_v3", "ace_v2b", "ace_movecall"}
    assert [r for r in rows if r["variant"] == "ace_v2b"][0]["rps_diff_vs_v2b"] == ""   # newest wins


def test_older_gate_evidence_on_more_break_pairs_wins_the_merge(tmp_path):
    import csv as _csv

    from scripts.ci import fetch_hindcast_summary as fh

    def write(d, rows):
        d.mkdir(parents=True, exist_ok=True)
        with (d / "hindcast_summary.csv").open("w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    cols = {"vs_ref_pool_v2_breaks": "", "vs_ref_pool_v2_breaks_n": ""}
    new, old = tmp_path / "new", tmp_path / "old"
    write(new, [{"variant": "ace_v2b", "model": "m", "track": "1", **cols, "tag": "new"},
                {"variant": "ace_v3", "model": "m", "track": "1", "vs_ref_pool_v2_breaks": "0.01",
                 "vs_ref_pool_v2_breaks_n": "20", "tag": "new"}])
    write(old, [{"variant": "ace_v2b", "model": "m", "track": "1", "vs_ref_pool_v2_breaks": "0.002",
                 "vs_ref_pool_v2_breaks_n": "30", "tag": "old"},
                {"variant": "ace_v3", "model": "m", "track": "1", "vs_ref_pool_v2_breaks": "0.0",
                 "vs_ref_pool_v2_breaks_n": "12", "tag": "old"}])
    assert fh.merge_older(new, old) == 1
    rows = {r["variant"]: r for r in _csv.DictReader((new / "hindcast_summary.csv").open())}
    assert rows["ace_v2b"]["tag"] == "old"   # the newest run was never rescored
    assert rows["ace_v3"]["tag"] == "new"    # the newest carries evidence on more pairs
