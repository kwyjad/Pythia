# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""The ``ace_v2b`` prompt in Track 1 production (30 Dec 2026): what is sent, how
it is stamped, what is kept away from it, and what the lanes do beside it."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

import forecaster.cli as cli  # noqa: E402
import forecaster.prompts as prompts  # noqa: E402
from forecaster import prompt_lanes as pl  # noqa: E402
from forecaster.prompts import build_spd_prompt_v2  # noqa: E402
from forecaster.providers import ModelSpec  # noqa: E402
from pythia import conflict_prompt as cp  # noqa: E402
from pythia.db import schema as db_schema  # noqa: E402
from pythia.tools import family_recalibration as fr  # noqa: E402

MONTHS = ["2027-01", "2027-02", "2027-03", "2027-04", "2027-05", "2027-06"]
PROD = [0.05, 0.05, 0.1, 0.2, 0.3, 0.2, 0.1]
LANE = [0.01, 0.01, 0.01, 0.07, 0.6, 0.2, 0.1]
ANCHOR = {h: [0.02, 0.05, 0.2, 0.5, 0.15, 0.05, 0.03] for h in range(1, 7)}
QID = "SDN_ACE_FATALITIES_2027-01"
HS = {"regime_change_level": 1, "regime_change_score": 0.2, "regime_change_likelihood": 0.4,
      "regime_change_direction": "up", "regime_change_magnitude": 0.5, "regime_change_window": "month_1-3"}
HIST = {
    "type": "conflict_trajectory", "source": "ACLED", "as_of_ym": "2026-12",
    "fatalities": {"source": "ACLED", "last_month": {"ym": "2026-11", "value": 1207},
                   "trailing_3m_avg": 948, "prior_3m_avg": 698, "trend_pct": 35.8,
                   "trend_direction": "escalating",
                   "last_6m": [{"ym": f"2026-{m:02d}", "value": 800} for m in range(6, 12)]},
    "displacements": {"source": "IDMC", "last_month": None, "note": "none"},
}


def _data(**extra):
    d = {
        "anchor_block": pl.ANCHOR_BLOCK_START + "  Level: 1,207 deaths in November 2026\n" + pl.ANCHOR_BLOCK_END,
        "block_version": pl.LANE_BLOCK_VERSION, "anchor_spds": ANCHOR,
        "level_ym": "2026-11", "level_value": 1207.0,
        "change_lines": "  Last twelve months: 2025-12 700, 2026-11 1,207\n",
    }
    d.update(extra)
    return d


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    for k in ("PYTHIA_PRIOR_ANCHOR_SPD", "PYTHIA_RC_SHIFT_SHARE", "PYTHIA_RC_SHIFT_GUIDANCE",
              "PYTHIA_ADVICE_EXPERIMENT_SHARE", "PYTHIA_PROMPT_LANES", "PYTHIA_ACE_T1_PROMPT",
              "PYTHIA_FAMILY_RECALIBRATION_MODE", "PYTHIA_BATCH_MODE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PYTHIA_PROMPT_V3_ORDER", "1")
    monkeypatch.setenv("PYTHIA_ADVERSARIAL_WITHHELD_SHARE", "0")
    monkeypatch.setenv("PYTHIA_TEST_MODE", "1")
    monkeypatch.chdir(tmp_path)
    cp.clear_active()
    pl.set_selection(None)
    fr.reset_factor_cache()
    yield
    cp.clear_active()
    pl.set_selection(None)
    fr.reset_factor_cache()


def _q(hz="ACE", metric="FATALITIES"):
    return {"question_id": f"SDN_{hz}_{metric}_2027-01", "iso3": "SDN", "hazard_code": hz, "metric": metric,
            "resolution_source": "ACLED", "wording": "w", "window_start_date": "2027-01-01",
            "target_months": "2027-06"}


def _build(track=1, hz="ACE", metric="FATALITIES"):
    return build_spd_prompt_v2(_q(hz, metric), HIST, HS, {}, {}, track=track, return_parts=True)


# ---------------------------------------------------------------------------
# The switch and its scope
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value,expected", [
    (None, cp.LEGACY), ("", cp.LEGACY), ("legacy", cp.LEGACY), ("v2b", cp.V2B), ("V2B", cp.V2B),
    ("nonsense", cp.LEGACY)])
def test_the_code_default_is_the_old_prompt(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv(cp.ENV, value)
    assert cp.configured() == expected


def test_both_production_workflows_send_the_new_prompt_and_set_the_caps():
    root = Path(__file__).resolve().parents[2] / ".github" / "workflows"
    for wf in ("pythia_pipeline_stage.yml", "run_horizon_scanner.yml"):
        text = (root / wf).read_text(encoding="utf-8")
        assert 'PYTHIA_ACE_T1_PROMPT: "v2b"' in text, wf
        assert 'PYTHIA_PROMPT_LANES_MAX_USD: "8"' in text, wf
        assert 'PYTHIA_PROMPT_LANES_EXPLORE_USD: "1.5"' in text, wf


@pytest.mark.parametrize("track,hz,metric", [
    (2, "ACE", "FATALITIES"), (1, "ACE", "PA"), (1, "FL", "PA"), (1, "DR", "PHASE3PLUS_IN_NEED"),
    (1, "TC", "PA")])
def test_nothing_else_changes_with_the_switch_on(monkeypatch, track, hz, metric):
    assert not cp.applies(hz, metric, track)
    off = _build(track, hz, metric)
    monkeypatch.setenv(cp.ENV, "v2b")
    assert not cp.applies(hz, metric, track)
    assert _build(track, hz, metric) == off


def test_the_new_prompt_is_the_transform_the_lane_and_the_hindcast_use(monkeypatch):
    base = _build()
    monkeypatch.setattr(pl, "variant_data", lambda con, **k: _data())
    monkeypatch.setattr(cli, "_with_db", lambda fn: fn(None))
    out = cli.rewrite_conflict_prompt(_q(), _build)
    assert out["version"] == cp.V2B, out["reason"]
    assert out["legacy"] == base
    assert out["prompt"] == pl.build_variant_prompt(*base, "ace_v2b", _data())[:2]
    assert out["prompt"] != base and cp.V2B_MARKER in "".join(out["prompt"])


@pytest.mark.parametrize("data,why", [
    ({"anchor_block": None, "anchor_reason": "no ACLED month"}, "no_anchor_block"),
    ({"change_lines": None, "change_reason": "fewer than twelve months"}, "trend_lines"),
])
def test_a_rewrite_that_cannot_be_made_whole_is_not_made(monkeypatch, data, why):
    base = _build()
    monkeypatch.setattr(pl, "variant_data", lambda con, **k: _data(**data))
    monkeypatch.setattr(cli, "_with_db", lambda fn: fn(None))
    out = cli.rewrite_conflict_prompt(_q(), _build)
    assert out["version"] == cp.LEGACY and why in out["reason"]
    assert out["prompt"] == out["legacy"] == base
    assert cp.active(QID) is None


def test_a_half_applied_rewrite_is_refused_when_production_wording_moves(monkeypatch):
    # Someone edits the hazard guidance: the transform no longer finds it.
    monkeypatch.setattr(pl, "variant_data", lambda con, **k: _data())
    monkeypatch.setattr(cli, "_with_db", lambda fn: fn(None))

    def moved():
        p, s = _build()
        old, new = pl.STEP3_OLD, pl.STEP3_OLD.replace(" ", "  ", 1)
        assert old in p + s
        return p.replace(old, new), s.replace(old, new)

    out = cli.rewrite_conflict_prompt(_q(), moved)
    assert out["version"] == cp.LEGACY and "step3" in out["reason"]
    assert out["prompt"] == moved()


# ---------------------------------------------------------------------------
# Stamps, and what must not reach the new prompt
# ---------------------------------------------------------------------------

def _activate():
    cp.set_active(QID, {"block_version": pl.LANE_BLOCK_VERSION, "anchor_spds": ANCHOR})


def test_the_stamps_differ_from_the_old_prompts():
    q = _q()
    assert prompts.rc_guidance_version(track=1, question_id=QID) is None
    _activate()
    assert prompts.rc_guidance_version(track=1, question_id=QID) == cp.RC_GUIDANCE_V2B
    assert prompts.rc_guidance_version(track=2, question_id=QID) is None
    assert prompts.prior_anchor_block_version(q) == "prior_anchor_v3_refpool"
    assert cp.RC_GUIDANCE_V2B not in (None, prompts.RC_SHIFT_GUIDANCE_VERSION)


def test_the_regime_change_split_test_loses_the_question(monkeypatch):
    monkeypatch.setenv("PYTHIA_RC_SHIFT_SHARE", "1.0")
    assert prompts.rc_shift_arm(QID) == "shift"
    shifted = _build()
    _activate()
    assert prompts.rc_shift_arm(QID) is None
    monkeypatch.setenv("PYTHIA_RC_SHIFT_SHARE", "0")
    plain = _build()
    monkeypatch.setenv("PYTHIA_RC_SHIFT_SHARE", "1.0")
    assert _build() == plain != shifted


@pytest.mark.parametrize("fitted", [
    [("prior_anchor_v1", None)],
    [("prior_anchor_v2", None)],
    [("prior_anchor_v1", None), ("prior_anchor_v2", None), ("prior_anchor_v2", "shift_v1")],
    [(None, None), ("prior_anchor_v2", "shift_v1")],
])
def test_factors_fitted_on_the_old_prompt_are_never_applied(monkeypatch, fitted):
    # The real lookup, exact version first and then the version group.
    monkeypatch.setenv("PYTHIA_FAMILY_RECALIBRATION_MODE", "apply")
    fams = {n: fr._family(n) for n in ("claude-opus-5-5", "gemini-3.8-flash")}
    assert all(fams.values())
    factors = {(fam, "ACE", "FATALITIES", "spd", fr.block_version_group(b), g): {1: 0.9, 2: 1.1, 3: 1.0}
               for fam in fams.values() for b, g in fitted}
    monkeypatch.setattr(fr, "_load_factors", lambda db_url=None: ("2026-12", factors))
    _activate()
    for name in fams:
        info = fr.lookup(name, "ACE", "FATALITIES",
                         base_rate_block_version=prompts.prior_anchor_block_version(_q()),
                         rc_guidance=prompts.rc_guidance_version(track=1, question_id=QID))
        assert info["mode"] == "auto_shadow"
    assert fr.block_version_group("prior_anchor_v3_refpool") not in {fr.block_version_group(b) for b, _g in fitted}


def test_relative_recalibration_never_applies_a_correction():
    from pythia.tools import relative_recalibration as rr

    root = Path(__file__).resolve().parents[2]
    for wf in ("pythia_pipeline_stage.yml", "run_horizon_scanner.yml"):
        for line in (root / ".github" / "workflows" / wf).read_text(encoding="utf-8").splitlines():
            if "PYTHIA_RELATIVE_RECALIBRATION" in line and ":" in line and not line.strip().startswith("#"):
                assert "apply" not in line
    assert rr.relative_mode() in ("off", "shadow")


def test_advice_measured_under_the_old_prompt_is_not_shown_beside_the_new(monkeypatch):
    findings = {"n_questions": 400, "prior": {"x": 1}, "buckets": {"y": 1}}
    seen = {}
    monkeypatch.setattr(prompts, "_advice_rows", lambda *a, **k: {"claude-opus-5-5": findings})

    def fake_render(f, **k):
        seen.update(k)
        return "ADVICE"

    monkeypatch.setattr(prompts, "render_advice_observations", fake_render)
    prompts._structured_member_advice("ACE", "FATALITIES", "claude-opus-5-5", cp.RC_GUIDANCE_V2B)
    dropped = {k: v for k, v in seen.items() if k.startswith("drop")}
    assert dropped.get("drop_prior") is True and dropped.get("drop_buckets") is True


# ---------------------------------------------------------------------------
# Through the forecaster
# ---------------------------------------------------------------------------

def _seed(db: Path, track=1):
    con = duckdb.connect(str(db))
    try:
        db_schema.ensure_schema(con)
        con.execute(
            """INSERT INTO questions (question_id, hs_run_id, scenario_ids_json, iso3, hazard_code, metric,
                target_month, window_start_date, window_end_date, wording, status, pythia_metadata_json, track)
               VALUES (?, '', '[]', 'SDN', 'ACE', 'FATALITIES', '2027-06', '2027-01-01', NULL, 'q', 'active',
                       NULL, ?)""", [QID, track])
        return con.execute("SELECT * FROM questions WHERE question_id = ?", [QID]).fetchone()
    finally:
        con.close()


def _patch(monkeypatch, seen, *, mode="v2b", lanes="", data=None):
    monkeypatch.setenv("PYTHIA_SPD_V2_WRITE_BOTH", "1")
    monkeypatch.setenv("PYTHIA_SPD_V2_DUAL_RUN", "0")
    monkeypatch.setenv(cp.ENV, mode)
    monkeypatch.setenv("PYTHIA_PROMPT_LANES", lanes)
    monkeypatch.setenv("PYTHIA_PROMPT_LANES_MAX_USD", "100")
    monkeypatch.setenv("PYTHIA_ANCHORED_POOL", "0")
    monkeypatch.setattr(cli, "load_hs_triage_entry", lambda *a, **k: dict(HS))
    monkeypatch.setattr(cli, "_build_history_summary", lambda *a, **k: dict(HIST))
    monkeypatch.setattr(cli, "_load_research_json", lambda *a, **k: {})
    monkeypatch.setattr(cli, "_load_structured_data", lambda *a, **k: {})
    monkeypatch.setattr(pl, "variant_data", lambda con, **k: _data(**(data or {})))

    async def fake_call(ms, prompt, **kwargs):
        seen.append({"name": ms.name, "prompt": prompt, "key": kwargs.get("prompt_cache_key"),
                     "prefix": kwargs.get("cache_prefix")})
        vec = LANE if "__lane_" in ms.name else PROD
        body = {"spds": {m: {"probs": vec} for m in MONTHS},
                "reasoning_trace": {"prior": {"spd": ANCHOR[1]}, "updates": []}}
        return json.dumps(body), {"total_tokens": 10, "elapsed_ms": 5, "cost_usd": 0.001}, None, ms

    monkeypatch.setattr(cli, "_call_spd_model_for_spec", fake_call)
    specs = [
        ModelSpec(name="gemini-3.8-flash", provider="google", model_id="gemini-3.8-flash", active=True,
                  purpose="spd_v2"),
        ModelSpec(name="claude-opus-5-5", provider="anthropic", model_id="claude-opus-5-5", active=True,
                  purpose="spd_v2", thinking="high"),
        ModelSpec(name="gpt-6.1-sol", provider="openai", model_id="gpt-6.1-sol", active=True, purpose="spd_v2"),
    ]
    monkeypatch.setattr(cli, "DEFAULT_ENSEMBLE", specs)
    monkeypatch.setattr(cli, "SPD_ENSEMBLE", specs)
    monkeypatch.setattr(cli, "TRACK2_MODEL_SPEC", ModelSpec(
        name="track2_flash", provider="google", model_id="gemini-3.8-flash", active=True, purpose="track2_spd"))
    for k, v in {"spent_usd": 0.0, "dropped": [], "written": 0, "unfinished": 0, "skipped_no_anchor": 0,
                 "calls": 0, "by_variant": {}, "skipped": [], "dated_items": [], "dated_checks": []}.items():
        cli._LANE_STATE[k] = v


def _run(tmp_path, monkeypatch, run="fc_1", track=1, row=None, **kw):
    db = tmp_path / "c.duckdb"
    monkeypatch.setenv("PYTHIA_DB_URL", f"duckdb:///{db}")
    row = row or _seed(db, track)
    seen: list = []
    _patch(monkeypatch, seen, **kw)
    ask = cli._run_track2_spd_for_question if track == 2 else cli._run_spd_for_question
    asyncio.run(ask(run, row))
    return db, row, seen


def _rows(db, sql, params=()):
    con = duckdb.connect(str(db))
    try:
        return con.execute(sql, list(params)).fetchall()
    finally:
        con.close()


def test_every_member_is_sent_the_new_prompt_and_is_still_a_member(tmp_path, monkeypatch):
    db, _row, seen = _run(tmp_path, monkeypatch)
    members = [c for c in seen if "__lane_" not in c["name"]]
    assert len(members) == 3 and len({c["prompt"] for c in members}) == 1
    assert cp.V2B_MARKER in members[0]["prompt"]
    keys = {c["key"] for c in members if c["key"]}
    assert keys <= {"pythia:spd_v2:ACE:FATALITIES:t1:ace_v2b"}
    rows = _rows(db, "SELECT DISTINCT model_name, prompt_variant, base_rate_block_version, rc_guidance "
                     "FROM forecasts_raw WHERE run_id = 'fc_1' AND model_name NOT LIKE 'ensemble%'")
    assert {r[0] for r in rows} == {"gemini-3.8-flash", "claude-opus-5-5", "gpt-6.1-sol"}
    assert {r[1:] for r in rows} == {(None, "prior_anchor_v3_refpool", cp.RC_GUIDANCE_V2B)}
    from pythia.forecast_names import is_non_member

    assert not any(is_non_member(r[0]) for r in rows)
    agg = _rows(db, "SELECT probability FROM forecasts_ensemble WHERE run_id = 'fc_1' AND month_index = 1 "
                    "AND model_name = 'ensemble_mean_v2' ORDER BY bucket_index")
    assert [r[0] for r in agg] == pytest.approx(PROD, abs=1e-6)


def test_the_trace_is_checked_against_the_block_the_member_was_shown(tmp_path, monkeypatch):
    db, _row, _seen = _run(tmp_path, monkeypatch)
    trace = json.loads(_rows(db, "SELECT reasoning_trace_json FROM forecasts_raw WHERE run_id = 'fc_1' "
                                 "AND model_name = 'claude-opus-5-5' LIMIT 1")[0][0])
    check = trace.get("prior_anchor_check") or {}
    # The member copied ANCHOR[1], the reference pool it was shown.
    assert check["version"] == "prior_anchor_v3_refpool" and check["js_distance"] == 0


def test_a_question_that_keeps_the_old_prompt_does_so_whole_and_is_counted(tmp_path, monkeypatch):
    db, _row, seen = _run(tmp_path, monkeypatch, data={"anchor_block": None, "anchor_reason": "no ACLED month"})
    assert len({c["prompt"] for c in seen}) == 1 and cp.V2B_MARKER not in seen[0]["prompt"]
    assert {c["key"] for c in seen if c["key"]} <= {"pythia:spd_v2:ACE:FATALITIES:t1"}
    guidance = _rows(db, "SELECT DISTINCT rc_guidance FROM forecasts_raw WHERE run_id = 'fc_1' "
                         "AND model_name = 'claude-opus-5-5'")
    assert guidance == [(None,)]
    con = duckdb.connect(str(db))
    try:
        counts = cp.run_counts(con, "fc_1")
    finally:
        con.close()
    assert (counts["n"], counts["v2b"], counts["legacy"]) == (1, 0, 1)
    assert "no_anchor_block" in counts["reasons"][QID]
    from scripts.debug_bundle.health_extra import conflict_prompt_check

    line = conflict_prompt_check(counts)
    assert line["status"] == "WARN" and QID in line["detail"]
    assert conflict_prompt_check({"n": 14, "v2b": 14, "legacy": 0, "reasons": {}})["status"] == "OK"
    assert conflict_prompt_check({})["status"] == "N/A"


def test_legacy_sends_the_old_prompt_byte_for_byte_and_records_nothing(tmp_path, monkeypatch):
    db, row, old = _run(tmp_path, monkeypatch, mode="legacy")
    _db, _r, unset = _run(tmp_path, monkeypatch, run="fc_2", row=row, mode="")
    assert {c["prompt"] for c in old} == {c["prompt"] for c in unset}
    assert not _rows(db, "SELECT 1 FROM information_schema.tables WHERE table_name = ?", [cp.TABLE])


def test_the_lanes_start_from_the_old_prompt_and_none_is_paid_for_twice(tmp_path, monkeypatch):
    lanes = "ace_v2b,ace_short,ace_count_history,ace_legacy"
    _db, row, before = _run(tmp_path, monkeypatch, mode="legacy", lanes=lanes)
    db, _r, after = _run(tmp_path, monkeypatch, run="fc_2", row=row, lanes=lanes)
    b = {c["name"]: c for c in before}
    a = {c["name"]: c for c in after}
    for name in ("claude-opus-5-5__lane_ace_short", "claude-opus-5-5__lane_ace_count_history",
                 "gemini-3.8-flash__lane_ace_short"):
        assert name in a and a[name]["prompt"] == b[name]["prompt"], name
        assert a[name]["key"] == b[name]["key"], name
    # The lane production now sends does not run; the old prompt does, on Claude.
    assert "claude-opus-5-5__lane_ace_v2b" in b and "claude-opus-5-5__lane_ace_v2b" not in a
    assert "gemini-3.8-flash__lane_ace_v2b" not in a and "gemini-3.8-flash__lane_ace_legacy" not in a
    assert not any(n.endswith("ace_legacy") for n in b)
    assert a["claude-opus-5-5__lane_ace_legacy"]["prompt"] == b["claude-opus-5-5"]["prompt"]
    # The new production prompt is the text the lane was sent before.
    assert a["claude-opus-5-5"]["prompt"] == b["claude-opus-5-5__lane_ace_v2b"]["prompt"]
    stamp = _rows(db, "SELECT DISTINCT prompt_variant, rc_guidance FROM forecasts_raw WHERE run_id = 'fc_2' "
                      "AND model_name = 'claude-opus-5-5__lane_ace_legacy'")
    assert stamp == [("ace_legacy", None)]


def test_the_collect_stage_reads_the_prompt_back_and_does_not_rebuild_it(tmp_path, monkeypatch):
    db, row, submit = _run(tmp_path, monkeypatch, lanes="ace_legacy")
    # A day later the data has moved: a rebuilt prompt would differ.
    seen: list = []
    _patch(monkeypatch, seen, lanes="ace_legacy", data={"level_value": 9.0, "change_lines": "  moved\n"})
    monkeypatch.setattr(cli, "_build_history_summary", lambda *a, **k: {})
    monkeypatch.setattr(cli, "_batch_collect_active", lambda: True)
    asyncio.run(cli._run_spd_for_question("fc_1", row))
    want = {c["name"]: c["prompt"] for c in submit}
    got = {c["name"]: c["prompt"] for c in seen}
    assert got["claude-opus-5-5"] == want["claude-opus-5-5"]
    if "claude-opus-5-5__lane_ace_legacy" in got:
        assert got["claude-opus-5-5__lane_ace_legacy"] == want["claude-opus-5-5__lane_ace_legacy"]
    assert _rows(db, "SELECT DISTINCT rc_guidance FROM forecasts_raw WHERE run_id = 'fc_1' "
                     "AND model_name = 'claude-opus-5-5'") == [(cp.RC_GUIDANCE_V2B,)]


def test_a_collect_with_no_stored_prompt_does_not_claim_the_new_one(tmp_path, monkeypatch):
    db = tmp_path / "c.duckdb"
    monkeypatch.setenv("PYTHIA_DB_URL", f"duckdb:///{db}")
    row = _seed(db)
    seen: list = []
    _patch(monkeypatch, seen)
    monkeypatch.setattr(cli, "_batch_collect_active", lambda: True)
    asyncio.run(cli._run_spd_for_question("fc_9", row))
    assert seen and all(cp.V2B_MARKER not in c["prompt"] for c in seen)
    assert _rows(db, "SELECT DISTINCT rc_guidance FROM forecasts_raw WHERE model_name = 'claude-opus-5-5'") == [(None,)]


def test_track2_is_sent_its_own_prompt(tmp_path, monkeypatch):
    db, row, on = _run(tmp_path, monkeypatch, track=2)
    _db, _r, off = _run(tmp_path, monkeypatch, run="fc_2", row=row, track=2, mode="legacy")
    assert on and [c["prompt"] for c in on] == [c["prompt"] for c in off]
    assert not _rows(db, "SELECT 1 FROM information_schema.tables WHERE table_name = ?", [cp.TABLE])


# ---------------------------------------------------------------------------
# The ace_v2b answer, wherever it is
# ---------------------------------------------------------------------------

def test_the_reference_answer_is_the_lane_in_december_and_production_in_january():
    con = duckdb.connect()
    con.execute("CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT, "
                "rc_guidance TEXT, prompt_variant TEXT)")
    con.execute("CREATE TABLE scores (run_id TEXT, question_id TEXT, horizon_m INT, score_type TEXT, "
                "model_name TEXT, value DOUBLE)")
    con.execute("INSERT INTO forecasts_raw VALUES "
                "('dec','q','claude-opus-5-5',NULL,NULL),"
                "('dec','q','claude-opus-5-5__lane_ace_v2b',NULL,'ace_v2b'),"
                f"('jan','q','claude-opus-5-5','{cp.RC_GUIDANCE_V2B}',NULL),"
                f"('jan','q','gpt-6.1-sol','{cp.RC_GUIDANCE_V2B}',NULL),"
                "('jan','q','claude-opus-5-5__lane_ace_legacy',NULL,'ace_legacy')")
    con.executemany("INSERT INTO scores VALUES (?, 'q', 1, 'crps', ?, ?)", [
        ("dec", "claude-opus-5-5", 0.9), ("dec", "claude-opus-5-5__lane_ace_v2b", 0.1),
        ("jan", "claude-opus-5-5", 0.8), ("jan", "claude-opus-5-5__raw", 0.2),
        ("jan", "claude-opus-5-5__lane_ace_legacy", 0.7), ("jan", "gpt-6.1-sol", 0.3)])
    got = con.execute(f"SELECT run_id, base_model, value FROM {cp.v2b_reference_sql(con)} ORDER BY 1, 2").fetchall()
    assert got == [("dec", "claude-opus-5-5", 0.1), ("jan", "claude-opus-5-5", 0.2), ("jan", "gpt-6.1-sol", 0.3)]


def test_the_reference_reads_a_database_from_before_the_columns():
    con = duckdb.connect()
    con.execute("CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT)")
    con.execute("CREATE TABLE scores (run_id TEXT, question_id TEXT, horizon_m INT, score_type TEXT, "
                "model_name TEXT, value DOUBLE)")
    assert con.execute(f"SELECT * FROM {cp.v2b_reference_sql(con)}").fetchall() == []
