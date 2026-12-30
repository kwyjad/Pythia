# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""End-to-end runner tests: model mocked, temp DuckDB, bundle-dir fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

import interpreter.run as run_mod
from interpreter.run import parse_model_json, run_interpreter

QID = "ETH_ACE_FATALITIES_2026-08"
FC_RUN = "fc_2000"


# ---------------------------------------------------------------------------
# Bundle fixtures (load_pack accepts a directory)
# ---------------------------------------------------------------------------


@pytest.fixture
def current_bundle(tmp_path: Path) -> Path:
    root = tmp_path / "current_bundle"
    (root / "questions").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({
        "bundle_kind": "current_run_analysis",
        "run_id": FC_RUN,
        "hs_run_id": "hs_2",
        "n_questions": 1,
    }), encoding="utf-8")
    (root / "ANALYST_GUIDE.md").write_text("# guide", encoding="utf-8")
    (root / "attention_index.csv").write_text(
        "question_id,iso3,hazard_code,metric,score_family,js_vs_baserate,"
        "log_ev_ratio,eiv_nominal,eiv_per_100k,rc_level,rc_score,"
        "attention_rank,baserate_source,record_path\n"
        f"{QID},ETH,ACE,FATALITIES,spd,0.3466,1.2,200000,180,2,0.24,1.0,"
        f"acled_monthly_fatalities:6m,questions/{QID}.json\n",
        encoding="utf-8",
    )
    (root / "deltas.json").write_text('{"previous_run_id": null, "note": "first cycle"}',
                                      encoding="utf-8")
    (root / "blind_spots.json").write_text('{"standing_caveats": []}', encoding="utf-8")
    (root / "questions" / f"{QID}.json").write_text(json.dumps({
        "question": {"question_id": QID},
        "bucket_labels": {"1": "0", "2": "1-<5", "3": "5-<25", "4": "25-<100",
                          "5": "100-<500", "6": "500-<1000", "7": ">=1000"},
        "ensemble": {
            "ensemble_mean_v2": {
                "months": {"1": {"1": 0.1, "2": 0.1, "3": 0.1, "4": 0.4,
                                 "5": 0.2, "6": 0.05, "7": 0.05}},
            },
        },
    }), encoding="utf-8")
    return root


@pytest.fixture
def scored_bundle(tmp_path: Path) -> Path:
    root = tmp_path / "scored_bundle"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({
        "bundle_kind": "scored_forecast_analysis",
        "generated_at": "2026-08-08T00:00:00+00:00",
        "n_scored_questions": 4,
    }), encoding="utf-8")
    (root / "digest.md").write_text("# digest", encoding="utf-8")
    (root / "rollups.csv").write_text(
        "hazard_code,metric,score_family,model_name,score_type,n_samples,"
        "n_questions,mean_value,median_value,climatology_mean,skill_vs_climatology\n"
        "ACE,FATALITIES,spd,ensemble_bayesmc_v2,brier,10,5,0.4,0.35,0.8,0.5\n"
        "ACE,FATALITIES,spd,__ext_climatology,brier,10,5,0.8,0.8,0.8,0.0\n",
        encoding="utf-8",
    )
    return root


def _content(kind: str) -> dict:
    content = {
        "schema_version": "1",
        "template_version": "v1",
        "kind": kind,
        "headline": "One risk stands out this month.",
        "attention": [{
            "rank": 1,
            "reason_code": "base_rate_deviation",
            "iso3": "ETH",
            "hazard_code": "ACE",
            "metric": "FATALITIES",
            "category": "worsening",
            "hazard_family": "conflict",
            "question_ids": [QID],
            "why_it_stands_out": "The ensemble moved {{fig:js_vs_baserate}} from its base rate, with a modal outcome of {{fig:modal_bucket_label}} fatalities.",
            "falsifier": "A dry run of weeks through the season would show this call to be wrong.",
            "decision_point": {"action": "Decide whether to preposition stock.", "deadline_month": "2026-09", "basis": "peak_horizon"},
            "lead_time_months": 2,
        }],
        "performance": {
            "plain_summary": "The system beat its base rate.",
        },
        "blind_spots": ["Impact reporting is thin."],
    }
    if kind == "scored":
        content.pop("attention")
        # The scored pack provides the skill figure; a combined run may only
        # reference it once a scored interpretation's figures are stored.
        content["performance"]["skill_statement"] = (
            "Skill against climatology was {{fig:skill_brier_spd}}."
        )
    if kind == "current":
        content.pop("performance")
    return content


@pytest.fixture
def mock_model(monkeypatch):
    """Patch the model seam; returns a recorder with .calls and .response."""
    class Recorder:
        def __init__(self):
            self.calls: list[str] = []
            self.response = json.dumps(_content("combined"))

    rec = Recorder()

    def _fake_call(prompt: str, model_ref: str):
        rec.calls.append(prompt)
        return rec.response, {"prompt_tokens": 1000, "completion_tokens": 200}, ""

    monkeypatch.setattr(run_mod, "_call_model", _fake_call)
    monkeypatch.setattr(run_mod, "_log_llm_call", lambda **kw: None)
    monkeypatch.delenv("PYTHIA_TEST_MODE", raising=False)
    return rec


def _rows(db: Path):
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.execute(
            "SELECT kind, version, status, content_md, figures_json, "
            "model_name, thinking_level FROM interpretations "
            "ORDER BY created_at, version"
        ).fetchall()
    finally:
        con.close()


class TestParseModelJson:
    def test_plain_fenced_and_prefixed(self):
        obj = {"a": 1}
        assert parse_model_json(json.dumps(obj)) == obj
        assert parse_model_json(f"```json\n{json.dumps(obj)}\n```") == obj
        assert parse_model_json(f"Here you go:\n{json.dumps(obj)} thanks") == obj
        assert parse_model_json("no json at all") is None
        assert parse_model_json("") is None


class TestRunner:
    def test_scored_then_combined(self, tmp_path, current_bundle, scored_bundle, mock_model):
        db = tmp_path / "p.duckdb"

        mock_model.response = json.dumps(_content("scored"))
        result = run_interpreter(db=str(db), kind="scored", pack_path=str(scored_bundle))
        assert result["status"] == "ok"

        combined = _content("combined")
        combined["performance"]["skill_statement"] = (
            "Skill against climatology was {{fig:skill_brier_spd}}."
        )
        mock_model.response = json.dumps(combined)
        result2 = run_interpreter(
            db=str(db), kind="combined", pack_path=str(current_bundle)
        )
        assert result2["status"] == "ok"

        rows = _rows(db)
        assert [(r[0], r[1], r[2]) for r in rows] == [
            ("scored", 1, "ok"), ("combined", 1, "ok"),
        ]
        # The combined prompt carried the stored scored interpretation.
        assert "scored-run interpretation already" in mock_model.calls[-1].replace("\n", " ") \
            or "already exists" in mock_model.calls[-1].replace("\n", " ")

        combined_md = rows[1][3]
        assert "{{fig:" not in combined_md
        # Per-question figure from the pack...
        assert "a long way from its usual pattern" in combined_md
        # ...modal bucket from the ensemble grid...
        assert "25-<100" in combined_md
        # ...and the performance figure from the SCORED interpretation's
        # stored figure map (the scored pack is not loaded here).
        assert "+50%" in combined_md
        assert rows[1][5] == "claude-opus-5-5"
        assert rows[1][6] == "high"

    def test_combined_without_scored_says_so(self, tmp_path, current_bundle, mock_model):
        db = tmp_path / "p.duckdb"
        # Without a stored scored interpretation there are no performance
        # figures to reference — the canned output mirrors the instructed
        # behaviour (plain statement, no placeholders). A skill placeholder
        # here would rightly fail the referential check.
        content = _content("combined")
        content["performance"] = {"plain_summary": "No forecast window has resolved yet."}
        mock_model.response = json.dumps(content)
        result = run_interpreter(db=str(db), kind="combined", pack_path=str(current_bundle))
        assert result["status"] == "ok"
        assert "NO scored run exists yet" in mock_model.calls[-1]

    def test_skip_then_force_new_version(self, tmp_path, current_bundle, mock_model):
        db = tmp_path / "p.duckdb"
        assert run_interpreter(db=str(db), kind="combined",
                               pack_path=str(current_bundle))["status"] == "ok"
        skipped = run_interpreter(db=str(db), kind="combined",
                                  pack_path=str(current_bundle))
        assert skipped["status"] == "skipped" and skipped["reason"] == "exists"
        assert len(mock_model.calls) == 1  # no second model call
        forced = run_interpreter(db=str(db), kind="combined",
                                 pack_path=str(current_bundle), force=True)
        assert forced["status"] == "ok" and forced["version"] == 2

    def test_dry_run_calls_nothing_stores_nothing(self, tmp_path, current_bundle, mock_model):
        db = tmp_path / "p.duckdb"
        out = tmp_path / "out"
        result = run_interpreter(
            db=str(db), kind="combined", pack_path=str(current_bundle),
            dry_run=True, out_dir=str(out),
        )
        assert result["reason"] == "dry_run"
        assert mock_model.calls == []
        assert (out / "prompt_combined.txt").exists()
        con = duckdb.connect(str(db), read_only=True)
        try:
            n = con.execute("SELECT COUNT(*) FROM interpretations").fetchone()[0]
        finally:
            con.close()
        assert n == 0

    def test_failed_generation_stored_and_inspectable(self, tmp_path, current_bundle, mock_model):
        db = tmp_path / "p.duckdb"
        mock_model.response = "I refuse to emit JSON."
        result = run_interpreter(db=str(db), kind="combined", pack_path=str(current_bundle))
        assert result["status"] == "failed_generation"
        rows = _rows(db)
        assert rows[0][2] == "failed_generation"

    def test_failed_validation_still_renders(self, tmp_path, current_bundle, mock_model):
        db = tmp_path / "p.duckdb"
        bad = _content("combined")
        del bad["headline"]
        mock_model.response = json.dumps(bad)
        result = run_interpreter(db=str(db), kind="combined", pack_path=str(current_bundle))
        assert result["status"] == "failed_validation"
        rows = _rows(db)
        assert rows[0][2] == "failed_validation"
        assert rows[0][3]  # content_md written so the failure is inspectable

    def test_prose_numeral_fails_validation_end_to_end(
        self, tmp_path, current_bundle, mock_model
    ):
        db = tmp_path / "p.duckdb"
        bad = _content("combined")
        bad["attention"][0]["why_it_stands_out"] = "Roughly 40,000 people affected."
        mock_model.response = json.dumps(bad)
        result = run_interpreter(db=str(db), kind="combined", pack_path=str(current_bundle))
        assert result["status"] == "failed_validation"
        assert not result["validation"]["checks"]["prose"]["passed"]

    def test_strict_mode_suppresses_publication_artifacts(
        self, tmp_path, current_bundle, mock_model, monkeypatch
    ):
        db = tmp_path / "p.duckdb"
        out = tmp_path / "out_strict"
        bad = _content("combined")
        bad["attention"][0]["why_it_stands_out"] = "Roughly 40,000 people affected."
        mock_model.response = json.dumps(bad)
        monkeypatch.setenv("PYTHIA_INTERPRETER_STRICT_VALIDATION", "1")
        result = run_interpreter(
            db=str(db), kind="combined", pack_path=str(current_bundle),
            out_dir=str(out),
        )
        assert result["status"] == "failed_validation"
        assert result["published"] is False
        assert not out.exists() or not list(out.iterdir())
        # The row is still stored — suppressed, never silent.
        assert _rows(db)[0][2] == "failed_validation"

        # Without strict mode the same failure still writes the artifacts.
        monkeypatch.delenv("PYTHIA_INTERPRETER_STRICT_VALIDATION")
        out2 = tmp_path / "out_lax"
        result2 = run_interpreter(
            db=str(db), kind="combined", pack_path=str(current_bundle),
            out_dir=str(out2), force=True,
        )
        assert result2["status"] == "failed_validation"
        assert result2["published"] is True
        assert any(out2.iterdir())

    def test_kill_switch(self, tmp_path, current_bundle, mock_model, monkeypatch):
        monkeypatch.setenv("PYTHIA_INTERPRETER_ENABLED", "0")
        result = run_interpreter(db=str(tmp_path / "p.duckdb"), kind="combined",
                                 pack_path=str(current_bundle))
        assert result["reason"] == "disabled"
        assert mock_model.calls == []

    def test_wrong_pack_kind_raises_but_main_returns_zero(
        self, tmp_path, current_bundle, scored_bundle, mock_model
    ):
        with pytest.raises(ValueError):
            run_interpreter(db=str(tmp_path / "p.duckdb"), kind="scored",
                            pack_path=str(current_bundle))
        rc = run_mod.main([
            "--db", str(tmp_path / "p.duckdb"), "--kind", "scored",
            "--pack", str(current_bundle),
        ])
        assert rc == 0  # never fail the pipeline


class TestTestModeDerivation:
    """Phase 6: the runner derives is_test from hs_runs (the Sibyl pattern)."""

    def _con_with_hs_run(self, tmp_path, is_test):
        import duckdb

        con = duckdb.connect(str(tmp_path / "tm.duckdb"))
        con.execute("CREATE TABLE hs_runs (hs_run_id TEXT, is_test BOOLEAN)")
        con.execute("INSERT INTO hs_runs VALUES ('hs_x', ?)", [is_test])
        return con

    def test_test_run_exports_the_flag(self, tmp_path, monkeypatch):
        monkeypatch.delenv("PYTHIA_TEST_MODE", raising=False)
        con = self._con_with_hs_run(tmp_path, True)
        run_mod._maybe_inherit_test_mode(con, "hs_x")
        import os

        assert os.environ.get("PYTHIA_TEST_MODE") == "1"
        con.close()

    def test_production_run_leaves_env_unset(self, tmp_path, monkeypatch):
        monkeypatch.delenv("PYTHIA_TEST_MODE", raising=False)
        con = self._con_with_hs_run(tmp_path, False)
        run_mod._maybe_inherit_test_mode(con, "hs_x")
        import os

        assert os.environ.get("PYTHIA_TEST_MODE") is None
        con.close()

    def test_explicit_env_always_wins(self, tmp_path, monkeypatch):
        # An operator's explicit "0" must never be flipped by the derivation.
        monkeypatch.setenv("PYTHIA_TEST_MODE", "0")
        con = self._con_with_hs_run(tmp_path, True)
        run_mod._maybe_inherit_test_mode(con, "hs_x")
        import os

        assert os.environ.get("PYTHIA_TEST_MODE") == "0"
        con.close()

    def test_missing_table_is_a_quiet_no_op(self, tmp_path, monkeypatch):
        import duckdb

        monkeypatch.delenv("PYTHIA_TEST_MODE", raising=False)
        con = duckdb.connect(str(tmp_path / "bare.duckdb"))
        run_mod._maybe_inherit_test_mode(con, "hs_x")
        import os

        assert os.environ.get("PYTHIA_TEST_MODE") is None
        con.close()


class TestValidationRetry:
    """One correction pass, because the failures that survive the prompt are
    usually a single slip in one field and a manual re-run costs a whole
    model call plus a warning banner on the dashboard in the meantime."""

    def _responses(self, monkeypatch, seq):
        """Serve a queued list of responses; record the prompts."""
        calls: list[str] = []
        queue = list(seq)

        def _fake(prompt: str, model_ref: str):
            calls.append(prompt)
            body = queue.pop(0) if queue else queue_last[0]
            queue_last[0] = body
            return body, {"prompt_tokens": 100, "completion_tokens": 20}, ""

        queue_last = [seq[-1]]
        monkeypatch.setattr(run_mod, "_call_model", _fake)
        monkeypatch.setattr(run_mod, "_log_llm_call", lambda **kw: None)
        return calls

    def test_a_slip_is_corrected_and_the_report_stores_ok(
        self, tmp_path, current_bundle, monkeypatch
    ):
        monkeypatch.delenv("PYTHIA_TEST_MODE", raising=False)
        bad = _content("combined")
        bad["attention"][0]["why_it_stands_out"] = "Roughly 40,000 people affected."
        good = _content("combined")
        calls = self._responses(monkeypatch, [json.dumps(bad), json.dumps(good)])

        db = tmp_path / "p.duckdb"
        result = run_interpreter(
            db=str(db), kind="combined", pack_path=str(current_bundle)
        )
        assert len(calls) == 2, "the runner must ask once for a correction"
        assert "failed these checks" in calls[1]
        assert "bare numeral" in calls[1], "the complaint must be quoted back"
        assert result["status"] == "ok"
        # Why the pass ran is kept on the stored row (Oct 2026), not only in
        # a job log.
        import duckdb as _duckdb

        con = _duckdb.connect(str(db))
        validation = json.loads(con.execute(
            "SELECT validation_json FROM interpretations"
        ).fetchone()[0])
        con.close()
        corr = validation["correction"]
        assert corr["attempted"] is True
        assert corr["kept"] == "retry"
        assert corr["n_first_attempt_complaints"] >= 1
        assert any("bare numeral" in c for c in corr["first_attempt_complaints"])

    def test_a_name_alone_sends_the_sentence_and_not_the_pack(
        self, tmp_path, current_bundle, monkeypatch
    ):
        monkeypatch.delenv("PYTHIA_TEST_MODE", raising=False)
        (current_bundle / "ANALYST_GUIDE.md").write_text("guide " * 9000, encoding="utf-8")
        bad = _content("combined")
        bad["attention"][0]["why_it_stands_out"] = (
            "The record is quiet at {{fig:js_vs_baserate}}. It recalls Typhoon Maysak and its toll."
        )
        fix = {"corrections": [{"id": 1, "sentence": "It recalls an earlier storm and its toll."}]}
        calls = self._responses(monkeypatch, [json.dumps(bad), json.dumps(fix)])
        db = tmp_path / "s.duckdb"
        result = run_interpreter(db=str(db), kind="combined", pack_path=str(current_bundle))
        assert result["status"] == "ok"
        assert len(calls) == 2 and "Maysak" in calls[1]
        assert len(calls[1]) < len(calls[0]) / 10, "the correction must cost a fraction of the report"

        con = duckdb.connect(str(db))
        content, validation, cost = con.execute(
            "SELECT content_json, validation_json, cost_usd FROM interpretations").fetchone()
        con.close()
        assert json.loads(content)["attention"][0]["why_it_stands_out"] == (
            "The record is quiet at {{fig:js_vs_baserate}}. It recalls an earlier storm and its toll."
        )
        corr = json.loads(validation)["correction"]
        assert (corr["path"], corr["kept"], corr["n_replaced"]) == ("sentences", "retry", 1)
        assert corr["cost_usd"] > 0 and cost > corr["cost_usd"]

    def test_a_correction_that_breaks_the_sentence_is_refused(
        self, tmp_path, current_bundle, monkeypatch
    ):
        monkeypatch.delenv("PYTHIA_TEST_MODE", raising=False)
        bad = _content("combined")
        bad["attention"][0]["why_it_stands_out"] = "It recalls Typhoon Maysak and its toll."
        for answer in ("It killed 40,000.", "It moved {{fig:js_vs_baserate}}."):
            calls = self._responses(monkeypatch, [
                json.dumps(bad), json.dumps({"corrections": [{"id": 1, "sentence": answer}]})])
            result = run_interpreter(
                db=str(tmp_path / "r.duckdb"), kind="combined",
                pack_path=str(current_bundle), force=True)
            assert result["status"] == "ok" and len(calls) == 2
            assert "'n_violations': 1" in str(result["validation"])

    def test_a_worse_correction_is_discarded(
        self, tmp_path, current_bundle, monkeypatch
    ):
        monkeypatch.delenv("PYTHIA_TEST_MODE", raising=False)
        bad = _content("combined")
        bad["attention"][0]["why_it_stands_out"] = "Roughly 40,000 people affected."
        worse = _content("combined")
        worse["attention"][0]["why_it_stands_out"] = (
            "Roughly 40,000 people affected across 12 districts."
        )
        self._responses(monkeypatch, [json.dumps(bad), json.dumps(worse)])

        db = tmp_path / "p2.duckdb"
        result = run_interpreter(
            db=str(db), kind="combined", pack_path=str(current_bundle)
        )
        # Both fail; the runner keeps the first rather than the worse retry.
        assert result["status"] == "failed_validation"

    def test_retries_can_be_turned_off(
        self, tmp_path, current_bundle, monkeypatch
    ):
        monkeypatch.delenv("PYTHIA_TEST_MODE", raising=False)
        monkeypatch.setenv("PYTHIA_INTERPRETER_VALIDATION_RETRIES", "0")
        bad = _content("combined")
        bad["attention"][0]["why_it_stands_out"] = "Roughly 40,000 people affected."
        calls = self._responses(monkeypatch, [json.dumps(bad)])

        db = tmp_path / "p3.duckdb"
        run_interpreter(db=str(db), kind="combined", pack_path=str(current_bundle))
        assert len(calls) == 1


class TestScoredReportFollowsTheScores:
    """The scored key is the month the bundle was built, so on 2026-09-28 the
    report was skipped as "already exists" although ACLED had revised
    August's fatalities since the 15 September report was written. A report
    now stands only for the scores it was written from."""

    def _write_scores(self, bundle: Path, value: str) -> None:
        (bundle / "scores_flat.csv").write_text(
            "question_id,horizon_m,model_name,score_type,value\n"
            f"{QID},1,ensemble_mean_v2,brier,{value}\n",
            encoding="utf-8",
        )

    def test_same_scores_skip_changed_scores_regenerate(
        self, tmp_path, scored_bundle, mock_model
    ):
        db = tmp_path / "p.duckdb"
        mock_model.response = json.dumps(_content("scored"))

        self._write_scores(scored_bundle, "0.40")
        first = run_interpreter(db=str(db), kind="scored", pack_path=str(scored_bundle))
        assert first["status"] == "ok" and first["version"] == 1

        # A rebuild of the same scores (the manifest timestamp moves) is skipped.
        manifest = json.loads((scored_bundle / "manifest.json").read_text())
        manifest["generated_at"] = "2026-08-20T00:00:00+00:00"
        (scored_bundle / "manifest.json").write_text(json.dumps(manifest))
        again = run_interpreter(db=str(db), kind="scored", pack_path=str(scored_bundle))
        assert again["status"] == "skipped" and again["reason"] == "exists"

        # Revised resolutions change the scores: a new version is written.
        self._write_scores(scored_bundle, "0.55")
        revised = run_interpreter(db=str(db), kind="scored", pack_path=str(scored_bundle))
        assert revised["status"] == "ok" and revised["version"] == 2
        assert len(mock_model.calls) == 2


class TestOneScoredReportACycle:
    """A second scored report in a cycle needs enough outcomes to have moved
    (interpreter/rescoring.py). On 11 December 2026 a second one was bought by
    a write time alone."""

    HEAD = ("question_id,horizon_m,model_name,score_type,value,resolved_value,source_snapshot_ym\n")

    def _write(self, bundle: Path, outcomes: dict[str, str], stamp: str = "2026-12-11 16:00") -> None:
        ids = [QID] + [f"KEN_FL_PA_2026-{i:02d}" for i in range(1, 20)]
        rows = "".join(f"{q},1,ensemble_mean_v2,brier,0.4,{outcomes.get(q, '0')},{stamp}\n" for q in ids)
        (bundle / "scores_flat.csv").write_text(self.HEAD + rows, encoding="utf-8")

    def _run(self, db, bundle, **kw):
        return run_interpreter(db=str(db), kind="scored", pack_path=str(bundle), **kw)

    def _log(self, db):
        con = duckdb.connect(str(db), read_only=True)
        try:
            return con.execute("SELECT decision, reason FROM cycle_budget_log ORDER BY created_at").fetchall()
        finally:
            con.close()

    def test_a_write_time_buys_nothing(self, tmp_path, scored_bundle, mock_model):
        db = tmp_path / "p.duckdb"
        mock_model.response = json.dumps(_content("scored"))
        self._write(scored_bundle, {})
        assert self._run(db, scored_bundle)["version"] == 1
        self._write(scored_bundle, {}, stamp="2026-12-11 18:45")
        assert self._run(db, scored_bundle)["reason"] == "exists"
        assert len(mock_model.calls) == 1
        assert [d for d, _ in self._log(db)] == ["written", "skipped"]

    def test_a_small_revision_is_recorded_and_told(self, tmp_path, scored_bundle, current_bundle, mock_model):
        db = tmp_path / "p.duckdb"
        mock_model.response = json.dumps(_content("scored"))
        self._write(scored_bundle, {})
        self._run(db, scored_bundle)
        self._write(scored_bundle, {QID: "7"})  # 1 of 20, under 10 per cent
        skipped = self._run(db, scored_bundle)
        assert skipped["status"] == "skipped" and "1 of 20" in skipped["reason"]
        assert len(mock_model.calls) == 1

        mock_model.response = json.dumps(_content("combined"))
        run_interpreter(db=str(db), kind="combined", pack_path=str(current_bundle))
        combined_md = _rows(db)[-1][3]
        assert "were revised for 1 of the 20 scored questions" in combined_md

    def test_enough_changed_outcomes_earn_a_second(self, tmp_path, scored_bundle, mock_model, monkeypatch):
        db = tmp_path / "p.duckdb"
        mock_model.response = json.dumps(_content("scored"))
        self._write(scored_bundle, {})
        self._run(db, scored_bundle)
        two = {QID: "7", "KEN_FL_PA_2026-01": "9"}  # 2 of 20
        self._write(scored_bundle, two)
        monkeypatch.setenv("PYTHIA_INTERPRETER_RESCORE_MIN_SHARE", "0.2")
        assert self._run(db, scored_bundle)["status"] == "skipped"
        monkeypatch.delenv("PYTHIA_INTERPRETER_RESCORE_MIN_SHARE")
        assert self._run(db, scored_bundle)["version"] == 2

    def test_a_new_cycle_writes_again(self, tmp_path, scored_bundle, mock_model):
        db = tmp_path / "p.duckdb"
        mock_model.response = json.dumps(_content("scored"))
        self._write(scored_bundle, {})
        self._run(db, scored_bundle)
        con = duckdb.connect(str(db))
        con.execute("UPDATE interpretations SET created_at = created_at - INTERVAL 40 DAY")
        con.close()
        self._write(scored_bundle, {QID: "7"})
        assert self._run(db, scored_bundle)["version"] == 2

    def test_asking_by_hand_always_writes(self, tmp_path, scored_bundle, mock_model):
        db = tmp_path / "p.duckdb"
        mock_model.response = json.dumps(_content("scored"))
        self._write(scored_bundle, {})
        self._run(db, scored_bundle)
        assert self._run(db, scored_bundle, force=True)["version"] == 2
        assert self._log(db)[-1][1] == "asked for by hand"


def test_compare_counts_revised_and_newly_known_apart():
    from interpreter.rescoring import compare

    old = {"a": {"1": "5"}, "b": {"1": "0"}, "gone": {"1": "1"}}
    new = {"a": {"1": "6"}, "b": {"1": "0", "2": "3"}, "c": {"1": "2"}, "d": {}}
    got = compare(old, new)
    assert (got["n_revised"], got["n_new_outcomes"]) == (2, 2)


def test_a_dry_run_says_what_the_report_should_cost(tmp_path, scored_bundle):
    from scripts.ci.report_estimate import sentence

    got = run_interpreter(db=str(tmp_path / "p.duckdb"), kind="scored", pack_path=str(scored_bundle), dry_run=True)
    assert got["estimated_usd"] > 0
    assert "about USD" in sentence("x\n[interpreter] RESULT=" + json.dumps(got))
    assert "USD 0" in sentence('RESULT={"status": "skipped", "reason": "exists"}')
    assert "could not be estimated" in sentence("nothing here")
