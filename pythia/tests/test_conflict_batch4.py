# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The anchored pool published, and the work that need not wait (Dec 2026).

Part B: the weight fit admits partial-input forecasts and stamps the counts;
the forecast run records which groups used the default weight. Part E:
ref_pool_v2 carries the bands chosen out of sample, and the other banded
references keep theirs. Part H: routing by the baseline's uncertainty keeps
the Track 1 count and is off in production.
"""

from __future__ import annotations

import json

import duckdb
import pytest

from pythia.tools import anchored_pool as ap
from pythia.tools import base_rate_spd as brs


# --- Part B ----------------------------------------------------------------

def _sample(qid, h, partial, j=0):
    return ap.Sample(question_id=qid, run_id="r", horizon=h, member=[0.5, 0.5], ref=[0.9, 0.1],
                     outcome=j, target_ym="2026-10", forecast_date=None,
                     extra={"partial_input": partial})


def test_the_production_fit_admits_partial_input_and_counts_each_kind():
    assert ap.FIT_INCLUDES_PARTIAL is True
    samples = [_sample(f"c{i}", 1, False) for i in range(16)] + [_sample(f"p{i}", 1, True) for i in range(30)]
    g1 = ap.fit_groups(samples)[0]
    assert g1.n_questions == 46
    assert (g1.n_complete_input, g1.n_partial_input) == (16, 30)
    assert g1.status == "fitted"


def test_weight_sources_and_default_groups_are_read_from_the_stored_rows(tmp_path):
    con = duckdb.connect(str(tmp_path / "w.duckdb"))
    ap.ensure_table(con)
    con.execute("INSERT INTO anchored_pool_weights (hazard_code, metric, track, horizon_group, w, status, "
                "as_of_month, is_test, pool_version) VALUES ('ACE','FATALITIES',1,'1',0.05,'fitted','2026-12',"
                "FALSE,'v2'), ('ACE','FATALITIES',1,'3-6',0.1,'too_few:shorter_group','2026-12',FALSE,'v2')")
    d = ap.load_weight_details(con, 1, pool="v2")
    assert d["1"] == {"w": 0.05, "source": "fitted", "status": "fitted", "as_of_month": "2026-12"}
    assert d["3-6"]["source"] == "inherited"
    assert d["2"]["source"] == "default" and d["2"]["w"] == ap.DEFAULT_WEIGHT
    con.execute("CREATE TABLE forecasts_raw (run_id TEXT, question_id TEXT, model_name TEXT, spd_json TEXT)")
    block = {"anchored": {"weights": {"1": 0.05, "2": 0.25, "3-6": 0.1},
                          "weight_sources": {"1": "fitted", "2": "default", "3-6": "inherited"}}}
    con.execute("INSERT INTO forecasts_raw VALUES ('fc', 'q1', 'ensemble_anchored_v2', ?)", [json.dumps(block)])
    assert ap.default_weight_groups(con, "fc") == ["ensemble_anchored_v2:2"]
    assert ap.default_weight_groups(con, "other") == []


# --- Part E ----------------------------------------------------------------

def test_ref_pool_v2_uses_its_own_frozen_bands_and_the_others_keep_theirs():
    assert brs.REFERENCE_POOL_V2_SIZE_BANDS == ((0,), (1, 2, 3), (4, 5, 6))
    assert brs.COUNT_SIZE_BANDS == ((0,), (1, 2), (3, 4), (5, 6))
    # 30 deaths: bucket 3 (25-<100). Four bands put it with 100-<500; three
    # bands with 1-<100.
    assert brs.count_size_band(30.0) == 2
    assert brs.count_size_band(30.0, brs.REFERENCE_POOL_V2_SIZE_BANDS) == 1


def test_the_out_of_sample_choice_and_verdict():
    from pythia.tools import ref_pool_v2_oos as oos

    rows = [
        {"subset": "all", "horizon": "all", "score_type": "rps", "status": "ok",
         "candidate": "pool_c12_0.75+banded_three", "mean": 0.0301, "diff_vs_ref": -0.0005,
         "diff_lo": -0.0008, "diff_hi": -0.0003},
        {"subset": "all", "horizon": "all", "score_type": "rps", "status": "ok",
         "candidate": "pool_c12_0.5+count_bootstrap", "mean": 0.0300, "diff_vs_ref": -0.0005,
         "diff_lo": -0.0012, "diff_hi": 0.0001},
        {"subset": "all", "horizon": "all", "score_type": "rps", "status": "ok",
         "candidate": "ref_pool", "mean": 0.0307},
    ]
    fz = oos.choose_frozen(rows)
    # The lower-mean pool is not clear of zero, so the clear one is chosen.
    assert fz["candidate"] == "pool_c12_0.75+banded_three"
    assert fz["weight"] == 0.75 and fz["bands"] == "three" and fz["matches_production"] is False
    assert oos.verdict({"hi90": -0.0004}, {"lo90": -0.0006}) == "v2 passes"
    assert oos.verdict({"hi90": 0.0001}, {"lo90": -0.0006}) == "v2 does not pass"
    assert oos.verdict({"hi90": -0.0004}, {"lo90": 0.0001}) == "v2 does not pass"


# --- Part H ----------------------------------------------------------------

def test_routing_is_rc_unless_switched(monkeypatch):
    from pythia.tools import ace_routing

    monkeypatch.delenv(ace_routing.ROUTING_ENV, raising=False)
    assert ace_routing.routing_mode() == "rc"
    monkeypatch.setenv(ace_routing.ROUTING_ENV, "nonsense")
    assert ace_routing.routing_mode() == "rc"
    monkeypatch.setenv(ace_routing.ROUTING_ENV, "baseline_uncertainty")
    assert ace_routing.routing_mode() == "baseline_uncertainty"


def test_the_production_workflows_keep_rc_routing():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for wf in ("pythia_pipeline_stage.yml", "run_horizon_scanner.yml"):
        assert 'PYTHIA_ACE_ROUTING: "rc"' in (root / ".github" / "workflows" / wf).read_text(), wf


def test_baseline_routing_keeps_the_track1_count_and_ranks_by_uncertainty(monkeypatch):
    from pythia.tools import ace_routing

    sig = {"A": {"mass": 0.1, "vol": 0.1, "edge": -2.0}, "B": {"mass": 0.6, "vol": 0.9, "edge": -0.1},
           "C": {"mass": 0.4, "vol": 0.5, "edge": -1.0}, "D": {"mass": 0.2, "vol": 0.3, "edge": -1.5}}
    monkeypatch.setattr(ace_routing, "signals_for", lambda con, iso, w, k: sig.get(iso))
    items = [{"iso3": "A", "track": 1}, {"iso3": "B", "track": 2}, {"iso3": "C", "track": 2},
             {"iso3": "D", "track": 1}]
    out = ace_routing.assign_tracks(None, items, window_start="2027-01", rule=("mass", "vol"))
    assert sum(1 for v in out.values() if v == 1) == 2
    assert out == {"A": 2, "B": 1, "C": 1, "D": 2}


def test_routing_reports_countries_that_kept_their_flag_track(monkeypatch, tmp_path):
    # A country with no signals keeps its flag track, so Track 1 can exceed
    # the target. Behaviour unchanged; the run diagnostic now says so.
    from pythia.tools import ace_routing

    sig = {"A": {"mass": 0.1, "vol": 0.1}, "B": {"mass": 0.6, "vol": 0.9}}
    monkeypatch.setattr(ace_routing, "signals_for", lambda con, iso, w, k: sig.get(iso))
    items = [{"iso3": "A", "track": 1}, {"iso3": "B", "track": 2},
             {"iso3": "X", "track": 1}, {"iso3": "Y", "track": 2}]
    report: dict = {}
    out = ace_routing.assign_tracks(None, items, window_start="2027-01",
                                    rule=("mass", "vol"), report=report)
    # Target 2 (the RC Track 1 count). A and B ranked: B and A both on Track 1
    # (k=2, two ranked); X keeps Track 1 for want of signals: 3 on Track 1.
    assert out == {"A": 1, "B": 1}
    assert report["track1_target"] == 2
    assert report["track1_actual"] == 3
    assert report["track1_over_target"] == 1
    assert report["kept_flag_track"] == [{"iso3": "X", "track": 1}, {"iso3": "Y", "track": 2}]

    import json

    from scripts.create_questions_from_triage import _write_routing_diagnostic

    monkeypatch.setenv("PYTHIA_DIAGNOSTICS_DIR", str(tmp_path))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    _write_routing_diagnostic(report, "hs_x")
    rec = json.loads((tmp_path / "ace_routing__hs_x.json").read_text())
    assert rec["track1_actual"] == 3 and rec["hs_run_id"] == "hs_x"


def test_a_signal_failure_falls_back_to_rc(monkeypatch):
    from pythia.tools import ace_routing

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(ace_routing, "signals_for", boom)
    assert ace_routing.assign_tracks(None, [{"iso3": "A", "track": 1}], window_start="2027-01") == {}


# --- Part G ----------------------------------------------------------------

def test_the_crisiswatch_backfill_budgets_read_the_environment(monkeypatch):
    import importlib

    import scripts.refresh_crisiswatch as rc

    monkeypatch.setenv("PYTHIA_CRISISWATCH_BACKFILL_MAX_DOWNLOADS", "300")
    monkeypatch.setenv("PYTHIA_CRISISWATCH_BACKFILL_DEADLINE_SEC", "6000")
    mod = importlib.reload(rc)
    assert (mod._BACKFILL_MAX_DOWNLOADS, mod._BACKFILL_DEADLINE_SEC) == (300, 6000)
    monkeypatch.delenv("PYTHIA_CRISISWATCH_BACKFILL_MAX_DOWNLOADS")
    monkeypatch.delenv("PYTHIA_CRISISWATCH_BACKFILL_DEADLINE_SEC")
    mod = importlib.reload(rc)
    assert (mod._BACKFILL_MAX_DOWNLOADS, mod._BACKFILL_DEADLINE_SEC) == (40, 1200)
