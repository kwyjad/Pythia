# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The primary-aggregate map (Dec 2026, pre-13 December follow-up, Part F).

Setting the override for ACE/FATALITIES Track 1 to ``ensemble_anchored_v1``
moves every reader of "the primary" for that (hazard, metric, track) and no
other; with no override every reader behaves as before; a stamped run keeps the
aggregate it published under after a switch.
"""

from __future__ import annotations

import duckdb
import pytest

from pythia import primary_aggregate as pa

ENV = "PYTHIA_PRIMARY_AGGREGATE_ACE_FATALITIES_T1"


@pytest.fixture(autouse=True)
def _config_without_overrides(request, monkeypatch):
    # These tests describe the env mechanism against an empty config map; the
    # shipped config's own overrides are tested below by name.
    if "shipped_config" not in request.keywords:
        monkeypatch.setattr(pa, "_config_block", lambda: {"default": list(pa.DEFAULT_CHAIN), "overrides": {}})


@pytest.fixture
def con(tmp_path):
    c = duckdb.connect(str(tmp_path / "p.duckdb"))
    c.execute("""CREATE TABLE questions (question_id TEXT, iso3 TEXT, hazard_code TEXT, metric TEXT,
                 track INTEGER, window_start_date DATE, is_test BOOLEAN DEFAULT FALSE)""")
    c.execute("""CREATE TABLE forecasts_ensemble (run_id TEXT, question_id TEXT, model_name TEXT,
                 month_index INTEGER, bucket_index INTEGER, probability DOUBLE, created_at TIMESTAMP,
                 is_test BOOLEAN DEFAULT FALSE)""")
    c.execute("""CREATE TABLE forecast_deviation (run_id TEXT, question_id TEXT, model_name TEXT,
                 hazard_code TEXT, metric TEXT, js_vs_baserate DOUBLE, is_test BOOLEAN DEFAULT FALSE)""")
    qs = [("ACE_T1", "SDN", "ACE", "FATALITIES", 1), ("ACE_T2", "MLI", "ACE", "FATALITIES", 2),
          ("FL_T1", "PAK", "FL", "PA", 1)]
    for qid, iso, hz, m, t in qs:
        c.execute("INSERT INTO questions VALUES (?, ?, ?, ?, ?, DATE '2026-12-01', FALSE)", [qid, iso, hz, m, t])
    models = {"ACE_T1": ["ensemble_bayesmc_v2", "ensemble_mean_v2", "ensemble_anchored_v1"],
              "ACE_T2": ["track2_flash", "track2_anchored_v1", "sibyl"],
              "FL_T1": ["ensemble_bayesmc_v2", "ensemble_mean_v2", "ensemble_anchored_v1"]}
    for i, (qid, names) in enumerate(models.items()):
        for j, name in enumerate(names):
            c.execute("INSERT INTO forecasts_ensemble VALUES ('fc_2', ?, ?, 1, 1, ?, TIMESTAMP '2026-12-13', FALSE)",
                      [qid, name, 0.1 * (j + 1)])
            hz = "FL" if qid.startswith("FL") else "ACE"
            met = "PA" if hz == "FL" else "FATALITIES"
            c.execute("INSERT INTO forecast_deviation VALUES ('fc_2', ?, ?, ?, ?, ?, FALSE)",
                      [qid, name, hz, met, float(j)])
    yield c
    c.close()


def _chosen(con, stamped=False):
    cte = pa.sql_chosen_model_cte("chosen_model", "src", run_col="run_id", stamped=stamped)
    rows = con.execute(f"WITH src AS (SELECT * FROM forecasts_ensemble), {cte} "
                       "SELECT question_id, chosen_model FROM chosen_model").fetchall()
    return dict(rows)


def _ordered(con):
    order = pa.sql_order_whens(
        "forecast_deviation.model_name", "forecast_deviation.hazard_code", "forecast_deviation.metric",
        "(SELECT _pq.track FROM questions _pq WHERE _pq.question_id = forecast_deviation.question_id)")
    rows = con.execute(
        f"""SELECT question_id, model_name FROM (
              SELECT question_id, model_name, ROW_NUMBER() OVER (
                PARTITION BY question_id ORDER BY CASE {order} ELSE 99 END, model_name) AS rn
              FROM forecast_deviation) WHERE rn = 1""").fetchall()
    return dict(rows)


def test_no_override_leaves_every_choice_as_it_was(con, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert pa.chain("ACE", "FATALITIES", 1) == pa.DEFAULT_CHAIN
    assert pa.describe()["overrides"] == {}
    assert _chosen(con) == {"ACE_T1": "ensemble_mean_v2", "ACE_T2": "track2_flash",
                            "FL_T1": "ensemble_mean_v2"}
    assert _ordered(con) == {"ACE_T1": "ensemble_mean_v2", "ACE_T2": "track2_flash",
                             "FL_T1": "ensemble_mean_v2"}


def test_track2_never_falls_to_sibyl_or_an_anchored_shadow_by_spelling(con, monkeypatch):
    # The old CASE ended "ELSE MIN(model_name)": 'sibyl' and 'track2_anchored_v1'
    # both sort before 'track2_flash', so a Track 2 question carrying either
    # showed it as Fred's forecast on the dashboard.
    monkeypatch.delenv(ENV, raising=False)
    assert _chosen(con)["ACE_T2"] == "track2_flash"


def test_override_moves_ace_fatalities_track1_and_nothing_else(con, monkeypatch):
    monkeypatch.setenv(ENV, "ensemble_anchored_v1")
    assert pa.chain("ACE", "FATALITIES", 1)[0] == "ensemble_anchored_v1"
    assert pa.chain("ACE", "FATALITIES", 2) == pa.DEFAULT_CHAIN
    assert pa.chain("FL", "PA", 1) == pa.DEFAULT_CHAIN
    # Dashboard SQL readers (risk index, questions index).
    assert _chosen(con) == {"ACE_T1": "ensemble_anchored_v1", "ACE_T2": "track2_flash",
                            "FL_T1": "ensemble_mean_v2"}
    # Interpreter and bundle SQL readers (routes, anchorcheck, gatecheck, mapviz, provenance).
    assert _ordered(con) == {"ACE_T1": "ensemble_anchored_v1", "ACE_T2": "track2_flash",
                             "FL_T1": "ensemble_mean_v2"}
    # An Interpreter-style base chain keeps its own order behind the override.
    assert pa.chain("ACE", "FATALITIES", 1, base=("ensemble_mean_v2", "ensemble_bayesmc_v2"))[:2] == (
        "ensemble_anchored_v1", "ensemble_mean_v2")
    assert pa.chain("FL", "PA", 1, base=("ensemble_mean_v2", "ensemble_bayesmc_v2"))[0] == "ensemble_mean_v2"


def test_python_readers_follow_the_override(con, monkeypatch):
    monkeypatch.setenv(ENV, "ensemble_anchored_v1")
    from interpreter import packs
    from scripts.ai_bundle import build_current_run_bundle as crb
    from sibyl.spd import _standard_chain

    by_model = {m: {"model_name": m} for m in ("ensemble_mean_v2", "ensemble_bayesmc_v2", "ensemble_anchored_v1")}
    ace = {"hazard_code": "ACE", "metric": "FATALITIES", "track": 1}
    fl = {"hazard_code": "FL", "metric": "PA", "track": 1}
    assert crb._preferred_deviation(by_model, ace)["model_name"] == "ensemble_anchored_v1"
    assert crb._preferred_deviation(by_model, fl)["model_name"] == "ensemble_mean_v2"
    grids = {"ensemble_mean_v2": {"g": 1}, "ensemble_anchored_v1": {"g": 2}}
    assert packs._preferred_grid({"ensemble": grids}, ace) == {"g": 2}
    assert packs._preferred_grid({"ensemble": grids}, fl) == {"g": 1}
    assert _standard_chain(con, "ACE_T1")[0] == "ensemble_anchored_v1"
    assert _standard_chain(con, "FL_T1")[0] == "ensemble_mean_v2"


def test_error_attribution_reads_the_map(con, monkeypatch):
    monkeypatch.setenv(ENV, "ensemble_anchored_v1")
    from scripts.ai_bundle.error_attribution import Context

    qmeta = {"ACE_T1": {"run_id": "fc_2", "hazard_code": "ACE", "metric": "FATALITIES", "track": 1},
             "FL_T1": {"run_id": "fc_2", "hazard_code": "FL", "metric": "PA", "track": 1}}
    scores = {(q, m, 1, "crps"): 0.1 for q in qmeta
              for m in ("ensemble_bayesmc_v2", "ensemble_mean_v2", "ensemble_anchored_v1")}
    ctx = Context(con=con, include_test=False, qmeta=qmeta, outcomes={}, bundle_qids=list(qmeta), scores=scores)
    ctx.index_scores()
    assert ctx.primary == {"ACE_T1": "ensemble_anchored_v1", "FL_T1": "ensemble_mean_v2"}


def test_a_stamp_keeps_history_as_published_after_a_switch(con, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert pa.stamp_run(con, "fc_2") == 3
    assert pa.stamp_run(con, "fc_2") == 0  # never rewritten
    monkeypatch.setenv(ENV, "ensemble_anchored_v1")
    stamps = pa.load_stamps(con)
    names = ["ensemble_bayesmc_v2", "ensemble_mean_v2", "ensemble_anchored_v1"]
    assert pa.primary_for(stamps, "fc_2", "ACE_T1", "ACE", "FATALITIES", 1, names) == "ensemble_mean_v2"
    # A run forecast after the switch takes the override.
    assert pa.primary_for(stamps, "fc_3", "ACE_T1", "ACE", "FATALITIES", 1, names) == "ensemble_anchored_v1"
    assert _chosen(con, stamped=True)["ACE_T1"] == "ensemble_mean_v2"


def test_the_default_chain_leads_with_the_simple_average():
    assert pa.DEFAULT_CHAIN == ("ensemble_mean_v2", "ensemble_bayesmc_v2", "track2_flash")
    assert pa.LEGACY_DEFAULT_CHAIN[0] == "ensemble_bayesmc_v2"
    assert pa.default_chain_on("2026-12-13") == pa.LEGACY_DEFAULT_CHAIN
    assert pa.default_chain_on("2027-01-13")[0] == "ensemble_mean_v2"


def test_a_question_stamped_bayesmc_before_the_switch_still_reports_bayesmc(con, monkeypatch):
    """The mean-first switch (15 Dec 2026) changes no published forecast: a
    stamp written before it still answers for its run, in Python and SQL."""
    monkeypatch.delenv(ENV, raising=False)
    pa.ensure_table(con)
    con.execute(f"INSERT INTO {pa.TABLE} (run_id, question_id, model_name, source) "
                "VALUES ('fc_2', 'FL_T1', 'ensemble_bayesmc_v2', 'forecast_run')")
    names = ["ensemble_bayesmc_v2", "ensemble_mean_v2"]
    stamps = pa.load_stamps(con)
    assert pa.primary_for(stamps, "fc_2", "FL_T1", "FL", "PA", 1, names) == "ensemble_bayesmc_v2"
    assert _chosen(con, stamped=True)["FL_T1"] == "ensemble_bayesmc_v2"
    # A later run of the same question, with no stamp, takes the new default.
    assert pa.primary_for(stamps, "fc_9", "FL_T1", "FL", "PA", 1, names) == "ensemble_mean_v2"
    # stamp_run never rewrites the earlier stamp.
    pa.stamp_run(con, "fc_2")
    assert pa.load_stamps(con)[("fc_2", "FL_T1")] == "ensemble_bayesmc_v2"


def test_an_unstamped_forecast_from_before_the_switch_is_stamped_bayesmc(con, monkeypatch):
    """A run created between the map's introduction and the switch that was
    never stamped is stamped with the chain of its own day, not today's."""
    monkeypatch.delenv(ENV, raising=False)
    assert pa.stamp_history(con) == 3  # fixture rows created 2026-12-13
    model = dict(con.execute(f"SELECT question_id, model_name FROM {pa.TABLE}").fetchall())
    assert model["FL_T1"] == "ensemble_bayesmc_v2"
    assert model["ACE_T1"] == "ensemble_bayesmc_v2"
    con.execute(f"DELETE FROM {pa.TABLE}")
    con.execute("UPDATE forecasts_ensemble SET created_at = TIMESTAMP '2027-01-13'")
    pa.stamp_history(con)
    model = dict(con.execute(f"SELECT question_id, model_name FROM {pa.TABLE}").fetchall())
    assert model["FL_T1"] == "ensemble_mean_v2"


def test_history_before_the_map_is_stamped_with_the_default_chain(con, monkeypatch):
    monkeypatch.setenv(ENV, "ensemble_anchored_v1")
    con.execute("UPDATE forecasts_ensemble SET created_at = TIMESTAMP '2026-11-13'")
    assert pa.stamp_history(con) == 3
    src = dict(con.execute(f"SELECT question_id, source FROM {pa.TABLE}").fetchall())
    model = dict(con.execute(f"SELECT question_id, model_name FROM {pa.TABLE}").fetchall())
    assert set(src.values()) == {"history_default"}
    assert model["ACE_T1"] == "ensemble_bayesmc_v2"


def test_an_unknown_override_is_ignored(monkeypatch):
    monkeypatch.setenv(ENV, "not_an_aggregate")
    assert pa.overrides() == {}
    assert pa.chain("ACE", "FATALITIES", 1) == pa.DEFAULT_CHAIN


# --- Dec 2026: the anchored pool on ref_pool_v2 is published --------------

@pytest.mark.shipped_config
def test_shipped_config_publishes_the_v2_anchored_pool_for_ace_fatalities_only(monkeypatch):
    for env in pa.ENV_OVERRIDES.values():
        monkeypatch.delenv(env, raising=False)
    ov = pa.overrides()
    assert ov == {("ACE", "FATALITIES", 1): "ensemble_anchored_v2",
                  ("ACE", "FATALITIES", 2): "track2_anchored_v2"}
    for hz, met in (("FL", "PA"), ("TC", "PA"), ("DR", "PHASE3PLUS_IN_NEED"), ("ACE", "PA"),
                    ("FL", "EVENT_OCCURRENCE"), ("DR", "EVENT_OCCURRENCE"), ("TC", "EVENT_OCCURRENCE")):
        for track in (1, 2):
            assert pa.chain(hz, met, track) == pa.DEFAULT_CHAIN, (hz, met, track)


@pytest.mark.shipped_config
def test_the_workflows_set_the_same_names_as_the_config(monkeypatch):
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for wf in ("pythia_pipeline_stage.yml", "run_horizon_scanner.yml"):
        text = (root / ".github" / "workflows" / wf).read_text()
        assert 'PYTHIA_PRIMARY_AGGREGATE_ACE_FATALITIES_T1: "ensemble_anchored_v2"' in text, wf
        assert 'PYTHIA_PRIMARY_AGGREGATE_ACE_FATALITIES_T2: "track2_anchored_v2"' in text, wf


def test_a_question_with_no_anchored_row_falls_back_and_is_counted(con, monkeypatch):
    monkeypatch.setenv(ENV, "ensemble_anchored_v1")
    con.execute("INSERT INTO questions VALUES ('ACE_T1B', 'SOM', 'ACE', 'FATALITIES', 1, "
                "DATE '2026-12-01', FALSE)")
    for name in ("ensemble_bayesmc_v2", "ensemble_mean_v2"):
        con.execute("INSERT INTO forecasts_ensemble VALUES ('fc_2', 'ACE_T1B', ?, 1, 1, 0.5, "
                    "TIMESTAMP '2026-12-13', FALSE)", [name])
    assert _chosen(con)["ACE_T1B"] == "ensemble_mean_v2"
    assert _chosen(con)["ACE_T1"] == "ensemble_anchored_v1"
    pa.stamp_run(con, "fc_2")
    rep = pa.fallback_report(con, "fc_2")
    assert rep["n_overridden"] == 2
    assert rep["n_fallback"] == 1
    assert rep["fallbacks"][0] == {"question_id": "ACE_T1B", "override": "ensemble_anchored_v1",
                                   "published": "ensemble_mean_v2", "reason": "no_row"}
    assert rep["warn"] is False


def test_fallback_report_is_empty_with_no_override(con, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert pa.fallback_report(con, "fc_2")["n_overridden"] == 0
