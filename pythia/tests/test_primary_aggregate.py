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
    assert _chosen(con) == {"ACE_T1": "ensemble_bayesmc_v2", "ACE_T2": "track2_flash",
                            "FL_T1": "ensemble_bayesmc_v2"}
    assert _ordered(con) == {"ACE_T1": "ensemble_bayesmc_v2", "ACE_T2": "track2_flash",
                             "FL_T1": "ensemble_bayesmc_v2"}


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
                            "FL_T1": "ensemble_bayesmc_v2"}
    # Interpreter and bundle SQL readers (routes, anchorcheck, gatecheck, mapviz, provenance).
    assert _ordered(con) == {"ACE_T1": "ensemble_anchored_v1", "ACE_T2": "track2_flash",
                             "FL_T1": "ensemble_bayesmc_v2"}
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
    assert _standard_chain(con, "FL_T1")[0] == "ensemble_bayesmc_v2"


def test_error_attribution_reads_the_map(con, monkeypatch):
    monkeypatch.setenv(ENV, "ensemble_anchored_v1")
    from scripts.ai_bundle.error_attribution import Context

    qmeta = {"ACE_T1": {"run_id": "fc_2", "hazard_code": "ACE", "metric": "FATALITIES", "track": 1},
             "FL_T1": {"run_id": "fc_2", "hazard_code": "FL", "metric": "PA", "track": 1}}
    scores = {(q, m, 1, "crps"): 0.1 for q in qmeta
              for m in ("ensemble_bayesmc_v2", "ensemble_mean_v2", "ensemble_anchored_v1")}
    ctx = Context(con=con, include_test=False, qmeta=qmeta, outcomes={}, bundle_qids=list(qmeta), scores=scores)
    ctx.index_scores()
    assert ctx.primary == {"ACE_T1": "ensemble_anchored_v1", "FL_T1": "ensemble_bayesmc_v2"}


def test_a_stamp_keeps_history_as_published_after_a_switch(con, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert pa.stamp_run(con, "fc_2") == 3
    assert pa.stamp_run(con, "fc_2") == 0  # never rewritten
    monkeypatch.setenv(ENV, "ensemble_anchored_v1")
    stamps = pa.load_stamps(con)
    names = ["ensemble_bayesmc_v2", "ensemble_mean_v2", "ensemble_anchored_v1"]
    assert pa.primary_for(stamps, "fc_2", "ACE_T1", "ACE", "FATALITIES", 1, names) == "ensemble_bayesmc_v2"
    # A run forecast after the switch takes the override.
    assert pa.primary_for(stamps, "fc_3", "ACE_T1", "ACE", "FATALITIES", 1, names) == "ensemble_anchored_v1"
    assert _chosen(con, stamped=True)["ACE_T1"] == "ensemble_bayesmc_v2"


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
