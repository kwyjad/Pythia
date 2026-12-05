# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Prompt 8: ACLED event features, neighbours, stress and trigger signals."""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd
import pytest

from pythia.tools import country_adjacency
from pythia.tools import escalation_events as ee
from pythia.tools import escalation_features as ef
from resolver.ingestion import acled_features as af


def _events():
    rows = []
    # Country AAA, 2024-01: two battles in two regions, one civilian-targeted VAC,
    # one protest; actors: Army, Rebels A.
    rows += [
        {"event_date": "2024-01-03", "iso3": "AAA", "country": "A", "event_type": "Battles",
         "sub_event_type": "Armed clash", "actor1": "Army", "actor2": "Rebels A", "admin1": "North",
         "fatalities": 5, "civilian_targeting": None, "latitude": 1.0, "longitude": 1.0},
        {"event_date": "2024-01-10", "iso3": "AAA", "country": "A", "event_type": "Battles",
         "sub_event_type": "Non-state actor overtakes territory", "actor1": "Rebels A", "actor2": "Army",
         "admin1": "South", "fatalities": 2, "civilian_targeting": None, "latitude": 1.0, "longitude": 1.0},
        {"event_date": "2024-01-11", "iso3": "AAA", "country": "A", "event_type": "Violence against civilians",
         "sub_event_type": "Attack", "actor1": "Rebels A", "actor2": "Civilians (A)", "admin1": "North",
         "fatalities": 3, "civilian_targeting": "Civilian targeting", "latitude": 1.0, "longitude": 1.0},
        {"event_date": "2024-01-12", "iso3": "AAA", "country": "A", "event_type": "Protests",
         "sub_event_type": "Peaceful protest", "actor1": "Protesters (A)", "actor2": None, "admin1": "North",
         "fatalities": 0, "civilian_targeting": None, "latitude": 1.0, "longitude": 1.0},
        {"event_date": "2024-03-01", "iso3": "AAA", "country": "A", "event_type": "Strategic developments",
         "sub_event_type": "Headquarters or base established", "actor1": "Rebels B", "actor2": None,
         "admin1": "East", "fatalities": 0, "civilian_targeting": None, "latitude": 1.0, "longitude": 1.0},
    ]
    return pd.DataFrame(rows)


def test_summarise_counts_types_regions_actors_and_civilians():
    f = af.normalise(_events())
    levels, am = af.summarise(f)
    jan = next(r for r in levels if r["iso3"] == "AAA" and r["ym"] == "2024-01")
    assert jan["events_total"] == 4
    assert jan["events_battles"] == 2 and jan["events_vac"] == 1 and jan["events_protests"] == 1
    assert jan["events_violent"] == 3 and jan["deaths_violent"] == 10
    assert jan["admin1_violent"] == 2 and jan["admin1_battles"] == 2
    assert jan["events_civ_targeted"] == 1 and abs(jan["civ_target_share"] - 1 / 3) < 1e-9
    # Protesters and Civilians are crowds, not armed actors.
    assert jan["actors_violent"] == 2
    assert jan["territory_change"] == 1
    mar = next(r for r in levels if r["ym"] == "2024-03")
    assert mar["sd_mobilisation"] == 1 and mar["events_violent"] == 0
    assert {a for (_i, a, ym) in am if ym == "2024-01"} == {af.actor_hash("Army"), af.actor_hash("Rebels A")}


def test_no_event_row_is_ever_stored_and_features_fill_zeros_and_changes():
    con = duckdb.connect()
    f = af.normalise(_events())
    levels, am = af.summarise(f)
    af.store_month_block(con, ["2024-01", "2024-02", "2024-03"], levels, am, [])
    n = af.rebuild_features(con)
    assert n == 3          # Feb filled with zeros inside coverage
    feb = con.execute("SELECT events_violent, events_violent_d1, known_at FROM acled_country_month_features "
                      "WHERE ym = '2024-02'").fetchone()
    assert feb[0] == 0 and feb[1] == -3 and feb[2] == date(2024, 3, 11)
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    assert not any("event" in t and "features" not in t and "week" not in t for t in tables)
    cols = {r[1] for r in con.execute("PRAGMA table_info('acled_actor_months')").fetchall()}
    assert cols == {"iso3", "actor", "ym"}            # hashes, never names


def test_new_actors_need_24_months_of_history():
    con = duckdb.connect()
    am = [("AAA", "h1", "2020-01"), ("AAA", "h1", "2022-06"), ("AAA", "h2", "2022-06"), ("AAA", "h1", "2022-07")]
    lv = [{"iso3": "AAA", "ym": ym, **{c: 0 for c in af.LEVEL_COLUMNS}} for ym in ("2020-01", "2022-06", "2022-07")]
    af.store_month_block(con, ["2020-01", "2022-06", "2022-07"], lv, am, [])
    af.rebuild_features(con)
    got = dict(con.execute("SELECT ym, actors_new FROM acled_country_month_features").fetchall())
    assert got["2020-01"] is None                      # too little history
    assert got["2022-06"] == 2                          # h1 unseen for 29 months, h2 new
    assert got["2022-07"] == 0


def test_month_in_progress_is_weeks_never_a_month():
    class Client:
        def fetch_events(self, s, e, fields=None):
            return _events().assign(event_date=["2024-03-04", "2024-03-05", "2024-03-12", "2024-02-20", "2024-02-21"])

    con = duckdb.connect()
    info = af.ingest_window(con, date(2024, 2, 1), date(2024, 3, 14), today=date(2024, 3, 14), client=Client())
    assert info["last_month"] == "2024-02"
    months = {r[0] for r in con.execute("SELECT ym FROM acled_features_levels").fetchall()}
    assert months == {"2024-02"}
    weeks = con.execute("SELECT week_start, events_violent FROM acled_week_features ORDER BY 1").fetchall()
    assert [w[0] for w in weeks] == [date(2024, 3, 4), date(2024, 3, 11)]


def test_adjacency_file_is_symmetric_and_cites_its_source():
    adj = country_adjacency.load()
    assert "SDN" in adj and {"TCD", "SSD", "EGY"} <= adj["SDN"]
    assert all(a in adj[b] for a, ns in adj.items() for b in ns)
    assert "ZWE" not in adj.get("NAM", set())
    text = country_adjacency.ADJACENCY_PATH.read_text()
    assert "Natural Earth" in text


def _acled_db(rows):
    con = duckdb.connect()
    con.execute("CREATE TABLE acled_monthly_fatalities (iso3 VARCHAR, month DATE, fatalities BIGINT, "
                "source VARCHAR, updated_at TIMESTAMP)")
    for iso, ym, v in rows:
        y, m = int(ym[:4]), int(ym[5:7])
        nxt = date(y + (m // 12), m % 12 + 1, 20)
        con.execute("INSERT INTO acled_monthly_fatalities VALUES (?, ?, ?, 'ACLED', ?)",
                    [iso, date(y, m, 1), v, nxt])
    return con


def test_neighbour_features_read_the_level_month_only():
    months = ee.months_between("2022-01", "2024-12")
    rows = [("SDN", ym, 10) for ym in months] + [("TCD", ym, 2) for ym in months]
    rows = [(i, ym, (900 if (i == "TCD" and ym == "2024-05") else v)) for i, ym, v in rows]
    con = _acled_db(rows)
    frame = [{"iso3": "SDN", "month": "2024-06"}, {"iso3": "SDN", "month": "2024-05"}]
    labels = ef.neighbours_group(con, frame, rows=[], adjacency={"SDN": {"TCD"}, "TCD": {"SDN"}})
    assert "nbr:deaths_sum" in labels
    assert frame[0]["nbr:deaths_sum"] == 900          # level month 2024-05
    assert frame[1]["nbr:deaths_sum"] == 2            # never reads the month after its own level month


def test_stress_uses_only_rows_known_by_the_forecast_day():
    con = duckdb.connect()
    con.execute("CREATE TABLE facts_resolved (iso3 VARCHAR, ym VARCHAR, publisher VARCHAR, metric VARCHAR, "
                "value DOUBLE, publication_date VARCHAR, hazard_code VARCHAR, alertlevel VARCHAR)")
    con.executemany("INSERT INTO facts_resolved VALUES (?,?,?,?,?,?,?,?)", [
        ("ETH", "2024-01", "FEWS NET", "phase3plus_in_need", 1e6, "2024-02-01", "DR", None),
        ("ETH", "2024-03", "FEWS NET", "phase3plus_in_need", 3e6, "2024-04-20", "DR", None),
        ("ETH", "2024-02", "GDACS", "event_occurrence", 1, None, "DR", "Orange"),
    ])
    frame = [{"iso3": "ETH", "month": "2024-04"}, {"iso3": "ETH", "month": "2024-05"}]
    ef.stress_group(con, frame)
    assert "stress:p3_change" not in frame[0]          # March figure published on the 20th
    assert frame[1]["stress:p3_change"] == 2e6
    assert frame[0]["stress:gdacs_drought_3m"] == 1.0


def test_triggers_need_date_first_known():
    con = duckdb.connect()
    con.execute("CREATE TABLE conflict_triggers (iso3 VARCHAR, event_type VARCHAR, scheduled_date DATE, "
                "date_first_known DATE, quote_verified BOOLEAN)")
    con.execute("INSERT INTO conflict_triggers VALUES ('NGA', 'election', DATE '2024-06-20', DATE '2024-05-01', TRUE)")
    frame = [{"iso3": "NGA", "month": "2024-04"}, {"iso3": "NGA", "month": "2024-05"}, {"iso3": "GHA", "month": "2024-05"}]
    ef.triggers_group(con, frame)
    assert "trig:within_1m" not in frame[0]             # before anything was known
    assert frame[1]["trig:within_1m"] == 0.0 and frame[1]["trig:within_2m"] == 1.0
    assert frame[2]["trig:within_3m"] == 0.0


def test_top_signals_rank_only_judged_feature_signals():
    from pythia.tools import escalation_signals as es

    res = [
        {"signal": "pool", "kind": "onset", "population": "all", "episodes": 16},
        {"signal": "nbr:deaths_sum", "label": "x", "kind": "onset", "population": "all", "episodes": 16,
         "recall@15_minus_pool": 0.1, "brier": {"status": "ok", "skill_vs_pool": 0.02},
         "added": {"status": "ok", "skill": 0.01}, "verdict": "v"},
        {"signal": "nbr:events_6m", "label": "z", "kind": "onset", "population": "all", "episodes": 16,
         "recall@15_minus_pool": -0.2, "added": {"status": "ok", "skill": 0.03}, "verdict": "u"},
        {"signal": "acled:events_vac", "label": "y", "kind": "onset", "population": "all", "episodes": 4,
         "recall@15_minus_pool": 0.5, "added": {"status": "ok", "skill": 0.5}, "verdict": "w"},
    ]
    top = es.top_signals(res)
    # Ranked by what each adds beside the pool; too few episodes is never ranked.
    assert [t["signal"] for t in top["onset"]] == ["nbr:events_6m", "nbr:deaths_sum"]


def test_border_zone_counts_violence_in_neighbours_near_the_border():
    from shapely.geometry import box

    from resolver.hazard_resolution.geometry import Country

    geoms = {
        "AAA": Country("AAA", "A", box(0, 0, 10, 10), (0, 0, 10, 10)),
        "BBB": Country("BBB", "B", box(10, 0, 20, 10), (10, 0, 20, 10)),
    }
    zones = af.BorderZones({"AAA": {"BBB"}, "BBB": {"AAA"}}, geometries=geoms)
    ev = pd.DataFrame([
        # In BBB, 1 degree (~111 km) from AAA: counts for AAA.
        {"event_date": "2024-01-05", "iso3": "BBB", "country": "B", "event_type": "Battles", "fatalities": 4,
         "latitude": 5.0, "longitude": 11.0},
        # In BBB, 8 degrees from AAA: does not.
        {"event_date": "2024-01-06", "iso3": "BBB", "country": "B", "event_type": "Battles", "fatalities": 9,
         "latitude": 5.0, "longitude": 18.0},
        # A protest near the border is not violence.
        {"event_date": "2024-01-07", "iso3": "BBB", "country": "B", "event_type": "Protests", "fatalities": 0,
         "latitude": 5.0, "longitude": 10.5},
    ])
    rows = af.border_rows(af.normalise(ev), zones)
    assert rows == [{"iso3": "AAA", "ym": "2024-01", "events": 1, "deaths": 4.0}]
