# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Prompt 10 Parts A and C (Dec 2026): the extended ACLED history, the long
split, the day-12 counts and conflict cells, and the nowcast backtest."""

from __future__ import annotations

import math
from datetime import date

import duckdb
import pandas as pd
import pytest

from resolver.ingestion import acled_features as af


def _ev(day: str, iso="AAA", typ="Battles", deaths=1, lat=1.2, lon=2.7):
    return {"event_date": day, "iso3": iso, "country": iso, "event_type": typ,
            "sub_event_type": "Armed clash", "actor1": "Army", "actor2": "Rebels", "admin1": "N",
            "fatalities": deaths, "civilian_targeting": None, "latitude": lat, "longitude": lon}


def test_day12_counts_and_conflict_cells():
    f = af.normalise(pd.DataFrame([_ev("2024-01-05", deaths=3), _ev("2024-01-12", deaths=2),
                                   _ev("2024-01-20", deaths=10, lat=5.1, lon=5.1),
                                   _ev("2024-01-02", typ="Protests", deaths=0)]))
    levels, _ = af.summarise(f)
    jan = levels[0]
    assert jan["deaths_to_day12"] == 5 and jan["deaths_total"] == 15
    assert jan["events_violent_to_day12"] == 2          # the protest is not violent
    cells = {(c["cell"], c["events"]) for c in af.conflict_cells(f)}
    assert cells == {("1.0,2.5", 2), ("5.0,5.0", 1)}


def test_old_months_are_reread_and_never_zero_filled():
    con = duckdb.connect()
    af.ensure_tables(con)
    # a month stored before the day-12 columns existed (NULL), and a new one
    con.execute("INSERT INTO acled_features_levels (iso3, ym, deaths_total, events_total) "
                "VALUES ('AAA', '2017-12', 4, 2)")
    f = af.normalise(pd.DataFrame([_ev("2018-01-03", deaths=6)]))
    levels, am = af.summarise(f)
    af.store_month_block(con, ["2018-01"], levels, am, [], af.conflict_cells(f))
    assert af.stored_months(con) == {"2018-01"}           # 2017-12 must be read again
    af.rebuild_features(con)
    rows = dict(con.execute("SELECT ym, deaths_to_day12 FROM acled_country_month_features").fetchall())
    assert rows["2017-12"] is None and rows["2018-01"] == 6
    ext = dict(con.execute("SELECT ym, extended_history FROM acled_country_month_features").fetchall())
    assert ext["2017-12"] is True and ext["2018-01"] is False
    assert con.execute("SELECT COUNT(*) FROM acled_conflict_cells").fetchone()[0] == 1


def test_a_refused_year_costs_only_itself():
    con = duckdb.connect()

    class Client:
        def fetch_events(self, start, end, fields=None):
            if start.year == 1998:
                raise RuntimeError("HTTP 403 tier")
            return pd.DataFrame([_ev(f"{start.year}-02-03")])

    out = af.run(con, since="1997-01", today=date(1999, 6, 20), client=Client())
    assert out["years_refused"] == ["1998"]
    assert out["by_year"]["1997"]["events_read"] == 1 and out["by_year"]["1999"]["events_read"] == 1


def _features_db(rows):
    con = duckdb.connect()
    con.execute("CREATE TABLE acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities DOUBLE, "
                "updated_at TIMESTAMP)")
    con.execute("INSERT INTO acled_monthly_fatalities VALUES ('AAA', '2018-01-01', 7, '2018-02-20')")
    con.execute("CREATE TABLE acled_country_month_features (iso3 TEXT, ym TEXT, deaths_total DOUBLE, "
                "deaths_to_day12 DOUBLE, extended_history BOOLEAN)")
    for r in rows:
        con.execute("INSERT INTO acled_country_month_features VALUES (?, ?, ?, ?, ?)", r)
    return con


def test_the_extended_history_is_read_only_when_asked():
    from pythia.tools import escalation_events as ee

    con = _features_db([("AAA", "2017-11", 3, 1, True), ("AAA", "2017-12", 9, 2, True),
                        ("AAA", "2018-01", 99, 50, False)])
    plain = ee.load_series(con)
    assert plain.coverage_start["AAA"] == "2018-01" and plain.value("AAA", "2017-12") is None
    ext = ee.load_series(con, extended=True)
    assert ext.coverage_start["AAA"] == "2017-11" and ext.value("AAA", "2017-12") == 9
    assert ext.value("AAA", "2018-01") == 7               # the monthly table wins where it holds the month
    assert ee.load_series(con).value("AAA", "2017-12") is None   # the default never changes


def test_the_long_split_moves_every_period():
    from pythia.tools import escalation_events as ee
    from pythia.tools import escalation_signals as es

    try:
        es.set_split("long")
        assert es.TRAIN_LAST_MONTH == "2015-09" and es.TEST_FIRST_MONTH == "2019-12"
        assert ee.TEST_START == "2020-01"
        with pytest.raises(ValueError):
            es.set_split("nope")
    finally:
        es.set_split("present")
    assert ee.TEST_START == "2024-01" and es.VALID_LAST_MONTH == "2023-09"


def _nowcast_rows():
    import random

    rng = random.Random(1)
    rows = []
    for c in range(12):
        lvl = 10 * (c + 1)
        for k in range(48):
            y, m = 2020 + k // 12, k % 12 + 1
            final = max(0, int(lvl * rng.uniform(0.5, 1.6)))
            rows.append((f"C{c:02d}", f"{y}-{m:02d}", final, int(final * 0.4), False))
    return rows


def test_the_backtest_scores_every_method_and_picks_one(tmp_path):
    from pythia.tools import nowcast_backtest as nb

    con = _features_db(_nowcast_rows())
    rep = nb.backtest(con)
    assert rep["n_train"] > 0 and rep["n_test"] > 0
    methods = {s["method"] for s in rep["summary"]}
    assert {"persistence", "v1", "v1_live_completeness", "v2"} <= methods
    assert rep["choice"]["method"] in ("v1", "v2")
    # the day-12 count carries the month here, so both nowcasts beat persistence
    by = {(s["method"], s["class"]): s for s in rep["summary"]}
    assert by[("v2", "all")]["mean_abs_log_err"] < by[("persistence", "all")]["mean_abs_log_err"]
    nb.write_fit(con, rep)
    assert nb.latest_fit(con)["method"] == rep["choice"]["method"]
    assert "Chosen for the live nowcast" in nb.render(rep)


def test_an_early_signal_enters_v2_when_present():
    from pythia.tools import nowcast_backtest as nb

    con = _features_db(_nowcast_rows())
    saved = list(nb.EXTRA_PREDICTORS)
    try:
        nb.EXTRA_PREDICTORS[:] = []
        nb.register_predictor("toy", lambda c: {("C00", "2021-05"): 1.0})
        rep = nb.backtest(con)
        assert rep["early_signals"] == ["toy"]
        assert any(s["method"] == "v2_no_early_signals" for s in rep["summary"])
    finally:
        nb.EXTRA_PREDICTORS[:] = saved


def test_no_day12_counts_means_no_test_months():
    from pythia.tools import nowcast_backtest as nb

    con = duckdb.connect()
    con.execute("CREATE TABLE acled_country_month_features (iso3 TEXT, ym TEXT, deaths_total DOUBLE)")
    rep = nb.backtest(con)
    assert rep["n_test"] == 0 and "No test months" in nb.render(rep)
