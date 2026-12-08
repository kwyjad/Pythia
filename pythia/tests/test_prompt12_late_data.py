# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Prompt 12 (Dec 2026): late GDACS data, drought on what is known, the switch rule."""

from __future__ import annotations

from datetime import date, datetime

import duckdb
import pytest

from forecaster import gdacs_history as gh


def _gdacs_db(path, rows):
    con = duckdb.connect(str(path))
    con.execute("""CREATE TABLE facts_resolved (ym VARCHAR, iso3 VARCHAR, hazard_code VARCHAR, metric VARCHAR,
                   value DOUBLE, alertlevel VARCHAR, publisher VARCHAR, publication_date VARCHAR,
                   created_at TIMESTAMP)""")
    for r in rows:
        con.execute("INSERT INTO facts_resolved VALUES (?, ?, ?, 'event_occurrence', ?, ?, 'GDACS / JRC', ?, ?)", r)
    return con


def test_a_late_backward_alert_is_source_delay_not_ingestion(tmp_path):
    from pythia.tools import gdacs_arrival as ga

    rows = []
    # Weekly fetches from mid-July to mid-November, writing a quiet KEN row each time.
    for d in ("2026-07-12", "2026-07-19", "2026-08-16", "2026-09-13", "2026-10-11", "2026-11-08", "2026-11-15"):
        rows.append(("2026-07", "KEN", "DR", 0, "Green", d, datetime.fromisoformat(d + " 05:00")))
    # ABW's July alert first appears on 15 Nov inside an episode ending 13 Nov.
    rows.append(("2026-07", "ABW", "DR", 1, "Orange", "2026-11-13", datetime(2026, 11, 15, 5, 0)))
    # ALB's July alert is seen while July is running.
    rows.append(("2026-07", "ALB", "DR", 1, "Orange", "2026-07-19", datetime(2026, 7, 19, 5, 0)))
    con = _gdacs_db(tmp_path / "a.duckdb", rows)
    arr = {a.iso3: a for a in ga.alert_arrivals(con, "DR")}
    abw, alb = arr["ABW"], arr["ALB"]
    assert not abw.known_by_forecast_day and abw.backward
    assert abw.ingestion_delay_max_days <= 7.1
    assert abw.source_delay_min_days >= 99
    assert alb.known_by_forecast_day and not alb.backward
    s = ga.summarise(list(arr.values()), date(2026, 12, 8))
    assert s["stored_after_forecast_day"] == 1


def test_provisional_months_are_marked_and_left_out_of_rates(tmp_path):
    rows = []
    for ym in [f"{y}-{m:02d}" for y in (2024, 2025, 2026) for m in range(1, 13)]:
        if ym > "2026-11":
            break
        rows.append((ym, "KEN", "DR", 1 if ym >= "2026-06" else 0, "Orange" if ym >= "2026-06" else "Green",
                     ym + "-28", datetime(2026, 7, 10)))
    con = _gdacs_db(tmp_path / "p.duckdb", rows)
    s = gh.gdacs_calendar_series(con, "KEN", "DR", today=date(2026, 12, 13))
    assert s["provisional_months"] == ["2026-08", "2026-09", "2026-10", "2026-11"]
    assert s["complete_total_months"] == s["total_months"] - 4
    assert s["complete_event_months"] == 2  # June and July only
    assert gh.provisional_months("FL", date(2026, 12, 13)) == []
    from forecaster.prompts import _format_gdacs_event_history_for_prompt

    d = {"type": "gdacs_event_history", "iso3": "KEN", "hazard_code": "DR", "data_range": "x to y",
         "total_months": s["total_months"], "event_months": s["complete_event_months"],
         "complete_total_months": s["complete_total_months"], "provisional_months": s["provisional_months"],
         "event_rate_pct": 5.0, "alert_distribution": {}, "seasonal": gh.seasonal_frequency(s["months"]),
         "recent_12": s["months"][-12:], "history_available": True}
    text = _format_gdacs_event_history_for_prompt(d, [1, 2])
    assert "2026-09: Orange (provisional)" in text
    assert "Months marked (provisional)" in text
    block = gh.parse_gdacs_prompt_block(text)
    assert block["provisional_months"] == ["2026-08", "2026-09", "2026-10", "2026-11"]
    assert block["event_months"] == 2 and block["rate_total_months"] == s["complete_total_months"]


def test_a_drought_event_month_is_final_120_days_after_it_ends():
    from pythia.tools.compute_resolutions import event_outcome_final

    assert not event_outcome_final("DR", "2026-08", date(2026, 12, 13))
    assert event_outcome_final("DR", "2026-08", date(2027, 1, 11))
    assert event_outcome_final("FL", "2026-11", date(2026, 12, 11))
    assert event_outcome_final("TC", "2026-11", date(2026, 12, 11))


def test_the_alert_history_records_changes_once(tmp_path):
    from resolver.ingestion import gdacs_alert_history as g

    con = _gdacs_db(tmp_path / "h.duckdb", [
        ("2026-07", "ABW", "DR", 0, "Green", "2026-07-31", datetime(2026, 8, 2)),
    ])
    assert g.record(con) == 1
    assert g.record(con) == 0
    con.execute("INSERT INTO facts_resolved VALUES ('2026-07', 'ABW', 'DR', 'event_occurrence', 1, 'Orange', "
                "'GDACS / JRC', '2026-11-13', TIMESTAMP '2026-11-15 05:00')")
    assert g.record(con, now=datetime(2026, 11, 15, 6)) == 1
    assert g.state_as_of(con, "ABW", "DR", "2026-07", datetime(2026, 8, 13)) == 0
    assert g.state_as_of(con, "ABW", "DR", "2026-07", datetime(2026, 11, 16)) == 2


def test_the_acled_history_keeps_every_value_with_its_date(tmp_path):
    from resolver.ingestion import acled_monthly_history as a

    con = duckdb.connect(str(tmp_path / "c.duckdb"))
    con.execute("CREATE TABLE acled_monthly_fatalities (iso3 VARCHAR, month DATE, fatalities BIGINT)")
    con.execute("INSERT INTO acled_monthly_fatalities VALUES ('SDN', DATE '2026-07-01', 165)")
    assert a.record(con, now=datetime(2026, 8, 11)) == 1
    assert a.record(con, now=datetime(2026, 8, 18)) == 0
    con.execute("UPDATE acled_monthly_fatalities SET fatalities = 769")
    assert a.record(con, now=datetime(2026, 9, 11)) == 1
    assert a.value_as_of(con, "SDN", "2026-07-01", datetime(2026, 8, 13)) == 165
    assert a.value_as_of(con, "SDN", "2026-07-01", datetime(2026, 12, 1)) == 769
    assert a.value_as_of(con, "SDN", "2026-07-01", datetime(2026, 7, 1)) is None


def test_an_alert_stored_after_the_forecast_is_not_visible_to_version_3(tmp_path):
    from pythia.tools import drought_known as dk
    from pythia.tools import event_reference as er

    rows = []
    for ym in [f"{y}-{m:02d}" for y in range(2023, 2027) for m in range(1, 13) if f"{y}-{m:02d}" <= "2026-10"]:
        rows.append((ym, "ETH", "DR", 0, "Green", ym + "-28", datetime(2026, 7, 9)))
    rows.append(("2026-08", "ETH", "DR", 1, "Orange", "2026-11-13", datetime(2026, 11, 15)))
    con = _gdacs_db(tmp_path / "v.duckdb", rows)
    con.execute("CREATE TABLE enso_state (fetch_date DATE)")
    panel = er.load_panel(con, "DR", countries=["ETH"], today=date(2026, 12, 8))
    assert panel.arrivals[("ETH", "2026-08")] == date(2026, 11, 15)
    sep = dk.build_rows(panel, panel.arrivals, first_month="2026-09", last_month="2026-09", countries=["ETH"],
                        horizons=(1,))[0]
    names = list(dk.NAMES)
    assert sep["x"][names.index("visible_level")] == 0.0  # level month 2026-08, alert stored 15 Nov
    dec = dk.build_rows(panel, panel.arrivals, first_month="2026-12", last_month="2026-12", countries=["ETH"],
                        horizons=(1,))[0]
    assert dec["x"][names.index("visible_provisional")] > 0


def test_the_switch_rule_asks_not_worse_than_climatology():
    from pythia.tools import event_reference as er
    from pythia.tools import phase3_reference as p3

    rep = {"rolling": {"1": {"forecasts": {"reference": {"brier_minus_climatology":
                                                          {"mean": 0.0, "lo90": -0.01, "hi90": 0.01}}}}}}
    assert er.not_worse(rep, rolling=True) and not er.passes(rep, rolling=True)
    rep["rolling"]["1"]["forecasts"]["reference"]["brier_minus_climatology"] = {"mean": 0.02, "lo90": 0.01,
                                                                                "hi90": 0.03}
    assert not er.not_worse(rep, rolling=True)
    p = {"diff_vs_phase3_proj": {"climatology": {"all": {"mean": -0.01, "lo90": -0.02, "hi90": 0.001}}}}
    assert p3.not_worse(p) and not p3.passes(p)


def test_the_forecast_time_ignores_backfill_rows(tmp_path):
    from pythia.tools.score_baselines import _forecast_time

    con = duckdb.connect(str(tmp_path / "f.duckdb"))
    con.execute("CREATE TABLE forecasts_ensemble (run_id VARCHAR, question_id VARCHAR, model_name VARCHAR, "
                "created_at TIMESTAMP, is_test BOOLEAN)")
    con.execute("INSERT INTO forecasts_ensemble VALUES ('fc_1', 'Q', 'ensemble_bayesmc_v2', "
                "TIMESTAMP '2026-07-15 06:00', FALSE), ('fc_1', 'Q', 'ensemble_anchored_v2_backfill', "
                "TIMESTAMP '2026-12-04 14:00', FALSE)")
    assert _forecast_time(con, "Q") == datetime(2026, 7, 15, 6, 0)


def test_a_projection_published_after_the_forecast_is_not_known(tmp_path, monkeypatch):
    from pythia.tools import phase3_reference as p3

    monkeypatch.setenv(p3.KNOWN_RULE_ENV, "published")
    known = {"2026-12": "2026-11-20", "2027-01": None}
    assert not p3._known("2026-12", "2026-11", known, in_db_on_date=True)  # published the 20th, forecast the 13th
    assert p3._known("2026-12", "2026-12", known, in_db_on_date=True)
    assert p3._known("2027-01", "2026-11", known, in_db_on_date=True)  # undated but stored by then
    monkeypatch.setenv(p3.KNOWN_RULE_ENV, "lead")
    assert not p3._known("2027-03", "2026-11", known, in_db_on_date=True)


def test_the_conflict_audit_reads_the_value_seen_on_the_date(tmp_path):
    from pythia.tools import base_rate_spd as brs
    from pythia.tools import conflict_asof_audit as ca

    con = duckdb.connect(str(tmp_path / "x.duckdb"))
    con.execute("CREATE TABLE acled_monthly_fatalities (iso3 VARCHAR, month DATE, fatalities BIGINT, "
                "source VARCHAR, updated_at TIMESTAMP)")
    con.execute("INSERT INTO acled_monthly_fatalities VALUES ('SDN', DATE '2026-09-01', 900, 'acled', "
                "TIMESTAMP '2026-12-01')")
    asof = {("SDN", "2026-09"): [(date(2026, 10, 13), 600.0)]}
    with ca.patched_series(asof) as stats:
        ca._CTX["known"] = date(2026, 10, 20)
        by_iso, _ = brs._acled_series_all(con, "2026-01", "2026-12")
        assert by_iso["SDN"]["2026-09"] == 600.0
        ca._CTX["known"] = date(2026, 10, 1)
        by_iso, _ = brs._acled_series_all(con, "2026-01", "2026-12")
        assert by_iso["SDN"]["2026-09"] == 900.0
        ca._CTX["known"] = None
    assert stats["replaced"] == 1
    by_iso, _ = brs._acled_series_all(con, "2026-01", "2026-12")
    assert by_iso["SDN"]["2026-09"] == 900.0
