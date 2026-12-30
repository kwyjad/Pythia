# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The repaired regime-change inputs (PYTHIA_HS_RC_INPUTS_V2)."""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

from horizon_scanner import rc_inputs  # noqa: E402

TODAY = date(2026, 12, 13)
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def con():
    c = duckdb.connect(":memory:")
    c.execute("CREATE TABLE acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities BIGINT)")
    c.execute("""CREATE TABLE acled_country_month_features (iso3 TEXT, ym TEXT, deaths_total DOUBLE,
        events_violent DOUBLE, events_battles DOUBLE, events_erv DOUBLE, events_vac DOUBLE,
        events_riots DOUBLE, events_protests DOUBLE)""")
    c.execute("""CREATE TABLE facts_resolved (iso3 TEXT, hazard_code TEXT, ym TEXT, metric TEXT,
        value DOUBLE, alertlevel TEXT, created_at TIMESTAMP)""")
    yield c
    c.close()


def _conflict(c, months, *, deaths=10, violent=100, protests=7, iso="UKR"):
    for ym in months:
        if deaths is not None:
            c.execute("INSERT INTO acled_monthly_fatalities VALUES (?, ?, ?)", [iso, f"{ym}-01", deaths])
        c.execute("INSERT INTO acled_country_month_features VALUES (?,?,?,?,?,?,?,?,?)",
                  [iso, ym, deaths or 0, violent, violent, 0, 0, 0, protests])


YEAR = ["2025-12"] + [f"2026-{m:02d}" for m in range(1, 12)]


def test_violent_events_are_counted_and_protests_kept_apart(con):
    _conflict(con, YEAR + ["2026-12"])  # the month in progress is left out
    text = rc_inputs.format_acled_summary(rc_inputs.build_acled_summary(con, "UKR", TODAY))
    assert "12 months: 1,200" in text and "Protests 84" in text
    assert "Deaths, 12 months: 120" in text and "2026-12" not in text


def test_a_month_missing_from_the_deaths_table_is_read_from_the_event_table(con):
    _conflict(con, YEAR, deaths=None)
    text = rc_inputs.format_acled_summary(rc_inputs.build_acled_summary(con, "UKR", TODAY))
    assert "no data" not in text and "Deaths, 12 months: 0" in text


def test_a_month_no_table_covers_is_no_data_and_not_a_zero(con):
    _conflict(con, YEAR[:-1])
    text = rc_inputs.format_acled_summary(rc_inputs.build_acled_summary(con, "UKR", TODAY))
    assert "2026-11 no data" in text
    assert "Deaths, 12 months" not in text and "11 of 12 months held" in text


def test_an_unread_event_table_says_so(con):
    _conflict(con, YEAR)
    con.execute("DROP TABLE acled_country_month_features")
    text = rc_inputs.format_acled_summary(rc_inputs.build_acled_summary(con, "UKR", TODAY))
    assert "could not be read" in text


def test_a_country_acled_does_not_hold_is_none(con):
    assert rc_inputs.build_acled_summary(con, "ISL", TODAY) is None


def test_gdacs_exposure_never_reaches_reported_impact(con):
    con.execute("INSERT INTO facts_resolved VALUES ('NPL','FL','2026-08','in_need',9e6,'Red',NULL)")
    out = rc_inputs.reported_impact(con, "NPL", "FL", TODAY)
    assert "9000000" not in json.dumps(out) and "not a zero" in out["notes"]


def test_the_people_affected_machine_is_read_with_its_three_answers(con):
    from resolver.hazard_resolution.schema import ensure_haz_schema

    ensure_haz_schema(con)
    for y, m, st, v in ((2025, 8, "RESOLVED_VALUE", 50000), (2025, 9, "RESOLVED_ZERO", 0),
                        (2025, 10, "NO_DATA", None), (2026, 8, "RESOLVED_VALUE", 70000)):
        con.execute("INSERT INTO haz_resolutions (iso3, year, month, hazard, status, value, "
                    "provenance_json, rule_fired) VALUES ('NPL',?,?,'FL',?,?,'{}','t')", [y, m, st, v])
    out = rc_inputs.reported_impact(con, "NPL", "FL", TODAY)
    assert (out["months_with_reported_impact"], out["months_with_none"],
            out["months_with_no_figure_found"]) == (2, 1, 1)
    assert out["latest_months_with_impact"][0] == {"month": "2026-08", "people": 70000}


def test_past_alerts_are_counted_by_season_once_per_month(con):
    for y in range(2020, 2027):
        con.execute("INSERT INTO facts_resolved VALUES ('XXX','FL',?,'event_occurrence',0,'Green',NULL)",
                    [f"{y}-01"])
    con.execute("INSERT INTO facts_resolved VALUES ('XXX','FL','2026-11','event_occurrence',0,'Green',NULL)")
    for _ in range(3):
        con.execute("INSERT INTO facts_resolved VALUES ('NPL','FL','2025-05','event_occurrence',1,'Red',NULL)")
    out = rc_inputs.alert_history(con, "NPL", "FL", TODAY)
    assert out["alert_months"].startswith("1 of ")
    assert out["years_with_an_alert_by_month_ahead"]["May"] == "1 of 7 years"
    assert list(out["years_with_an_alert_by_month_ahead"]) == ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]


def test_a_stale_forecast_is_left_out_and_its_absence_stated():
    from horizon_scanner.conflict_forecasts import format_conflict_forecasts_for_prompt as fmt

    src = {"views_fatalities": [{"lead_months": 2, "value": 685.8}], "views_issue_date": "2026-10-01",
           "cf_risk_3m": 0.9, "cf_issue_date": "2026-12-01"}
    text = fmt(rc_inputs.drop_stale_forecasts(src, TODAY))
    assert "685.8" not in text and "VIEWS (newest issue 2026-10-01, 73 days old)" in text
    assert "0.900" in text and "WARNING" not in text
    assert "685.8" in fmt(src)  # the old path is untouched


def test_the_prompt_version_moves_with_the_flag(monkeypatch):
    monkeypatch.delenv(rc_inputs.FLAG, raising=False)
    assert rc_inputs.prompt_version("2.0.0") == "2.0.0"
    monkeypatch.setenv(rc_inputs.FLAG, "1")
    assert rc_inputs.prompt_version("2.0.0") == "2.0.0+inputs2"


def _archived(name):
    path = REPO / "docs" / "prompts" / "2026-12-30-2" / name
    spec = importlib.util.spec_from_file_location(f"archived_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("order", ["0", "1"])
def test_flag_off_rc_prompts_are_byte_identical_to_the_archived_ones(monkeypatch, order):
    from horizon_scanner import rc_prompts

    monkeypatch.delenv(rc_inputs.FLAG, raising=False)
    monkeypatch.setenv("PYTHIA_PROMPT_V3_ORDER", order)
    kw = dict(country_name="Sudan", iso3="SDN", resolver_features={"iso3": "SDN"}, evidence_pack=None)
    ace = dict(acled_summary={"fatalities_trailing_12m": 750, "events_trailing_12m": 5},
               conflict_forecasts={"views_fatalities": [{"lead_months": 1, "value": 3.0}],
                                   "views_issue_date": "2025-01-01"})
    for hz in ("ACE", "DR", "FL", "TC"):
        extra = ace if hz == "ACE" else {}
        assert (rc_prompts.build_rc_prompt(hz, **kw, **extra)
                == _archived("rc_prompts.py").build_rc_prompt(hz, **kw, **extra))
