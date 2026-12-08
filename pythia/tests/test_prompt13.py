# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Prompt 13 (Dec 2026): the nowcast chosen on all months (Part B), the early
sources on a country set chosen without hindsight (Part C), and the FIRMS
history backfill (Part D)."""

from __future__ import annotations

from datetime import date

import duckdb
import pytest

from pythia.tools import early_signals as es
from pythia.tools import early_signals_clean as esc
from pythia.tools import nowcast_backtest as nb


# ---------------------------------------------------------------------------
# Part B: the nowcast choice
# ---------------------------------------------------------------------------

def _scored(v1_stay, v1_break, v2_stay, v2_break, n_stay=80, n_break=20, countries=10):
    out = {"v1": [], "v2": []}
    for i in range(n_stay + n_break):
        cls = "stay" if i < n_stay else "break"
        iso = f"C{i % countries:02d}"
        out["v1"].append({"iso3": iso, "ym": f"2024-{i:03d}", "class": cls,
                          "rps": v1_stay if cls == "stay" else v1_break + 0.001 * (i % 3)})
        out["v2"].append({"iso3": iso, "ym": f"2024-{i:03d}", "class": cls,
                          "rps": v2_stay if cls == "stay" else v2_break + 0.001 * (i % 3)})
    return out


def _summary(scored):
    rows = []
    for m, recs in scored.items():
        for cls in ("all", "stay", "break"):
            sub = [x for x in recs if cls == "all" or x["class"] == cls]
            rows.append({"method": m, "class": cls, "n": len(sub),
                         "mean_rps": sum(x["rps"] for x in sub) / len(sub)})
    return rows


def test_the_nowcast_is_chosen_on_all_months_when_its_break_loss_is_smaller_than_its_gain():
    # The shape of the December 2026 backtest: v1 far better on stays (4/5 of
    # months), worse on breaks with the interval clear of zero.
    sc = _scored(v1_stay=0.004, v1_break=0.070, v2_stay=0.017, v2_break=0.050)
    c = nb.choose(_summary(sc), sc)
    assert c["method"] == "v1"
    assert c["break_diff"]["lo90"] > 0          # worse on breaks, clear of zero
    assert c["break_loss_on_all_months_scale"] < c["all_months_gain"]
    assert "smaller than the gain" in c["basis"]


def test_a_break_loss_larger_than_the_all_months_gain_hands_the_choice_to_the_other():
    # v1 gains 0.01 on each stay (0.008 a month) and loses 0.03 on each break
    # (0.006 a month): it still wins on all months by 0.002, but its break
    # loss on that scale (0.006) is larger than that gain.
    sc = _scored(v1_stay=0.004, v1_break=0.080, v2_stay=0.014, v2_break=0.050)
    c = nb.choose(_summary(sc), sc)
    assert c["all_months_choice"] == "v1" and c["method"] == "v2"


def test_not_worse_on_breaks_keeps_the_all_months_choice():
    sc = _scored(v1_stay=0.004, v1_break=0.050, v2_stay=0.017, v2_break=0.052)
    c = nb.choose(_summary(sc), sc)
    assert c["method"] == "v1" and "not worse on break months" in c["basis"]


# ---------------------------------------------------------------------------
# Part C: the clean country set and the fetch that serves it
# ---------------------------------------------------------------------------

def _rw(days_titles, total=None):
    data = [{"fields": {"date": {"created": f"{d}T08:00:00+00:00"}, "title": t}} for d, t in days_titles]
    return {"data": data, "totalCount": total if total is not None else len(data)}


def test_the_covered_set_is_chosen_without_outcomes():
    con = duckdb.connect()
    con.execute("CREATE TABLE acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities INTEGER)")
    con.execute("INSERT INTO acled_monthly_fatalities VALUES ('SDN', '2020-01-01', 900), ('ISL', '2020-01-01', 0)")
    covered = set(es.covered_countries(con))
    # Every mapped country is in, whether or not it ever had fighting.
    assert {"SDN", "ISL", "NOR", "FJI"} <= covered
    assert es.conflict_countries(con) == ["SDN"]


def test_a_backfill_reads_a_new_country_whole_in_two_calls_and_stops_at_the_call_budget(monkeypatch):
    monkeypatch.setattr(es.time, "sleep", lambda s: None)
    con = duckdb.connect()
    es.ensure_tables(con)
    calls = []

    def post(url, payload, params, timeout):
        iso = payload["filter"]["conditions"][0]["value"]
        calls.append(iso)
        return _rw([("2016-05-02", "Flash Update")] if iso == "nga" else [])

    rep = es.fetch(con, since="2015-01", sources=["reliefweb"], today=date(2026, 12, 8),
                   countries=["NGA", "ISL", "NOR"], post=post, max_calls=4)
    # Two countries read whole (OCHA + IOM each), then the budget stops it.
    assert rep["countries_read_whole_span"] == 2 and rep["calls"] == 4
    assert rep["stopped_by"] == "max_calls (4)"
    spans = es.read_spans(con)
    assert spans[("rw_ocha_conflict", "ISL")] == [(date(2015, 1, 1), date(2026, 12, 7))]
    # The next run resumes with the unread country first, and the read ones
    # need nothing for past years.
    calls.clear()
    rep = es.fetch(con, since="2015-01", sources=["reliefweb"], today=date(2026, 12, 8),
                   countries=["NGA", "ISL", "NOR"], post=post, max_calls=100)
    assert calls[:2] == ["nor", "nor"] and rep["countries_read_whole_span"] == 1
    assert len(calls) == 2       # the whole-span reads already cover 2026 to yesterday


def test_signals_rate_and_presence_are_read_only_where_the_fetch_covered():
    daily = {("rw_ocha_flash", "NGA"): {date(2024, 3, 5): 2}}
    full = [(date(2015, 1, 1), date(2026, 12, 7))]
    spans = {(s, "NGA"): full for s in es.RW_SOURCES} | {(s, "ISL"): full for s in es.RW_SOURCES}
    frame = [{"iso3": "NGA", "month": "2024-03"}, {"iso3": "ISL", "month": "2024-03"},
             {"iso3": "NOR", "month": "2024-03"}]
    names = esc.add_signals(frame, daily, spans)
    nga, isl, nor = frame
    # 5 March falls in the 14 days before the 13th.
    assert nga["clean:rw_ocha_flash_14d_any"] == 1.0 and nga["clean:rw_ocha_flash_14d"] > 0
    # A quiet covered country reads zero, not unknown: this is what the old
    # set could never show.
    assert isl["clean:rw_ocha_flash_14d_any"] == 0.0 and "clean:rw_ocha_flash_14d" in isl
    # An unread country carries no value.
    assert not any(n in nor for n in names)
    biased = esc.biased_copy(frame, names, {"NGA"})
    assert "clean:rw_ocha_flash_14d" not in biased[1] and "clean:rw_ocha_flash_14d" in biased[0]


def test_base_rates_count_countries_that_never_have_a_report():
    frame = ([{"iso3": "ISL", "clean:rw_ocha_conflict_level_any": 0.0} for _ in range(10)]
             + [{"iso3": "SDN", "clean:rw_ocha_conflict_level_any": float(i % 2)} for i in range(10)])
    b = esc.base_rates(frame)["rw_ocha_conflict"]
    assert b["countries"] == 2 and b["countries_never"] == 1
    assert b["months_with_any_overall"] == pytest.approx(0.25)


def test_the_clean_test_is_not_judged_before_the_backfill_reaches_it():
    v = esc.verdict([], {"share": 0.4, "countries": 200, "countries_with_reading": 61})
    assert v.startswith("Not yet judged") and "61 of 200" in v
    clean = [{"kind": "onset", "signal": "clean:rw_iom_ett_level", "episodes": 20,
              "recall@15_minus_pool": 0.10, "recall_lo90": -0.05, "recall_hi90": 0.25}]
    assert esc.verdict(clean, {"share": 0.99}).startswith("No:")
    clean[0]["recall_lo90"] = 0.02
    assert esc.verdict(clean, {"share": 0.99}).startswith("Yes:")


# ---------------------------------------------------------------------------
# Part D: FIRMS history
# ---------------------------------------------------------------------------

def test_the_firms_backfill_reaches_each_sensors_archive_newest_first(monkeypatch):
    monkeypatch.setattr(es.time, "sleep", lambda s: None)
    monkeypatch.setenv("FIRMS_MAP_KEY", "K")
    con = duckdb.connect()
    es.ensure_tables(con)
    con.execute("CREATE TABLE acled_conflict_cells (iso3 TEXT, ym TEXT, cell TEXT, events INTEGER)")
    for ym in ("2000-10", "2000-11", "2000-12", "2012-01"):
        con.execute("INSERT INTO acled_conflict_cells VALUES ('SDN', ?, '13.0,25.0', 1)", [ym])
    seen = []

    def get(url, timeout):
        seen.append(url.split("/")[7] + "@" + url.rsplit("/", 1)[1][:7])
        return 200, "latitude,longitude,acq_date\n"

    rep = es.fetch(con, since="2000-01", sources=["firms"], today=date(2012, 3, 1), countries=["SDN"],
                   get=get, firms_sources=["MODIS", "VIIRS_SNPP"])
    assert rep["firms"]["MODIS"]["first_month"] == "2000-11"
    assert rep["firms"]["VIIRS_SNPP"]["first_month"] == "2012-01"
    modis = [s for s in seen if s.startswith("MODIS")]
    assert modis[0].endswith("2012-02") and all(not s.endswith("2000-10") for s in modis)
    assert any(s.startswith("VIIRS_SNPP") for s in seen)
    # Months with no conflict cells are counted, not fetched.
    assert rep["firms"]["MODIS"]["country_months_without_conflict_cells"] > 0
