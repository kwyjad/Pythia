# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Conflict forecasting batch 2 (Dec 2026): count references, the nowcast,
the RC flag as a number, recalibration around the anchor, CrisisWatch hit
rates and outside forecasts read against themselves."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

from pythia.tools import base_rate_spd as brs  # noqa: E402


def _acled_db(series_by_iso, first="2022-01", last="2026-10", updated="2026-11-20"):
    """An ACLED table: {iso: {ym: deaths}}; every listed month complete."""
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities BIGINT, "
        "source TEXT, updated_at TIMESTAMP)"
    )
    for iso, ser in series_by_iso.items():
        for ym, v in ser.items():
            con.execute("INSERT INTO acled_monthly_fatalities VALUES (?, ?, ?, 'ACLED', ?)",
                        [iso, date(int(ym[:4]), int(ym[5:7]), 1), int(v), datetime.fromisoformat(updated)])
    return con


def _months(first, last):
    out, ym = [], first
    while ym <= last:
        out.append(ym)
        ym = brs._add_months(ym, 1)
    return out


# --- Part A ----------------------------------------------------------------------

def test_count_vector_moves_the_count_not_the_bucket():
    k = 7
    # 480 deaths (bucket 4, 100-<500) moved up by log(1.1): 528, bucket 5.
    import math

    v = brs.count_vector_from_changes(480, [math.log1p(528) - math.log1p(480)], k)
    assert max(range(k), key=lambda i: v[i]) == 5
    # 120 deaths moved by the same proportional change stays in bucket 4.
    v2 = brs.count_vector_from_changes(120, [math.log1p(528) - math.log1p(480)], k)
    assert max(range(k), key=lambda i: v2[i]) == 4
    assert abs(sum(v) - 1) < 1e-9 and min(v) >= brs.LEVEL_VOLATILITY_FLOOR / 1.1


def test_banded_bootstrap_takes_changes_from_the_levels_size_band_only():
    # A country swinging between zero and 600 (war on, war off) and a quiet
    # level: the plain bootstrap from zero borrows nothing (log1p changes from
    # zero are applied to zero), the banded one from the zero band only.
    quiet = {ym: (0 if i % 2 else 3) for i, ym in enumerate(_months("2022-01", "2026-10"))}
    con = _acled_db({"AAA": quiet})
    spds, src, detail = brs.count_bootstrap_banded_spds(con, "AAA", "2026-12", known_at="2026-11-13")
    assert src == brs.COUNT_BOOTSTRAP_BANDED_MODEL_SOURCE
    assert detail["size_band"] == brs.count_size_band(detail["level_value"])
    assert set(spds) == {1, 2, 3, 4, 5, 6}
    for vec in spds.values():
        assert abs(sum(vec) - 1) < 1e-9


def test_reference_pool_v2_is_the_stated_mixture():
    ser = {ym: 100 + (i % 5) * 40 for i, ym in enumerate(_months("2022-01", "2026-10"))}
    con = _acled_db({"BBB": ser})
    v2, src, _d = brs.reference_pool_v2_spds(con, "BBB", "2026-12", known_at="2026-11-13")
    c12 = brs.conflictology_spds(con, "BBB", "2026-12", known_at="2026-11-13")[0]
    cb = brs.count_bootstrap_banded_spds(con, "BBB", "2026-12", known_at="2026-11-13")[0]
    expect = brs.pool_vectors(c12[1], cb[1], 0.75)
    assert src == brs.REFERENCE_POOL_V2_MODEL_SOURCE
    assert all(abs(a - b) < 1e-12 for a, b in zip(v2[1], expect))


def test_backtest_pairs_every_candidate_with_the_reference_pool():
    from pythia.tools import conflict_backtest as cb

    ser = {ym: 50 + (i * 37) % 300 for i, ym in enumerate(_months("2021-01", "2026-10"))}
    con = _acled_db({"CCC": ser, "DDD": {ym: 0 for ym in ser}})
    store, info = cb.backtest(con, ["2025-01", "2025-02"],
                              {**cb.standard_candidates(), **cb.count_candidates()},
                              pools=cb.count_pools())
    rows = cb.summarise(store, draws=200)
    assert info["status"] == "ok"
    v2 = [r for r in rows if r["candidate"] == "ref_pool_v2" and r["horizon"] == "all"
          and r["score_type"] == "rps"][0]
    assert v2["n_paired"] == v2["n"] and "diff_vs_ref" in v2
    ref = [r for r in rows if r["candidate"] == "ref_pool" and r["horizon"] == "all"
           and r["score_type"] == "rps"][0]
    assert "diff_vs_ref" not in ref


# --- Part B ----------------------------------------------------------------------

def test_a_partial_month_is_never_read_as_a_month():
    from pythia.tools import acled_nowcast as nc

    ser = {ym: 200 for ym in _months("2023-01", "2026-10")}
    con = _acled_db({"SDN": ser})
    nc.store_snapshot(con, [("SDN", "2026-11-01", 40)], month="2026-11-01",
                      snapshot_date="2026-11-11", latest_event_date="2026-11-07",
                      daily_rows=[("SDN", "2026-11-03", 40)])
    by_iso, live = brs._acled_series_all(con, "2026-01", "2026-12")
    assert "2026-11" not in by_iso["SDN"] and "2026-11" not in live
    # The level the references read is still the last complete month.
    state, _ = brs._acled_level(con, "SDN", "2026-12", "2026-11-13")
    assert state["level_ym"] == "2026-10"
    # And the monthly table never holds the partial count.
    assert con.execute("SELECT COUNT(*) FROM acled_monthly_fatalities WHERE month = '2026-11-01'").fetchone()[0] == 0


def test_nowcast_is_wide_when_few_days_are_covered():
    from pythia.tools import acled_nowcast as nc

    early = sorted(nc.predictive_counts(20, 0.1, 0.85, 400, 2.0))
    late = sorted(nc.predictive_counts(360, 0.9, 0.85, 400, 2.0))
    width = lambda xs: nc._quantile(xs, 0.9) - nc._quantile(xs, 0.1)  # noqa: E731
    assert width(early) > 2 * width(late)
    assert min(late) >= 360  # never below what is already counted


def test_nowcast_pool_needs_a_snapshot_dated_before_the_forecast():
    from pythia.tools import acled_nowcast as nc

    con = _acled_db({"SDN": {ym: 200 for ym in _months("2023-01", "2026-10")}})
    out, _src, why = nc.nowcast_pool_spds(con, "SDN", "2026-12", known_at="2026-11-13")
    assert out == {} and "no nowcast" in why["reason"]
    nc.store_snapshot(con, [("SDN", "2026-11-01", 100)], month="2026-11-01",
                      snapshot_date="2026-11-11", latest_event_date="2026-11-07")
    assert nc.build(con)["status"] == "ok"
    out, src, d = nc.nowcast_pool_spds(con, "SDN", "2026-12", known_at="2026-11-13")
    assert src == nc.NOWCAST_MODEL_SOURCE and set(out) == {1, 2, 3, 4, 5, 6}
    assert 0 < d["share_covered"] < 1
    # A snapshot taken after the forecast is not used.
    out2, _s, _d = nc.nowcast_pool_spds(con, "SDN", "2026-12", known_at="2026-11-10")
    assert out2 == {}


@pytest.mark.duckdb
def test_the_ingest_stores_the_partial_month_apart(tmp_path, monkeypatch):
    from resolver.cli import acled_to_duckdb
    from resolver.db import duckdb_io

    frame = pd.DataFrame({"iso3": ["SOM", "SOM"], "month": pd.to_datetime(["2026-10-01", "2026-11-01"]),
                          "fatalities": [583, 120], "source": ["ACLED"] * 2})

    class _Stub:
        latest_event_date = pd.Timestamp("2026-11-07")
        daily_fatalities = pd.DataFrame({"iso3": ["SOM"], "event_day": [pd.Timestamp("2026-11-05")],
                                         "fatalities": [120]})

        def __init__(self, *_a, **_k):
            pass

        def monthly_fatalities(self, *_a, **_k):
            return frame.copy()

    monkeypatch.setattr(acled_to_duckdb, "ACLEDClient", _Stub)
    monkeypatch.setenv("ACLED_TODAY", "2026-11-11")
    db = tmp_path / "a.duckdb"
    assert acled_to_duckdb.run(["--start", "2026-10-01", "--end", "2026-11-30", "--db", str(db)]) == 0
    con = duckdb_io.get_db(f"duckdb:///{db.as_posix()}")
    try:
        months = [str(r[0])[:7] for r in con.execute("SELECT month FROM acled_monthly_fatalities").fetchall()]
        snap = con.execute("SELECT iso3, fatalities, latest_event_date FROM acled_partial_month_snapshots").fetchall()
        daily = con.execute("SELECT COUNT(*) FROM acled_daily_fatalities").fetchone()[0]
    finally:
        duckdb_io.close_db(con)
    assert months == ["2026-10"]
    assert snap == [("SOM", 120, date(2026, 11, 7))]
    assert daily == 1


# --- Part C ----------------------------------------------------------------------

def test_a_cell_with_no_upward_move_is_not_called_a_separation():
    from pythia.tools import rc_transition as rt

    samples = [rt.Sample(f"q{i}", "AAA", 1, 2, "up", 3, 3, 2, date(2026, 8, 13), date(2026, 10, 12),
                         {0: 0.87, 1: 0.13}) for i in range(13)]
    point, lo, hi = rt.separation_interval(samples)
    assert point == pytest.approx(-0.13)
    assert lo < 0 < hi  # 0 of 13 against 13% expected says nothing


def test_shrinkage_pulls_a_small_cell_to_the_unconditional():
    from pythia.tools import rc_transition as rt

    shr = rt.shrink({1: 1.0}, {0: 0.9, 1: 0.1}, n=1)
    assert shr[1] < 0.2 and abs(sum(shr.values()) - 1) < 1e-9
    ratios = rt.tilt_ratios(shr, {0: 0.9, 1: 0.1})
    vec = rt.tilt_vector([0.1, 0.6, 0.3], 1, ratios, 0.005)
    assert vec[2] > 0.3 and abs(sum(vec) - 1) < 1e-9


def test_no_flag_leaves_the_reference_pool_alone():
    from pythia.tools import rc_transition as rt

    assert rt.cell_key(0, "up") == (0, "none")
    assert rt.tilt_vector([0.2, 0.8], 0, {}, 0.005) == pytest.approx([0.2, 0.8])


# --- Part D ----------------------------------------------------------------------

def test_relative_classes_are_centred_on_the_anchor_mode():
    from pythia.tools import relative_recalibration as rr

    assert [rr.rel_class(b, 3) for b in range(7)] == [0, 0, 1, 2, 3, 4, 4]


def test_relative_fit_moves_mass_toward_the_anchor_when_outcomes_sit_on_it():
    from pythia.tools import relative_recalibration as rr

    items = [rr.Item(f"q{i}", "fam", (None, None), [0.05, 0.1, 0.3, 0.35, 0.1, 0.05, 0.05],
                     3, 3 if i % 2 else 2, "2026-0" + str(1 + i % 6)) for i in range(40)]
    f = rr.fit_relative(items)
    assert f[2] > 1.0  # "on the anchor" was under-forecast
    out = rr.apply_relative(items[0].probs, 3, f)
    assert out[3] > items[0].probs[3] and abs(sum(out) - 1) < 1e-9
    lomo = rr.lomo_rps(items)
    assert set(lomo) == set(rr.METHODS) and lomo["relative"] <= lomo["raw"]


def test_recal_rel_rows_are_never_members():
    from pythia.forecast_names import is_non_member
    from pythia.tools import family_recalibration as fr

    for name in ("gpt-6-sol__recal_rel", "ensemble_anchored_v1__recal_rel"):
        assert is_non_member(name)
        assert fr.is_derived_name(name)
    assert fr.base_model_name("gpt-6-sol__recal_rel") == "gpt-6-sol"


def test_shadow_writes_nothing_when_off(monkeypatch):
    from pythia.tools import relative_recalibration as rr

    monkeypatch.delenv("PYTHIA_RELATIVE_RECALIBRATION_MODE", raising=False)
    assert rr.relative_mode() == "off"
    assert rr.write_shadow(duckdb.connect(":memory:"), "fc_1") == {"run_id": "fc_1", "mode": "off"}


# --- Part E ----------------------------------------------------------------------

def test_crisiswatch_tags():
    from pythia.tools import signal_hit_rates as sh

    assert sh.tags_for("deteriorated", None) == ["arrow:deteriorated"]
    assert sh.tags_for("unchanged", "conflict_risk") == ["listed:no_arrow", "alert:conflict_risk"]
    assert sh.tags_for(None, None) == ["listed:no_arrow", "untagged"]


def test_newcombe_interval_is_not_a_point_at_zero_of_n():
    from pythia.tools import signal_hit_rates as sh

    d, lo, hi = sh.diff_interval(0, 6, 9, 100)
    assert lo < d < hi and hi > 0


def test_hit_rates_join_editions_to_acled_moves():
    from pythia.tools import signal_hit_rates as sh

    con = _acled_db({"AAA": {"2026-01": 0, "2026-02": 50, "2026-03": 50, "2026-04": 50},
                     "BBB": {"2026-01": 0, "2026-02": 0, "2026-03": 0, "2026-04": 0}})
    con.execute("CREATE TABLE crisiswatch_entries (iso3 TEXT, month INTEGER, year INTEGER, arrow TEXT, alert_type TEXT)")
    con.execute("INSERT INTO crisiswatch_entries VALUES ('AAA', 1, 2026, 'deteriorated', NULL)")
    res = sh.compute(con)
    row = [r for r in res["rows"] if r["tag"] == "arrow:deteriorated" and r["months_ahead"] == 1][0]
    assert row["n"] == 1 and row["share_up"] == 1.0
    assert res["n_editions"] == 1


# --- Part F ----------------------------------------------------------------------

def test_views_ratio_is_against_its_own_earlier_forecasts():
    from pythia.tools import outside_forecasts as of

    vint = {"2026-07": {"2026-08": 100.0, "2026-09": 100.0},
            "2026-08": {"2026-09": 100.0, "2026-10": 100.0},
            "2026-09": {"2026-10": 300.0}}
    r = of.views_ratios(vint, "2026-09")
    assert r == {1: pytest.approx(301 / 101)}
    assert of.views_ratios({"2026-09": {"2026-10": 5.0}}, "2026-09") == {}


def test_cf_relative_percentile_and_change():
    from pythia.tools import outside_forecasts as of

    rel = of.cf_relative({"2026-08": 0.1, "2026-09": 0.3, "2026-10": 0.2}, "2026-10")
    assert rel["percentile"] == pytest.approx(200 / 3) and rel["change"] == pytest.approx(-0.1)


def test_relative_formatter_is_silent_for_a_stale_source():
    from horizon_scanner.conflict_forecasts import format_conflict_forecasts_relative

    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE conflict_forecasts (source TEXT, iso3 TEXT, metric TEXT, value DOUBLE, "
                "forecast_issue_date DATE, target_month DATE)")
    for issue, tgt, v in (("2026-06-01", "2026-07-01", 10), ("2026-07-01", "2026-08-01", 10),
                          ("2026-08-01", "2026-09-01", 30)):
        con.execute("INSERT INTO conflict_forecasts VALUES ('VIEWS', 'AAA', 'views_predicted_fatalities', ?, ?, ?)",
                    [v, issue, tgt])
    con.execute("INSERT INTO conflict_forecasts VALUES ('VIEWS', 'AAA', 'views_predicted_fatalities', 10, '2026-06-01', '2026-08-01')")
    assert format_conflict_forecasts_relative("AAA", con=con, today=date(2027, 3, 1)) == ""
    text = format_conflict_forecasts_relative("AAA", con=con, today=date(2026, 8, 13))
    assert "VIEWS (issued 2026-08)" in text and "not yet measured" in text


# --- pre-13 December follow-up, Part E: does the flag predict that anything moves? ---


def _mv(qid, level, start, outcome, h=1):
    from pythia.tools import rc_transition as rt

    return rt.Sample(qid, "AAA", h, level, "up", start, outcome, h, date(2026, 8, 13),
                     date(2026, 10, 12), {0: 1.0})


def test_movement_counts_a_question_once_and_compares_within_band():
    from pythia.tools import rc_transition as rt

    samples = []
    # Band 2 (start bucket 3): 12 flagged, 9 move; 12 unflagged, 3 move.
    for i in range(12):
        samples.append(_mv(f"f{i}", 1, 3, 4 if i < 9 else 3))
        samples.append(_mv(f"f{i}", 1, 3, 3, h=2))  # second horizon: the question still counts once
        samples.append(_mv(f"u{i}", 0, 3, 4 if i < 3 else 3))
    rows = rt.movement_cells(samples)
    pooled = [r for r in rows if r["rc_level"] == rt.POOLED and r["band"] == rt.ALL_BANDS
              and r["moved"] == "moved1"][0]
    assert pooled["n_flagged"] == 12 and pooled["k_flagged"] == 9
    assert pooled["n_unflagged"] == 12 and pooled["k_unflagged"] == 3
    assert pooled["diff"] == pytest.approx(0.5)
    assert pooled["called"] and pooled["separates"] and pooled["lo90"] > 0
    assert "predicts movement" in rt.movement_sentence(rows)


def test_movement_is_never_called_under_ten():
    from pythia.tools import rc_transition as rt

    samples = [_mv(f"f{i}", 2, 3, 5) for i in range(6)] + [_mv(f"u{i}", 0, 3, 3) for i in range(6)]
    rows = rt.movement_cells(samples)
    assert all(not r["called"] and not r["separates"] for r in rows)
    assert "too few" in rt.movement_sentence(rows)
