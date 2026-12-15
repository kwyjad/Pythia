# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Prompt 10b Parts C and D: the extended ACLED death series and the
departure-dependent member weight."""

from __future__ import annotations

from datetime import date

import duckdb
import pytest

from pythia.tools import acled_extended as ax
from pythia.tools import base_rate_spd as brs
from pythia.tools import departure_weight as dw


def _ym(y: int, m: int) -> str:
    return f"{y:04d}-{m:02d}"


def _months(first: str, last: str):
    y, m = int(first[:4]), int(first[5:7])
    while _ym(y, m) <= last:
        yield _ym(y, m)
        m += 1
        if m > 12:
            y, m = y + 1, 1


def _db(tmp_path):
    con = duckdb.connect(str(tmp_path / "x.duckdb"))
    con.execute("CREATE TABLE acled_monthly_fatalities (iso3 TEXT, month DATE, fatalities BIGINT, "
                "source TEXT, updated_at TIMESTAMP)")
    con.execute("CREATE TABLE acled_country_month_features (iso3 TEXT, ym TEXT, deaths_total DOUBLE, "
                "known_at DATE, extended_history BOOLEAN)")
    # SOM: covered from 2010 in the features; COL: only from 2018 (no early rows).
    for i, ym in enumerate(_months("2010-01", "2026-10")):
        v = 30 + (i % 7) * 10
        con.execute("INSERT INTO acled_country_month_features VALUES ('SOM', ?, ?, NULL, ?)",
                    [ym, float(v), ym < "2018-01"])
        if ym >= "2018-01":
            con.execute("INSERT INTO acled_monthly_fatalities VALUES ('SOM', ?, ?, 'ACLED', '2026-10-02')",
                        [ym + "-01", v])
            con.execute("INSERT INTO acled_monthly_fatalities VALUES ('COL', ?, 5, 'ACLED', '2026-10-02')",
                        [ym + "-01"])
            con.execute("INSERT INTO acled_country_month_features VALUES ('COL', ?, 5, NULL, FALSE)", [ym])
    return con


def test_production_references_are_unchanged_and_the_extended_series_is_opt_in(tmp_path):
    con = _db(tmp_path)
    ax.build(con)
    known = date(2025, 6, 13)
    plain = brs.reference_pool_v2_spds(con, "SOM", "2025-07", (1, 2, 3), known)
    assert brs.reference_pool_v2_spds(con, "SOM", "2025-07", (1, 2, 3), known, extended=False) == plain
    # A 2025 window reads only 2018+ months, so the extended read changes nothing there.
    assert brs.reference_pool_v2_spds(con, "SOM", "2025-07", (1, 2, 3), known, extended=True)[0] == plain[0]
    # Before 2018 there is no baseline without the opt-in, and one with it.
    early = date(2014, 6, 13)
    assert brs.reference_pool_v2_spds(con, "SOM", "2014-07", (1,), early)[0] == {}
    ext, _s, d = brs.reference_pool_v2_spds(con, "SOM", "2014-07", (1,), early, extended=True)
    assert ext and d["level_month"] == "2014-05"
    # A country ACLED did not cover before 2018 stays dark: no quiet zeros.
    assert brs.conflictology_spds(con, "COL", "2014-07", (1,), early, extended=True)[0] == {}
    assert not brs.extended_history_on()


def test_check_compares_the_two_series_from_2018(tmp_path):
    con = _db(tmp_path)
    ax.build(con)
    con.execute("UPDATE acled_monthly_fatalities SET fatalities = fatalities + 9 "
                "WHERE iso3 = 'SOM' AND month = '2024-12-01'")
    rep = ax.check(con)
    assert rep["n_both"] == 2 * len(list(_months("2018-01", "2026-10")))
    assert rep["n_both"] - rep["n_exact"] == 1 and rep["abs_diff_deaths"] == 9
    assert rep["largest"][0]["month"] == "2024-12"
    assert "Rows that differ are revisions" in ax.render(rep)


def _pair(qid, month, p, ref, j, cls, backed=None):
    return {"qid": qid, "h": 1, "j": j, "p": p, "ref": ref, "cls": cls, "target_ym": month,
            "departure": dw.tv_distance(p, ref), "shift": 0.0, "backed": backed}


def test_the_rules_never_fit_on_the_month_they_score():
    ref = [0.5, 0.5, 0.0]
    right = [0.0, 1.0, 0.0]
    # Month A the member is right, month B wrong: each month's fit sees only the other.
    pairs = [_pair("a", "2026-08", right, ref, 1, "break"), _pair("b", "2026-09", right, ref, 0, "stay")]
    scores, params = dw.loo_scores("fixed", pairs)
    assert dict(params)["2026-08"] == (0.0,)   # fitted on month B, where the member was wrong
    assert dict(params)["2026-09"] == (1.0,)
    assert scores[0] == pytest.approx(dw._rps(ref, 1))


def test_an_unbacked_departure_counts_as_none():
    p = {"departure": 0.8, "backed": False}
    assert dw._weight("backed", (0.0, 10.0), p) == pytest.approx(0.5)
    assert dw._weight("departure", (0.0, 10.0), p) > 0.99


def test_evaluate_says_how_many_break_pairs_are_missing():
    ref = [0.4, 0.4, 0.2]
    pairs = [_pair(f"q{i}", f"2026-{8 + i % 3:02d}", [0.1, 0.8, 0.1], ref, 1, "break" if i < 12 else "stay")
             for i in range(20)]
    res = dw.evaluate(pairs, ci=lambda by_q: (0.0, -0.1, 0.1))
    assert res["n_breaks"] == 12 and not res["called"] and res["more_break_pairs_needed"] == 18
    assert "backed" not in res["rules"]
    assert "18 more needed" in dw.render({("control", "m", "2"): res})


def test_a_window_across_new_year_is_covered_by_two_year_spans():
    """The fetch log stores a span per calendar year; a window crossing
    1 January must read as covered when the two spans meet."""
    from datetime import date as d
    from pythia.tools.early_signals import _covered, rate_ratio

    spans = [(d(2019, 1, 1), d(2019, 12, 31)), (d(2020, 1, 1), d(2020, 12, 31))]
    assert _covered(spans, d(2019, 6, 1), d(2020, 5, 31))
    assert not _covered(spans[:1], d(2019, 6, 1), d(2020, 5, 31))
    assert not _covered([spans[0], (d(2020, 2, 1), d(2020, 12, 31))], d(2019, 6, 1), d(2020, 5, 31))
    # the year before a June window, which crosses 1 January
    assert rate_ratio({d(2020, 6, 3): 2}, d(2020, 6, 1), d(2020, 6, 30), spans + [(d(2021, 1, 1), d(2021, 12, 31))]) is not None


def test_nowcast_backtest_main_registers_early_predictors_in_its_own_module(tmp_path, monkeypatch):
    """Run as ``python -m``, the backtest is ``__main__``; the early-signal
    predictors must be registered there, not only in a second import."""
    import duckdb
    from pythia.tools import nowcast_backtest as nb

    seen = []
    monkeypatch.setattr(nb, "EXTRA_PREDICTORS", [])
    monkeypatch.setattr(nb, "backtest", lambda con: seen.extend(n for n, _ in nb.EXTRA_PREDICTORS) or {"n_test": 0})
    monkeypatch.setattr(nb, "render", lambda rep: "", raising=False)
    db = tmp_path / "x.duckdb"
    duckdb.connect(str(db)).close()
    try:
        nb.main(["--db", str(db), "--out-dir", str(tmp_path / "o")])
    except Exception:  # noqa: BLE001  the stub report is not a full one
        pass
    assert "early:rw_ocha_conflict_d1_12" in seen and "early:rw_iom_ett_d1_12" in seen
