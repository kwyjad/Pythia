# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Prompt 10 Part B (Dec 2026): ReliefWeb counts, fires in conflict cells,
local-language news, and the move targets the signals are scored against."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta

import duckdb
import pytest

from pythia.tools import early_signals as es


def _rw_response(days_titles, total=None):
    data = [{"fields": {"date": {"created": f"{d}T08:00:00+00:00"}, "title": t}} for d, t in days_titles]
    return {"data": data, "totalCount": total if total is not None else len(data)}


def test_reliefweb_counts_by_day_and_pages_to_the_total():
    con = duckdb.connect()
    es.ensure_tables(con)
    calls = []

    def post(url, payload, params, timeout):
        calls.append(payload)
        src = [c["value"] for c in payload["filter"]["conditions"] if c["field"] == "source.shortname"][0]
        if src == "OCHA":
            if payload["offset"] == 0:
                return _rw_response([("2024-03-02", "Sudan: Flash Update No. 3"), ("2024-03-02", "Sitrep")], total=1001)
            return _rw_response([("2024-03-09", "Situation Report")], total=1001)
        return _rw_response([("2024-03-05", "DTM Emergency Tracking - Darfur")])

    tot = es.fetch_reliefweb(con, "SDN", date(2024, 3, 1), date(2024, 3, 31), post=post, pause=0)
    assert tot == {"rw_ocha_conflict": 3, "rw_ocha_flash": 1, "rw_iom_ett": 1}
    assert sum(1 for c in calls if any(x["value"] == "OCHA" for x in c["filter"]["conditions"])) == 2
    rows = con.execute(f"SELECT source, day, n FROM {es.DAILY_TABLE} ORDER BY 1, 2").fetchall()
    assert ("rw_ocha_conflict", date(2024, 3, 2), 2) in rows
    # the country filter uses the primary country, never any country tagged
    assert calls[0]["filter"]["conditions"][0]["field"] == "primary_country.iso3"


def test_a_changed_reliefweb_shape_is_a_failed_read_not_zero_reports():
    con = duckdb.connect()
    es.ensure_tables(con)
    tot = es.fetch_reliefweb(con, "SDN", date(2024, 3, 1), date(2024, 3, 31),
                             post=lambda *a: {"error": "moved"}, pause=0)
    assert tot == {}
    ok = con.execute(f"SELECT COUNT(*) FROM {es.FETCH_LOG_TABLE} WHERE ok").fetchone()[0]
    assert ok == 0
    assert es.read_spans(con) == {}          # so no feature reads the month as quiet


def test_rate_ratio_needs_the_year_before_to_have_been_read():
    days = {date(2024, 3, 10): 4}
    spans = [(date(2023, 3, 1), date(2024, 3, 31))]
    v = es.rate_ratio(days, date(2024, 3, 1), date(2024, 3, 12), spans)
    assert v == pytest.approx(math.log(5.0 / 1.0))
    assert es.rate_ratio(days, date(2024, 3, 1), date(2024, 3, 12), [(date(2024, 1, 1), date(2024, 3, 31))]) is None


def test_firms_counts_only_conflict_cells_and_hides_the_key():
    con = duckdb.connect()
    es.ensure_tables(con)
    con.execute("CREATE TABLE acled_conflict_cells (iso3 TEXT, ym TEXT, cell TEXT, events INTEGER)")
    con.execute("INSERT INTO acled_conflict_cells VALUES ('SDN', '2024-02', '13.0,25.0', 3)")
    body = ("latitude,longitude,brightness,acq_date\n13.2,25.1,330,2024-03-03\n13.3,25.4,331,2024-03-04\n"
            "15.0,30.0,320,2024-03-04\n")
    urls = []

    def get(url, timeout):
        urls.append(url)
        return 200, body

    n = es.fetch_firms_month(con, "SDN", "2024-03", key="SECRETKEY", get=get, today=date(2026, 1, 1), pause=0)
    assert n == 2 * len(urls)                 # each call returns the same two in-cell fires
    assert all("/MODIS_SP/" in u for u in urls)
    assert len(urls) == 7                     # March in calls of at most 5 days


def test_no_firms_request_asks_more_than_five_days():
    # FIRMS answers HTTP 400 "Invalid day range. Expects [1..5]." to anything
    # longer; at 10 days the first backfill read nothing.
    con = duckdb.connect()
    es.ensure_tables(con)
    con.execute("CREATE TABLE acled_conflict_cells (iso3 TEXT, ym TEXT, cell TEXT, events INTEGER)")
    con.execute("INSERT INTO acled_conflict_cells VALUES ('SDN', '2024-02', '13.0,25.0', 3)")
    ranges, starts = [], []

    def get(url, timeout):
        parts = url.rstrip("/").split("/")
        ranges.append(int(parts[-2]))
        starts.append(date.fromisoformat(parts[-1]))
        return 200, "latitude,longitude,brightness,acq_date\n"

    for ym in ("2024-02", "2024-03", "2024-04"):
        ranges.clear(); starts.clear()
        assert es.fetch_firms_month(con, "SDN", ym, key="K", get=get, today=date(2026, 1, 1), pause=0) == 0
        assert ranges and all(1 <= r <= 5 for r in ranges)
        # the calls cover the whole month, each day once
        days = {s + timedelta(days=i) for s, r in zip(starts, ranges) for i in range(r)}
        first = date(int(ym[:4]), int(ym[5:]), 1)
        assert min(days) == first and len(days) == sum(ranges) == (max(days) - first).days + 1
        assert max(days).month == first.month and (max(days) + timedelta(days=1)).month != first.month
    # A refusal of the key is not a failed month: it raises and logs nothing.
    with pytest.raises(es.FirmsRefused) as refused:
        es.fetch_firms_month(con, "SDN", "2024-04", key="SECRETKEY",
                             get=lambda u, t: (403, "Invalid MAP_KEY SECRETKEY"), today=date(2026, 1, 1), pause=0)
    assert refused.value.kind == "invalid_map_key" and "SECRETKEY" not in str(refused.value)
    assert con.execute(f"SELECT COUNT(*) FROM {es.FETCH_LOG_TABLE} WHERE NOT ok").fetchone()[0] == 0
    bad = es.fetch_firms_month(con, "SDN", "2024-04", key="SECRETKEY",
                               get=lambda u, t: (500, "server error SECRETKEY"), today=date(2026, 1, 1), pause=0)
    assert bad is None
    err = con.execute(f"SELECT error FROM {es.FETCH_LOG_TABLE} WHERE NOT ok").fetchone()[0]
    assert "SECRETKEY" not in err


def _firms_db():
    con = duckdb.connect()
    es.ensure_tables(con)
    con.execute("CREATE TABLE acled_conflict_cells (iso3 TEXT, ym TEXT, cell TEXT, events INTEGER)")
    for ym in ("2024-01", "2024-02", "2024-03"):
        con.execute("INSERT INTO acled_conflict_cells VALUES ('SDN', ?, '13.0,25.0', 1)", [ym])
    return con


def test_a_refusal_is_waited_out_and_the_month_asked_again(monkeypatch):
    """The second backfill read 838 months and then kept asking while refused,
    so the window never reset: 15,836 months failed. A refusal now waits and
    the same month is asked again; nothing is logged as failed."""
    slept = []
    monkeypatch.setattr(es.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setenv("FIRMS_MAP_KEY", "K")
    con = _firms_db()
    answers = iter([(400, "Exceeding allowed transaction limit."), (400, "Invalid MAP_KEY.")])

    def get(url, timeout):
        if "mapkey_status" in url:
            return 200, '{"transaction_limit": 5000, "current_transactions": 10}'
        return next(answers, (200, "latitude,longitude,acq_date\n"))

    rep = es.fetch(con, since="2024-03", sources=["firms"], today=date(2024, 4, 15), countries=["SDN"], get=get)
    r = rep["firms"]["MODIS"]
    assert r["months_read"] == 1 and r["months_not_read"] == 0 and rep["stopped_by"] is None
    assert r["refusals"] == {"transaction_limit": 1, "invalid_map_key": 1}
    assert slept.count(es.FIRMS_REFUSAL_WAIT_SEC) == 2
    assert con.execute(f"SELECT COUNT(*) FROM {es.FETCH_LOG_TABLE} WHERE NOT ok").fetchone()[0] == 0


def test_refusals_in_a_row_stop_the_run_and_leave_the_month_unread(monkeypatch):
    monkeypatch.setattr(es.time, "sleep", lambda s: None)
    monkeypatch.setenv("FIRMS_MAP_KEY", "K")
    con = _firms_db()
    n = []

    def get(url, timeout):
        if "mapkey_status" in url:
            return 200, '{"transaction_limit": 5000, "current_transactions": 10}'
        n.append(url)
        return 400, "Invalid MAP_KEY."

    rep = es.fetch(con, since="2024-03", sources=["firms"], today=date(2024, 4, 15), countries=["SDN"], get=get)
    assert rep["stopped_by"] == "firms_refused (invalid_map_key)"
    assert len(n) == es.FIRMS_MAX_REFUSALS
    assert con.execute(f"SELECT COUNT(*) FROM {es.FETCH_LOG_TABLE}").fetchone()[0] == 0


def test_the_pacer_keeps_requests_under_the_window_limit(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(es, "_now", lambda: clock[0])
    monkeypatch.setattr(es, "_sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    pacer = es.FirmsPacer(limit=10, window=600.0)
    stamps = []
    for _ in range(35):
        pacer.before_request()
        stamps.append(clock[0])
        clock[0] += 0.2
    for t in stamps:
        assert sum(1 for u in stamps if t <= u < t + 600.0) <= 10


def test_the_firms_anomaly_needs_two_earlier_years():
    firms = {("c", "2024-03"): 30, ("c", "2023-03"): 10, ("c", "2022-03"): 10}
    cache = {"firms": firms, "cells": lambda iso, ym: {"c"}}
    assert es.firms_anomaly(cache, "X", "2024-03") == pytest.approx(math.log(31 / 11))
    del firms[("c", "2022-03")]
    assert es.firms_anomaly(cache, "X", "2024-03") is None


def test_the_early_group_reads_only_what_was_known_on_the_13th():
    con = duckdb.connect()
    es.ensure_tables(con)
    es._log_fetch(con, "rw_ocha_conflict", "SDN", date(2022, 1, 1), date(2024, 12, 31), 3, True)
    for d in (date(2024, 3, 5), date(2024, 3, 12), date(2024, 3, 13)):
        con.execute(f"INSERT INTO {es.DAILY_TABLE} VALUES ('rw_ocha_conflict', 'SDN', ?, 1)", [d])
    frame = [{"iso3": "SDN", "month": "2024-03"}]
    labels = es.early_group(con, frame)
    # the report on the 13th is not counted in the 14 days before the 13th
    assert frame[0]["early:rw_ocha_conflict_14d"] == pytest.approx(math.log(3.0 / 1.0))
    assert "early:rw_ocha_conflict_14d" in labels


def test_the_early_group_is_registered_and_kept_out_of_the_screen():
    from pythia.tools import escalation_features as ef
    from pythia.tools import escalation_screen as scr

    assert "early" in ef.GROUPS
    assert not any(p.startswith("early") for p in scr.V1_PREFIXES)


def test_move_targets_are_opt_in():
    from pythia.tools import escalation_events as ee
    from pythia.tools import escalation_signals as sig

    assert sig.KINDS == sig.EVENT_KINDS
    try:
        sig.set_targets("moves")
        assert sig.BREAK in sig.KINDS and sig.UP2 in sig.KINDS
        r = ee.Row(iso3="A", month="2024-03", region="x", targets=[30.0, 600.0, 10.0], level_value=10.0)
        mv = sig._moves(r, {1: [0.1, 0.2, 0.5, 0.1, 0.05, 0.03, 0.02], 2: [0.0] * 7, 3: [0.0] * 7})
        assert mv[sig.BREAK]["event"] and mv[sig.BREAK]["p"] == pytest.approx(0.5)
        assert mv[sig.UP2]["event"] and mv[sig.UP2]["first"] == "2024-05"   # 30 is one up; 600 is two
        d = {"moves": mv}
        assert sig.at_risk(d, sig.UP2) and sig.is_event(d, sig.UP2)
    finally:
        sig.set_targets("events")
    assert sig.KINDS == sig.EVENT_KINDS


def test_local_news_keeps_only_quotes_found_in_a_listed_result():
    from pythia.tools import local_news_signal as ln

    results = [{"url": "https://a", "title": "Affrontements à Ménaka", "snippet": "De violents combats ont éclaté"}]
    ans = json.dumps({"reports": [
        {"url": "https://a", "quote": "De violents combats ont éclaté", "kind": "new_fighting"},
        {"url": "https://a", "quote": "invented sentence not in the text", "kind": "new_fighting"},
        {"url": "https://b", "quote": "Affrontements", "kind": "new_fighting"},
    ]})
    ok, bad = ln.verify(ans, results)
    assert len(ok) == 1 and bad == 2


def test_local_news_runs_under_its_cap(monkeypatch):
    from pythia.tools import local_news_signal as ln

    con = duckdb.connect()
    monkeypatch.setattr(ln, "top_countries", lambda con, **k: ("2027-01", ["MLI", "SDN", "XXX"]))
    searched = []

    def search(q, lang, country):
        searched.append((lang, country))
        return [{"url": "https://a", "title": "t", "snippet": "combats à Gao aujourd'hui"}]

    def call(prompt):
        return json.dumps({"reports": [{"url": "https://a", "quote": "combats à Gao", "kind": "new_fighting"}]}), \
            {"cost_usd": 0.01}, ""

    out = ln.run(con, max_usd=1.0, search=search, call=call, log_calls=False)
    by = {(r["iso3"], r.get("lang")): r for r in out["rows"]}
    assert by[("MLI", "fr")]["reports"] == 1
    assert by[("XXX", None)]["status"] == "no_language_listed"
    assert out["spent_usd"] <= 1.0 + 0.02
    stored = con.execute(f"SELECT COUNT(*) FROM {ln.TABLE}").fetchone()[0]
    assert stored == len([r for r in out["rows"] if r.get("lang")])


def test_every_local_news_request_uses_codes_brave_accepts():
    """Brave answers any other code with HTTP 422, and three in a row stop
    every search after them (13 December 2026)."""
    from pythia.tools import local_news_signal as ln
    from pythia.web_research.backends import brave_search as bs

    for iso, langs in ln.LANGS.items():
        for lang in langs:
            code, region = bs.supported_hints(lang, ln._iso2(iso))
            assert region in bs.BRAVE_COUNTRIES, iso
            assert code is None or code in bs.BRAVE_SEARCH_LANGS, lang
    assert bs.supported_hints("ar", "LB") == ("ar", "ALL")
    assert bs.supported_hints("pt", "BR") == ("pt-br", "BR")
    assert bs.supported_hints("pt", "MZ") == ("pt-pt", "ALL")
    assert bs.supported_hints(None, None) == (None, None)


def _ln_status(monkeypatch, *, http, results=(), answer='{"reports": []}'):
    from pythia.tools import local_news_signal as ln
    from pythia.web_research import brave_circuit_breaker
    from pythia.web_research.backends import brave_search as bs

    brave_circuit_breaker.reset()
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "x")
    monkeypatch.setattr(ln, "top_countries", lambda con, **k: ("2027-02", ["LBN", "IRN", "AFG", "TUR"]))

    class Resp:
        status_code = http

        def json(self):
            return {"web": {"results": list(results)}}

    monkeypatch.setattr(bs.requests, "get", lambda *a, **k: Resp())
    con = duckdb.connect()
    out = ln.run(con, call=lambda p: (answer, {"cost_usd": 0.001}, ""), log_calls=False)
    brave_circuit_breaker.reset()
    return out, [r[0] for r in con.execute(f"SELECT status FROM {ln.TABLE}").fetchall()]


def test_a_refused_search_is_unread_not_quiet(monkeypatch, capsys):
    out, stored = _ln_status(monkeypatch, http=422)
    assert stored[:3] == ["search_failed:http_422"] * 3
    assert stored[3:] == ["search_failed:circuit_breaker_tripped"] * 2  # Pashto, Turkish
    assert out["n_unread"] == 5 and "5 of 5 searches were not read" in capsys.readouterr().out


def test_an_answered_search_with_nothing_in_it_is_quiet(monkeypatch):
    out, stored = _ln_status(monkeypatch, http=200)
    assert set(stored) == {"ok"} and out["n_unread"] == 0


def test_a_model_answer_nobody_can_read_is_unread(monkeypatch):
    hit = [{"url": "https://a", "title": "t", "description": "d"}]
    _, stored = _ln_status(monkeypatch, http=200, results=hit, answer="I could not find")
    assert set(stored) == {"model_unreadable"}


def test_the_first_runs_false_zeros_are_relabelled():
    from pythia.tools import local_news_signal as ln

    con = duckdb.connect()
    ln.ensure_table(con)
    row = "INSERT INTO local_news_signal (epoch, iso3, n_results, status, created_at) VALUES "
    con.execute(row + "('2027-01', 'LBN', 0, 'ok', '2026-12-13 12:35:12'), ('2027-02', 'LBN', 0, 'ok', '2027-01-13')")
    ln.ensure_table(con)
    got = con.execute("SELECT status FROM local_news_signal ORDER BY epoch").fetchall()
    assert got[0][0].startswith("search_failed") and got[1][0] == "ok"


def test_a_signal_is_judged_only_in_months_the_pool_also_covers():
    from pythia.tools import escalation_signals as sig

    def row(month, pool):
        return {"month": month, "asked": True, "iso3": "A",
                "values": {"x": 1.0}, "pool": pool}

    frame = [row("2016-01", None), row("2019-01", 0.2)]
    orig_vo, orig_ar = sig.value_of, sig.at_risk
    try:
        sig.value_of = lambda d, s, k: d["pool"] if s == "pool" else d["values"].get(s)
        sig.at_risk = lambda d, k: True
        assert list(sig._months_for(frame, "x", "onset", "all")) == ["2019-01"]
    finally:
        sig.value_of, sig.at_risk = orig_vo, orig_ar


def test_the_pacer_waits_while_firms_says_the_key_is_near_its_limit(monkeypatch):
    """FIRMS weighs a request by more than one transaction, so the pacer reads
    FIRMS's own count and waits while it is within the margin of the limit."""
    slept = []
    monkeypatch.setattr(es, "_sleep", lambda s: slept.append(s))
    counts = iter([4900, 4700, 1200])

    def get(url, timeout):
        assert "mapkey_status" in url and "MAP_KEY=K" in url
        return 200, '{"transaction_limit": 5000, "current_transactions": %d}' % next(counts)

    pacer = es.FirmsPacer(key="K", get=get, every=20)
    pacer.before_request()
    assert slept == [es.FIRMS_STATUS_WAIT_SEC] * 2 and pacer.status_checks == 3
    for _ in range(19):
        pacer.before_request()  # no status read until the 21st request
    assert pacer.status_checks == 3


def test_an_unreadable_key_status_does_not_stop_the_fetch(monkeypatch):
    monkeypatch.setattr(es, "_sleep", lambda s: None)
    pacer = es.FirmsPacer(key="K", get=lambda u, t: (503, "busy"))
    pacer.before_request()
    assert pacer.status_unreadable == 1 and pacer.waited_sec == 0


def test_local_news_every_search_names_its_country():
    """Most of these countries have no search region, so a query without the
    name reads the whole world's news in that language."""
    from pythia.tools import local_news_signal as ln

    for iso, langs in ln.LANGS.items():
        for lang in langs:
            q = ln.query_for(iso, lang)
            assert q.startswith(ln._NAMES[lang][iso]) and q.endswith(ln._WORDS[lang])
