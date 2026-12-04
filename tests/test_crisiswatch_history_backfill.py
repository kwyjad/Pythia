# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The CrisisWatch history backfill is polite and resumable (Dec 2026).

The deep walk of 4 December 2026 recovered three editions, was refused by
archive.org after 11 downloads, and then counted an attempt for all 43
editions it never reached. These tests pin: Retry-After and exponential
back-off, a clean stop at a refusal, the ``tried`` / ``not_reached`` split,
walking in the order given, the resume order, walks counted only when they
happened, and the weekly gate.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pytest

import scripts.refresh_crisiswatch as rc
from scripts.ci import crisiswatch_history_gate as gate


# --- polite GET ------------------------------------------------------------

class _Resp:
    def __init__(self, status, headers=None, body=b"ok"):
        self.status_code = status
        self.headers = headers or {}
        self.content = body


def _patch_get(monkeypatch, responses):
    seq = list(responses)
    calls = []

    def fake_get(url, **kw):
        calls.append(url)
        item = seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(rc.requests, "get", fake_get)
    return calls


def test_backoff_doubles_and_honours_retry_after(monkeypatch):
    sleeps = []
    monkeypatch.setattr(rc.time, "sleep", sleeps.append)
    _patch_get(monkeypatch, [_Resp(500), _Resp(429, {"Retry-After": "90"}), _Resp(200)])
    rc._LAST_REFUSAL.clear()
    resp = rc._get_with_retries("u", max_attempts=3, backoff_sec=10)
    assert resp is not None and resp.status_code == 200
    # 10s after the first failure; after the second the back-off would be
    # 20s but the server asked for 90.
    assert sleeps == [10, 90]
    assert not rc._LAST_REFUSAL


def test_a_long_retry_after_stops_and_is_recorded(monkeypatch):
    sleeps = []
    monkeypatch.setattr(rc.time, "sleep", sleeps.append)
    _patch_get(monkeypatch, [_Resp(429, {"Retry-After": "3600"})])
    rc._LAST_REFUSAL.clear()
    assert rc._get_with_retries("u", max_attempts=3, backoff_sec=1) is None
    assert sleeps == []
    assert rc._LAST_REFUSAL["reason"] == "HTTP 429"
    assert rc._LAST_REFUSAL["retry_after"] == 3600


def test_a_refused_connection_that_outlasts_the_retries_is_a_refusal(monkeypatch):
    monkeypatch.setattr(rc.time, "sleep", lambda s: None)
    err = rc.requests.ConnectionError("[Errno 111] Connection refused")
    _patch_get(monkeypatch, [err, err, err])
    rc._LAST_REFUSAL.clear()
    assert rc._get_with_retries("u", max_attempts=3, backoff_sec=1) is None
    assert rc._LAST_REFUSAL["reason"] == "connection refused"


def test_a_404_is_not_a_refusal(monkeypatch):
    _patch_get(monkeypatch, [_Resp(404)])
    rc._LAST_REFUSAL.clear()
    assert rc._get_with_retries("u") is None
    assert not rc._LAST_REFUSAL


def test_retry_after_reads_an_http_date():
    when = datetime(2030, 1, 1, tzinfo=timezone.utc)
    secs = rc._retry_after_seconds("Tue, 01 Jan 2030 00:00:00 GMT")
    assert secs is not None and abs(secs - (when - datetime.now(timezone.utc)).total_seconds()) < 5


# --- the walk ----------------------------------------------------------------

class _Archive:
    """Captures per month, and a refusal after ``refuse_after`` downloads."""

    def __init__(self, editions_by_capture, refuse_after=None):
        self.by_capture = editions_by_capture
        self.refuse_after = refuse_after
        self.downloads = 0

    def cdx(self, *, from_date, to_date, limit, timeout_sec=30):
        return [t for t in self.by_capture if from_date <= t[:8] <= to_date]

    def fetch(self, timestamp, timeout_sec=120):
        self.downloads += 1
        if self.refuse_after is not None and self.downloads > self.refuse_after:
            rc._LAST_REFUSAL.update({"url": timestamp, "reason": "connection refused",
                                     "retry_after": None})
            return None
        return self.by_capture[timestamp]


def _parse(html, provenance=""):
    y, m = html.split("-")
    return {"month": ["", "January", "February", "March", "April", "May", "June", "July",
                      "August", "September", "October", "November", "December"][int(m)],
            "year": int(y), "entries": [{"x": 1}],
            "parse_accounting": {"resolved_iso3": 1}}


@pytest.fixture
def archive(monkeypatch):
    def make(by_capture, refuse_after=None):
        a = _Archive(by_capture, refuse_after)
        monkeypatch.setattr(rc, "_cdx_timestamps", a.cdx)
        monkeypatch.setattr(rc, "_list_wayback_snapshots", lambda **kw: [])
        monkeypatch.setattr(rc, "_fetch_snapshot_html", a.fetch)
        monkeypatch.setattr(rc, "parse_edition", _parse)
        monkeypatch.setattr(rc, "_record_backfill_accounting", lambda r: None)
        return a
    return make


def test_a_refusal_stops_the_walk_and_splits_tried_from_not_reached(archive, tmp_path):
    # Captures for 2024-01 and 2024-02 (published the month after); the
    # archive refuses after the first download.
    archive({"20240205000000": "2024-01", "20240305000000": "2024-02",
             "20240405000000": "2024-03"}, refuse_after=1)
    res = rc.backfill_editions("2024-01,2024-02,2024-03", backfill_dir=tmp_path, pause_sec=0)
    assert res["recovered"] == ["2024-01"]
    assert res["refused"]["reason"] == "connection refused"
    assert "archive.org refused" in res["stopped_early"]
    assert res["tried"] == []
    assert res["not_reached"] == ["2024-02", "2024-03"]


def test_editions_are_walked_in_the_order_given(archive, tmp_path):
    a = archive({"20240205000000": "2024-01", "20240305000000": "2024-02"})
    res = rc.backfill_editions("2024-02,2024-01", backfill_dir=tmp_path, pause_sec=0)
    assert res["wanted"] == ["2024-02", "2024-01"]
    assert res["recovered"] == ["2024-02", "2024-01"]
    assert a.downloads == 2


def test_an_edition_with_no_capture_counts_as_walked(archive, tmp_path):
    archive({})
    res = rc.backfill_editions("2024-01", backfill_dir=tmp_path, pause_sec=0)
    assert res["tried"] == ["2024-01"] and res["not_reached"] == []


def test_the_pause_doubles_after_a_failed_download(archive, tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(rc.time, "sleep", sleeps.append)
    a = archive({"20240201000000": "2024-01", "20240202000000": "2024-01",
                 "20240203000000": "2024-01"})
    calls = {"n": 0}

    def flaky(timestamp, timeout_sec=120):
        calls["n"] += 1
        return None if calls["n"] < 3 else a.by_capture[timestamp]

    monkeypatch.setattr(rc, "_fetch_snapshot_html", flaky)
    res = rc.backfill_editions("2024-01", backfill_dir=tmp_path, pause_sec=4)
    assert res["recovered"] == ["2024-01"]
    assert sleeps == [8, 16]


# --- the attempts table and the resume order (needs DuckDB) ------------------

@pytest.fixture
def cw_db(tmp_path, monkeypatch):
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "cw.duckdb"
    monkeypatch.setenv("PYTHIA_DB_URL", f"duckdb:///{path}")
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE crisiswatch_entries (iso3 TEXT, year INTEGER, month INTEGER)")
    con.execute("INSERT INTO crisiswatch_entries VALUES ('SDN', 2026, 10)")
    # The old table shape, with the 4 December rows: an attempt each, never walked.
    con.execute("CREATE TABLE crisiswatch_backfill_attempts (edition TEXT PRIMARY KEY, "
                "attempts INTEGER NOT NULL, last_attempt DATE NOT NULL)")
    for ed in ("2024-01", "2024-02", "2024-03"):
        con.execute("INSERT INTO crisiswatch_backfill_attempts VALUES (?, 3, ?)",
                    [ed, date(2026, 12, 4)])
    con.close()
    from pythia.db import schema
    try:
        schema.close_pooled_connections()
    except Exception:  # noqa: BLE001
        pass
    return path


def test_attempts_a_walk_never_made_do_not_shelve_an_edition(cw_db):
    from horizon_scanner import crisiswatch as cw

    # Three attempts each under the old count, but none walked: not gaps.
    assert cw._archive_gaps(date(2026, 12, 20)) == set()
    cw.record_backfill_attempts(["2024-01"], today=date(2026, 12, 20))
    cw.record_backfill_attempts(["2024-01"], today=date(2026, 12, 27))
    cw.record_backfill_attempts(["2024-01"], today=date(2027, 1, 3))
    assert cw._archive_gaps(date(2027, 1, 4)) == {"2024-01"}


def test_backfill_order_puts_unwalked_editions_first_newest_first(cw_db):
    from horizon_scanner import crisiswatch as cw

    cw.record_backfill_attempts(["2024-03"], today=date(2026, 12, 20))
    order = cw.backfill_order(["2024-01", "2024-03", "2025-06", "2024-02"])
    assert order == ["2025-06", "2024-02", "2024-01", "2024-03"]


def test_backfill_state_says_what_is_left(cw_db):
    from horizon_scanner import crisiswatch as cw

    st = cw.backfill_state(3, {"recovered": [], "tried": ["2026-09"],
                               "not_reached": ["2026-08"]}, today=date(2026, 12, 4))
    assert st["editions_held_in_window"] == 1
    assert st["missing"] == ["2026-09", "2026-11"]
    assert st["complete"] is False
    assert st["not_reached_this_run"] == ["2026-08"]


# --- the weekly gate ------------------------------------------------------------

def _at(day, hour=9):
    return datetime(2026, 12, day, hour, 23, tzinfo=timezone.utc)


@pytest.mark.parametrize("day", [10, 11, 12, 13, 14])
def test_the_gate_never_runs_in_a_chain_window(day):
    d = gate.decide(now=_at(day), state=None, event="schedule")
    assert d["proceed"] is False and "chain window" in d["reason"]


def test_the_gate_will_not_run_into_a_chain_window():
    # Starting at 23:00 on the 9th, a two-hour run would end on the 10th.
    d = gate.decide(now=_at(9, 23), state=None, event="schedule")
    assert d["proceed"] is False


def test_the_gate_runs_while_editions_are_missing():
    d = gate.decide(now=_at(16), state={"complete": False, "missing": ["2024-01"]},
                    event="schedule")
    assert d["proceed"] is True and d["disable"] is False


def test_the_gate_stops_itself_when_nothing_is_missing():
    st = {"complete": True, "missing": [], "editions_held_in_window": 58, "window_months": 60}
    d = gate.decide(now=_at(16), state=st, event="schedule")
    assert d == {**d, "proceed": False, "disable": True}
    # A person can still force a run, outside the window.
    assert gate.decide(now=_at(16), state=st, event="workflow_dispatch", force=True)["proceed"]
    assert not gate.decide(now=_at(12), state=st, event="workflow_dispatch", force=True)["proceed"]


def test_the_workflow_is_a_guarded_canonical_producer():
    root = Path(__file__).resolve().parents[1]
    wf = (root / ".github/workflows/crisiswatch_history_backfill.yml").read_text()
    assert "group: pythia-resolver-db" in wf
    assert "guard-canonical-upload" in wf
    assert "check_pipeline_active" in wf
    for f in (".github/actions/download-canonical-db/action.yml",
              ".github/workflows/publish_latest_data.yml",
              ".github/workflows/run_horizon_scanner.yml"):
        assert "CrisisWatch History Backfill" in (root / f).read_text(), f
