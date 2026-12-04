# Pythia / Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
"""The adversarial counter-evidence step is off for conflict (Dec 2026, Part D).

For ACE there is no search, no synthesis call and no block in the prompt, even
where an earlier run stored a check. Every other hazard is selected, loaded and
shown exactly as before.
"""

from __future__ import annotations

import json

import pytest

duckdb = pytest.importorskip("duckdb")

from forecaster import cli, prompts
from pythia import adversarial_check as adv

_CHECK = {"net_assessment": "strong_counter", "summary": "A proposed truce may reduce fighting.",
          "sources": []}
_HIST = {"source": "x", "summary": "24 months of data"}
_TRI = {"regime_change_level": 2, "regime_change_direction": "up",
        "regime_change_likelihood": 0.5, "regime_change_magnitude": 0.4, "triage_score": 0.6}
_RC = {"likelihood": 0.6, "magnitude": 0.6, "direction": "up", "window": "month_1-2"}


@pytest.fixture()
def db(tmp_path, monkeypatch):
    path = tmp_path / "t.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE hs_adversarial_checks (hs_run_id TEXT, iso3 TEXT, hazard_code TEXT, "
                "payload_json TEXT, created_at TIMESTAMP)")
    for hz in ("ACE", "FL"):
        con.execute("INSERT INTO hs_adversarial_checks VALUES ('hs_1', 'SDN', ?, ?, now())",
                    [hz, json.dumps(_CHECK)])
    con.close()
    url = f"duckdb:///{path}"
    monkeypatch.setenv("PYTHIA_DB_URL", url)
    monkeypatch.setenv("RESOLVER_DB_URL", url)
    monkeypatch.setenv("PYTHIA_PROMPT_V3_ORDER", "1")
    monkeypatch.setenv("PYTHIA_ADVERSARIAL_WITHHELD_SHARE", "0")
    monkeypatch.delenv("PYTHIA_ADVERSARIAL_EXCLUDED_HAZARDS", raising=False)
    monkeypatch.setattr(cli, "connect", lambda read_only=False: duckdb.connect(str(path)))
    prompts.reset_adversarial_eligibility()
    yield path
    prompts.reset_adversarial_eligibility()


def _prompt(hz: str, metric: str, sd):
    q = {"question_id": f"SDN_{hz}_{metric}_2027-01", "iso3": "SDN", "hazard_code": hz,
         "metric": metric, "wording": "w", "window_start_date": "2027-01-01",
         "target_month": "2027-06"}
    return prompts.build_spd_prompt_v2(q, _HIST, _TRI, {}, structured_data=sd, track=1)


def test_ace_is_excluded_by_default_and_flood_is_not(monkeypatch):
    assert not adv.adversarial_applies("ACE")
    assert adv.adversarial_applies("FL") and adv.adversarial_applies("DR") and adv.adversarial_applies("TC")
    monkeypatch.setenv("PYTHIA_ADVERSARIAL_EXCLUDED_HAZARDS", "none")
    assert adv.adversarial_applies("ACE")


def test_an_ace_track1_question_loads_no_check_and_its_prompt_has_no_block(db):
    sd = cli._load_structured_data("SDN", "ACE", hs_run_id="hs_1", rc_level=2)
    assert "adversarial_check" not in sd
    text = _prompt("ACE", "FATALITIES", sd)
    assert "ADVERSARIAL EVIDENCE CHECK" not in text
    assert prompts.adversarial_arm_applied("SDN_ACE_FATALITIES_2027-01") in (None, "n/a")


def test_a_flood_track1_question_is_unchanged(db):
    sd = cli._load_structured_data("SDN", "FL", hs_run_id="hs_1", rc_level=2)
    assert sd.get("adversarial_check") == _CHECK
    assert "ADVERSARIAL EVIDENCE CHECK" in _prompt("FL", "PA", sd)


def test_an_ace_check_makes_no_call_and_a_flood_check_still_does(monkeypatch):
    calls = []

    def boom(*a, **k):
        calls.append(a)
        raise RuntimeError("search reached")

    monkeypatch.setattr(adv, "_build_adversarial_queries", boom)
    assert adv.run_adversarial_check("SDN", "Sudan", "ACE", _RC, "hs_1") is None
    assert calls == []
    try:
        adv.run_adversarial_check("SDN", "Sudan", "FL", _RC, "hs_1")
    except RuntimeError:
        pass
    assert len(calls) == 1
