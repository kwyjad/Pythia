# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Escalation targets, the signals scored against them, and the routing date
gate (Dec 2026, prompt 7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pythia.tools import escalation_events as ee
from pythia.tools import escalation_signals as es

ROOT = Path(__file__).resolve().parents[2]


def _series(values, start="2020-01", iso="AAA", last=None, cov=None):
    months = ee.months_between(start, ee.ym_add(start, len(values) - 1))
    by = {iso: {m: float(v) for m, v in zip(months, values) if v is not None}}
    return ee.Series(by_iso=by, coverage_start={iso: cov or start}, region_start={"X": start},
                     last_month=last or months[-1])


def _month(start, k):
    return ee.ym_add(start, k)


# --- Part A ----------------------------------------------------------------

def test_onset_needs_twelve_quiet_months_and_a_target_at_25():
    vals = [0] * 12 + [3, 30, 0, 0]          # index 12 is the month in progress (ignored)
    s = _series(vals)
    m = _month("2020-01", 12)                 # level = index 11; quiet window indices 0..11
    r = ee.classify(s, "AAA", m)
    assert r.onset_at_risk and r.onset and r.onset_first == _month("2020-01", 13)
    vals[5] = 5                               # one month at 5 inside the quiet window
    r = ee.classify(_series(vals), "AAA", m)
    assert not r.onset_at_risk and not r.onset


def test_a_month_before_coverage_is_unknown_not_quiet():
    s = _series([0] * 16, cov="2020-06")
    r = ee.classify(s, "AAA", _month("2020-01", 12))
    assert not r.onset_at_risk                # the quiet window starts before coverage


def test_rows_need_all_three_targets():
    s = _series([0] * 14)
    assert ee.classify(s, "AAA", _month("2020-01", 12)) is None


def test_escalation_two_consecutive_months_two_buckets_up():
    base = [10, 12, 8, 15, 9, 11]             # median 10.5 -> bucket 5-24 (b=2); threshold 100
    s = _series(base + [0, 150, 200, 0, 0])   # forecast month = index 6 (level = index 5)
    r = ee.classify(s, "AAA", _month("2020-01", 6))
    assert r.esc_at_risk and r.base_bucket == 2 and r.esc_threshold == 100.0
    assert r.escalation and r.escalation_first == _month("2020-01", 7)


def test_spike_is_not_an_escalation_and_late_qualifier_is_undetermined():
    base = [10, 12, 8, 15, 9, 11]
    r = ee.classify(_series(base + [0, 150, 20, 20, 0]), "AAA", _month("2020-01", 6))
    assert not r.escalation and r.spike is True
    # A qualifying third target month with the next month unknown: undetermined.
    r = ee.classify(_series(base + [0, 20, 20, 150]), "AAA", _month("2020-01", 6))
    assert r.spike is None
    # ... and with the next month also qualifying: an escalation past the window.
    r = ee.classify(_series(base + [0, 20, 20, 150, 150]), "AAA", _month("2020-01", 6))
    assert r.spike is False and not r.escalation


def test_top_buckets_use_three_times_the_median():
    base = [600, 700, 650, 800, 700, 750]     # median 700 -> 500-999, b+2 does not exist
    b, thr = ee.escalation_threshold(700.0)
    assert b == 5 and thr == pytest.approx(2100.0)
    r = ee.classify(_series(base + [0, 2500, 2200, 0]), "AAA", _month("2020-01", 6))
    assert r.escalation


def test_one_escalation_seen_from_consecutive_months_is_one_episode():
    base = [10] * 6
    vals = base + [10, 150, 200, 300, 300, 300, 300]
    s = _series(vals)
    rows = [r for m in range(6, 10) if (r := ee.classify(s, "AAA", _month("2020-01", m)))]
    eps = ee.episodes(rows, ee.ESCALATION)
    assert len(eps) == 1


def test_asked_reads_the_six_month_window():
    w = {"AAA": ["2026-08"]}
    assert ee.asked(w, "AAA", "2026-08") and ee.asked(w, "AAA", "2027-01")
    assert not ee.asked(w, "AAA", "2027-02") and not ee.asked(w, "BBB", "2026-08")


def test_every_listed_country_has_one_region():
    seen = {}
    for reg, s in ee._REGIONS.items():
        for iso in s.split():
            assert iso not in seen, (iso, reg, seen.get(iso))
            seen[iso] = reg


# --- Part C ----------------------------------------------------------------

def test_prob_at_least_and_months_combination():
    vec = [0.5, 0.2, 0.1, 0.1, 0.05, 0.03, 0.02]
    assert es.prob_at_least(vec, 25.0) == pytest.approx(0.2)
    # 2100 sits in the open top bucket: half of it.
    assert es.prob_at_least(vec, 2100.0) == pytest.approx(0.01)
    # 750 straddles 500-999: half its range above.
    assert es.prob_at_least(vec, 750.0) == pytest.approx(0.03 * 0.5 + 0.02)
    assert es.combine_months([0.5, 0.5]) == pytest.approx(0.75)


def test_ties_share_the_remaining_alert_slots():
    c = es.top_k_credit([3.0, 2.0, 2.0, 2.0, None], 2)
    assert c[0] == 1.0 and c[1:4] == pytest.approx([1 / 3] * 3) and c[4] == 0.0


def _frame():
    rows = []
    for m in range(24):
        month = ee.ym_add("2019-01", m)
        for i in range(30):
            ev = (i == m % 30) and m % 2 == 0
            rows.append({"iso3": f"C{i:02d}", "month": month, "region": "X", "onset_at_risk": True,
                         "esc_at_risk": False, "onset": ev, "escalation": False, "asked": False,
                         "episode": {k: ((f"C{i:02d}", ee.ONSET, month) if ev else None) for k in es.KINDS},
                         "first": {}, "p_onset": 0.9 if ev else 0.01 + 0.001 * i, "mass": 0.5,
                         "edge": -1.0, "vol": float(i)})
    return rows


def test_a_perfect_pool_and_a_blind_signal():
    f = _frame()
    pool = es.evaluate(f, "pool", ee.ONSET, "all")
    assert pool["sig_recall@10"] == pytest.approx(1.0)
    blind = es.evaluate(f, "mass", ee.ONSET, "all")      # every row tied
    assert blind["sig_recall@10"] == pytest.approx(10 / 30)
    assert blind[f"recall@{es.HEADLINE_K}_minus_pool"] < 0


def test_too_few_events_cannot_be_judged():
    assert es.verdict({"signal": "vol", "episodes": 4}).startswith("cannot be judged")
    assert es.verdict({"signal": "pool", "episodes": 40}).startswith("baseline")


# --- Part D ----------------------------------------------------------------

def test_the_date_gate_routes_from_its_month(monkeypatch):
    from pythia.tools import ace_routing as ar

    monkeypatch.delenv(ar.ROUTING_ENV, raising=False)
    monkeypatch.setenv(ar.ROUTING_FROM_ENV, "2027-02")
    assert ar.routing_mode("2027-01") == "rc"
    assert ar.routing_mode("2027-02") == "baseline_uncertainty"
    assert ar.routing_mode("2027-06-01") == "baseline_uncertainty"
    assert ar.routing_mode() == "rc"               # no window: only the force flag counts
    monkeypatch.setenv(ar.ROUTING_ENV, "rc")
    assert ar.routing_mode("2027-03") == "baseline_uncertainty"
    monkeypatch.setenv(ar.ROUTING_FROM_ENV, "off")
    assert ar.routing_mode("2027-03") == "rc"
    monkeypatch.setenv(ar.ROUTING_ENV, "baseline_uncertainty")
    assert ar.routing_mode("2020-01") == "baseline_uncertainty"


def test_the_switch_is_set_in_config_and_both_workflows(monkeypatch):
    import yaml

    from pythia.tools import ace_routing as ar

    cfg = yaml.safe_load((ROOT / "pythia" / "config.yaml").read_text())
    assert cfg["forecaster"]["ace_routing"]["from"] == ar.SWITCH_FROM_MONTH == "2027-02"
    for wf in ("pythia_pipeline_stage.yml", "run_horizon_scanner.yml"):
        assert 'PYTHIA_ACE_ROUTING_FROM: "2027-02"' in (ROOT / ".github" / "workflows" / wf).read_text(), wf
    monkeypatch.delenv(ar.ROUTING_FROM_ENV, raising=False)
    assert ar.routing_from() == "2027-02"          # read from config with no env
    assert ar.routing_mode("2027-01") == "rc"


def test_the_anchored_fit_reads_one_routed_population(monkeypatch):
    from datetime import date

    from pythia.tools import ace_routing as ar
    from pythia.tools import anchored_pool as ap

    monkeypatch.setenv(ar.ROUTING_FROM_ENV, "2027-02")

    def s(q, window):
        return ap.Sample(question_id=q, run_id="r", horizon=1, member=[1.0], ref=[1.0], outcome=0,
                         target_ym=window, forecast_date=date(2027, 1, 13), extra={"window": window})

    old = [s(f"o{i}", "2026-12") for i in range(30)]
    few = [s(f"n{i}", "2027-03") for i in range(5)]
    got, pop = ap.routing_population(old + few)
    assert pop == "rc_routed_until_routed_has_enough" and len(got) == 30
    many = [s(f"n{i}", "2027-03") for i in range(ap.ROUTED_MIN_QUESTIONS)]
    got, pop = ap.routing_population(old + many)
    assert pop == "uncertainty_routed" and len(got) == ap.ROUTED_MIN_QUESTIONS
    assert ap.routing_population(old)[1] == "rc_routed"
