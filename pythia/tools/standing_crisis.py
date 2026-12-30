# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Questions asked because the figures say the crisis is large.

Triage asked a model whether a hazard was serious enough to forecast. In the
December 2026 scan that left out 17 of the 32 scanned countries with a million
or more people in food crisis, because the food question hung on the DROUGHT
score, and it could leave out any country a season calendar or an empty search
budget had skipped. These rules read stored figures instead. A model can still
add a country; it can no longer remove one the figures put in.

========  ==============================================================
Hazard    Asked when
========  ==============================================================
food      1,000,000 or more people in Phase 3+ in the newest assessment,
          and that assessment is fresh enough to grade
          (``phase3_eligibility``). Food question only, no drought alert.
ACE       500 or more deaths in the last 12 complete months, or 100 or
          more in any of the last 3.
FL, TC    an orange or red GDACS alert in the window's six calendar
          months in 2 or more of the last 10 years.
========  ==============================================================

The thresholds were chosen after looking at the scans of July to December
2026, so their record on those scans flatters them; the triage scorecard
(``triage_scorecard.py``) judges them from the February 2027 scan on.

``select`` never raises. A source that cannot be read, or has not reached the
last months, gives the rule status ``unread``, which is stored and warned
about and is never "no country qualifies". A rule that would name more than
``MAX_COUNTRIES`` countries is refused as implausible.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional

from pythia import triage_settings

LOG = logging.getLogger(__name__)

TABLE = "standing_crisis_rules"
TIER = "standing_crisis"
FOOD = "FOOD"
RULES = (FOOD, "ACE", "FL", "TC")

FOOD_MIN_PEOPLE = 1_000_000
ACE_MIN_DEATHS_12M = 500
ACE_MIN_DEATHS_MONTH = 100
SEASON_MIN_YEARS = 2
SEASON_YEARS = 10
#: The newest complete month a source may lag the window's first month by. A
#: scan on the 13th opens next month's window and holds last month: 2.
MAX_SOURCE_LAG_MONTHS = 3
#: The largest rule named 33 countries on the December 2026 data. A rule
#: above this is reading a broken table.
MAX_COUNTRIES = 60

READ = "read"
UNREAD = "unread"


def _add(ym: str, k: int) -> str:
    i = int(ym[:4]) * 12 + int(ym[5:7]) - 1 + k
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def _gap(later: str, earlier: str) -> int:
    return (int(later[:4]) - int(earlier[:4])) * 12 + int(later[5:7]) - int(earlier[5:7])


def _rule(status: str, qualifying: Optional[Mapping[str, Any]] = None, reason: str = "") -> Dict[str, Any]:
    return {"status": status, "reason": reason, "qualifying": dict(qualifying or {})}


def _food(con: Any, window: str) -> Dict[str, Any]:
    from pythia.tools import phase3_eligibility

    decision = phase3_eligibility.decide(con, window_start=window)
    if not decision.used_rule:
        return _rule(UNREAD, reason=decision.reason)
    out: Dict[str, Any] = {}
    rows = con.execute(
        "SELECT upper(iso3), substr(CAST(ym AS VARCHAR), 1, 7), MAX(value) FROM facts_resolved "
        "WHERE lower(metric) = 'phase3plus_in_need' AND value IS NOT NULL GROUP BY 1, 2"
    ).fetchall()
    figures = {(i, m): float(v) for i, m, v in rows}
    for iso, (ym, source) in decision.fresh.items():
        v = figures.get((iso, ym))
        if v is not None and v >= FOOD_MIN_PEOPLE:
            out[iso] = {"people": v, "month": ym, "source": source,
                        "why": f"{v:,.0f} people in Phase 3 or worse in {ym} ({source})"}
    return _rule(READ, out)


def _conflict(con: Any, window: str) -> Dict[str, Any]:
    from pythia.tools.base_rate_spd import acled_complete_month_clause

    # The scan happens the month before the window opens, so the month in
    # progress is window - 1 and the newest complete one window - 2.
    rows = con.execute(
        "SELECT upper(iso3), substr(CAST(month AS VARCHAR), 1, 7), SUM(fatalities) "
        "FROM acled_monthly_fatalities "
        f"WHERE substr(CAST(month AS VARCHAR), 1, 7) < ? AND {acled_complete_month_clause(con)} "
        "GROUP BY 1, 2", [_add(window, -1)]).fetchall()
    if not rows:
        return _rule(UNREAD, reason="acled_monthly_fatalities holds no complete month")
    newest = max(r[1] for r in rows)
    if _gap(window, newest) > MAX_SOURCE_LAG_MONTHS:
        return _rule(UNREAD, reason=f"the newest complete ACLED month is {newest}")
    months = [_add(newest, -k) for k in range(12)]
    by: Dict[str, Dict[str, float]] = {}
    for iso, ym, v in rows:
        by.setdefault(iso, {})[ym] = float(v or 0)
    out = {}
    for iso, series in by.items():
        total = sum(series.get(m, 0.0) for m in months)
        peak = max(months[:3], key=lambda m: series.get(m, 0.0))
        top = series.get(peak, 0.0)
        if total >= ACE_MIN_DEATHS_12M or top >= ACE_MIN_DEATHS_MONTH:
            out[iso] = {"deaths_12m": total, "peak_recent_month": peak, "peak_recent_deaths": top,
                        "why": f"{total:,.0f} conflict deaths in the 12 months to {newest}, "
                               f"{top:,.0f} in {peak}"}
    return _rule(READ, out)


def season_alert_years(con: Any, window: str, hazard: str) -> Dict[str, Any]:
    """Past years with an orange or red GDACS alert in the window's six
    calendar months: ``{"years": {iso3: n}, "covered": n, "reason": ""}``.
    A country absent from ``years`` had none. ``reason`` is set, and nothing
    else can be read off, when GDACS has not reached the last months."""
    span = con.execute(
        "SELECT MIN(substr(CAST(ym AS VARCHAR), 1, 7)), MAX(substr(CAST(ym AS VARCHAR), 1, 7)) "
        "FROM facts_resolved WHERE upper(hazard_code) = ? AND lower(metric) = 'event_occurrence' "
        "AND substr(CAST(ym AS VARCHAR), 1, 7) < ?", [hazard, window]).fetchone()
    first, last = span or (None, None)
    if not last:
        return {"years": {}, "covered": 0, "reason": f"no GDACS {hazard} rows"}
    if _gap(window, last) > MAX_SOURCE_LAG_MONTHS:
        return {"years": {}, "covered": 0, "reason": f"the newest GDACS {hazard} month is {last}"}
    alerts = {(i, m) for i, m in con.execute(
        "SELECT DISTINCT upper(iso3), substr(CAST(ym AS VARCHAR), 1, 7) FROM facts_resolved "
        "WHERE upper(hazard_code) = ? AND lower(metric) = 'event_occurrence' AND value >= 1 "
        "AND substr(CAST(ym AS VARCHAR), 1, 7) < ?", [hazard, window]).fetchall()}
    seasons = [[_add(window, k - 12 * y) for k in range(6)] for y in range(1, SEASON_YEARS + 1)]
    seasons = [s for s in seasons if s[0] >= first]
    years = {iso: sum(any((iso, m) in alerts for m in s) for s in seasons) for iso in {i for i, _m in alerts}}
    return {"years": {i: n for i, n in years.items() if n}, "covered": len(seasons), "reason": ""}


def _seasonal(con: Any, window: str, hazard: str) -> Dict[str, Any]:
    past = season_alert_years(con, window, hazard)
    if past["reason"]:
        return _rule(UNREAD, reason=past["reason"])
    n_years = past["covered"]
    return _rule(READ, {
        iso: {"years_with_alert": n, "years_covered": n_years,
              "why": f"an orange or red GDACS alert in these six calendar months in {n} of the last "
                     f"{n_years} years"}
        for iso, n in past["years"].items() if n >= SEASON_MIN_YEARS})


def select(con: Any, window_start: str) -> Dict[str, Dict[str, Any]]:
    """``{rule: {status, reason, qualifying: {iso3: evidence}}}``. Never raises.

    Reads only months before the window opens, so a past window can be asked
    about too (with the figures as they stand today, revisions included).
    """
    window = str(window_start)[:7]
    out: Dict[str, Dict[str, Any]] = {}
    for name in RULES:
        try:
            if name == FOOD:
                res = _food(con, window)
            elif name == "ACE":
                res = _conflict(con, window)
            else:
                res = _seasonal(con, window, name)
        except Exception as exc:  # noqa: BLE001 - unread is an answer, not a crash
            res = _rule(UNREAD, reason=f"{type(exc).__name__}: {exc}"[:200])
        if len(res["qualifying"]) > MAX_COUNTRIES:
            res = _rule(UNREAD, reason=f"{len(res['qualifying'])} countries qualify, more than "
                                       f"{MAX_COUNTRIES}: refused as implausible")
        out[name] = res
    return out


def active(window_start: str) -> bool:
    return triage_settings.reached("standing_crisis_from", window_start)


def conflict_call_retired(con: Any, window_start: str) -> bool:
    """Whether the conflict triage call can stop for this run.

    Past its gate, with the rules on, the ACLED rule readable now, and at
    least one earlier production run that recorded it. Anything else keeps
    the model call: a rule that cannot read its source would otherwise leave
    conflict with no way in but the regime-change flag. Never raises.
    """
    if not (active(window_start) and triage_settings.reached("conflict_call_off_from", window_start)):
        return False
    try:
        before = con.execute(
            f"SELECT COUNT(*) FROM {TABLE} WHERE NOT COALESCE(is_test, FALSE) AND window_start < ? "
            "AND json_extract_string(rules_json, '$.ACE.status') = 'read'", [str(window_start)[:7]]
        ).fetchone()[0]
        if not before:
            return False
        res = _conflict(con, str(window_start)[:7])
        return res["status"] == READ and 0 < len(res["qualifying"]) <= MAX_COUNTRIES
    except Exception as exc:  # noqa: BLE001
        LOG.warning("conflict triage kept: the rule could not be checked (%s)", exc)
        return False


def ensure_table(con: Any) -> None:
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            hs_run_id TEXT PRIMARY KEY,
            window_start TEXT,
            rules_json TEXT,
            added_json TEXT,
            already_asked_json TEXT,
            model_only_json TEXT,
            is_test BOOLEAN DEFAULT FALSE,
            decided_at TIMESTAMP
        )
        """
    )


def record(con: Any, rules: Mapping[str, Any], *, hs_run_id: str, window_start: str,
           added: Iterable[str], already_asked: Iterable[str], model_only: Iterable[str],
           is_test: bool) -> str:
    """Store one row per HS run and say it where a person looks."""
    ensure_table(con)
    added, already, only = sorted(set(added)), sorted(set(already_asked)), sorted(set(model_only))
    con.execute(f"DELETE FROM {TABLE} WHERE hs_run_id = ?", [hs_run_id])
    con.execute(
        f"INSERT INTO {TABLE} (hs_run_id, window_start, rules_json, added_json, already_asked_json, "
        "model_only_json, is_test, decided_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [hs_run_id, window_start, json.dumps(rules), json.dumps(added), json.dumps(already),
         json.dumps(only), bool(is_test), datetime.now(timezone.utc).replace(tzinfo=None)])
    line = (f"Standing-crisis rules for the window opening {window_start}: added {len(added)} "
            f"({', '.join(added) or 'none'}); {len(already)} already asked; {len(only)} asked by the "
            "scan alone")
    print(line)
    unread = {k: v["reason"] for k, v in rules.items() if v["status"] != READ}
    for k, why in unread.items():
        print(f"::warning title=Standing-crisis rule {k} did not run::{why}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        try:
            with open(summary, "a", encoding="utf-8") as fh:
                fh.write(f"\n#### Standing-crisis rules\n\n{line}\n")
                fh.writelines(f"\n- {k} did not run: {why}\n" for k, why in unread.items())
        except OSError:
            pass
    return line


def scanned_countries(con: Any, hs_run_id: str) -> List[str]:
    return [r[0] for r in con.execute(
        "SELECT DISTINCT upper(iso3) FROM hs_triage WHERE run_id = ? ORDER BY 1", [hs_run_id]).fetchall()]


__all__ = ["FOOD", "READ", "RULES", "TABLE", "TIER", "UNREAD", "active", "conflict_call_retired",
           "ensure_table", "record", "scanned_countries", "season_alert_years", "select"]
