# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Did the scan ask about the crises that turned out large?

For every production scan and every hazard it covers: which large outcomes
fell in the forecast window so far, whether a question was asked, what put it
on the list (the regime-change flag, the triage score, or a standing-crisis
rule), and whether the rules alone would have named the country.

A LARGE OUTCOME uses the sizes approved for the regime-change events (owner
decision, 30 December 2026), without their "break from the pattern" half: a
standing war is exactly what triage is there to keep on the list.

=================  ===========================================================
Measure            Large when, in any settled month of the window
=================  ===========================================================
``deaths``         100 or more conflict deaths (ACLED)
``displacement``   50,000 or more newly displaced by conflict (IDMC)
``fl_affected``    50,000 or more people affected (``haz_resolutions``)
``tc_affected``    the same, for cyclones
``fl_alert``       an orange or red GDACS alert; likewise ``tc_alert``
``dr_alert``       an orange or red drought alert that was not already running
                   in the two months before the window opened
``food``           1,000,000 or more people in Phase 3+
=================  ===========================================================

What the rules would have named is read from ``standing_crisis_rules`` for a
run that had them, and otherwise recomputed from today's database, which holds
revisions the scan never saw (``rule_basis`` says which). A country counts once
per scan and measure, so a war that lasts counts in every scan: the summary
gives the number of different countries beside the number of country-scans, and
says "too few to judge" below ``MIN_COUNTRIES``.

An outcome a source did not cover is not "no outcome": each measure's months
stop at the newest month its source holds, and a measure whose source cannot be
read has a summary row saying so. Read-only.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from pythia.tools import standing_crisis as sc

MIN_SCANNED = 60
MIN_COUNTRIES = 10
AFFECTED = 50_000
DISPLACED = 50_000
DEATHS = 100
FOOD = 1_000_000

#: measure -> (hazard, metrics that count as having asked, rule)
MEASURES: Dict[str, Tuple[str, Tuple[str, ...], Optional[str]]] = {
    "deaths": ("ACE", ("FATALITIES",), "ACE"),
    "displacement": ("ACE", ("FATALITIES", "PA"), "ACE"),
    "fl_affected": ("FL", ("PA",), "FL"),
    "tc_affected": ("TC", ("PA",), "TC"),
    "fl_alert": ("FL", ("EVENT_OCCURRENCE",), "FL"),
    "tc_alert": ("TC", ("EVENT_OCCURRENCE",), "TC"),
    "dr_alert": ("DR", ("EVENT_OCCURRENCE",), None),
    "food": ("DR", ("PHASE3PLUS_IN_NEED",), sc.FOOD),
}

COLUMNS = ["window", "hs_run_id", "measure", "hazard_code", "iso3", "first_month", "peak_month",
           "peak_value", "asked", "asked_by", "triage_tier", "triage_score", "rc_level",
           "rule_names_it", "rule_basis", "second_wording_score"]
SUMMARY_COLUMNS = ["window", "measure", "months_read", "large_outcomes", "countries", "asked",
                   "asked_by_flag", "asked_by_triage", "asked_by_rule", "missed",
                   "rule_alone_would_catch", "rule_names", "countries_asked", "verdict"]

_NOT_SCORED = {"rc_promoted", "rule_only", "seasonal_skip", "acled_low_activity", "error"}


def production_scans(con: Any) -> List[Tuple[str, str]]:
    """``[(window, hs_run_id)]``: the newest full production scan per window."""
    rows = con.execute(
        "SELECT run_id FROM hs_triage WHERE NOT COALESCE(is_test, FALSE) AND run_id LIKE 'hs_%' "
        "GROUP BY 1 HAVING COUNT(DISTINCT iso3) >= ? ORDER BY 1", [MIN_SCANNED]).fetchall()
    out: Dict[str, str] = {}
    for (run,) in rows:
        stamp = run[3:9]
        if stamp.isdigit():
            out[sc._add(f"{stamp[:4]}-{stamp[4:]}", 1)] = run
    return sorted(out.items())


def _outcomes(con: Any, today: date) -> Dict[str, Dict[str, Any]]:
    """``{measure: {"values": {(iso3, ym): v}, "last": ym} | {"reason": text}}``."""
    from forecaster.gdacs_history import last_complete_month, provisional_months
    from pythia.tools.base_rate_spd import acled_complete_month_clause

    end = last_complete_month(today)
    ym = "substr(CAST(ym AS VARCHAR), 1, 7)"
    facts = (f"SELECT upper(iso3), {ym}, MAX(value) FROM facts_resolved WHERE upper(hazard_code) = '{{h}}' "
             f"AND lower(metric) = '{{m}}' AND value IS NOT NULL GROUP BY 1, 2")

    def affected(hazard: str) -> str:
        return ("SELECT upper(iso3), printf('%04d-%02d', year, month), value FROM haz_resolutions "
                f"WHERE upper(hazard) = '{hazard}' AND status <> 'NO_DATA' AND NOT COALESCE(provisional, FALSE)")

    sql = {
        "deaths": "SELECT upper(iso3), substr(CAST(month AS VARCHAR), 1, 7), SUM(fatalities) "
                  f"FROM acled_monthly_fatalities WHERE {acled_complete_month_clause(con)} GROUP BY 1, 2",
        "displacement": facts.format(h="ACE", m="new_displacements"),
        "fl_affected": affected("FL"), "tc_affected": affected("TC"),
        "fl_alert": facts.format(h="FL", m="event_occurrence"),
        "tc_alert": facts.format(h="TC", m="event_occurrence"),
        "dr_alert": facts.format(h="DR", m="event_occurrence"),
        "food": facts.format(h="DR", m="phase3plus_in_need"),
    }
    # Drought alerts are published weeks late: a month is read once settled.
    drought = provisional_months("DR", today)
    dr_end = sc._add(min(drought), -1) if drought else end
    out: Dict[str, Dict[str, Any]] = {}
    for name, q in sql.items():
        try:
            stop = dr_end if name == "dr_alert" else end
            values = {(i, m): float(v or 0) for i, m, v in con.execute(q).fetchall() if m <= stop}
            out[name] = ({"values": values, "last": max(m for _i, m in values)} if values
                         else {"reason": "its source holds no settled month"})
        except Exception as exc:  # noqa: BLE001 - said in the summary
            out[name] = {"reason": f"its source could not be read ({type(exc).__name__})"}
    return out


THRESHOLD = {"deaths": DEATHS, "displacement": DISPLACED, "fl_affected": AFFECTED,
             "tc_affected": AFFECTED, "food": FOOD}


def _asked(con: Any, run: str, window: str) -> Dict[Tuple[str, str], Dict[str, str]]:
    """``{(iso3, metric key): {"tier"}}`` for the questions one run asked."""
    out: Dict[Tuple[str, str], Dict[str, str]] = {}
    for q in ("SELECT upper(iso3), upper(hazard_code), upper(metric), tier FROM run_questions WHERE hs_run_id = ?",
              "SELECT upper(iso3), upper(hazard_code), upper(metric), NULL FROM questions WHERE hs_run_id = ?"):
        try:
            for iso, hz, metric, tier in con.execute(q, [run]).fetchall():
                out.setdefault((iso, f"{hz}/{metric}"), {"tier": str(tier or "")})
        except Exception:  # noqa: BLE001 - an older database has one of the two
            continue
    return out


def _rules(con: Any, run: str, window: str) -> Tuple[Dict[str, Set[str]], str]:
    try:
        row = con.execute(f"SELECT rules_json FROM {sc.TABLE} WHERE hs_run_id = ?", [run]).fetchone()
        if row:
            rules = json.loads(row[0])
            return {k: set(v["qualifying"]) for k, v in rules.items() if v["status"] == sc.READ}, "as run"
    except Exception:  # noqa: BLE001 - the table starts with the February 2027 scan
        pass
    rules = sc.select(con, window)
    return {k: set(v["qualifying"]) for k, v in rules.items() if v["status"] == sc.READ}, "recomputed today"


def build(con: Any, today: Optional[date] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """``(rows, summary)``."""
    outcomes = _outcomes(con, today or date.today())
    rows: List[Dict[str, Any]] = []
    summary: List[Dict[str, Any]] = []
    for window, run in production_scans(con):
        triage = {(r[0], r[1]): r for r in con.execute(
            "SELECT upper(iso3), upper(hazard_code), tier, triage_score, regime_change_level, "
            "json_extract_string(data_quality_json, '$.status') FROM hs_triage WHERE run_id = ?",
            [run]).fetchall()}
        scanned = {iso for iso, _hz in triage}
        asked = _asked(con, run, window)
        named, basis = _rules(con, run, window)
        try:
            second = {(i, h): s for i, h, s in con.execute(
                "SELECT iso3, hazard_code, triage_score FROM hs_triage_shadow WHERE hs_run_id = ? "
                "AND status = 'ok'", [run]).fetchall()}
        except Exception:  # noqa: BLE001 - no shadow before February 2027
            second = {}
        for measure, (hazard, metrics, rule) in MEASURES.items():
            out = outcomes[measure]
            base = {"window": window, "measure": measure}
            rule_set = named.get(rule or "", set()) & scanned
            n_asked = len({i for i, k in asked if k in {f"{hazard}/{m}" for m in metrics} and i in scanned})
            months = [m for m in (sc._add(window, k) for k in range(6)) if m <= out.get("last", "")]
            if not months:
                summary.append({**base, "months_read": 0, "rule_names": len(rule_set) if rule else None,
                                "countries_asked": n_asked,
                                "verdict": out.get("reason") or "no month of the window has settled"})
                continue
            values = out["values"]
            floor = THRESHOLD.get(measure, 1)
            found = []
            for iso in sorted(scanned):
                hits = [m for m in months if values.get((iso, m), 0) >= floor]
                if measure == "dr_alert" and any(values.get((iso, sc._add(window, -k)), 0) >= 1 for k in (1, 2)):
                    hits = []
                if not hits:
                    continue
                peak = max(hits, key=lambda m: values[(iso, m)])
                t = triage.get((iso, hazard))
                q = next((asked[(iso, f"{hazard}/{m}")] for m in metrics if (iso, f"{hazard}/{m}") in asked), None)
                level = int(t[4] or 0) if t else None
                by = None
                if q:
                    by = ("rule" if q["tier"] == sc.TIER else "flag" if (level or 0) >= 1 else "triage")
                status = (t[5] or "") if t else ""
                found.append({
                    **base, "hs_run_id": run, "hazard_code": hazard, "iso3": iso, "first_month": hits[0],
                    "peak_month": peak, "peak_value": values[(iso, peak)], "asked": bool(q), "asked_by": by,
                    "triage_tier": status if status in _NOT_SCORED else (t[2] if t else "not scanned"),
                    # A placeholder is not a score.
                    "triage_score": t[3] if t and status not in _NOT_SCORED else None, "rc_level": level,
                    "rule_names_it": (iso in rule_set) if rule else None, "rule_basis": basis if rule else "no rule",
                    "second_wording_score": second.get((iso, hazard)),
                })
            rows += found
            summary.append({
                **base, "months_read": len(months), "rule_names": len(rule_set) if rule else None,
                "countries_asked": n_asked, **_tally(found, rule)})
    for measure, (_hz, _m, rule) in MEASURES.items():
        found = [r for r in rows if r["measure"] == measure]
        summary.append({"window": "all", "measure": measure, **_tally(found, rule)})
    return rows, summary


def _tally(found: Sequence[Mapping[str, Any]], rule: Optional[str]) -> Dict[str, Any]:
    countries = len({r["iso3"] for r in found})
    n_asked = sum(r["asked"] for r in found)
    return {
        "large_outcomes": len(found), "countries": countries, "asked": n_asked,
        **{f"asked_by_{k}": sum(r["asked_by"] == k for r in found) for k in ("flag", "triage", "rule")},
        "missed": len(found) - n_asked,
        "rule_alone_would_catch": sum(bool(r["rule_names_it"]) for r in found) if rule else None,
        "verdict": "" if countries >= MIN_COUNTRIES else f"too few to judge: {countries} countries, needs {MIN_COUNTRIES}",
    }


def digest_lines(rows: Sequence[Mapping[str, Any]], summary: Sequence[Mapping[str, Any]]) -> List[str]:
    pooled = [s for s in summary if s["window"] == "all" and s["large_outcomes"]]
    if not pooled:
        return []
    lines = ["", "## Did the scan ask about the large crises (`triage_scorecard.csv`)", "",
             "_Country-scans with a large outcome in the settled months of the window. A lasting crisis counts "
             "once in every scan. The rules' thresholds were set after seeing the 2026 scans, so only scans "
             "from February 2027 test them._", "",
             "| measure | large | countries | asked | flag / triage / rule | missed | rules alone |",
             "|---|---|---|---|---|---|---|"]
    for s in pooled:
        alone = "no rule" if s["rule_alone_would_catch"] is None else s["rule_alone_would_catch"]
        lines.append(f"| {s['measure']} | {s['large_outcomes']} | {s['countries']} | {s['asked']} | "
                     f"{s['asked_by_flag']} / {s['asked_by_triage']} / {s['asked_by_rule']} | {s['missed']} | {alone} |")
    windows = sorted({r["window"] for r in rows})
    if windows:
        last = [r for r in rows if r["window"] == windows[-1] and not r["asked"]]
        names = ", ".join(sorted({f"{r['iso3']} ({r['measure']})" for r in last})) or "none"
        lines += ["", f"Missed so far in the newest window with an outcome ({windows[-1]}): {names}."]
    return lines


__all__ = ["COLUMNS", "MEASURES", "SUMMARY_COLUMNS", "build", "digest_lines", "production_scans"]
