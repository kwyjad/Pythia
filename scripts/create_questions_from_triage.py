# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb

from pythia.db.schema import ensure_schema
from pythia.run_questions import backfill_run_questions, record_run_question
from pythia.test_mode import is_test_mode
from pythia.tools import ace_pa_eligibility, phase3_eligibility, standing_crisis
from pythia.tools.question_repairs import repair_questions_pointing_at_test_scans  # noqa: F401  re-exported


DEFAULT_DB_URL = "duckdb:///data/resolver.duckdb"
LOG = logging.getLogger(__name__)


@dataclass
class TriagedHazard:
    iso3: str
    hazard_code: str
    tier: str
    triage_score: Optional[float]
    need_full_spd: bool
    track: Optional[int] = None
    # Set when a standing-crisis rule asked for the question and triage did not.
    rule: Optional[str] = None
    why: Optional[str] = None


SUPPORTED_HAZARD_METRICS: Dict[str, List[str]] = {
    "ACE": ["FATALITIES", "PA"],
    "DR": ["PA", "EVENT_OCCURRENCE"],
    "FL": ["PA", "EVENT_OCCURRENCE"],
    "TC": ["PA", "EVENT_OCCURRENCE"],
}

HAZARD_HUMAN_NAMES = {
    "DR": "drought",
    "FL": "flooding",
    "TC": "tropical cyclone",
}

_FEWSNET_COUNTRIES_FILE = Path(__file__).resolve().parent.parent / "resolver" / "data" / "fewsnet_countries.json"
_IPC_COUNTRIES_FILE = Path(__file__).resolve().parent.parent / "resolver" / "data" / "ipc_countries.json"
_COUNTRIES_CSV = Path(__file__).resolve().parent.parent / "resolver" / "data" / "countries.csv"


def _load_country_names() -> Dict[str, str]:
    """ISO3 -> country name from the resolver registry (empty dict on failure)."""
    names: Dict[str, str] = {}
    try:
        with open(_COUNTRIES_CSV, encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                iso3 = (row.get("iso3") or "").strip().upper()
                name = (row.get("country_name") or "").strip()
                if iso3 and name:
                    names[iso3] = name
    except Exception:
        return {}
    return names


COUNTRY_NAMES: Dict[str, str] = _load_country_names()


def _is_fewsnet_country(iso3: str) -> bool:
    """Check if a country is in the FEWS NET monitoring list."""
    if not _FEWSNET_COUNTRIES_FILE.exists():
        return True  # fail-open: if file missing, generate questions
    try:
        with open(_FEWSNET_COUNTRIES_FILE) as f:
            countries = json.load(f)
        return iso3.upper() in {c.upper() for c in countries}
    except Exception:
        return True  # fail-open


def _is_ipc_country(iso3: str) -> bool:
    """Check if a country is in the IPC API monitoring list."""
    if not _IPC_COUNTRIES_FILE.exists():
        return False  # fail-closed: don't generate questions without IPC data
    try:
        with open(_IPC_COUNTRIES_FILE) as f:
            countries = json.load(f)
        return iso3.upper() in {c.upper() for c in countries}
    except Exception:
        return False  # fail-closed


_FOOD_SECURITY_DB_CACHE: Dict[int, set] = {}


def _db_food_security_countries(con) -> set:
    """Countries with resolvable IPC Phase 3+ data in facts_resolved.

    Fallback for when the runtime country-list JSONs are absent or stale: the
    IPC list (`ipc_countries.json`) is written by the connector at ingest time
    and never committed, so at question-generation time it typically does not
    exist — without this fallback IPC-only countries could never get DR
    Phase 3+ questions. A country with `phase3plus_in_need` rows in the last
    36 months is resolvable regardless of which list it appears on (resolution
    queries the metric publisher-agnostically).
    """
    if con is None:
        return set()
    key = id(con)
    if key in _FOOD_SECURITY_DB_CACHE:
        return _FOOD_SECURITY_DB_CACHE[key]
    try:
        today = date.today()
        cutoff_ym = f"{today.year - 3:04d}-{today.month:02d}"
        rows = con.execute(
            """
            SELECT DISTINCT upper(iso3)
            FROM facts_resolved
            WHERE lower(metric) = 'phase3plus_in_need'
              AND iso3 IS NOT NULL AND iso3 <> ''
              AND ym >= ?
            """,
            [cutoff_ym],
        ).fetchall()
        countries = {r[0] for r in rows if r and r[0]}
    except Exception as exc:
        LOG.warning("food-security DB fallback query failed: %s", exc)
        countries = set()
    _FOOD_SECURITY_DB_CACHE[key] = countries
    return countries


def _is_food_security_country(iso3: str, con=None) -> bool:
    """Is there a resolution source for a DR Phase 3+ question in this country?

    The DB decides whenever it can: a country with ``phase3plus_in_need`` rows
    in the last 36 months can resolve, whatever list it is on, and a country
    with none cannot — ``fewsnet_countries.json`` lists who FEWS NET
    *monitors*, not who it *publishes numbers for* (Eritrea is on the list
    and has never had a row, and on 2026-09-01 it got a Phase 3+ question that
    can never resolve). The curated lists are only consulted when the DB has
    no food-security rows at all (fresh checkout, no connection), where they
    keep the old fail-open behaviour.
    """
    db_countries = _db_food_security_countries(con)
    if db_countries:
        return iso3.upper() in db_countries
    return _is_fewsnet_country(iso3) or _is_ipc_country(iso3)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create Pythia questions from hs_triage for the latest HS run."
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_DB_URL,
        help="DuckDB URL, e.g. duckdb:///data/resolver.duckdb",
    )
    parser.add_argument(
        "--hs-run-id",
        default=None,
        help="Optional explicit hs_run_id. If omitted, we use the latest from hs_runs/hs_triage.",
    )
    return parser.parse_args()


def _resolve_db_path(db_url: str) -> str:
    if db_url.startswith("duckdb:///"):
        return db_url[len("duckdb:///") :]
    return db_url


def _select_hs_run_id(
    con: duckdb.DuckDBPyConnection, explicit: Optional[str]
) -> Optional[str]:
    if explicit:
        return explicit

    row = con.execute(
        """
        SELECT hs_run_id
        FROM hs_runs
        ORDER BY generated_at DESC
        LIMIT 1
        """
    ).fetchone()
    if row and row[0]:
        return row[0]

    row = con.execute(
        """
        SELECT run_id
        FROM hs_triage
        ORDER BY rowid DESC
        LIMIT 1
        """
    ).fetchone()
    if row and row[0]:
        return row[0]

    return None


def _metrics_for_hazard(hz: str) -> List[str]:
    hz_up = (hz or "").upper()
    return SUPPORTED_HAZARD_METRICS.get(hz_up, [])


def _country_label(iso3: str) -> str:
    return COUNTRY_NAMES.get((iso3 or "").upper(), (iso3 or "").upper())


def _build_question_wording(
    iso3: str,
    hazard_code: str,
    metric: str,
    window_start_date: date,
    window_end_date: date,
) -> str:
    iso3_up = (iso3 or "").upper()
    hz = (hazard_code or "").upper()
    m = (metric or "").upper()
    country = _country_label(iso3_up)

    start_str = window_start_date.isoformat()
    end_str = window_end_date.isoformat()

    if hz == "ACE" and m == "PA":
        return (
            f"How many people will be newly displaced each month by armed conflict in {country} "
            f"between {start_str} and {end_str}, as resolved on the best reported figure: "
            f"IDMC first, then new displacement reported by OCHA or a UN agency, then the "
            f"rise in IOM DTM's displaced count between two close rounds (a lower bound)?"
        )

    if hz == "ACE" and m == "FATALITIES":
        return (
            f"How many people will be killed each month by armed conflict in {country} "
            f"between {start_str} and {end_str}, as resolved by ACLED?"
        )

    if hz in {"FL", "TC"} and m == "PA":
        # Resolved by the people-affected resolution machine since 2026-10-12
        # (pythia/tools/compute_resolutions.py, MACHINE_PA_HAZARDS): the first
        # figure on its ladder, a displacement count counting as a lower
        # bound, a quiet month resolving to zero. EM-DAT heads the ladder but
        # is stood down (no credential), so the wording does not promise it.
        # New questions only; stored
        # questions keep the text they were asked with.
        hazard_name = HAZARD_HUMAN_NAMES.get(hz, hz)
        return (
            f"How many people will be affected each month by {hazard_name} in {country} "
            f"between {start_str} and {end_str}? Resolved by Pythia's people-affected "
            f"resolution machine: the first figure available among figures stated in "
            f"ReliefWeb reports, IFRC GO and IDMC displacement records (a "
            f"displacement count is a lower bound on people affected). A month with no "
            f"qualifying {hazard_name} event and no report of one resolves to zero; a "
            f"month with an event but no figure from any source is not resolved."
        )

    if hz == "DR" and m == "PA":
        # Named after what resolves it today (pythia/tools/compute_resolutions.py,
        # docs/montandon_assessment.md): people-affected figures in the Resolver
        # facts, IFRC GO ahead of IDMC and direct affected counts ahead of
        # displacement. EM-DAT has no active connector. A month with no such
        # record stays unresolved; it is never scored as zero.
        hazard_name = HAZARD_HUMAN_NAMES.get(hz, hz)
        return (
            f"How many people will be affected each month by {hazard_name} in {country} "
            f"between {start_str} and {end_str}, as reported by IFRC GO (field reports, "
            f"DREF and emergency appeals) or, failing that, IDMC displacement records? "
            f"A month with no such record is not resolved."
        )

    return (
        f"How many people will be affected each month in {country} by hazard {hz} "
        f"between {start_str} and {end_str}?"
    )


def _build_binary_question_wording(
    iso3: str,
    hazard_code: str,
    window_start_date: date,
    window_end_date: date,
) -> str:
    country = _country_label(iso3)
    hz = (hazard_code or "").upper()
    hazard_name = HAZARD_HUMAN_NAMES.get(hz, hz)
    start_str = window_start_date.isoformat()
    end_str = window_end_date.isoformat()
    return (
        f"Will GDACS report a significant {hazard_name} event "
        f"(Orange or Red alert level) affecting {country} during each month "
        f"between {start_str} and {end_str}?"
    )


def _build_dr_phase3_question_wording(
    iso3: str,
    window_start_date: date,
    window_end_date: date,
) -> str:
    """Build question wording for DR Phase 3+ PA questions (FEWS NET or IPC)."""
    country = _country_label(iso3)
    return (
        f"How many people will be in IPC Phase 3+ (Crisis or worse) food "
        f"insecurity each month in {country} between "
        f"{window_start_date.isoformat()} and {window_end_date.isoformat()}, "
        f"as reported by the latest IPC/FEWS NET Current Situation assessment?"
    )


def _compute_target_and_window(today: date) -> Tuple[str, str, date, date]:
    """Return (epoch_label, target_month, opening, closing).

    epoch_label  — opening month (e.g. "2026-04"), used in question_id to
                   make each forecast epoch distinct.
    target_month — 6th horizon month (e.g. "2026-09"), the last month covered.
    opening      — first day of the first forecast month.
    closing      — last day of the 6th forecast month.
    """
    start_month = today.month + 1
    start_year = today.year + (start_month - 1) // 12
    start_month = ((start_month - 1) % 12) + 1
    opening = date(start_year, start_month, 1)

    end_month = start_month + 5
    end_year = start_year + (end_month - 1) // 12
    end_month = ((end_month - 1) % 12) + 1
    if end_month == 12:
        next_year, next_month = end_year + 1, 1
    else:
        next_year, next_month = end_year, end_month + 1
    closing = date(next_year, next_month, 1) - timedelta(days=1)

    epoch_label = f"{opening.year:04d}-{opening.month:02d}"
    target_month_label = f"{end_year:04d}-{end_month:02d}"
    return epoch_label, target_month_label, opening, closing


def _load_triage_rows(
    con: duckdb.DuckDBPyConnection, run_id: str
) -> List[TriagedHazard]:
    # Check if track column exists (backward compat with older DBs)
    cols = {r[0] for r in con.execute("DESCRIBE hs_triage").fetchall()}
    track_expr = "track" if "track" in cols else "NULL AS track"
    rows = con.execute(
        f"""
        SELECT iso3, hazard_code, tier, triage_score, need_full_spd, {track_expr}
        FROM hs_triage
        WHERE run_id = ?
        """,
        [run_id],
    ).fetchall()

    triaged: List[TriagedHazard] = []
    for iso3, hz, tier, score, need_full_spd, track_val in rows:
        iso3_up = (iso3 or "").upper()
        hz_up = (hz or "").upper()
        tier_str = (tier or "").lower()
        # Trust the stored need_full_spd verbatim: the HS writer already sets
        # it TRUE for RC>0 and priority tiers, and clears it when the Brave
        # circuit-breaker gate blocks an ungrounded hazard. Re-deriving from
        # tier here would bypass that safety gate for priority hazards.
        need = bool(need_full_spd)
        score_f = float(score or 0.0)
        track_int = int(track_val) if track_val is not None else None
        if hz_up == "ACO":
            LOG.info(
                "Skipping ACO triage/question for %s; ACE is the canonical conflict hazard",
                iso3_up,
            )
            continue
        if not need:
            continue
        if not _metrics_for_hazard(hz_up):
            continue
        triaged.append(
            TriagedHazard(
                iso3=iso3_up,
                hazard_code=hz_up,
                tier=tier_str,
                triage_score=score_f,
                need_full_spd=need,
                track=track_int,
            )
        )

    triaged.sort(key=lambda th: (th.iso3, th.hazard_code, th.tier, th.triage_score))
    return triaged


def _apply_standing_crisis_rules(
    con: duckdb.DuckDBPyConnection, run_id: str, triaged: List[TriagedHazard], window_start: str,
    *, is_test: bool,
) -> List[TriagedHazard]:
    """The hazards the standing-crisis rules add to this run (Track 2).

    Only for countries the run scanned, and only where the scan did not
    already ask. A rule's food question is the Phase 3+ one alone. Records the
    decision in ``standing_crisis_rules``. Never raises: an empty list leaves
    the run as triage left it, with a warning.
    """
    if not standing_crisis.active(window_start):
        return []
    try:
        scanned = set(standing_crisis.scanned_countries(con, run_id))
        rules = standing_crisis.select(con, window_start)
        have = {(th.iso3, th.hazard_code) for th in triaged}
        added: List[TriagedHazard] = []
        already: List[str] = []
        named: set = set()
        for rule, res in rules.items():
            hazard = "DR" if rule == standing_crisis.FOOD else rule
            for iso3 in sorted(set(res["qualifying"]) & scanned):
                named.add((iso3, hazard))
                if (iso3, hazard) in have:
                    already.append(f"{iso3}_{rule}")
                    continue
                added.append(TriagedHazard(
                    iso3=iso3, hazard_code=hazard, tier=standing_crisis.TIER, triage_score=None,
                    need_full_spd=True, track=2, rule=rule, why=res["qualifying"][iso3]["why"]))
    except Exception as exc:  # noqa: BLE001 - question creation goes on without the rules
        print(f"::warning title=Standing-crisis rules failed::{type(exc).__name__}: {exc}")
        return []
    try:
        standing_crisis.record(
            con, rules, hs_run_id=run_id, window_start=window_start,
            added=[f"{t.iso3}_{t.rule}" for t in added], already_asked=already,
            model_only=[f"{i}_{h}" for i, h in have - named], is_test=is_test)
    except Exception as exc:  # noqa: BLE001 - the record must never stop question creation
        print(f"::warning title=Standing-crisis rules not recorded::{exc}")
    return added


def _question_meta(th: TriagedHazard, run_id: str) -> Dict[str, Any]:
    if th.rule:
        return {"source": standing_crisis.TIER, "hs_run_id": run_id, "tier": th.tier,
                "triage_score": None, "rule": th.rule, "selected_because": th.why}
    return {"source": "hs_triage", "hs_run_id": run_id, "tier": th.tier,
            "triage_score": th.triage_score}


def _write_routing_diagnostic(report: Dict[str, Any], run_id: str) -> None:
    """Write the ACE routing diagnostic (target and actual Track 1 counts, the
    countries that kept their flag track) to ``diagnostics/ace_routing__<run>.json``
    and the step summary. Never raises: a diagnostic must not stop question
    creation."""
    if not report:
        return
    try:
        out_dir = Path(os.getenv("PYTHIA_DIAGNOSTICS_DIR", "diagnostics"))
        out_dir.mkdir(parents=True, exist_ok=True)
        rec = {"hs_run_id": run_id, **report}
        (out_dir / f"ace_routing__{run_id}.json").write_text(
            json.dumps(rec, indent=2, default=str), encoding="utf-8")
        kept = ", ".join(f"{k['iso3']} (track {k['track']})"
                         for k in report.get("kept_flag_track") or []) or "none"
        line = (f"ACE routing (baseline_uncertainty): Track 1 target "
                f"{report.get('track1_target')}, actual {report.get('track1_actual')}; "
                f"kept their flag track: {kept}")
        LOG.info(line)
        summary = os.getenv("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as fh:
                fh.write(f"\n### ACE routing\n\n{line}\n")
    except Exception as exc:  # noqa: BLE001
        LOG.warning("ACE routing diagnostic not written: %s", exc)


def _add_escalation_questions(con, *, run_id: str, triaged_ace: Sequence[str], epoch_label: str,
                              target_month: Optional[str], opening: date, closing: date,
                              is_test: bool, today: Optional[date] = None) -> Dict[str, Any]:
    """Part D1 of the escalation layer (prompt 9): every country in the
    escalation screen's top N for either event gets an ACE/FATALITIES
    question, even where the horizon scan raised none. At most N are added a
    run, on Track 2. Acts only when ``PYTHIA_ESCALATION_QUESTIONS`` /
    ``forecaster.escalation.questions`` is ``on`` AND the newest screen model
    passed its backtest; otherwise returns ``{"active": False}``. The report
    (added countries and the cost estimate) goes to
    ``diagnostics/escalation_questions__<run>.json``. Never raises."""
    rep: Dict[str, Any] = {"active": False, "hs_run_id": run_id}
    try:
        from pythia import escalation_flags
        from pythia.tools import escalation_screen as sc

        if not escalation_flags.active("questions", con):
            rep["reason"] = ("flag off" if escalation_flags.flag("questions") != "on"
                             else "the newest screen model did not pass its backtest")
            return rep
        n = escalation_flags.setting("questions_top_n", 8)
        t = today or date.today()
        rows = sc.latest(con, f"{t.year:04d}-{t.month:02d}")
        have = {str(i).upper() for i in triaged_ace}
        cands = [iso for iso in sc.top_countries(rows, n, per_event=True) if iso not in have][:n]
        rep.update({"active": True, "screen_month": rows[0]["month"] if rows else None, "top_n": n,
                    "already_asked": sorted(have & set(sc.top_countries(rows, n))), "added": []})
        for iso in cands:
            prob = max(float(r["probability"]) for r in rows if r["iso3"] == iso)
            meta = {"source": "escalation_screen", "hs_run_id": run_id, "tier": "escalation_screen",
                    "triage_score": None, "hazard_family": "conflict", "screen_probability": prob}
            _upsert_question(
                con, question_id=f"{iso}_ACE_FATALITIES_{epoch_label}", hs_run_id=run_id, iso3=iso,
                hazard_code="ACE", metric="FATALITIES",
                wording=_build_question_wording(iso, "ACE", "FATALITIES", opening, closing),
                status="active", metadata=meta, target_month=target_month, window_start_date=opening,
                window_end_date=closing, track=2, is_test=is_test)
            rep["added"].append({"iso3": iso, "screen_probability": prob})
        # Cost: one Track 2 call per added question, priced from the newest
        # production run's mean track2 call.
        try:
            r = con.execute("SELECT AVG(cost_usd) FROM llm_calls WHERE phase = 'track2_spd' "
                            "AND NOT COALESCE(is_test, FALSE) AND cost_usd > 0").fetchone()
            per = float(r[0]) if r and r[0] else None
        except Exception:  # noqa: BLE001
            per = None
        rep["cost_per_question_usd"] = per
        rep["added_cost_usd"] = None if per is None else per * len(rep["added"])
    except Exception as exc:  # noqa: BLE001
        rep["error"] = repr(exc)
    try:
        out_dir = Path(os.getenv("PYTHIA_DIAGNOSTICS_DIR", "diagnostics"))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"escalation_questions__{run_id}.json").write_text(
            json.dumps(rep, indent=2, default=str), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return rep


def _upsert_question(
    con: duckdb.DuckDBPyConnection,
    *,
    question_id: str,
    hs_run_id: str,
    iso3: str,
    hazard_code: str,
    metric: str,
    wording: str,
    status: str,
    metadata: Dict[str, Any],
    target_month: Optional[str],
    window_start_date: date,
    window_end_date: date,
    track: Optional[int] = None,
    is_test: bool = False,
) -> bool:
    existing = con.execute(
        "SELECT COALESCE(is_test, FALSE) FROM questions WHERE question_id = ?", [question_id]
    ).fetchone()
    meta_json = json.dumps(metadata, ensure_ascii=False)
    # Every run records the questions it asked for, as it saw them, whatever
    # happens to the questions row below. A test run in an epoch production
    # has already opened leaves the production row alone and still finds the
    # question through this link (the 6 Oct 2026 rehearsal forecast 2 of 21).
    record_run_question(
        con,
        hs_run_id=hs_run_id,
        question_id=question_id,
        iso3=iso3,
        hazard_code=hazard_code,
        metric=metric,
        track=track,
        tier=(metadata or {}).get("tier"),
        triage_score=(metadata or {}).get("triage_score"),
        metadata=metadata,
        is_test=is_test,
    )
    if existing and is_test and not bool(existing[0]):
        # A test run changes nothing on a production question. Same-epoch
        # test scans used to re-point hs_run_id and the metadata at
        # themselves, so 28 production questions on the 1 Oct 2026 release
        # named a test scan as their origin (Oct 2026).
        return False
    if existing:
        # Same-epoch re-run: update hs_run_id so the assertion can find
        # questions belonging to the current run.  Window dates are identical
        # within the same epoch so provenance is not destroyed. The metadata
        # JSON embeds hs_run_id/tier/triage_score from its run, so refresh it
        # together with the column — otherwise the blob keeps pointing at the
        # first run while the column points at the latest.
        # is_test transitions one way only (TRUE -> FALSE): a production run
        # adopting a same-epoch test question clears the flag (otherwise its
        # forecasts stay hidden and excluded from calibration), while a test
        # run can never taint an existing production question.
        con.execute(
            "UPDATE questions SET hs_run_id = ?, track = ?, pythia_metadata_json = ?, "
            "is_test = (COALESCE(is_test, FALSE) AND ?) "
            "WHERE question_id = ?",
            [hs_run_id, track, meta_json, is_test, question_id],
        )
        return False  # signal: no new row inserted
    con.execute(
        """
        INSERT INTO questions (
            question_id, hs_run_id, scenario_ids_json,
            iso3, hazard_code, metric,
            target_month, window_start_date, window_end_date,
            wording, status, pythia_metadata_json, track,
            is_test
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            question_id,
            hs_run_id,
            "[]",
            iso3,
            hazard_code,
            metric,
            target_month,
            window_start_date,
            window_end_date,
            wording,
            status,
            meta_json,
            track,
            is_test,
        ],
    )
    return True  # new row inserted


def create_questions_from_triage(db_url: str, hs_run_id: Optional[str] = None) -> int:
    db_path = _resolve_db_path(db_url)
    con = duckdb.connect(db_path)
    try:
        ensure_schema(con)
        repair_questions_pointing_at_test_scans(con)
        run_id = _select_hs_run_id(con, hs_run_id)
        try:
            # Never the run being created: it has no links yet, and
            # reconstructing it from its triage would link questions this run
            # decides not to ask (pythia/tools/ace_pa_eligibility.py).
            backfill = backfill_run_questions(con, exclude=[run_id] if run_id else None)
            if backfill.get("runs_examined"):
                print(
                    "run_questions backfill: "
                    f"{backfill['runs_linked']} of {backfill['runs_examined']} run(s) linked, "
                    f"{backfill['links_written']} link(s) written; could not reconstruct: "
                    f"{', '.join(backfill['unreconstructable']) or 'none'}"
                )
        except Exception as exc:  # noqa: BLE001 - a backfill must never stop question creation
            print(f"run_questions backfill skipped: {exc}")
        if not run_id:
            print("create_questions_from_triage: no hs_run_id found; nothing to do.")
            return 0

        _is_test = is_test_mode()
        today = date.today()
        epoch_label, target_month, opening, closing = _compute_target_and_window(today)

        triaged = _load_triage_rows(con, run_id)
        triaged += _apply_standing_crisis_rules(con, run_id, triaged, epoch_label, is_test=_is_test)
        if not triaged:
            print(f"create_questions_from_triage: no eligible hs_triage rows for run_id={run_id}.")
            return 0

        inserted = 0
        updated = 0

        # ACE/PA only for a regular IDMC reporter (owner decision 2026-10-08;
        # pythia/tools/ace_pa_eligibility.py). Existing questions are left
        # alone: an open one for an irregular country keeps its forecast.
        ace_pa = ace_pa_eligibility.decide(con, window_start=epoch_label, hs_run_id=run_id)
        ace_pa_asked: List[str] = []
        ace_pa_not_asked: List[str] = []

        # DR Phase 3+ only where the source still publishes (12 Oct 2026;
        # pythia/tools/phase3_eligibility.py): the country's newest Current
        # Situation row must be no more than PHASE3_MAX_STALENESS_MONTHS
        # before the window's first month. DR/EVENT_OCCURRENCE is unaffected.
        phase3 = phase3_eligibility.decide(con, window_start=epoch_label)
        phase3_asked: List[str] = []
        phase3_dropped: List[str] = []

        # Uncertainty routing (Dec 2026, Part H; date-gated by
        # PYTHIA_ACE_ROUTING_FROM / forecaster.ace_routing.from): from the gate's
        # month, or under PYTHIA_ACE_ROUTING=baseline_uncertainty, the
        # ACE/FATALITIES questions go to Track 1 by
        # where the reference pool is least sure, keeping the RC Track 1
        # count (pythia/tools/ace_routing.py). ACE/PA keeps RC routing.
        ace_fatalities_track: Dict[str, int] = {}
        try:
            from pythia.tools import ace_routing

            if ace_routing.routing_mode(epoch_label) == "baseline_uncertainty":
                routing_report: Dict[str, Any] = {"routing_from": ace_routing.routing_from()}
                ace_fatalities_track = ace_routing.assign_tracks(
                    con,
                    [{"iso3": th.iso3, "track": th.track} for th in triaged if th.hazard_code == "ACE"],
                    window_start=epoch_label,
                    report=routing_report,
                )
                _write_routing_diagnostic(routing_report, run_id)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("ACE routing unavailable, RC routing kept: %s", exc)

        for th in triaged:
            metrics = _metrics_for_hazard(th.hazard_code)
            if th.hazard_code == "ACE":
                conflict_meta = {**_question_meta(th, run_id), "hazard_family": "conflict"}
                if _upsert_question(
                    con,
                    question_id=f"{th.iso3}_ACE_FATALITIES_{epoch_label}",
                    hs_run_id=run_id,
                    iso3=th.iso3,
                    hazard_code="ACE",
                    metric="FATALITIES",
                    wording=_build_question_wording(
                        th.iso3, "ACE", "FATALITIES", opening, closing
                    ),
                    status="active",
                    metadata=conflict_meta,
                    target_month=target_month,
                    window_start_date=opening,
                    window_end_date=closing,
                    track=ace_fatalities_track.get(th.iso3, th.track),
                    is_test=_is_test,
                ):
                    inserted += 1
                else:
                    updated += 1

                if not ace_pa.admits(th.iso3):
                    ace_pa_not_asked.append(th.iso3)
                    continue
                ace_pa_asked.append(th.iso3)
                if _upsert_question(
                    con,
                    question_id=f"{th.iso3}_ACE_PA_{epoch_label}",
                    hs_run_id=run_id,
                    iso3=th.iso3,
                    hazard_code="ACE",
                    metric="PA",
                    wording=_build_question_wording(
                        th.iso3, "ACE", "PA", opening, closing
                    ),
                    status="active",
                    metadata=conflict_meta,
                    target_month=target_month,
                    window_start_date=opening,
                    window_end_date=closing,
                    track=th.track,
                    is_test=_is_test,
                ):
                    inserted += 1
                else:
                    updated += 1
                continue

            if th.rule == standing_crisis.FOOD:
                metrics = ["PA"]  # the Phase 3+ question, without the drought-alert one
            for mt in metrics:
                if th.hazard_code == "DR" and mt == "PA":
                    if not _is_food_security_country(th.iso3, con):
                        LOG.info(
                            "Skipping DR/PA (PHASE3PLUS_IN_NEED) for %s: not monitored by "
                            "FEWS NET or IPC. Binary DR/EVENT_OCCURRENCE still generated.",
                            th.iso3,
                        )
                        continue
                    if not phase3.admits(th.iso3):
                        phase3_dropped.append(th.iso3)
                        LOG.info(
                            "Skipping DR/PHASE3PLUS_IN_NEED for %s: %s. Binary "
                            "DR/EVENT_OCCURRENCE still generated.",
                            th.iso3, phase3.why_not(th.iso3),
                        )
                        continue
                    phase3_asked.append(th.iso3)
                    # Use IPC Phase 3+ metric for resolution
                    actual_metric = "PHASE3PLUS_IN_NEED"
                    wording = _build_dr_phase3_question_wording(
                        th.iso3, opening, closing
                    )
                elif mt == "EVENT_OCCURRENCE":
                    actual_metric = mt
                    wording = _build_binary_question_wording(
                        th.iso3, th.hazard_code, opening, closing
                    )
                else:
                    actual_metric = mt
                    wording = _build_question_wording(
                        th.iso3, th.hazard_code, mt, opening, closing
                    )

                meta = _question_meta(th, run_id)

                if _upsert_question(
                    con,
                    question_id=f"{th.iso3}_{th.hazard_code}_{actual_metric}_{epoch_label}",
                    hs_run_id=run_id,
                    iso3=th.iso3,
                    hazard_code=th.hazard_code,
                    metric=actual_metric,
                    wording=wording,
                    status="active",
                    metadata=meta,
                    target_month=target_month,
                    window_start_date=opening,
                    window_end_date=closing,
                    track=th.track,
                    is_test=_is_test,
                ):
                    inserted += 1
                else:
                    updated += 1

        esc = _add_escalation_questions(
            con, run_id=run_id, triaged_ace=[th.iso3 for th in triaged if th.hazard_code == "ACE"],
            epoch_label=epoch_label, target_month=target_month, opening=opening, closing=closing,
            is_test=_is_test, today=today,
        )
        if esc.get("added"):
            inserted += len(esc["added"])
            print(f"escalation screen: added {len(esc['added'])} ACE/FATALITIES question(s): "
                  + ", ".join(a["iso3"] for a in esc["added"]))

        try:
            ace_pa_eligibility.record(
                con, ace_pa, hs_run_id=run_id, asked=ace_pa_asked,
                not_asked=ace_pa_not_asked, is_test=_is_test,
            )
        except Exception as exc:  # noqa: BLE001 - the record must never stop question creation
            print(f"::warning::ACE/PA eligibility could not be recorded: {exc}")

        try:
            phase3_eligibility.record(
                con, phase3, hs_run_id=run_id, asked=phase3_asked,
                dropped=phase3_dropped, is_test=_is_test,
            )
        except Exception as exc:  # noqa: BLE001 - the record must never stop question creation
            print(f"::warning::DR Phase 3+ eligibility could not be recorded: {exc}")

        total = inserted + updated
        print(
            f"create_questions_from_triage: ensured {total} questions for run_id={run_id}"
            f" ({inserted} inserted, {updated} updated)"
        )
        return inserted
    finally:
        con.close()


def main() -> None:
    args = _parse_args()
    create_questions_from_triage(args.db, args.hs_run_id)


if __name__ == "__main__":
    main()
