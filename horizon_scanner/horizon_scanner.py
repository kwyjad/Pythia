# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

from __future__ import annotations

"""Horizon Scanner v2 triage entrypoint.

This version replaces the previous risk-report generator with a
triage-first pipeline that writes structured outputs into the ``hs_triage``
table and runs with bounded concurrency.
"""

import asyncio
import concurrent.futures
import csv
import json
import logging
import os
import sys
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple, TypedDict

from forecaster.providers import (
    GEMINI_MODEL_ID,
    ModelSpec,
    call_chat_ms,
    estimate_cost_usd,
    parse_ensemble_specs,
    reset_provider_failures_for_run,
)
from horizon_scanner import rc_inputs
from horizon_scanner.db_writer import (
    BLOCKED_HAZARDS,
    HAZARD_CONFIG,
    get_expected_hs_hazards,
    log_hs_adversarial_checks_to_db,
    log_hs_country_reports_to_db,
    log_hs_run_to_db,
)
from horizon_scanner.regime_change import (
    check_rc_distribution,
    coerce_regime_change,
    compute_level,
    compute_score,
    should_force_full_spd,
)
from horizon_scanner.prompts import build_hs_triage_prompt
from horizon_scanner.llm_logging import log_hs_llm_call
from horizon_scanner.regime_change_llm import run_rc_for_country
from horizon_scanner.triage import run_triage_for_country
from pythia.adversarial_check import run_adversarial_check
from pythia.db.schema import connect as pythia_connect, ensure_schema
from pythia.test_mode import is_test_mode
from pythia.web_research import fetch_evidence_pack

# Ensure package imports resolve when executed as a script
CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

HS_MAX_WORKERS = int(os.getenv("HS_MAX_WORKERS", "6"))
HS_TEMPERATURE = float(os.getenv("HS_TEMPERATURE", "0.0"))
HS_PRIORITY_THRESHOLD = float(os.getenv("PYTHIA_HS_PRIORITY_THRESHOLD", "0.50"))
HS_EVIDENCE_MAX_SOURCES = int(os.getenv("PYTHIA_HS_EVIDENCE_MAX_SOURCES", "8"))
HS_EVIDENCE_MAX_SIGNALS = int(os.getenv("PYTHIA_HS_EVIDENCE_MAX_SIGNALS", "8"))
def _hs_fallback_default() -> str:
    from pythia.llm_profiles import get_role_model

    return get_role_model("hs_fallback")

HS_FALLBACK_MODEL_SPECS = os.getenv("PYTHIA_HS_FALLBACK_MODEL_SPECS") or _hs_fallback_default()
# Max RC-promoted hazards per country handed to adversarial checks
# (was PYTHIA_HS_HAZARD_TAIL_PACKS_MAX_PER_COUNTRY before the tail-pack
# subsystem was removed in July 2026).
HS_ADVERSARIAL_MAX_PER_COUNTRY = int(os.getenv("PYTHIA_HS_ADVERSARIAL_MAX_PER_COUNTRY", "2"))
COUNTRIES_CSV = REPO_ROOT / "resolver" / "data" / "countries.csv"
NATURAL_HAZARD_CODES = {
    "FL": "flood",
    "DR": "drought",
    "TC": "tropical_cyclone",
}
_COUNTRY_ALIASES = {
    "democratic republic of congo": "COD",
    "democratic republic of the congo": "COD",
    "dr congo": "COD",
    "drc": "COD",
    "congo (drc)": "COD",
    "congo, dem. rep.": "COD",
    "cote d'ivoire": "CIV",
    "cote divoire": "CIV",
    "cote d’ivoire": "CIV",
}

_HS_FALLBACK_SPECS: list[ModelSpec] = []


def _norm_country_key(raw: str) -> str:
    """Normalise a country key for robust matching.

    - Lowercase
    - Strip diacritics
    - Replace non-alphanumeric characters with spaces
    - Collapse whitespace
    """

    if raw is None:
        return ""

    normalized = unicodedata.normalize("NFKD", str(raw))
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    normalized = re.sub(r"([a-z])([A-Z])", r"\1 \2", normalized)
    normalized = normalized.lower()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _build_hs_evidence_query(country_name: str, iso3: str) -> str:
    """Build a grounded web-research query for HS triage."""

    iso3_val = (iso3 or "").strip().upper()
    name = (country_name or "").strip()
    label = f"{name} ({iso3_val})" if name else iso3_val
    return (
        f"{label} horizon scan web research focused on out-of-pattern/regime-change triggers and "
        "baseline continuation signals from the last 120 days across conflict, displacement, "
        "disasters, food security, and political stability. Recent signals must be bullets "
        "formatted like: TAIL-UP | month_2-3 | UP | <signal>; TAIL-DOWN | month_1-2 | DOWN | <signal>; "
        "BASELINE | month_1-6 | MIXED | <signal>. Provide observable trigger indicators "
        "(policy moves, troop mobilization, rainfall anomalies, river gauge alerts, border closures, "
        "camp saturation, UNHCR/IOM updates). Hazard trigger vocabulary: "
        "ACE: ceasefire collapse, major offensive, external intervention, election violence. "
        "DI: border policy, forced returns, new corridor, camp capacity, UNHCR/IOM updates. "
        "FL/TC: seasonal outlook, rainfall anomalies, SST/ENSO, landfall/track, dam releases. "
        "DR/HW: rainfall deficit, vegetation stress, heat index warnings, water rationing, food price spikes. "
        "Also include concise structural drivers (max 8 lines) as background context."
    )


def _render_evidence_markdown(pack: dict[str, Any]) -> str:
    structural = (pack.get("structural_context") or "(none)").strip()
    recent_signals = pack.get("recent_signals") or []
    sources = pack.get("sources") or []

    lines = ["# Evidence pack", ""]
    lines.append(f"Query: {pack.get('query', '')}")
    if pack.get("recency_days"):
        lines.append(f"Recency window: last {pack.get('recency_days')} days")
    lines.append(f"Grounded: {bool(pack.get('grounded'))}")
    lines.append("")
    lines.append("Structural context (background only):")
    lines.append(structural if structural else "(none)")
    lines.append("")
    lines.append("Recent signals (last window):")
    if recent_signals:
        for sig in recent_signals:
            lines.append(f"- {sig}")
    else:
        lines.append("- (none)")
    lines.append("")
    lines.append("Sources:")
    if sources:
        for src in sources:
            title = src.get("title") or src.get("url") or "(untitled)"
            url = src.get("url") or ""
            lines.append(f"- {title} — {url}")
    else:
        lines.append("- (none)")
    return "\n".join(lines)


def _sort_sources_by_url(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _url_key(src: dict[str, Any]) -> str:
        return str(src.get("url") or "").strip()

    return sorted(sources, key=_url_key)


# DEPRECATED: No longer called. Per-hazard grounding in regime_change_llm.py and triage.py replaced this.
def _maybe_build_country_evidence_pack(run_id: str, iso3: str, country_name: str) -> dict[str, Any] | None:
    retriever_enabled = os.getenv("PYTHIA_RETRIEVER_ENABLED", "0") == "1"
    if not retriever_enabled and os.getenv("PYTHIA_HS_RESEARCH_WEB_SEARCH_ENABLED", "0") != "1":
        return None

    pack: dict[str, Any] | None = None
    try:
        query = _build_hs_evidence_query(country_name, iso3)
        logger.debug("HS web research query for %s: %s", iso3, query)
        model_id = (os.getenv("PYTHIA_RETRIEVER_MODEL_ID") or "").strip() if retriever_enabled else None
        pack = dict(
            fetch_evidence_pack(
                query,
                purpose="hs_country_pack",
                run_id=run_id,
                hs_run_id=run_id,
                model_id=model_id or None,
            )
            or {}
        )
    except Exception as exc:  # noqa: BLE001 - defensive around web research
        logger.warning("HS web research failed for %s: %s", iso3, exc)
        pack = {
            "query": query if "query" in locals() else iso3,
            "recency_days": 120,
            "grounded": False,
            "sources": [],
            "structural_context": "",
            "recent_signals": [],
            "debug": {"error": f"{exc}"},
        }

    pack = dict(pack or {})
    sources_raw = pack.get("sources") or []
    sources_list = [src for src in sources_raw if isinstance(src, dict)]
    signals_raw = pack.get("recent_signals") or []
    signals_list = [str(sig) for sig in signals_raw if str(sig).strip()]

    sources_before = len(sources_list)
    signals_before = len(signals_list)
    sources_list = _sort_sources_by_url(sources_list)[:HS_EVIDENCE_MAX_SOURCES]
    signals_list = signals_list[:HS_EVIDENCE_MAX_SIGNALS]
    pack["sources"] = sources_list
    pack["recent_signals"] = signals_list

    markdown = _render_evidence_markdown(pack)
    debug = pack.get("debug") or {}
    grounding_debug = {
        "groundingSupports_count": debug.get("groundingSupports_count", 0),
        "groundingChunks_count": debug.get("groundingChunks_count", 0),
        "webSearchQueries_len": len(debug.get("webSearchQueries") or []),
        "n_sources_before": sources_before,
        "n_sources_after": len(sources_list),
        "n_signals_before": signals_before,
        "n_signals_after": len(signals_list),
        "reason_code": debug.get("reason_code"),
    }
    pack["grounding_debug"] = grounding_debug
    pack["grounded"] = bool(pack.get("grounded"))
    pack.setdefault("structural_context", "")
    pack.setdefault("recent_signals", [])

    try:
        log_hs_country_reports_to_db(
            run_id,
            {
                iso3.upper(): {
                    "markdown": markdown,
                    "sources": pack.get("sources") or [],
                    "grounded": pack.get("grounded", False),
                    "grounding_debug": grounding_debug,
                    "structural_context": pack.get("structural_context") or "",
                    "recent_signals": pack.get("recent_signals") or [],
                }
            },
            is_test=is_test_mode(),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to persist HS evidence pack for %s: %s", iso3, exc)

    pack["markdown"] = markdown
    return pack


def _select_rc_promoted_hazards(triage: dict[str, Any], expected_hazards: list[str]) -> list[dict[str, Any]]:
    """Select RC Level 1+ hazards (descending level/score) for adversarial checks.

    The RC-level threshold here (>= 1) must stay in sync with the re-check
    inside pythia/adversarial_check.py and with the forecaster's injection
    gate (rc_level >= 1 in forecaster/cli.py + forecaster/prompts.py).
    """
    hazards = triage.get("hazards") if isinstance(triage, dict) else {}
    if not isinstance(hazards, dict):
        hazards = {}

    candidates: list[dict[str, Any]] = []
    for hz_code in expected_hazards:
        hdata = hazards.get(hz_code) or {}
        if not isinstance(hdata, dict):
            hdata = {}
        regime_change = coerce_regime_change(hdata.get("regime_change"))
        rc_score = compute_score(regime_change.get("likelihood"), regime_change.get("magnitude"))
        rc_level = compute_level(
            regime_change.get("likelihood"),
            regime_change.get("magnitude"),
            rc_score,
        )
        if rc_level < 1:
            continue
        candidates.append(
            {
                "hazard_code": hz_code,
                "rc_level": rc_level,
                "rc_score": rc_score,
                "rc_direction": regime_change.get("direction"),
                "rc_window": regime_change.get("window"),
                "triage_score": float(hdata.get("triage_score") or 0.0),
            }
        )

    candidates.sort(
        key=lambda item: (
            -int(item.get("rc_level") or 0),
            -float(item.get("rc_score") or 0.0),
            -float(item.get("triage_score") or 0.0),
            str(item.get("hazard_code") or ""),
        )
    )
    selected = candidates[: max(0, HS_ADVERSARIAL_MAX_PER_COUNTRY)]
    # Excluded hazards (ACE since Dec 2026) are dropped AFTER the per-country
    # cap, so every other hazard is selected exactly as before: a slot an
    # excluded hazard held is not handed to another one.
    try:
        from pythia.adversarial_check import adversarial_applies

        selected = [c for c in selected if adversarial_applies(c.get("hazard_code"))]
    except Exception:  # noqa: BLE001
        pass
    if selected:
        logger.debug(
            "HS RC-promoted hazard selection (adversarial checks): %s",
            [
                {
                    "hazard": item.get("hazard_code"),
                    "rc_level": item.get("rc_level"),
                    "rc_score": item.get("rc_score"),
                }
                for item in selected
            ],
        )
    return selected


def _adversarial_check_exists(run_id: str, iso3: str, hazard_code: str) -> bool:
    con = pythia_connect(read_only=True)
    iso3_up = (iso3 or "").upper()
    hazard_up = (hazard_code or "").upper()
    try:
        try:
            table_info = con.execute("PRAGMA table_info('hs_adversarial_checks')").fetchall()
        except Exception:  # noqa: BLE001
            return False
        if not table_info:
            return False
        row = con.execute(
            """
            SELECT 1
            FROM hs_adversarial_checks
            WHERE hs_run_id = ? AND iso3 = ? AND hazard_code = ?
            LIMIT 1
            """,
            [run_id, iso3_up, hazard_up],
        ).fetchone()
        return row is not None
    finally:
        con.close()


def _resolve_hs_model() -> str:
    from horizon_scanner._utils import resolve_hs_model

    return resolve_hs_model()


def _resolve_hs_fallback_specs() -> list[ModelSpec]:
    specs = parse_ensemble_specs(HS_FALLBACK_MODEL_SPECS)
    return [spec for spec in specs if spec.active]


def _load_country_registry() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return lookup maps for iso3->name and name_norm->iso3."""

    if not COUNTRIES_CSV.exists():
        return {}, {}

    iso3_to_name: Dict[str, str] = {}
    name_to_iso3: Dict[str, str] = {}
    try:
        with open(COUNTRIES_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = (row.get("country_name") or row.get("\ufeffcountry_name") or "").strip()
                iso3 = (row.get("iso3") or "").strip().upper()
                if not name or not iso3:
                    continue
                iso3_to_name[iso3] = name
                name_to_iso3[_norm_country_key(name)] = iso3
    except Exception:
        logger.exception("Failed to read country registry from %s", COUNTRIES_CSV)

    for alias, iso3 in _COUNTRY_ALIASES.items():
        if iso3 in iso3_to_name:
            name_to_iso3.setdefault(_norm_country_key(alias), iso3)
        else:
            logger.warning("Skipping country alias %r -> %s (iso3 not in registry)", alias, iso3)
    return iso3_to_name, name_to_iso3

def _resolve_country(
    candidate: str, iso3_to_name: Dict[str, str], name_to_iso3: Dict[str, str]
) -> tuple[str, str | None]:
    raw = (candidate or "").strip()
    if not raw:
        return candidate, None

    normalized = _norm_country_key(raw)

    if normalized in name_to_iso3:
        iso3 = name_to_iso3[normalized]
        return iso3_to_name.get(iso3, raw), iso3

    if len(raw) == 3 and raw.isalpha():
        iso3 = raw.upper()
        if iso3 in iso3_to_name:
            return iso3_to_name[iso3], iso3
        return raw, None

    return raw, None


def _build_hazard_catalog() -> Dict[str, str]:
    catalog: Dict[str, str] = {}
    for code, cfg in HAZARD_CONFIG.items():
        if code in BLOCKED_HAZARDS:
            logger.debug("Skipping blocked hazard %s in HS triage", code)
            continue
        label = cfg.get("label") or code
        catalog[code] = label
    return dict(sorted(catalog.items()))


def _build_acled_summary_for_country(iso3: str) -> Optional[Dict[str, Any]]:
    """Trailing ACLED fatalities and events, for the ACE prompt block.

    ``build_rc_prompt_ace`` and ``build_triage_prompt_ace`` have taken an
    ``acled_summary`` since they were written, and no live caller ever
    passed one. So every ACE prompt in the 2026-09-15 cycle — all 120 of
    them — opened its ACLED section with "ACLED summary unavailable ... do
    not assume either", a few lines above RESOLVER FEATURES carrying the
    ACLED numbers. The model was told a source was absent and then handed
    it, which is worse than either.

    Built from the rows the machine already ingests. Returns None when
    there is genuinely nothing, so the formatter's honest "unavailable"
    text still fires for a country ACLED does not cover.
    """

    from datetime import date, timedelta

    con = pythia_connect(read_only=True)
    if rc_inputs.enabled():
        try:
            return rc_inputs.build_acled_summary(con, iso3)
        finally:
            con.close()
    summary: Dict[str, Any] = {}

    # The current month is partial, and a partial month read as a complete
    # one manufactures a de-escalating trend every time (the same fault
    # _build_conflict_base_rate was fixed for).
    today = date.today()
    cutoff = date(today.year, today.month, 1)

    try:
        rows = con.execute(
            """
            SELECT month, fatalities
            FROM acled_monthly_fatalities
            WHERE iso3 = ? AND month < ?
            ORDER BY month DESC
            LIMIT 12
            """,
            [iso3.upper(), cutoff],
        ).fetchall()
    except Exception as exc:  # noqa: BLE001 - schema drift is not worth a crash
        logger.warning("ACLED summary (fatalities) failed for %s: %s", iso3, exc)
        rows = []

    if rows:
        values = [int(r[1] or 0) for r in rows]  # newest first
        summary["fatalities_trailing_12m"] = sum(values)
        summary["fatalities_trailing_3m"] = sum(values[:3])
        last3 = sum(values[:3])
        prior3 = sum(values[3:6])
        if prior3 > 0:
            pct = (last3 - prior3) / prior3 * 100.0
            summary["trend_pct_change"] = pct
            summary["trend_direction"] = (
                "escalating" if pct > 10 else "de-escalating" if pct < -10 else "stable"
            )
        elif last3 > 0:
            summary["trend_direction"] = "escalating"

    try:
        ev_rows = con.execute(
            """
            SELECT event_type, event_date
            FROM acled_political_events
            WHERE iso3 = ? AND event_date IS NOT NULL AND event_date <> ''
            """,
            [iso3.upper()],
        ).fetchall()
    except Exception:  # noqa: BLE001 - the table is optional
        ev_rows = []

    if ev_rows:
        from collections import Counter

        horizon_12m = (cutoff - timedelta(days=365)).isoformat()
        horizon_3m = (cutoff - timedelta(days=92)).isoformat()
        cutoff_iso = cutoff.isoformat()
        in_12m = [
            (str(t or ""), str(d))
            for t, d in ev_rows
            if horizon_12m <= str(d) < cutoff_iso
        ]
        if in_12m:
            summary["events_trailing_12m"] = len(in_12m)
            summary["events_trailing_3m"] = sum(
                1 for _t, d in in_12m if d >= horizon_3m
            )
            counts = Counter(t for t, _d in in_12m if t)
            if counts:
                summary["top_event_types"] = counts.most_common(4)

    return summary or None


def _build_resolver_features_for_country(iso3: str) -> Dict[str, Any]:
    """Summarize Resolver history per hazard to ground triage."""

    con = pythia_connect(read_only=True)
    features: Dict[str, Any] = {"iso3": iso3}

    def _trend_from(values: list[float]) -> str:
        if len(values) >= 2:
            if values[-1] > values[0]:
                return "up"
            if values[-1] < values[0]:
                return "down"
        return "flat"

    def _last_values(series: list[tuple[str, float]], limit: int = 6) -> list[dict[str, float]]:
        tail = series[-limit:]
        return [{"ym": ym, "value": val} for ym, val in tail]

    def _coerce_ym(raw_ym: Any) -> str:
        try:
            if hasattr(raw_ym, "isoformat"):
                return raw_ym.isoformat()
        except Exception:
            pass
        return str(raw_ym)

    # Conflict/fatalities base-rate features
    try:
        rows = con.execute(
            """
            SELECT month, fatalities
            FROM acled_monthly_fatalities
            WHERE iso3 = ?
            ORDER BY month
            """,
            [iso3],
        ).fetchall()
        if rc_inputs.enabled():
            # The month in progress is partial and would read as a fall.
            this_month = datetime.now().strftime("%Y-%m")
            rows = [r for r in rows if str(r[0])[:7] < this_month]
        values = [int(r[1]) for r in rows]
        n = len(values)
        if n:
            recent = values[-min(6, n) :]
            features["conflict"] = {
                "source": "ACLED",
                "history_length": n,
                "recent_mean": sum(recent) / len(recent),
                "recent_max": max(recent),
                "trend": "up"
                if n >= 2 and recent[-1] > recent[0]
                else "down"
                if n >= 2 and recent[-1] < recent[0]
                else "flat",
                "data_quality": "high",
                "notes": "ACLED coverage is relatively strong.",
            }
        else:
            features["conflict"] = {
                "source": "ACLED",
                "history_length": 0,
                "data_quality": "low",
                "notes": "No ACLED history for this country.",
            }
    except Exception as exc:  # pragma: no cover - defensive fallback for schema drift
        logging.warning("Resolver conflict features failed for %s: %s", iso3, exc)
        features["conflict"] = {
            "source": "ACLED",
            "history_length": 0,
            "data_quality": "unknown",
            "notes": f"Resolver conflict features unavailable: {type(exc).__name__}",
        }

    # TODO: similar minimalist blocks for IDMC, EM-DAT if you want them
    # Displacement flows (IDMC/DTM, facts_deltas)
    try:
        displacement_rows = con.execute(
            """
            SELECT ym, SUM(
                CASE
                    WHEN lower(metric) = 'new_displacements' THEN COALESCE(value_new, 0)
                    WHEN lower(metric) = 'idp_displacement_new_dtm' THEN COALESCE(value_new, 0)
                    WHEN lower(metric) = 'idp_displacement_flow_idmc' THEN COALESCE(value_new, 0)
                    ELSE 0
                END
            ) AS flow_value
            FROM facts_deltas
            WHERE upper(iso3) = ?
              AND lower(series_semantics) = 'new'
              AND lower(metric) IN (
                'new_displacements',
                'idp_displacement_new_dtm',
                'idp_displacement_flow_idmc'
              )
            GROUP BY ym
            ORDER BY ym
            """,
            [iso3],
        ).fetchall()
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Resolver displacement features failed for %s: %s", iso3, exc)
        displacement_rows = None

    if displacement_rows:
        disp_series: list[tuple[str, float]] = []
        for ym_val, flow_val in displacement_rows:
            try:
                disp_series.append((_coerce_ym(ym_val), float(flow_val or 0.0)))
            except Exception:
                continue
        values_only = [v for _ym, v in disp_series]
        features["displacement"] = {
            "source": "IDMC/DTM",
            "history_length": len(disp_series),
            "recent_mean": sum(values_only[-6:]) / len(values_only[-6:]) if values_only[-6:] else None,
            "recent_max": max(values_only) if values_only else None,
            "trend": _trend_from(values_only),
            "last_6_values": _last_values(disp_series),
            "data_quality": "medium",
            "notes": "IDMC/DTM monthly displacement flows from facts_deltas (noisy, often sparse).",
        }
    else:
        features["displacement"] = {
            "source": "IDMC/DTM",
            "history_length": 0,
            "data_quality": "low",
            "notes": "No IDMC/DTM flows in DB for this country (common).",
        }

    # Natural hazards (IFRC Montandon PA via facts_resolved)
    features["natural_hazards"] = {}
    for hz_code in NATURAL_HAZARD_CODES:
        if rc_inputs.enabled():
            features["natural_hazards"][hz_code] = rc_inputs.natural_hazard_features(
                con, iso3, hz_code
            )
            continue
        try:
            nh_rows = con.execute(
                """
                SELECT ym, value
                FROM facts_resolved
                WHERE upper(iso3) = ?
                  AND hazard_code = ?
                  AND lower(metric) IN ('affected', 'in_need', 'pa')
                ORDER BY ym
                """,
                [iso3, hz_code],
            ).fetchall()
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning(
                "Resolver IFRC features failed for %s/%s: %s",
                iso3,
                hz_code,
                exc,
            )
            nh_rows = None

        if nh_rows:
            nh_series: list[tuple[str, float]] = []
            for ym_val, pa_val in nh_rows:
                try:
                    nh_series.append((_coerce_ym(ym_val), float(pa_val or 0.0)))
                except Exception:
                    continue
            values_only = [v for _ym, v in nh_series]
            features["natural_hazards"][hz_code] = {
                "source": "IFRC",
                "history_length": len(nh_series),
                "recent_mean": sum(values_only[-6:]) / len(values_only[-6:]) if values_only[-6:] else None,
                "recent_max": max(values_only) if values_only else None,
                "trend": _trend_from(values_only),
                "last_6_values": _last_values(nh_series),
                "data_quality": "medium",
                "notes": "IFRC Montandon PA history (may be sparse for some hazards/countries).",
            }
        else:
            features["natural_hazards"][hz_code] = {
                "source": "IFRC",
                "history_length": 0,
                "data_quality": "low",
                "notes": "No IFRC Montandon PA history for this hazard/country.",
            }

    con.close()
    return features


def _parse_hs_triage_json(raw: str) -> dict[str, Any]:
    """Parse HS triage output, preferring unfenced JSON but allowing fences."""

    s = (raw or "").strip()
    if not s:
        raise ValueError("empty response")

    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    fenced_json = re.search(r"```json\s*(.*?)\s*```", s, flags=re.S | re.I)
    if fenced_json:
        return json.loads(fenced_json.group(1).strip())

    fenced_any = re.search(r"```\s*(.*?)\s*```", s, flags=re.S)
    if fenced_any:
        return json.loads(fenced_any.group(1).strip())

    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(s[start : end + 1])

    raise json.JSONDecodeError("could not locate JSON object", s, 0)


def _coerce_score(raw: Any) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def _coerce_score_or_none(raw: Any) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value != value:
        return None
    return value


def _coerce_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    cleaned: list[str] = []
    for item in raw:
        value = str(item).strip()
        if value:
            cleaned.append(value)
    return cleaned


def _short_error(raw: str | None, limit: int = 200) -> str:
    if not raw:
        return ""
    text = str(raw).strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def _status_from_error(error_text: str | None) -> str:
    if not error_text:
        return "ok"
    lowered = str(error_text).lower()
    if "cooldown active" in lowered:
        return "cooldown"
    if "timeout" in lowered or "timed out" in lowered:
        return "timeout"
    if "parse failed" in lowered or "json" in lowered:
        return "parse_error"
    if "empty response" in lowered:
        return "empty_response"
    return "provider_error"


def _merge_unique(values_a: list[str], values_b: list[str], limit: int = 6) -> list[str]:
    merged = sorted({value for value in values_a + values_b if value})
    return merged[:limit]


def _merge_unique_signals(
    signals_a: list[dict[str, Any]],
    signals_b: list[dict[str, Any]],
    limit: int = 6,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in signals_a + signals_b:
        if not isinstance(entry, dict):
            continue
        key = json.dumps(entry, sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        merged.append(entry)
        if len(merged) >= limit:
            break
    merged.sort(key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
    return merged[:limit]


async def _repair_hs_triage_json(
    raw_text: str,
    *,
    run_id: str | None = None,
    fallback_specs: list[ModelSpec],
) -> tuple[dict[str, Any], dict[str, Any], str, ModelSpec | None]:
    if not raw_text:
        return {}, {}, "empty response", None
    repair_prompt = (
        "Convert the following into valid JSON ONLY. No prose. Preserve keys/values. "
        "Output a single JSON object.\n\n"
        f"{raw_text}"
    )
    for spec in fallback_specs:
        text, usage, error = await call_chat_ms(
            spec,
            repair_prompt,
            temperature=0.0,
            prompt_key="hs.triage.json_repair",
            prompt_version="1.0.0",
            component="HorizonScanner",
            run_id=run_id,
        )
        if error:
            continue
        try:
            obj = _parse_hs_triage_json(text)
        except Exception as exc:  # noqa: BLE001
            return {}, usage or {}, f"triage repair parse failed: {type(exc).__name__}: {exc}", spec
        return obj, usage or {}, "", spec
    return {}, {}, "triage repair failed", None


def _build_pass_hazards(
    hazards_raw: Dict[str, Any],
    expected_hazards: list[str],
) -> Dict[str, Dict[str, Any]]:
    normalized: Dict[str, Any] = {}
    if isinstance(hazards_raw, dict):
        for hz_code, hdata in hazards_raw.items():
            key = (hz_code or "").upper().strip()
            if key:
                normalized[key] = hdata if isinstance(hdata, dict) else {}

    pass_hazards: Dict[str, Dict[str, Any]] = {}
    for hz_code in expected_hazards:
        hdata = normalized.get(hz_code) if isinstance(normalized.get(hz_code), dict) else None
        if not hdata:
            regime_change = coerce_regime_change(None)
            pass_hazards[hz_code] = {
                "score": None,
                "score_valid": False,
                "drivers": [],
                "regime_shifts": [],
                "data_quality": {"status": "missing_in_model_output"},
                "scenario_stub": "",
                "rc_valid": regime_change.get("valid", False),
                "rc_likelihood": regime_change.get("likelihood"),
                "rc_magnitude": regime_change.get("magnitude"),
                "rc_direction": regime_change.get("direction"),
                "rc_window": regime_change.get("window"),
                "rc_json": regime_change,
            }
            continue

        data_quality = hdata.get("data_quality") or {}
        if not isinstance(data_quality, dict):
            data_quality = {"raw": data_quality}

        score_value = _coerce_score_or_none(hdata.get("triage_score"))
        regime_change = coerce_regime_change(hdata.get("regime_change"))
        pass_hazards[hz_code] = {
            "score": score_value,
            "score_valid": score_value is not None,
            "drivers": _coerce_list(hdata.get("drivers")),
            "regime_shifts": _coerce_list(hdata.get("regime_shifts")),
            "data_quality": data_quality,
            "scenario_stub": str(hdata.get("scenario_stub") or ""),
            "rc_valid": regime_change.get("valid", False),
            "rc_likelihood": regime_change.get("likelihood"),
            "rc_magnitude": regime_change.get("magnitude"),
            "rc_direction": regime_change.get("direction"),
            "rc_window": regime_change.get("window"),
            "rc_json": regime_change,
        }

    return pass_hazards


def tier_from_score(score: float) -> str:
    if score >= HS_PRIORITY_THRESHOLD:
        return "priority"
    return "quiet"


RC_PROMOTED_TIER = "rc_promoted"
# Conflict once its triage call is left to the standing-crisis rule.
RULE_ONLY_TIER = "rule_only"


def _stored_tier(hdata: dict, data_quality: dict, score: float) -> str:
    """The tier written to ``hs_triage``.

    A hazard promoted to Track 1 by its RC level is never triaged, so its
    ``triage_score`` of 0.0 is a placeholder (the column is NOT NULL), not a
    reading. Deriving the tier from that placeholder wrote "quiet" on every
    such row, and the scored bundle then described 105 Track-1 questions as
    quiet hazards. The tier says what happened instead.
    """
    status = ""
    if isinstance(data_quality, dict):
        status = str(data_quality.get("status") or "")
    if (hdata or {}).get("tier") == RC_PROMOTED_TIER or status == RC_PROMOTED_TIER:
        return RC_PROMOTED_TIER
    if status == RULE_ONLY_TIER:
        return RULE_ONLY_TIER
    return tier_from_score(score)


def _is_missing_regime_change_column_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "regime_change" in message and (
        "column" in message or "no such column" in message or "does not exist" in message
    )


def _hazard_has_grounding(run_id: str, iso3: str, hazard_code: str) -> bool:
    """Check if a hazard received grounding evidence during this run.

    Queries the llm_calls table for RC or triage grounding calls that
    returned successfully (success=true) for this run/iso3/hazard combination.
    """
    con = pythia_connect(read_only=True)
    iso3_up = (iso3 or "").upper()
    hazard_up = (hazard_code or "").upper()
    try:
        row = con.execute(
            """
            SELECT 1 FROM llm_calls
            WHERE hs_run_id = ?
              AND UPPER(COALESCE(iso3, '')) = ?
              AND (
                LOWER(hazard_code) = LOWER(?)
                OR LOWER(hazard_code) = LOWER(?)
              )
              AND COALESCE(status, '') = 'ok'
            LIMIT 1
            """,
            # Two faults hid here. iso3 was computed and never bound, so the
            # gate asked "did ANY country get grounding for this hazard in
            # this run". And the row filter read `success = true` against a
            # table that has no such column (llm_calls carries `status`, set
            # by derive_status): DuckDB raised, the bare except returned
            # False, and with the breaker tripped EVERY hazard of EVERY
            # country was blocked as ungrounded — no test hit the SQL, since
            # the breaker tests patch this function.
            [run_id, iso3_up, f"grounding_{hazard_up}", f"TRIAGE_GROUNDING_{hazard_up}"],
        ).fetchone()
        return row is not None
    except Exception as exc:  # noqa: BLE001
        # A query that cannot run must not read as "no grounding" quietly:
        # that answer blocks the hazard from forecasting.
        logger.warning("_hazard_has_grounding query failed for %s/%s: %s", iso3_up, hazard_up, exc)
        return False
    finally:
        con.close()


def _write_hs_triage(run_id: str, iso3: str, triage: Dict[str, Any], error_text: str | None = None, is_test: bool = False) -> None:
    allowed_hazards = set(_build_hazard_catalog().keys())
    expected_hazards = get_expected_hs_hazards()
    con = pythia_connect(read_only=False)
    try:
        hazards = triage.get("hazards") or {}
        normalized_hazards: Dict[str, Any] = {}
        if isinstance(hazards, dict):
            for hz_code, hdata in hazards.items():
                key = (hz_code or "").upper().strip()
                if key:
                    normalized_hazards[key] = hdata

        iso3_up = (iso3 or "").upper().strip()
        # Idempotent like the sibling writers (hs_runs / tail packs /
        # adversarial checks all delete-first): hs_finalize reuses the
        # hs_submit run_id, so a re-dispatched finalize would otherwise
        # append a second full row set under the same run_id.
        con.execute(
            "DELETE FROM hs_triage WHERE run_id = ? AND iso3 = ?",
            [run_id, iso3_up],
        )
        for hz_code in expected_hazards:
            hz_up = (hz_code or "").upper().strip()
            if hz_up == "ACO":
                logger.info(
                    "HS triage: skipping ACO hazard for %s; ACE is the canonical conflict hazard.",
                    iso3_up,
                )
                continue
            if hz_up not in allowed_hazards:
                logger.info(
                    "HS triage: ignoring unknown hazard code from model | run_id=%s iso3=%s hazard=%s",
                    run_id,
                    iso3_up,
                    hz_up,
                )
                continue

            hdata = normalized_hazards.get(hz_up)
            if not isinstance(hdata, dict):
                hdata = {}

            placeholder_reason = ""
            if error_text:
                placeholder_reason = error_text
            elif not hdata:
                placeholder_reason = "missing hazard in triage output"

            if placeholder_reason:
                score = 0.0
                drivers = []
                regime_shifts = []
                data_quality = {"status": "error", "error_text": placeholder_reason}
                scenario_stub = ""
                regime_change = coerce_regime_change(None)
            else:
                score = float(hdata.get("triage_score") or 0.0)
                drivers = hdata.get("drivers") or []
                regime_shifts = hdata.get("regime_shifts") or []
                data_quality = hdata.get("data_quality") or {}
                if not isinstance(data_quality, dict):
                    data_quality = {"raw": data_quality}
                scenario_stub = hdata.get("scenario_stub") or ""
                regime_change = coerce_regime_change(hdata.get("regime_change"))

            tier = _stored_tier(hdata, data_quality, score)
            regime_change_score = compute_score(
                regime_change.get("likelihood"), regime_change.get("magnitude")
            )
            regime_change_level = compute_level(
                regime_change.get("likelihood"),
                regime_change.get("magnitude"),
                regime_change_score,
            )
            # Track assignment: RC > 0 → Track 1, Priority + RC=0 → Track 2
            track = None
            if regime_change_level > 0:
                track = 1
                need_full_spd = True
            elif tier == "priority":
                track = 2
                need_full_spd = True
            else:
                need_full_spd = False

            # Brave circuit breaker gate: block ungrounded hazards from forecasting
            from pythia.web_research.brave_circuit_breaker import is_tripped as _brave_breaker_tripped
            if need_full_spd and _brave_breaker_tripped():
                if not _hazard_has_grounding(run_id, iso3_up, hz_up):
                    need_full_spd = False
                    data_quality["brave_budget_gate"] = "blocked_no_grounding"
                    logger.warning(
                        "HS triage: blocking forecast for %s/%s — Brave budget exhausted and no grounding evidence",
                        iso3_up, hz_up,
                    )

            logger.debug(
                "HS triage regime change | run_id=%s iso3=%s hazard=%s likelihood=%s magnitude=%s "
                "direction=%s window=%s score=%.3f level=%s track=%s",
                run_id,
                iso3_up,
                hz_up,
                regime_change.get("likelihood"),
                regime_change.get("magnitude"),
                regime_change.get("direction"),
                regime_change.get("window"),
                regime_change_score,
                regime_change_level,
                track,
            )

            insert_payload = [
                run_id,
                iso3_up,
                hz_up,
                tier,
                score,
                need_full_spd,
                json.dumps(drivers),
                json.dumps(regime_shifts),
                json.dumps(data_quality),
                scenario_stub,
                regime_change.get("likelihood"),
                regime_change.get("magnitude"),
                regime_change_score,
                regime_change_level,
                regime_change.get("direction"),
                regime_change.get("window"),
                json.dumps(regime_change),
                track,
                is_test,
            ]
            try:
                con.execute(
                    """
                    INSERT INTO hs_triage (
                        run_id, iso3, hazard_code,
                        tier, triage_score, need_full_spd,
                        drivers_json, regime_shifts_json, data_quality_json, scenario_stub,
                        regime_change_likelihood, regime_change_magnitude, regime_change_score,
                        regime_change_level, regime_change_direction, regime_change_window,
                        regime_change_json, track,
                        is_test
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    insert_payload,
                )
            except Exception as exc:  # noqa: BLE001
                if not _is_missing_regime_change_column_error(exc):
                    raise
                logger.warning(
                    "HS triage: regime_change columns missing; retrying legacy insert | run_id=%s iso3=%s hazard=%s",
                    run_id,
                    iso3_up,
                    hz_up,
                )
                con.execute(
                    """
                    INSERT INTO hs_triage (
                        run_id, iso3, hazard_code,
                        tier, triage_score, need_full_spd,
                        drivers_json, regime_shifts_json, data_quality_json, scenario_stub
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        run_id,
                        iso3_up,
                        hz_up,
                        tier,
                        score,
                        need_full_spd,
                        json.dumps(drivers),
                        json.dumps(regime_shifts),
                        json.dumps(data_quality),
                        scenario_stub,
                    ],
                )
    finally:
        con.close()


class _TriageCallResult(TypedDict):
    iso3: str
    response_text: str
    pass_results: list[dict[str, Any]]
    final_status: str
    pass1_status: str
    pass2_status: str
    pass1_valid: bool
    pass2_valid: bool
    primary_model_id: str
    fallback_model_id: str | None
    error_text: str | None
    triage_status: str
    rc_status: str
    triage_result: dict[str, Any]
    rc_result: dict[str, Any]


async def _call_hs_model(
    prompt_text: str,
    *,
    run_id: str | None = None,
    fallback_specs: list[ModelSpec] | None = None,
) -> tuple[str, Dict[str, Any], str, ModelSpec]:
    hs_model_id = _resolve_hs_model()
    spec = ModelSpec(
        name=hs_model_id,  # specific model id — never a generic family label
        provider="google",
        model_id=hs_model_id,
        active=True,
        purpose="hs_triage",
    )
    start = time.time()
    try:
        text, usage, error = await call_chat_ms(
            spec,
            prompt_text,
            temperature=HS_TEMPERATURE,
            prompt_key="hs.triage.v2",
            prompt_version="1.1.0",
            component="HorizonScanner",
            run_id=run_id,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = int((time.time() - start) * 1000)
        return "", {"elapsed_ms": elapsed_ms}, f"provider call error: {exc}", spec

    usage = usage or {}
    usage.setdefault("elapsed_ms", int((time.time() - start) * 1000))
    if not error:
        usage["fallback_used"] = False
        usage["model_selected"] = f"{spec.provider}:{spec.model_id}"
        return text, usage, error, spec

    primary_error = _short_error(error)
    fallback_specs = fallback_specs or []
    for fallback_spec in fallback_specs:
        fallback_start = time.time()
        try:
            fallback_text, fallback_usage, fallback_error = await call_chat_ms(
                fallback_spec,
                prompt_text,
                temperature=HS_TEMPERATURE,
                prompt_key="hs.triage.v2",
                prompt_version="1.1.0",
                component="HorizonScanner",
                run_id=run_id,
            )
        except Exception as exc:  # noqa: BLE001
            fallback_error = f"provider call error: {exc}"
            fallback_text = ""
            fallback_usage = {}
        fallback_usage = fallback_usage or {}
        fallback_usage.setdefault("elapsed_ms", int((time.time() - fallback_start) * 1000))
        fallback_usage["fallback_used"] = True
        fallback_usage["primary_error"] = primary_error
        fallback_usage["model_selected"] = f"{fallback_spec.provider}:{fallback_spec.model_id}"
        if not fallback_error:
            return fallback_text, fallback_usage, "", fallback_spec
    usage["fallback_used"] = True
    usage["primary_error"] = primary_error
    usage["model_selected"] = f"{spec.provider}:{spec.model_id}"
    return "", usage, error, spec


def _run_hs_for_country(run_id: str, iso3: str, country_name: str, crisiswatch_data: dict[str, Any] | None = None) -> _TriageCallResult:
    """Run HS triage for a single country using separate RC and triage modules.

    Execution order: RC first → triage second (RC output fed as context).
    Each module performs 2 passes internally for reliability.
    """

    iso3_up = (iso3 or "").upper()
    logger.info("Running HS pipeline for %s (%s): RC → Triage", country_name, iso3_up)

    from horizon_scanner import hs_batch

    # 1. Build shared inputs (once per country)
    resolver_features = _build_resolver_features_for_country(iso3)
    hazard_catalog = _build_hazard_catalog()
    evidence_pack = None  # Country-level pack retired; per-hazard grounding provides evidence
    expected_hazards = sorted(hazard_catalog.keys())
    fallback_specs = _HS_FALLBACK_SPECS or _resolve_hs_fallback_specs()
    # In staged mode, anchor the seasonal-filter date to the run id so a
    # calendar-month boundary between stages cannot flip a hazard's
    # active/inactive set (which would desync batch replay lookups). In
    # full mode the run id was minted moments ago, so this is identical to
    # datetime.now().date().
    run_date = hs_batch.run_date_from_run_id(run_id)

    # 2. Run REGIME CHANGE first (per-hazard with seasonal filtering). In
    # hs_finalize the merged RC dicts saved by hs_rc_collect are reused so
    # rc_promoted decisions and hs_triage writes can't drift from what the
    # triage prompts embedded; batch replay is the fallback when the saved
    # state is missing (e.g. hs_rc_collect crashed mid-country).
    rc_result: Dict[str, Any] | None = None
    if hs_batch.stage() == "hs_finalize":
        rc_result = hs_batch.load_stage_state(run_id, iso3_up, "rc_result")
    if rc_result is None:
        rc_result = run_rc_for_country(
            run_id=run_id,
            iso3=iso3_up,
            country_name=country_name,
            hazard_catalog=hazard_catalog,
            resolver_features=resolver_features,
            evidence_pack=evidence_pack,
            fallback_specs=fallback_specs,
            expected_hazards=expected_hazards,
            run_date=run_date,
            crisiswatch_data=crisiswatch_data,
        )
    if hs_batch.stage() == "hs_rc_collect":
        try:
            hs_batch.save_stage_state(run_id, iso3_up, "rc_result", rc_result)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to save RC stage state for %s: %s", iso3_up, exc)

    if not hs_batch.triage_enabled():
        # hs_submit: RC prompts are enqueued; triage needs RC results and
        # runs in the next stages.
        return {
            "iso3": iso3_up,
            "error_text": None,
            "response_text": "",
            "pass_results": [],
            "final_status": "submitted",
            "pass1_status": rc_result.get("status", "pending_batch"),
            "pass2_status": "pending_batch",
            "pass1_valid": True,
            "pass2_valid": True,
            "primary_model_id": _resolve_hs_model(),
            "fallback_model_id": fallback_specs[0].model_id if fallback_specs else None,
            "triage_status": "pending_batch",
            "rc_status": rc_result.get("status", "pending_batch"),
            "triage_result": {},
            "rc_result": rc_result,
        }

    # 3. Run TRIAGE second, feeding RC results as context (per-hazard with seasonal filtering)
    triage_result = run_triage_for_country(
        run_id=run_id,
        iso3=iso3_up,
        country_name=country_name,
        hazard_catalog=hazard_catalog,
        resolver_features=resolver_features,
        evidence_pack=evidence_pack,
        fallback_specs=fallback_specs,
        rc_results=rc_result,
        expected_hazards=expected_hazards,
        run_date=run_date,
    )

    if not hs_batch.finalize_enabled():
        # hs_rc_collect: triage prompts are enqueued; the DB write,
        # adversarial checks and coverage reporting run in hs_finalize.
        return {
            "iso3": iso3_up,
            "error_text": None,
            "response_text": "",
            "pass_results": [],
            "final_status": "submitted",
            "pass1_status": rc_result.get("status", "failed"),
            "pass2_status": "pending_batch",
            "pass1_valid": rc_result.get("status") != "failed",
            "pass2_valid": True,
            "primary_model_id": _resolve_hs_model(),
            "fallback_model_id": fallback_specs[0].model_id if fallback_specs else None,
            "triage_status": "pending_batch",
            "rc_status": rc_result.get("status", "failed"),
            "triage_result": triage_result,
            "rc_result": rc_result,
        }

    # 4. Combine into unified triage dict for DB write
    combined_hazards: Dict[str, Any] = {}
    for hz_code in expected_hazards:
        triage_hz = triage_result.get("hazards", {}).get(hz_code, {})
        rc_hz = rc_result.get("hazards", {}).get(hz_code, {})
        combined_hazards[hz_code] = {
            **triage_hz,
            "regime_change": rc_hz,
        }

    triage = {"country": iso3_up, "hazards": combined_hazards}
    _write_hs_triage(run_id, iso3_up, triage, is_test=is_test_mode())

    # 5. Adversarial checks (counter-evidence for RC L1+ hazards).
    # The tail-pack subsystem that used to sit here was removed July 2026 —
    # adversarial checks (generated AND injected at RC L1+) replace it; the
    # RC/triage grounding packs still persist to hs_hazard_tail_packs for
    # SPD-prompt injection.
    adversarial_enabled = os.getenv("PYTHIA_ADVERSARIAL_CHECK_ENABLED", "1") == "1"
    if adversarial_enabled:
        adv_candidates = _select_rc_promoted_hazards(triage, get_expected_hs_hazards())
        for candidate in adv_candidates:
            hazard_code = candidate.get("hazard_code") or ""
            if _adversarial_check_exists(run_id, iso3_up, hazard_code):
                continue
            rc_full = combined_hazards.get(hazard_code, {}).get("regime_change", {})
            try:
                adv_result = run_adversarial_check(
                    iso3=iso3_up,
                    country_name=country_name,
                    hazard_code=hazard_code,
                    rc_result=rc_full,
                    run_id=run_id,
                    evidence_pack=evidence_pack,
                )
                if adv_result:
                    log_hs_adversarial_checks_to_db(
                        run_id,
                        [
                            {
                                "iso3": iso3_up,
                                "hazard_code": hazard_code,
                                "rc_level": candidate.get("rc_level"),
                                "net_assessment": adv_result.get("net_assessment"),
                                "summary": adv_result.get("summary"),
                                "payload_json": json.dumps(adv_result, ensure_ascii=False),
                                "sources_json": json.dumps(
                                    adv_result.get("sources", []), ensure_ascii=False
                                ),
                                "grounded": adv_result.get("grounded", False),
                                "model_id": adv_result.get("model_id", ""),
                                "prompt_version": adv_result.get("prompt_version"),
                            }
                        ],
                        is_test=is_test_mode(),
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "HS adversarial check failed for %s %s: %s",
                    iso3_up,
                    hazard_code,
                    exc,
                )

    # 6. Build result
    rc_status = rc_result.get("status", "failed")
    triage_status = triage_result.get("status", "failed")
    if rc_status == "ok" and triage_status == "ok":
        final_status = "ok"
    elif rc_status == "failed" and triage_status == "failed":
        final_status = "failed"
    else:
        final_status = "degraded"

    all_pass_results = (
        rc_result.get("pass_results", []) + triage_result.get("pass_results", [])
    )
    total_tokens = sum(r.get("usage", {}).get("total_tokens") or 0 for r in all_pass_results)
    total_cost = sum(r.get("usage", {}).get("cost_usd") or 0.0 for r in all_pass_results)
    logger.info(
        "HS pipeline completed for %s (%s): rc=%s triage=%s final=%s tokens=%s cost_usd=%.4f",
        country_name, iso3_up, rc_status, triage_status, final_status,
        total_tokens, total_cost,
    )

    overall_error = None
    if final_status == "failed":
        overall_error = f"rc={rc_status} triage={triage_status}"

    return {
        "iso3": iso3_up,
        "error_text": overall_error,
        "response_text": "",
        "pass_results": all_pass_results,
        "final_status": final_status,
        "pass1_status": rc_status,
        "pass2_status": triage_status,
        "pass1_valid": rc_status != "failed",
        "pass2_valid": triage_status != "failed",
        "primary_model_id": _resolve_hs_model(),
        "fallback_model_id": fallback_specs[0].model_id if fallback_specs else None,
        "triage_status": triage_status,
        "rc_status": rc_status,
        "triage_result": triage_result,
        "rc_result": rc_result,
    }


def _load_country_list(
    provided: list[str] | None,
) -> Tuple[list[Tuple[str, str]], list[dict[str, str]], list[str]]:
    iso3_to_name, name_to_iso3 = _load_country_registry()

    if provided:
        raw_countries = provided
    else:
        env_only = os.getenv("PYTHIA_HS_ONLY_COUNTRIES", "").strip()
        if env_only:
            raw_countries = [part.strip() for part in env_only.split(",") if part.strip()]
        else:
            country_list_path = CURRENT_DIR / "hs_country_list.txt"
            with open(country_list_path, "r", encoding="utf-8") as f:
                raw_countries = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    resolved: list[Tuple[str, str]] = []
    skipped_entries: list[dict[str, str]] = []
    for raw in raw_countries:
        name, iso3 = _resolve_country(raw, iso3_to_name, name_to_iso3)
        if iso3:
            resolved.append((name, iso3))
        else:
            skipped_entries.append(
                {
                    "raw": raw,
                    "normalized": _norm_country_key(raw),
                    "reason": "not_found",
                }
            )

    if skipped_entries:
        logger.warning(
            "HS country resolver: skipped %d unknown/invalid entries: %s",
            len(skipped_entries),
            [entry.get("raw", "") for entry in skipped_entries],
        )

    return resolved, skipped_entries, raw_countries


def _triage_shadow_stage_end(stage: str, run_id: str) -> None:
    """The flood and cyclone wording shadow (horizon_scanner/triage_shadow.py)."""

    try:
        from horizon_scanner import hs_batch, triage_shadow

        if stage == "hs_rc_collect":
            triage_shadow.submit(run_id, stage)
        elif stage == "hs_finalize":
            with hs_batch._DB_LOCK:
                triage_shadow.collect(hs_batch.batch_con(), hs_batch.pipeline_id() or run_id, run_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Triage shadow stage work failed (%s): %s", stage, exc)


def _rc_shadow_stage_end(stage: str, run_id: str) -> None:
    """The RC shadow arm's per-stage work (horizon_scanner/rc_shadow.py)."""

    try:
        from horizon_scanner import hs_batch, rc_shadow

        if not rc_shadow.enabled():
            return
        if stage == "hs_submit":
            rc_shadow.submit(run_id, stage)
        elif stage in ("hs_rc_collect", "hs_finalize"):
            with hs_batch._DB_LOCK:
                rc_shadow.collect_shadow(
                    hs_batch.batch_con(), hs_batch.pipeline_id() or run_id, run_id,
                    final=False, run_unsubmitted=(stage == "hs_rc_collect"),
                )
            rc_shadow.wait_background(rc_shadow.wait_seconds())
        else:
            rc_shadow.wait_background(rc_shadow.wait_seconds())
        logger.info("RC shadow (%s): %s", stage, rc_shadow.stats())
    except Exception as exc:  # noqa: BLE001
        logger.warning("RC shadow stage work failed (%s): %s", stage, exc)


def main(
    countries: list[str] | None = None,
    stage: str = "full",
    pipeline_id: str | None = None,
):
    from horizon_scanner import hs_batch

    hs_batch.set_stage(stage, pipeline_id)
    logger.info(
        "Starting Horizon Scanner triage run... (%s)", hs_batch.batch_flags_summary()
    )
    ensure_schema()

    _is_test = is_test_mode()

    start_time = datetime.now(timezone.utc).replace(tzinfo=None)
    if stage in ("hs_rc_collect", "hs_finalize"):
        # Collect stages continue the run minted by hs_submit — the run id
        # travels in llm_batches (the DB is the cross-stage state).
        if not hs_batch.pipeline_id():
            raise SystemExit(f"--pipeline-id is required for --stage {stage}")
        resolved = hs_batch.resolve_run_id_for_pipeline(hs_batch.pipeline_id())
        if not resolved:
            raise SystemExit(
                f"No hs_run_id found for pipeline {hs_batch.pipeline_id()!r} in "
                "either llm_batches or hs_stage_state; did hs_submit run against "
                "this DB (check the --db-run-id the stage downloaded)?"
            )
        run_id = resolved
        # Ingest any provider batches the poller hasn't collected yet
        # (idempotent; stragglers past the wait cap are canceled and
        # salvaged, and the unserved remainder is re-batched, bounded,
        # before any item takes the sync fallback). This sits OUTSIDE
        # main()'s try/finally, so an exception here used to escape as a
        # bare traceback with the connection left open and no HS_RUN_ID
        # line — the workflow then reported "HS_RUN_ID not found" in place
        # of the real cause. Name it and exit 1 instead.
        try:
            hs_batch.collect_pending_batches(hs_batch.pipeline_id(), hs_run_id=run_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("collect-stage batch ingest failed for %s: %s", run_id, exc)
            print(f"::error title=Collect-stage batch ingest failed::{type(exc).__name__}: {exc}")
            hs_batch.close_con()
            raise SystemExit(1) from exc
    else:
        run_id = f"hs_{start_time.strftime('%Y%m%dT%H%M%S')}"
        if hs_batch.staged() and not hs_batch.pipeline_id():
            # Cron entry mints the run id with no --pipeline-id. Custom ids
            # are pipeline-scoped, so the scope must be fixed BEFORE any
            # enqueue — default it to the run id (same convention
            # submit_family already uses for llm_batches.pipeline_id).
            hs_batch.set_stage(stage, run_id)
        if stage == "hs_submit":
            # Durable pipeline -> hs_run_id mapping, written BEFORE any model
            # work. llm_batches only gets a row when a provider batch is
            # actually created, so a submit stage that creates none (provider
            # outage, rejected batch payload, provider excluded from
            # PYTHIA_BATCH_PROVIDERS) would otherwise leave the collect stages
            # unable to resolve their run id — see save_pipeline_run_id.
            hs_batch.save_pipeline_run_id(hs_batch.pipeline_id() or run_id, run_id)
    os.environ["PYTHIA_HS_RUN_ID"] = run_id
    reset_provider_failures_for_run(run_id)
    from pythia.web_research.brave_circuit_breaker import reset as reset_brave_breaker
    reset_brave_breaker()
    if stage in ("hs_rc_collect", "hs_finalize"):
        # Carry breaker state across stages: a trip during an earlier
        # grounding stage must still drive the blocked-no-grounding gate
        # (and HS_BRAVE_BREAKER_TRIPPED) in this process.
        hs_batch.restore_breaker_state(run_id)

    _hs_id_emitted = False
    try:
        fallback_specs = _resolve_hs_fallback_specs()
        if not fallback_specs:
            raise SystemExit(
                "HS fallback model required but not active; check OPENAI_API_KEY / config"
            )
        global _HS_FALLBACK_SPECS
        _HS_FALLBACK_SPECS = fallback_specs

        # Pre-fetch/refresh HDX Signals cache (once per run, shared across countries).
        try:
            from horizon_scanner.hdx_signals import ensure_cache_fresh
            ensure_cache_fresh()
        except Exception as exc:
            logger.error("HDX Signals cache init failed: %s", exc, exc_info=True)

        # Fetch ICG CrisisWatch data (once per run, passed to workers).
        crisiswatch_data = None
        try:
            from horizon_scanner.crisiswatch import fetch_crisiswatch, get_horizon_countries
            crisiswatch_data = fetch_crisiswatch()
            if crisiswatch_data:
                flagged = get_horizon_countries(crisiswatch_data)
                logger.info(
                    "CrisisWatch: %d countries total, %d flagged (On the Horizon): %s",
                    len(crisiswatch_data), len(flagged), sorted(flagged.keys()),
                )
            else:
                logger.info("CrisisWatch: no data returned")
        except Exception as exc:
            logger.warning("CrisisWatch fetch failed (non-fatal): %s", exc)

        country_entries, skipped_entries, requested_countries = _load_country_list(countries)
        if not country_entries:
            logger.warning("No countries supplied to Horizon Scanner; exiting.")
            if skipped_entries:
                logger.warning(
                    "HS country resolver skipped %d unknown/invalid entries; see warnings above for details",
                    len(skipped_entries),
                )
            print(f"HS_RUN_ID={run_id}", flush=True)
            print("HS_RESOLVED_ISO3S=", flush=True)
            _hs_id_emitted = True
            return

        logger.info("Processing %d countries with max %d workers", len(country_entries), HS_MAX_WORKERS)

        triage_results: list[_TriageCallResult] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=HS_MAX_WORKERS) as pool:
            futures = {
                pool.submit(_run_hs_for_country, run_id, iso3, name, crisiswatch_data): (iso3, name)
                for name, iso3 in country_entries
            }

            for fut in concurrent.futures.as_completed(futures):
                try:
                    result = fut.result()
                    if result:
                        triage_results.append(result)
                except Exception:
                    iso3, _name = futures.get(fut, ("", ""))
                    logger.exception("HS triage failed for one country")
                    if iso3:
                        triage_results.append(
                            {
                                "iso3": iso3.upper(),
                                "error_text": "triage execution failed",
                                "response_text": "",
                                "pass_results": [],
                                "final_status": "failed",
                                "pass1_status": "provider_error",
                                "pass2_status": "provider_error",
                                "pass1_valid": False,
                                "pass2_valid": False,
                                "primary_model_id": _resolve_hs_model(),
                                "fallback_model_id": fallback_specs[0].model_id if fallback_specs else None,
                                "triage_status": "failed",
                                "rc_status": "failed",
                                "triage_result": {},
                                "rc_result": {},
                            }
                        )

        iso3_list = [iso3 for (_name, iso3) in country_entries]
        if stage in ("full", "hs_submit"):
            # The hs_runs row is written once, when the run is minted —
            # collect stages continue the same run.
            try:
                git_sha = os.getenv("GITHUB_SHA") or ""
                config_profile = os.getenv("PYTHIA_CONFIG_PROFILE", "default")
                log_hs_run_to_db(
                    run_id,
                    iso3_list,
                    git_sha=git_sha,
                    config_profile=config_profile,
                    requested_countries=requested_countries,
                    skipped_entries=skipped_entries,
                    is_test=_is_test,
                )
            except Exception as exc:  # pragma: no cover - best-effort logging
                logger.warning("Failed to log hs_run %s: %s", run_id, exc)

        if stage in ("hs_submit", "hs_rc_collect"):
            # Submit this stage's enqueued family as provider batches and
            # stop — the poller dispatches the next stage when they finish.
            family = "hs_rc" if stage == "hs_submit" else "hs_triage"
            created = hs_batch.submit_family(family, run_id=run_id, stage_name=stage)
            # Persist breaker state (cumulative — restore above seeded this
            # stage's counters from the previous stage) for the next stage.
            hs_batch.save_breaker_state(run_id)
            pid = hs_batch.pipeline_id() or run_id
            logger.info(
                "HS stage %s: submitted %d %s batch(es): %s",
                stage, len(created), family, created,
            )
            print(f"HS_RUN_ID={run_id}", flush=True)
            print(f"BATCH_PIPELINE_ID={pid}", flush=True)
            print(f"HS_RESOLVED_ISO3S={','.join(sorted({i for i in iso3_list}))}", flush=True)
            print(f"HS_BATCHES_SUBMITTED={len(created)}", flush=True)
            sys.stdout.flush()
            _hs_id_emitted = True
            return

        logger.info(
            "Horizon Scanner triage run complete for %d countries (skipped %d unknown/invalid entries)",
            len(country_entries),
            len(skipped_entries),
        )

        # --- Run-level RC distribution sanity check ---
        try:
            _con = pythia_connect(read_only=True)
            try:
                rc_rows = _con.execute(
                    "SELECT regime_change_level FROM hs_triage WHERE run_id = ?",
                    [run_id],
                ).fetchall()
                rc_levels = [int(row[0]) for row in rc_rows if row[0] is not None]
            finally:
                _con.close()

            if rc_levels:
                dist_result = check_rc_distribution(rc_levels, run_id=run_id)
                if dist_result.get("warnings"):
                    for w in dist_result["warnings"]:
                        logger.warning("HS %s", w)
        except Exception:  # pragma: no cover - best-effort diagnostics
            logger.debug("RC distribution check skipped (could not read hs_triage)", exc_info=True)

        diagnostics_dir = Path("diagnostics")
        diagnostics_dir.mkdir(parents=True, exist_ok=True)
        coverage_rows: list[dict[str, Any]] = []
        failures_payload: list[dict[str, Any]] = []
        for result in sorted(triage_results, key=lambda r: r.get("iso3", "")):
            coverage_rows.append(
                {
                    "iso3": result.get("iso3"),
                    # The internal keys are historical: pass1/pass2 have not
                    # meant "two passes of one model" since RC and triage were
                    # split into separate stages. Emit what they actually hold.
                    "rc_status": result.get("pass1_status"),
                    "triage_status": result.get("pass2_status"),
                    "primary_model_id": result.get("primary_model_id"),
                    "fallback_model_id": result.get("fallback_model_id"),
                    "final_status": result.get("final_status"),
                }
            )
            if result.get("final_status") != "ok":
                failures_payload.append(
                    {
                        "iso3": result.get("iso3"),
                        "final_status": result.get("final_status"),
                        "rc_status": result.get("pass1_status"),
                        "triage_status": result.get("pass2_status"),
                        "rc_valid": result.get("pass1_valid"),
                        "triage_valid": result.get("pass2_valid"),
                        "primary_model_id": result.get("primary_model_id"),
                        "fallback_model_id": result.get("fallback_model_id"),
                        "pass_results": result.get("pass_results", []),
                    }
                )

        coverage_path = diagnostics_dir / f"hs_triage_coverage__{run_id}.csv"
        try:
            with open(coverage_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "iso3",
                        "rc_status",
                        "triage_status",
                        "primary_model_id",
                        "fallback_model_id",
                        "final_status",
                    ],
                )
                writer.writeheader()
                writer.writerows(coverage_rows)
            logger.info("Wrote HS triage coverage report to %s", coverage_path)
        except Exception:  # pragma: no cover - best-effort
            logger.exception("Failed to write HS triage coverage report")

        failures_path = diagnostics_dir / f"hs_triage_failures__{run_id}.json"
        try:
            failures_path.write_text(
                json.dumps(failures_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("Wrote HS triage failure diagnostics to %s", failures_path)
        except Exception:  # pragma: no cover - best-effort
            logger.exception("Failed to write HS triage failure diagnostics")

        # --- Brave circuit breaker run stats ---
        from pythia.web_research.brave_circuit_breaker import get_breaker as _get_brave_breaker
        breaker_stats = _get_brave_breaker().stats()
        if breaker_stats["tripped"]:
            logger.error(
                "BRAVE CIRCUIT BREAKER was tripped during this run. "
                "Stats: %s. Questions without grounding were blocked from forecasting.",
                breaker_stats,
            )
        else:
            logger.info("Brave circuit breaker stats: %s", breaker_stats)

        resolved_iso3s = sorted({iso3 for iso3 in iso3_list})
        print(f"HS_RUN_ID={run_id}", flush=True)
        print(f"HS_BRAVE_BREAKER_TRIPPED={'true' if breaker_stats['tripped'] else 'false'}", flush=True)
        print(f"HS_RESOLVED_ISO3S={','.join(resolved_iso3s)}", flush=True)
        ok_iso3s = sorted(
            [result.get("iso3") for result in triage_results if result.get("final_status") == "ok"]
        )
        degraded_iso3s = sorted(
            [result.get("iso3") for result in triage_results if result.get("final_status") == "degraded"]
        )
        failed_iso3s = sorted(
            [result.get("iso3") for result in triage_results if result.get("final_status") == "failed"]
        )
        rerun_iso3s = sorted({*degraded_iso3s, *failed_iso3s})
        print(f"HS_TRIAGE_OK_ISO3S={','.join([iso3 for iso3 in ok_iso3s if iso3])}", flush=True)
        print(f"HS_TRIAGE_DEGRADED_ISO3S={','.join([iso3 for iso3 in degraded_iso3s if iso3])}", flush=True)
        print(f"HS_TRIAGE_FAILED_ISO3S={','.join([iso3 for iso3 in failed_iso3s if iso3])}", flush=True)
        print(f"HS_TRIAGE_RERUN_ISO3S={','.join([iso3 for iso3 in rerun_iso3s if iso3])}", flush=True)
        print(f"HS_TRIAGE_COVERAGE_CSV={coverage_path}", flush=True)
        sys.stdout.flush()
        _hs_id_emitted = True
    except SystemExit:
        raise
    except Exception:
        logger.exception("Horizon Scanner main() crashed")
        if hs_batch.staged():
            # In a staged stage a swallowed crash is catastrophic: the
            # finally-block emits empty markers, the workflow greps succeed,
            # the stage goes green, and hs_finalize proceeds to question
            # creation over a PARTIAL hs_triage — a silently truncated
            # month. Fail the process so the stage turns red instead.
            raise SystemExit(1)
    finally:
        # The RC shadow arm's stage work: submit its own (non-blocking)
        # batches, collect what has finished, wait (bounded) for sync-path
        # shadow calls. Never raises; touches nothing production reads.
        _rc_shadow_stage_end(stage, run_id)
        _triage_shadow_stage_end(stage, run_id)
        # Checkpoint the staged batch/stage-state writes before the workflow
        # uploads the DB (the artifact excludes the .wal file).
        if hs_batch.staged():
            hs_batch.close_con()
        if not _hs_id_emitted:
            # Guarantee HS_RUN_ID is always emitted so the workflow can parse it,
            # even when the process crashes mid-run.
            try:
                print(f"HS_RUN_ID={run_id}", flush=True)
                print("HS_RESOLVED_ISO3S=", flush=True)
                print("HS_TRIAGE_OK_ISO3S=", flush=True)
                print("HS_TRIAGE_DEGRADED_ISO3S=", flush=True)
                print("HS_TRIAGE_FAILED_ISO3S=", flush=True)
                print("HS_TRIAGE_RERUN_ISO3S=", flush=True)
                print("HS_TRIAGE_COVERAGE_CSV=", flush=True)
                sys.stdout.flush()
            except Exception:
                pass


def _parse_cli_args():
    import argparse

    parser = argparse.ArgumentParser(description="Pythia Horizon Scanner")
    parser.add_argument(
        "--stage",
        default="full",
        choices=["full", "hs_submit", "hs_rc_collect", "hs_finalize"],
        help=(
            "Staged Batch-API mode: 'full' (default) runs the whole RC+triage "
            "pipeline synchronously as before; 'hs_submit' grounds + enqueues "
            "RC prompts as a provider batch and exits; 'hs_rc_collect' replays "
            "RC results, grounds + enqueues triage prompts and exits; "
            "'hs_finalize' replays triage results and writes hs_triage + "
            "adversarial checks + coverage. Collect stages require "
            "--pipeline-id and the DB written by the previous stage."
        ),
    )
    parser.add_argument(
        "--pipeline-id",
        default="",
        help="Staged-pipeline id shared across stages (minted by hs_submit when omitted).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    _cli_args = _parse_cli_args()
    main(stage=_cli_args.stage, pipeline_id=(_cli_args.pipeline_id or None))
