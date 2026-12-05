# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""ICG CrisisWatch connector — monthly conflict monitoring data.

Loads the latest ICG CrisisWatch data from two sources, in priority order:

  1. **Local JSON file** (``horizon_scanner/data/crisiswatch_latest.json``)
     produced by ``scripts/refresh_crisiswatch.py`` — refreshed monthly in
     CI via the Wayback Machine path (``--source wayback``,
     ``.github/workflows/refresh-crisiswatch.yml``); a local Playwright
     path (``--source live``) is kept for manual runs.
     Used even if stale (>45 days — a warning is logged).
  2. **Gemini grounding calls** (fallback) — "On the Horizon" flags +
     Global Overview arrows.  Only attempted when the JSON file is missing
     or empty.

Called ONCE per HS run (not per-country). Results are cached in-memory
for the run duration and persisted to the ``crisiswatch_entries`` DuckDB
table for cross-run access (triage, SPD).

Usage::

    data = fetch_crisiswatch()
    if data:
        entry = data.get("SOM")
        if entry:
            print(entry["arrow"], entry["summary"])
"""

from __future__ import annotations

import calendar
import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

import requests

log = logging.getLogger(__name__)

_CURRENT_DIR = Path(__file__).parent
_DATA_DIR = _CURRENT_DIR / "data"
_FALLBACK_PATH = _DATA_DIR / "crisiswatch_latest.json"

# ---------------------------------------------------------------------------
# In-memory cache (per HS run)
# ---------------------------------------------------------------------------
_CACHE: Dict[str, Any] | None = None

# ---------------------------------------------------------------------------
# ICG country name -> ISO3 mapping
# ---------------------------------------------------------------------------
# ICG uses its own country naming conventions. This dict maps all known
# CrisisWatch country names to ISO3 codes. Unmatched names are logged
# as warnings so they can be added here.
_ICG_COUNTRY_ISO3: dict[str, str] = {
    "Afghanistan": "AFG",
    "Albania": "ALB",
    "Algeria": "DZA",
    "Angola": "AGO",
    "Armenia": "ARM",
    "Azerbaijan": "AZE",
    "Bahrain": "BHR",
    "Bangladesh": "BGD",
    "Belarus": "BLR",
    "Benin": "BEN",
    "Bolivia": "BOL",
    "Bosnia and Herzegovina": "BIH",
    "Bosnia-Herzegovina": "BIH",
    "Brazil": "BRA",
    "Burkina Faso": "BFA",
    "Burundi": "BDI",
    "Cambodia": "KHM",
    "Cameroon": "CMR",
    "Central African Republic": "CAF",
    "Chad": "TCD",
    "Chile": "CHL",
    "China": "CHN",
    # A bilateral heading whose second party (the United States) is not a
    # Pythia country; the entry is about China's side of it. Explicit, because
    # it used to resolve only through the substring test that is now gone.
    "China-U.S.": "CHN",
    "Colombia": "COL",
    "Comoros": "COM",
    "Congo": "COG",
    "Costa Rica": "CRI",
    "Cote d'Ivoire": "CIV",
    "Côte d\u2019Ivoire": "CIV",
    "Côte d'Ivoire": "CIV",
    "Croatia": "HRV",
    "Cuba": "CUB",
    "Cyprus": "CYP",
    "Democratic Republic of Congo": "COD",
    "Democratic Republic of the Congo": "COD",
    "DRC": "COD",
    "Djibouti": "DJI",
    "Dominican Republic": "DOM",
    "Ecuador": "ECU",
    "Egypt": "EGY",
    "El Salvador": "SLV",
    "Equatorial Guinea": "GNQ",
    "Eritrea": "ERI",
    "Eswatini": "SWZ",
    "Ethiopia": "ETH",
    "Fiji": "FJI",
    "Gabon": "GAB",
    "Gambia": "GMB",
    "Georgia": "GEO",
    "Ghana": "GHA",
    "Guatemala": "GTM",
    "Guinea": "GIN",
    "Guinea Conakry": "GIN",
    "Guinea-Bissau": "GNB",
    "Guyana": "GUY",
    "Haiti": "HTI",
    "Honduras": "HND",
    "India": "IND",
    "Indonesia": "IDN",
    "Iran": "IRN",
    "Iraq": "IRQ",
    "Israel": "ISR",
    "Jamaica": "JAM",
    "Jordan": "JOR",
    "Kazakhstan": "KAZ",
    "Kenya": "KEN",
    # RKS is the code resolver/data/countries.csv and the question list use;
    # XKX (the user-assigned code some libraries carry) matched nothing.
    "Kosovo": "RKS",
    "Kuwait": "KWT",
    "Kyrgyzstan": "KGZ",
    "Laos": "LAO",
    "Lebanon": "LBN",
    "Lesotho": "LSO",
    "Liberia": "LBR",
    "Libya": "LBY",
    "Madagascar": "MDG",
    "Malawi": "MWI",
    "Malaysia": "MYS",
    "Maldives": "MDV",
    "Mali": "MLI",
    "Mauritania": "MRT",
    "Mexico": "MEX",
    "Moldova": "MDA",
    "Mongolia": "MNG",
    "Morocco": "MAR",
    "Mozambique": "MOZ",
    "Myanmar": "MMR",
    "Nagorno-Karabakh": "AZE",
    "Namibia": "NAM",
    "Nepal": "NPL",
    # ICG heads this entry with the administering state in brackets. It was
    # unmatched in 16 of the editions the Sept 2026 backfill walked, so New
    # Caledonia's arrow reached no prompt and no row.
    "New Caledonia": "NCL",
    "New Caledonia (France)": "NCL",
    "Nicaragua": "NIC",
    "Niger": "NER",
    "Nigeria": "NGA",
    "North Korea": "PRK",
    "North Macedonia": "MKD",
    # First seen unmapped in the September 2026 edition, as "Northern Ireland
    # (UK)"; the bracketed qualifier is stripped before lookup.
    "Northern Ireland": "GBR",
    "Oman": "OMN",
    "Pakistan": "PAK",
    "Palestine": "PSE",
    "Palestinian Territories": "PSE",
    "Panama": "PAN",
    "Papua New Guinea": "PNG",
    "Peru": "PER",
    "Philippines": "PHL",
    "Poland": "POL",
    "Qatar": "QAT",
    "Republic of Congo": "COG",
    "Russia": "RUS",
    "Rwanda": "RWA",
    "Saudi Arabia": "SAU",
    "Senegal": "SEN",
    "Serbia": "SRB",
    "Sierra Leone": "SLE",
    "Solomon Islands": "SLB",
    "Somalia": "SOM",
    "Somaliland": "SOM",
    "South Africa": "ZAF",
    # A maritime zone rather than a pair of places; ICG's entry is written
    # around Chinese activity. Kept explicit for the same reason as China-U.S.
    "South China Sea": "CHN",
    "South Korea": "KOR",
    "South Sudan": "SSD",
    "Sri Lanka": "LKA",
    "Sudan": "SDN",
    "Suriname": "SUR",
    "Syria": "SYR",
    "Taiwan": "TWN",
    "Taiwan Strait": "TWN",
    "Tajikistan": "TJK",
    "Tanzania": "TZA",
    "Thailand": "THA",
    "Timor-Leste": "TLS",
    "Togo": "TGO",
    "Trinidad and Tobago": "TTO",
    "Tunisia": "TUN",
    "Turkey": "TUR",
    "Türkiye": "TUR",
    "Turkiye": "TUR",
    "Turkmenistan": "TKM",
    "Uganda": "UGA",
    "Ukraine": "UKR",
    "United Arab Emirates": "ARE",
    "Uzbekistan": "UZB",
    "Venezuela": "VEN",
    "Vietnam": "VNM",
    "Western Sahara": "ESH",
    "Yemen": "YEM",
    "Zambia": "ZMB",
    "Zimbabwe": "ZWE",
}

#: Headings that name MORE THAN ONE country. Each is expanded into one row
#: per member state, stamped ``regional_source`` so a country's own entry
#: still wins the merge (``_merge_country_rows``). The single source of this
#: map: ``scripts/refresh_crisiswatch.py`` imports it as its
#: ``_REGIONAL_ENTRY_MAP``. Until October 2026 "Israel/Palestine" resolved to
#: ISR alone, so PSE's conflict questions ran with no CrisisWatch entry, and
#: "India-Pakistan (Kashmir)" reached India alone.
MULTI_COUNTRY_HEADINGS: dict[str, list[tuple[str, str]]] = {
    "Amazon": [("Brazil", "BRA"), ("Ecuador", "ECU"), ("Colombia", "COL")],
    "Nile Waters": [("Ethiopia", "ETH"), ("Sudan", "SDN"), ("Egypt", "EGY")],
    "Korean Peninsula": [("South Korea", "KOR"), ("North Korea", "PRK")],
    "Israel/Palestine": [("Israel", "ISR"), ("Palestine", "PSE")],
    "Israel-Palestine": [("Israel", "ISR"), ("Palestine", "PSE")],
    "India-Pakistan (Kashmir)": [("India", "IND"), ("Pakistan", "PAK")],
    "Morocco/Western Sahara": [("Morocco", "MAR"), ("Western Sahara", "ESH")],
    # First seen in the September 2026 edition (run 38128096290).
    "China/Japan": [("China", "CHN"), ("Japan", "JPN")],
}

_MULTI_LOOKUP: dict[str, str] = {k.upper(): k for k in MULTI_COUNTRY_HEADINGS}

# Case-insensitive lookup version (built once).
_ICG_LOOKUP: dict[str, str] = {k.upper(): v for k, v in _ICG_COUNTRY_ISO3.items()}

#: Headings seen this process that resolved to nothing, in first-seen order.
#: Read by the scraper's parse accounting and by the run issue register.
_UNMAPPED_HEADINGS: list[str] = []


def multi_country_heading(country_name: str) -> str | None:
    """The canonical spelling of a multi-country heading, or None."""
    if not country_name:
        return None
    return _MULTI_LOOKUP.get(country_name.strip().upper())


def unmapped_headings() -> list[str]:
    """Headings this process could not resolve (a copy)."""
    return list(_UNMAPPED_HEADINGS)


def _resolve_iso3(country_name: str) -> str | None:
    """Resolve an ICG heading to ONE ISO3, by explicit alias only.

    Exact match, then the heading with a bracketed qualifier removed
    ("Russia (Internal)", "New Caledonia (France)"). There is no substring
    fallback: until October 2026 one tested ``key in k or k in key``, which
    can put Niger inside Nigeria, Guinea inside Guinea-Bissau and Mali inside
    Somalia, depending only on dictionary order. A heading that names several
    countries is not resolved here (see ``MULTI_COUNTRY_HEADINGS``). Anything
    else unknown returns None and is logged by name, once per process, so it
    reaches the parse accounting as a named issue rather than a guess.
    """
    if not country_name:
        return None
    key = country_name.strip().upper()
    iso3 = _ICG_LOOKUP.get(key)
    if iso3:
        return iso3
    stripped = re.sub(r"\s*\(.*?\)\s*", "", country_name).strip().upper()
    if stripped and stripped != key:
        iso3 = _ICG_LOOKUP.get(stripped)
        if iso3:
            return iso3
    if key in _MULTI_LOOKUP:
        return None
    name = country_name.strip()
    if name not in _UNMAPPED_HEADINGS:
        _UNMAPPED_HEADINGS.append(name)
        log.warning(
            "CrisisWatch heading %r maps to no country; add it to "
            "_ICG_COUNTRY_ISO3 or MULTI_COUNTRY_HEADINGS.",
            name,
        )
    return None


# ---------------------------------------------------------------------------
# Direct Gemini grounding call (bypasses EvidencePack JSON re-parsing)
# ---------------------------------------------------------------------------

def _default_crisiswatch_candidates() -> list[str]:
    from pythia.llm_profiles import get_role_model, split_model_ref

    return [split_model_ref(get_role_model("crisiswatch"))[1]]


_GEMINI_MODEL_CANDIDATES = _default_crisiswatch_candidates()


def _call_gemini_grounding(prompt: str, *, timeout_sec: int = 30) -> str:
    """Make a direct Gemini grounding call and return the raw text response.

    Unlike ``fetch_via_gemini`` (which parses the response into an
    EvidencePack expecting ``recent_signals``/``structural_context`` keys),
    this returns the raw text blob so CrisisWatch can parse its own
    JSON schema (``conflict_risks``, ``countries``, etc.).
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        log.warning("CrisisWatch: GEMINI_API_KEY / GOOGLE_API_KEY not set")
        return ""

    env_model = os.getenv("PYTHIA_GROUNDING_MODEL_ID", "").strip()
    if env_model:
        model_candidates = [env_model] + [
            m for m in _GEMINI_MODEL_CANDIDATES if m != env_model
        ]
    else:
        model_candidates = list(_GEMINI_MODEL_CANDIDATES)

    gen_cfg = {"temperature": 0.2, "maxOutputTokens": 768}
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": gen_cfg,
    }

    last_errors: List[str] = []

    for model_id in model_candidates:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_id}:generateContent"
        )
        try:
            resp = requests.post(
                url, headers={"x-goog-api-key": api_key}, json=body, timeout=timeout_sec,
            )
            status_code = resp.status_code
            try:
                response_data: Dict[str, Any] = resp.json()
            except Exception:
                response_data = {"error_text": (resp.text or "")[:800]}
        except Exception as exc:
            last_errors.append(f"{model_id}: exception {exc!r}")
            continue

        if status_code != 200:
            msg = ""
            err_obj = response_data.get("error")
            if isinstance(err_obj, dict):
                msg = err_obj.get("message", "")
            if not msg:
                msg = response_data.get("error_text", f"status={status_code}")
            last_errors.append(f"{model_id}: {msg[:200]}")
            continue

        # Extract raw text from response
        raw_text = ""
        for cand in response_data.get("candidates") or []:
            content = cand.get("content") or {}
            for part in content.get("parts") or []:
                t = part.get("text")
                if t:
                    raw_text = str(t).strip()
                    break
            if raw_text:
                break

        if raw_text:
            log.debug(
                "CrisisWatch: Gemini response from %s, length=%d",
                model_id, len(raw_text),
            )
            return raw_text

        last_errors.append(f"{model_id}: empty response text")

    if last_errors:
        log.warning("CrisisWatch: all Gemini models failed: %s", last_errors)
    return ""


# ---------------------------------------------------------------------------
# Gemini grounding fetch
# ---------------------------------------------------------------------------


def _fetch_on_the_horizon(
    year: int, month_name: str
) -> list[dict[str, Any]]:
    """Gemini call #1: fetch ICG "On the Horizon" flags."""
    prompt = f"""\
You are a research assistant. Search for the latest ICG CrisisWatch \
"On the Horizon" section for {month_name} {year}.

"On the Horizon" is a monthly feature by the International Crisis Group \
that highlights ~3 CONFLICT RISKS and ~1 RESOLUTION OPPORTUNITY expected \
to emerge or escalate in the next 3-6 months.

Find the most recent "On the Horizon" and extract:
1. Each country or situation flagged
2. Whether it is flagged as "Conflict Risk" or "Resolution Opportunity"
3. A brief (1-2 sentence) summary of why it was flagged

Return a JSON object with this structure:
{{
  "month": "Month Year",
  "conflict_risks": [
    {{"country": "...", "summary": "..."}}
  ],
  "resolution_opportunities": [
    {{"country": "...", "summary": "..."}}
  ]
}}

If you cannot find any "On the Horizon" content, return: \
{{"month": "unknown", "conflict_risks": [], "resolution_opportunities": []}}
"""

    try:
        raw_text = _call_gemini_grounding(prompt, timeout_sec=30)
        log.info(
            "CrisisWatch On-the-Horizon: raw response length=%d",
            len(raw_text),
        )
        return _parse_horizon_response(raw_text)
    except Exception as exc:
        log.warning("On the Horizon Gemini fetch failed: %s", exc)
        return []


def _fetch_global_overview(
    year: int, month_name: str
) -> list[dict[str, Any]]:
    """Gemini call #2: fetch ICG CrisisWatch Global Overview arrows."""
    prompt = f"""\
You are a research assistant. Search for the latest ICG CrisisWatch \
Global Overview for {month_name} {year} (or the most recent month available).

The ICG CrisisWatch Global Overview categorizes ~70 countries into three \
groups each month:
- DETERIORATED SITUATIONS (arrow down) — conflict/crisis worsened
- IMPROVED SITUATIONS (arrow up) — conflict/crisis improved
- UNCHANGED SITUATIONS — no significant change

For each country mentioned, extract:
1. The country name
2. The arrow direction: "deteriorated", "improved", or "unchanged"
3. A brief (1-2 sentence) summary of the key development

Return a JSON object:
{{
  "month": "Month Year",
  "countries": [
    {{"country": "...", "arrow": "deteriorated|improved|unchanged", "summary": "..."}}
  ]
}}

Include ALL countries you can find, not just deteriorated ones. \
If you cannot find the Global Overview, return: \
{{"month": "unknown", "countries": []}}
"""

    try:
        raw_text = _call_gemini_grounding(prompt, timeout_sec=30)
        log.info(
            "CrisisWatch Global Overview: raw response length=%d",
            len(raw_text),
        )
        return _parse_overview_response(raw_text)
    except Exception as exc:
        log.warning("Global Overview Gemini fetch failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Response parsers
# ---------------------------------------------------------------------------


def _parse_horizon_response(text: str) -> list[dict[str, Any]]:
    """Parse the Gemini response to extract On-the-Horizon flags."""
    results: list[dict[str, Any]] = []
    json_match = re.search(r"\{[\s\S]*\}", text)
    if not json_match:
        return results
    try:
        data = json.loads(json_match.group())
        for entry in data.get("conflict_risks", []):
            country = (entry.get("country") or "").strip()
            if country:
                results.append({
                    "country": country,
                    "alert_type": "conflict_risk",
                    "summary": (entry.get("summary") or "").strip(),
                })
        for entry in data.get("resolution_opportunities", []):
            country = (entry.get("country") or "").strip()
            if country:
                results.append({
                    "country": country,
                    "alert_type": "resolution_opportunity",
                    "summary": (entry.get("summary") or "").strip(),
                })
    except json.JSONDecodeError:
        log.warning("CrisisWatch: failed to parse On-the-Horizon JSON")
    return results


def _parse_overview_response(text: str) -> list[dict[str, Any]]:
    """Parse the Gemini response to extract Global Overview arrows."""
    results: list[dict[str, Any]] = []
    json_match = re.search(r"\{[\s\S]*\}", text)
    if not json_match:
        return results
    try:
        data = json.loads(json_match.group())
        for entry in data.get("countries", []):
            country = (entry.get("country") or "").strip()
            arrow = (entry.get("arrow") or "").strip().lower()
            if country and arrow in ("deteriorated", "improved", "unchanged"):
                results.append({
                    "country": country,
                    "arrow": arrow,
                    "summary": (entry.get("summary") or "").strip(),
                })
    except json.JSONDecodeError:
        log.warning("CrisisWatch: failed to parse Global Overview JSON")
    return results


# ---------------------------------------------------------------------------
# JSON file loader (primary source)
# ---------------------------------------------------------------------------

_STALENESS_DAYS = 45


# Arrow and alert strength, for merging several scraped rows onto one ISO3.
# Higher wins.  A neutral row must never erase a signal, in either direction:
# a regional "unchanged" row arriving after a country's own "deteriorated" one
# used to overwrite it, which is how Ethiopia's August 2026 deterioration was
# dropped from every ACE prompt.
_ARROW_STRENGTH: Dict[str, int] = {
    "deteriorated": 3,
    "improved": 2,
    "unchanged": 1,
    "": 0,
}

_ALERT_STRENGTH: Dict[str, int] = {
    "conflict_risk": 2,
    "resolution_opportunity": 1,
    "": 0,
}

# Ceiling on a merged summary.  Each scraped summary is already capped at ~500
# chars by the scraper; a country carrying three rows (CHN: China-U.S.,
# China/Japan, South China Sea) would otherwise put 1,500 chars into a prompt.
_MERGED_SUMMARY_MAX_CHARS = 900


def _merge_country_rows(
    iso3: str, rows: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Merge every scraped row that resolves to *iso3* into one entry.

    CrisisWatch publishes some headings that are not a single country: regional
    entries expanded by the scraper's ``_REGIONAL_ENTRY_MAP`` (Nile Waters ->
    ETH/SDN/EGY), bilateral headings that resolve by name (China-U.S. -> CHN,
    India-Pakistan (Kashmir) -> IND) and territories (Somaliland -> SOM).  All
    of them are genuine information about the country, so none is discarded.

    The merge:

    * ``arrow`` and ``alert_type`` take the STRONGEST value across the rows,
      so a neutral row can never erase a signal.
    * identity fields (``country``) come from the country's OWN entry when one
      is present — a row the scraper did not stamp with ``regional_source`` —
      and otherwise from the first row in document order.
    * ``summary`` leads with the primary row's text and appends the others,
      each labelled with the heading it came from, bounded by
      ``_MERGED_SUMMARY_MAX_CHARS``.

    A single-row country (the overwhelming majority) round-trips unchanged
    apart from the dropped ``regional_source`` marker.
    """

    def _is_own(row: Dict[str, Any]) -> bool:
        # Absent marker means an older JSON file or a DB row written before
        # the scraper stamped provenance: fall back to document order, which
        # puts a country's own entry ahead of the regional one.
        return not (row.get("regional_source") or "").strip()

    primary = next((r for r in rows if _is_own(r)), rows[0])

    arrow = max(
        (r.get("arrow") or "" for r in rows),
        key=lambda a: _ARROW_STRENGTH.get(a, 0),
    )
    alert_type = max(
        (r.get("alert_type") or "" for r in rows),
        key=lambda a: _ALERT_STRENGTH.get(a, 0),
    )

    summary = (primary.get("summary") or "").strip()
    seen = {summary} if summary else set()
    for row in rows:
        if row is primary:
            continue
        text = (row.get("summary") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        label = (row.get("regional_source") or row.get("country") or "").strip()
        # On a legacy row with no provenance marker the fallback label is the
        # country's own name, which says nothing; drop it in that case.
        if label == (primary.get("country") or "").strip():
            label = ""
        addition = f" | {label}: {text}" if label else f" | {text}"
        if len(summary) + len(addition) > _MERGED_SUMMARY_MAX_CHARS:
            summary += " | ..."
            break
        summary += addition

    # A country with no entry of its own is named by the heading it came
    # from ("Israel/Palestine"), so the prompt says which entry it is reading.
    country = primary.get("country", "")
    if not _is_own(primary):
        country = (primary.get("regional_source") or country).strip()

    return {
        "country": country,
        "iso3": iso3,
        "arrow": arrow,
        "alert_type": alert_type,
        "summary": summary,
    }


#: Per-entry reason codes for the gap between "entries parsed" and "rows
#: stored". The September 2026 run parsed 85 and stored 78 with no line
#: saying where the seven went; every parsed entry now carries one of these.
REASON_STORED = "stored"
REASON_UNRESOLVED_ISO3 = "unresolved_iso3"
REASON_MERGED_PREFIX = "merged_into_"
REASON_NO_EDITION_MONTH = "no_edition_month"

#: The accounting of the most recent ``_load_from_json`` call, read by
#: ``bulk_store_crisiswatch`` so the store's own line can say how many were
#: parsed, how many loaded, and why the difference.
_LAST_LOAD_ACCOUNTING: Dict[str, Any] = {}


def _new_accounting(parsed: int, month: str) -> Dict[str, Any]:
    return {
        "edition": month,
        "parsed": parsed,
        "loaded": 0,
        "reasons": {},
        "not_stored": [],
    }


def _account(
    accounting: Dict[str, Any], entry: Dict[str, Any], reason: str, *, iso3: str = ""
) -> None:
    reasons = accounting["reasons"]
    reasons[reason] = reasons.get(reason, 0) + 1
    if reason != REASON_STORED:
        accounting["not_stored"].append({
            "country": (entry.get("country") or "").strip(),
            "iso3": iso3 or (entry.get("iso3") or "").strip().upper(),
            "regional_source": (entry.get("regional_source") or "").strip(),
            "reason": reason,
        })


def _log_accounting(accounting: Dict[str, Any]) -> None:
    """One line per entry that did not become its own row, and the totals."""

    for item in accounting.get("not_stored", []):
        log.info(
            "CrisisWatch entry accounting: %r (%s) -> %s",
            item["country"], item.get("iso3") or "no iso3", item["reason"],
        )
    reasons = ", ".join(
        f"{k}={v}" for k, v in sorted(accounting.get("reasons", {}).items())
    )
    log.info(
        "CrisisWatch: %d entries parsed, %d loaded as ISO3 rows (%s)",
        accounting.get("parsed", 0), accounting.get("loaded", 0), reasons,
    )


def load_accounting() -> Dict[str, Any]:
    """The most recent JSON load's per-entry accounting (a copy)."""

    return dict(_LAST_LOAD_ACCOUNTING)


def entry_content_hash(entry: Dict[str, Any]) -> str:
    """sha256 over the fields a stored row carries — what "changed" means."""

    payload = "\x1f".join(
        str(entry.get(key) or "").strip()
        for key in ("arrow", "alert_type", "summary", "country")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def expand_multi_country_entries(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expand any multi-country heading into one entry per member state.

    The scraper already does this for files it writes now. A file written
    before October 2026 carries "Israel/Palestine" with ``iso3: ISR`` stamped
    on it, and re-reading it must give Palestine its entry too. An entry the
    scraper already expanded carries ``regional_source`` and passes through.
    """
    out: List[Dict[str, Any]] = []
    for entry in entries:
        heading = None
        if not (entry.get("regional_source") or "").strip():
            heading = multi_country_heading(str(entry.get("country") or ""))
        if heading is None:
            out.append(entry)
            continue
        for sub_country, sub_iso3 in MULTI_COUNTRY_HEADINGS[heading]:
            out.append({
                **entry,
                "country": sub_country,
                "iso3": sub_iso3,
                "regional_source": heading,
                "iso3_reason": "regional_expansion",
            })
    return out


def _load_from_json(path: Path | None = None) -> Dict[str, Any] | None:
    """Load CrisisWatch data from a scraped JSON file (primary source).

    Reads ``horizon_scanner/data/crisiswatch_latest.json`` by default, or
    *path* — which is how a backfilled edition recovered by
    ``scripts/refresh_crisiswatch.py --backfill-editions`` reaches the
    table without disturbing the latest-edition file.  If the file's
    ``fetched_at`` timestamp is older than ``_STALENESS_DAYS``, a warning is
    logged but the data is still returned (stale data is better than none).

    Returns an ISO3-keyed dict matching the schema consumed by
    ``get_horizon_countries()`` and ``format_crisiswatch_for_prompt()``, or
    ``None`` if the file is missing / unparseable / empty.
    """
    source_path = Path(path) if path is not None else _FALLBACK_PATH
    if not source_path.exists():
        log.debug("CrisisWatch JSON file not found at %s", source_path)
        return None
    try:
        data = json.loads(source_path.read_text(encoding="utf-8"))
        entries = data.get("entries", [])
        if not entries:
            log.debug("CrisisWatch JSON file has no entries.")
            return None

        # --- staleness check on fetched_at ---
        fetched_at_str = data.get("fetched_at", "")
        if fetched_at_str:
            try:
                fetched_at = datetime.fromisoformat(fetched_at_str)
                age_days = (datetime.now(timezone.utc) - fetched_at).days
                if age_days > _STALENESS_DAYS:
                    log.warning(
                        "CrisisWatch JSON is %d days old (fetched %s) — "
                        "exceeds %d-day staleness threshold.  Using anyway.",
                        age_days, fetched_at_str, _STALENESS_DAYS,
                    )
            except (ValueError, TypeError):
                log.debug("CrisisWatch JSON: could not parse fetched_at=%r",
                          fetched_at_str)

        # --- build ISO3-keyed result dict ---
        # Several scraped rows can land on one ISO3: a regional entry expanded
        # by _REGIONAL_ENTRY_MAP (Nile Waters -> ETH/SDN/EGY), a bilateral
        # heading that resolves by name (China-U.S. -> CHN), or a territory
        # (Somaliland -> SOM).  They are merged, never overwritten.
        entries = expand_multi_country_entries(entries)
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        accounting = _new_accounting(len(entries), data.get("month", ""))
        for entry in entries:
            iso3 = (entry.get("iso3") or "").strip().upper()
            if not iso3:
                country = entry.get("country", "")
                iso3 = _resolve_iso3(country) or ""
            if iso3:
                grouped.setdefault(iso3, []).append(entry)
            else:
                _account(accounting, entry, REASON_UNRESOLVED_ISO3)

        result: Dict[str, Any] = {}
        for iso3, rows in grouped.items():
            merged = _merge_country_rows(iso3, rows)
            merged["month"] = data.get("month", "")
            merged["year"] = data.get("year", 0)
            result[iso3] = merged
            _account(accounting, rows[0], REASON_STORED, iso3=iso3)
            for extra in rows[1:]:
                _account(accounting, extra, f"{REASON_MERGED_PREFIX}{iso3}", iso3=iso3)

        n_collisions = sum(1 for rows in grouped.values() if len(rows) > 1)
        if n_collisions:
            log.info(
                "CrisisWatch: merged %d ISO3 code(s) carrying more than one "
                "scraped row (regional, bilateral or territory entries).",
                n_collisions,
            )
        accounting["loaded"] = len(result)
        _log_accounting(accounting)
        global _LAST_LOAD_ACCOUNTING
        _LAST_LOAD_ACCOUNTING = accounting

        if not result:
            return None

        # --- summary log ---
        n_deteriorated = sum(
            1 for e in result.values() if e.get("arrow") == "deteriorated"
        )
        n_improved = sum(
            1 for e in result.values() if e.get("arrow") == "improved"
        )
        n_conflict_risk = sum(
            1 for e in result.values()
            if e.get("alert_type") == "conflict_risk"
        )
        n_resolution = sum(
            1 for e in result.values()
            if e.get("alert_type") == "resolution_opportunity"
        )
        log.info(
            "CrisisWatch: loaded %d entries from JSON (month=%s), "
            "deteriorated=%d, improved=%d, conflict_risk=%d, "
            "resolution_opportunity=%d",
            len(result), data.get("month", "unknown"),
            n_deteriorated, n_improved, n_conflict_risk, n_resolution,
        )
        return result
    except Exception as exc:
        log.warning("CrisisWatch JSON load failed: %s", exc)
        return None


# Keep legacy alias for any external callers.
_load_fallback_json = _load_from_json


# ---------------------------------------------------------------------------
# DuckDB persistence
# ---------------------------------------------------------------------------


def store_crisiswatch_entries(entries: Dict[str, Any]) -> Dict[str, Any]:
    """Write CrisisWatch entries to ``crisiswatch_entries``, change-aware.

    This is the ONE writer of the table, and it is the guard: a row is
    inserted when its key is new, rewritten (and ``fetched_at`` moved) only
    when its content hash differs from the stored one, and left untouched
    otherwise. Until Sept 2026 it was ``INSERT OR REPLACE`` for every entry
    on every run — so the refresh script's "not newer than existing —
    skipping write" guard was honoured for the JSON file while 78 rows
    landed in the table with a fresh ``fetched_at`` regardless, and the
    table could not say whether an edition had been revised.

    Returns the accounting: ``inserted``, ``updated``, ``unchanged``,
    ``skipped_no_month``, ``rows_for_edition`` and ``error`` (empty when
    the store succeeded). Never raises.
    """

    counts: Dict[str, Any] = {
        "inserted": 0, "updated": 0, "unchanged": 0, "skipped_no_month": 0,
        "rows_for_edition": 0, "error": "",
    }
    if not entries:
        return counts
    try:
        from pythia.db.schema import connect, ensure_schema
    except ImportError:
        log.debug("Pythia DB helpers unavailable — skipping CrisisWatch store.")
        counts["error"] = "pythia.db.schema unavailable"
        return counts

    try:
        con = connect(read_only=False)
    except Exception as exc:
        log.warning("Could not connect to DuckDB for CrisisWatch store: %s", exc)
        counts["error"] = f"connect failed: {exc}"
        return counts

    now = datetime.now(timezone.utc).isoformat()
    editions: set = set()
    try:
        ensure_schema(con)
        for iso3, entry in entries.items():
            month_str = entry.get("month", "")
            year = entry.get("year", 0)
            # Parse month number from month name string like "March 2026"
            month_num = _month_num_from_str(month_str)
            if not month_num or not year:
                counts["skipped_no_month"] += 1
                log.warning(
                    "CrisisWatch entry accounting: %s -> %s (month=%r year=%r)",
                    iso3, REASON_NO_EDITION_MONTH, month_str, year,
                )
                continue
            key = [iso3.upper(), int(year), int(month_num)]
            editions.add((int(year), int(month_num)))
            new_hash = entry_content_hash(entry)
            existing = con.execute(
                "SELECT content_hash FROM crisiswatch_entries "
                "WHERE iso3 = ? AND year = ? AND month = ?",
                key,
            ).fetchone()
            if existing is not None and existing[0] == new_hash:
                counts["unchanged"] += 1
                continue
            values = [
                entry.get("arrow", ""),
                entry.get("alert_type", ""),
                entry.get("summary", ""),
                entry.get("country", ""),
                now,
                new_hash,
            ]
            if existing is not None:
                con.execute(
                    """
                    UPDATE crisiswatch_entries
                    SET arrow = ?, alert_type = ?, summary = ?, country_name = ?,
                        fetched_at = ?, content_hash = ?
                    WHERE iso3 = ? AND year = ? AND month = ?
                    """,
                    values + key,
                )
                counts["updated"] += 1
            else:
                con.execute(
                    """
                    INSERT INTO crisiswatch_entries
                        (iso3, year, month, arrow, alert_type, summary,
                         country_name, fetched_at, content_hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    key + values,
                )
                counts["inserted"] += 1
        counts.update(repair_stored_headings(con))
        for year, month_num in editions:
            counts["rows_for_edition"] += int(
                con.execute(
                    "SELECT COUNT(*) FROM crisiswatch_entries WHERE year = ? AND month = ?",
                    [year, month_num],
                ).fetchone()[0]
            )
        log.info(
            "CrisisWatch: DuckDB store — %d inserted, %d updated (content changed), "
            "%d unchanged (row and fetched_at left alone), %d skipped (no edition "
            "month); %d rows now held for this edition",
            counts["inserted"], counts["updated"], counts["unchanged"],
            counts["skipped_no_month"], counts["rows_for_edition"],
        )
    except Exception as exc:
        log.warning("CrisisWatch DuckDB store failed: %s", exc)
        counts["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            con.close()
        except Exception:
            pass
    return counts


#: Stored codes that were wrong and what they should have been. Kosovo was
#: stored as XKX; every other table and the question list use RKS.
_RENAMED_ISO3 = {"XKX": "RKS"}


def repair_stored_headings(con: Any) -> Dict[str, int]:
    """Give every stored multi-country heading a row for each member state.

    Rows written before October 2026 hold "Israel/Palestine" under ISR only,
    so PSE had no entry in any edition. For each stored row whose
    ``country_name`` is a multi-country heading, a copy is inserted for every
    member state that has no row for that edition; a member's own row is never
    touched. Codes in ``_RENAMED_ISO3`` move to their correct code where the
    correct code holds no row. Idempotent: a second run inserts nothing.
    """

    out = {"heading_rows_added": 0, "iso3_renamed": 0}
    rows = con.execute(
        "SELECT iso3, year, month, arrow, alert_type, summary, country_name, "
        "fetched_at, content_hash FROM crisiswatch_entries"
    ).fetchall()
    held = {(r[0], int(r[1]), int(r[2])) for r in rows}
    for iso3, year, month, arrow, alert, summary, name, fetched, chash in rows:
        heading = multi_country_heading(str(name or ""))
        if heading is None:
            continue
        for _sub_country, sub_iso3 in MULTI_COUNTRY_HEADINGS[heading]:
            k = (sub_iso3, int(year), int(month))
            if k in held:
                continue
            con.execute(
                """
                INSERT INTO crisiswatch_entries
                    (iso3, year, month, arrow, alert_type, summary,
                     country_name, fetched_at, content_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [sub_iso3, int(year), int(month), arrow, alert, summary,
                 heading, fetched, chash],
            )
            held.add(k)
            out["heading_rows_added"] += 1
    for wrong, right in _RENAMED_ISO3.items():
        for (iso3, year, month) in sorted(k for k in held if k[0] == wrong):
            if (right, year, month) in held:
                con.execute(
                    "DELETE FROM crisiswatch_entries WHERE iso3 = ? AND year = ? AND month = ?",
                    [wrong, year, month],
                )
            else:
                con.execute(
                    "UPDATE crisiswatch_entries SET iso3 = ? "
                    "WHERE iso3 = ? AND year = ? AND month = ?",
                    [right, wrong, year, month],
                )
            out["iso3_renamed"] += 1
    if out["heading_rows_added"] or out["iso3_renamed"]:
        log.info(
            "CrisisWatch: repaired stored headings — %d member row(s) added for "
            "multi-country headings, %d row(s) moved to a corrected ISO3",
            out["heading_rows_added"], out["iso3_renamed"],
        )
    return out


def bulk_store_crisiswatch(path: Path | str | None = None) -> int:
    """Load CrisisWatch from a JSON file and persist to DuckDB.

    Convenience function for the backfill workflow::

        python -c "from horizon_scanner.crisiswatch import bulk_store_crisiswatch; bulk_store_crisiswatch()"

    Returns the number of entries stored (0 on failure).
    """
    try:
        data = _load_from_json(Path(path) if path is not None else None)
        if not data:
            log.warning(
                "bulk_store_crisiswatch: no data loaded from %s.",
                path or _FALLBACK_PATH,
            )
            return 0
        counts = store_crisiswatch_entries(data)
        accounting = load_accounting()
        record = {
            "edition": accounting.get("edition"),
            "parsed": accounting.get("parsed"),
            "loaded": accounting.get("loaded"),
            "load_reasons": accounting.get("reasons", {}),
            "not_stored": accounting.get("not_stored", []),
            **counts,
        }
        _record_store_accounting(record)
        log.info(
            "bulk_store_crisiswatch: %s parsed -> %s loaded -> %d inserted, %d updated, "
            "%d unchanged, %d skipped; %d rows held for the edition%s",
            record["parsed"], record["loaded"], counts["inserted"], counts["updated"],
            counts["unchanged"], counts["skipped_no_month"], counts["rows_for_edition"],
            f" (store error: {counts['error']})" if counts["error"] else "",
        )
        if counts["error"]:
            return 0
        return int(counts["rows_for_edition"])
    except Exception as exc:
        log.warning("bulk_store_crisiswatch failed: %s", exc)
        return 0


#: Where ``scripts/refresh_crisiswatch.py --backfill-editions`` leaves a
#: recovered edition. Kept beside the reader so the two halves of the
#: backfill cannot drift apart.
BACKFILL_DIR = _DATA_DIR / "crisiswatch_editions"
#: Past editions read from CrisisWatch's own database on the owner's machine
#: (``scripts/refresh_crisiswatch.py --history``, prompt 8 Part F). Tracked, so
#: they reach CI through a commit; every store of backfilled editions reads it.
HISTORY_DIR = _DATA_DIR / "crisiswatch_history"


def missing_editions(months_back: int = 12, today: Any | None = None) -> List[str]:
    """Return ``YYYY-MM`` months in the window that ``crisiswatch_entries`` has no row for.

    The window ends at the PREVIOUS complete month: ICG publishes an
    edition in the first days of the month after the one it describes, so
    the current month is legitimately absent and naming it would send the
    backfill after something that does not exist yet.

    Returns ``[]`` when the table cannot be read — a backfill that cannot
    tell what is missing must ask for nothing, not for everything.

    An edition registered as unrecoverable in ``crisiswatch_known_gaps`` is
    not asked for while its entry is in force: on 11 October 2026 the
    backfill spent 40 downloads and 18 minutes of the Resolver Update on
    2026-05, which that register already said the archive does not hold.
    """

    try:
        from pythia.db.schema import connect
    except ImportError:
        log.debug("Pythia DB helpers unavailable — cannot list missing editions.")
        return []

    today = today or datetime.now(timezone.utc).date()
    # Walk back from the previous complete month.
    year, month = today.year, today.month
    months: List[tuple] = []
    for _ in range(max(0, int(months_back))):
        month -= 1
        if month == 0:
            year, month = year - 1, 12
        months.append((year, month))
    if not months:
        return []

    try:
        con = connect(read_only=False)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not connect to DuckDB to list missing editions: %s", exc)
        return []
    try:
        rows = con.execute(
            "SELECT DISTINCT year, month FROM crisiswatch_entries"
        ).fetchall()
    except Exception as exc:  # noqa: BLE001 - a missing table is not a fault here
        log.info("crisiswatch_entries not readable (%s) — no backfill list.", exc)
        return []
    finally:
        # Same lifecycle as store_crisiswatch_entries: this module opens and
        # closes its own handle.
        try:
            con.close()
        except Exception:  # noqa: BLE001
            pass

    present = {(int(r[0]), int(r[1])) for r in rows if r[0] and r[1]}
    missing = [f"{y:04d}-{m:02d}" for (y, m) in sorted(months) if (y, m) not in present]
    log.info(
        "CrisisWatch editions in the last %d months: %d present, %d missing%s",
        len(months), len(months) - len(missing), len(missing),
        (" (" + ", ".join(missing) + ")") if missing else "",
    )
    gaps = _archive_gaps(today)
    if gaps:
        resting = [ym for ym in missing if ym in gaps]
        if resting:
            log.info(
                "CrisisWatch editions not asked for this run — %d earlier runs "
                "each walked the archive for them and found nothing, so they "
                "are treated as archive gaps until %d days pass: %s",
                BACKFILL_GIVE_UP_AFTER_RUNS, BACKFILL_RETRY_AFTER_DAYS,
                ", ".join(resting),
            )
        missing = [ym for ym in missing if ym not in gaps]
    try:
        from horizon_scanner.crisiswatch_known_gaps import split_missing

        missing, registered = split_missing(missing, today)
    except Exception:  # noqa: BLE001 - the register is advisory here
        registered = []
    if registered:
        log.info(
            "CrisisWatch editions not asked for: registered as unrecoverable in "
            "crisiswatch_known_gaps.py: %s", ", ".join(registered),
        )
    return missing


#: How many runs may walk the archive for one edition and find nothing
#: before it is treated as a gap the archive does not hold. Run 36401252026
#: was the fourth in a row to spend 35 downloads on 2026-05 for nothing.
BACKFILL_GIVE_UP_AFTER_RUNS = 3

#: A gap is asked about again after this long, because archive.org does
#: occasionally surface an old capture late.
BACKFILL_RETRY_AFTER_DAYS = 90

_ATTEMPTS_TABLE = "crisiswatch_backfill_attempts"


def _ensure_attempts_table(con: Any) -> None:
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {_ATTEMPTS_TABLE} (
            edition TEXT PRIMARY KEY,
            attempts INTEGER NOT NULL,
            last_attempt DATE NOT NULL,
            walked INTEGER DEFAULT 0
        )
        """
    )
    # ``walked`` (Dec 2026) counts runs that WALKED the edition's captures to
    # the end and found nothing. ``attempts`` counted every run that merely
    # listed the edition, so the 4 December 2026 deep run, refused after 11
    # downloads, gave 43 editions it never reached an attempt each; three such
    # runs would have shelved all of them for 90 days. Shelving reads
    # ``walked``; rows from before the column start at 0.
    con.execute(f"ALTER TABLE {_ATTEMPTS_TABLE} ADD COLUMN IF NOT EXISTS walked INTEGER DEFAULT 0")


def _archive_gaps(today: Any) -> set:
    """Editions the backfill has given up on for now. Never raises."""

    try:
        from pythia.db.schema import connect

        con = connect(read_only=False)
    except Exception:  # noqa: BLE001 - no table, no gaps: ask as before
        return set()
    try:
        rows = con.execute(
            f"SELECT edition, COALESCE(walked, 0), last_attempt FROM {_ATTEMPTS_TABLE}"
        ).fetchall()
    except Exception:  # noqa: BLE001 - the table (or the column) appears on the first walk
        return set()
    finally:
        try:
            con.close()
        except Exception:  # noqa: BLE001
            pass
    gaps = set()
    for edition, attempts, last_attempt in rows:
        if int(attempts or 0) < BACKFILL_GIVE_UP_AFTER_RUNS or last_attempt is None:
            continue
        if (today - last_attempt).days < BACKFILL_RETRY_AFTER_DAYS:
            gaps.add(str(edition))
    return gaps


def record_backfill_attempts(wanted: Iterable[str], today: Any | None = None) -> Dict[str, int]:
    """Count one more fruitless walk for each edition still absent.

    Pass the editions the backfill actually WALKED (its report's ``tried``)
    plus any it recovered; an edition a stopped walk never reached must not be
    passed, or it is shelved for a walk that did not happen. An edition the
    table now holds is forgotten; one it still lacks gains a walk. Never
    raises; returns ``{"recovered": n, "still_missing": n}``.
    """

    editions = [str(e).strip() for e in wanted if str(e).strip()]
    outcome = {"recovered": 0, "still_missing": 0}
    if not editions:
        return outcome
    today = today or datetime.now(timezone.utc).date()
    try:
        from pythia.db.schema import connect

        con = connect(read_only=False)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not record CrisisWatch backfill attempts: %s", exc)
        return outcome
    try:
        _ensure_attempts_table(con)
        present = {
            f"{int(y):04d}-{int(m):02d}"
            for y, m in con.execute(
                "SELECT DISTINCT year, month FROM crisiswatch_entries"
            ).fetchall()
            if y and m
        }
        for edition in editions:
            if edition in present:
                con.execute(
                    f"DELETE FROM {_ATTEMPTS_TABLE} WHERE edition = ?", [edition]
                )
                outcome["recovered"] += 1
                continue
            con.execute(
                f"""
                INSERT INTO {_ATTEMPTS_TABLE} (edition, attempts, last_attempt, walked)
                VALUES (?, 1, ?, 1)
                ON CONFLICT (edition) DO UPDATE
                SET attempts = {_ATTEMPTS_TABLE}.attempts + 1,
                    walked = COALESCE({_ATTEMPTS_TABLE}.walked, 0) + 1,
                    last_attempt = excluded.last_attempt
                """,
                [edition, today],
            )
            outcome["still_missing"] += 1
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not record CrisisWatch backfill attempts: %s", exc)
    finally:
        try:
            con.close()
        except Exception:  # noqa: BLE001
            pass
    return outcome


def backfill_order(editions: Iterable[str]) -> List[str]:
    """The order a backfill should walk ``editions`` in, so each dispatch
    starts where the last one stopped: editions no run has walked first, then
    the least-walked, newest first within each. Never raises; with no
    attempts table it is simply newest first.
    """

    eds = [str(e).strip() for e in editions if str(e).strip()]
    walked: Dict[str, int] = {}
    try:
        from pythia.db.schema import connect

        con = connect(read_only=False)
        try:
            rows = con.execute(
                f"SELECT edition, COALESCE(walked, 0) FROM {_ATTEMPTS_TABLE}"
            ).fetchall()
            walked = {str(e): int(w or 0) for e, w in rows}
        except Exception:  # noqa: BLE001 - no table or column yet: nothing walked
            walked = {}
        finally:
            try:
                con.close()
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        walked = {}
    return sorted(dict.fromkeys(eds), key=lambda e: (walked.get(e, 0), _neg_ym(e)))


def _neg_ym(edition: str) -> int:
    try:
        y, m = edition.split("-")
        return -(int(y) * 12 + int(m))
    except ValueError:
        return 0


def backfill_state(months_back: int, report: Dict[str, Any] | None = None,
                   today: Any | None = None) -> Dict[str, Any]:
    """What the history backfill still owes, for the weekly gate to read.

    ``missing`` is ``missing_editions(months_back)`` after this run's store:
    editions still askable (resting archive gaps and registered gaps are left
    out, so an empty list means there is nothing left to ask for). Never
    raises.
    """

    report = report or {}
    today = today or datetime.now(timezone.utc).date()
    try:
        missing = missing_editions(months_back, today=today)
    except Exception:  # noqa: BLE001
        missing = None
    held = None
    try:
        from pythia.db.schema import connect

        con = connect(read_only=False)
        try:
            months = []
            y, m = today.year, today.month
            for _ in range(max(0, int(months_back))):
                m -= 1
                if m == 0:
                    y, m = y - 1, 12
                months.append(y * 100 + m)
            rows = con.execute(
                "SELECT DISTINCT year * 100 + month FROM crisiswatch_entries"
            ).fetchall()
            held = len({int(r[0]) for r in rows if r[0]} & set(months))
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        held = None
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_months": int(months_back),
        "editions_held_in_window": held,
        "missing": missing,
        "complete": missing == [],
        "recovered_this_run": list(report.get("recovered") or []),
        "walked_this_run": list(report.get("tried") or []),
        "not_reached_this_run": list(report.get("not_reached") or []),
        "refused": dict(report.get("refused") or {}),
        "stopped_early": str(report.get("stopped_early") or ""),
    }


def _editions_held() -> set:
    """{(year, month)} the table holds. Empty when it cannot be read."""
    try:
        from pythia.db.schema import connect

        con = connect(read_only=False)
        try:
            return {(int(y), int(m)) for y, m in con.execute(
                "SELECT DISTINCT year, month FROM crisiswatch_entries").fetchall()}
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return set()


def store_backfilled_editions(directory: Path | str | None = None) -> Dict[str, Any]:
    """Store every recovered edition JSON in *directory* into the table.

    One file per edition, each stored through the same change-aware writer
    the monthly refresh uses, so a re-run is a no-op. Never raises; returns
    ``{"files": n, "rows": n, "per_file": {...}}``.
    """

    targets = [Path(directory)] if directory is not None else [HISTORY_DIR, BACKFILL_DIR]
    outcome: Dict[str, Any] = {"files": 0, "rows": 0, "per_file": {}}
    paths = []
    for target in targets:
        if target.exists():
            paths.extend(sorted(target.glob("crisiswatch_*.json")))
        else:
            log.info("No backfilled CrisisWatch editions at %s", target)
    # The Wayback recovery (BACKFILL_DIR) is stored after the database history,
    # so where both hold an edition the Wayback copy, a page as published,
    # has the last word.
    held = _editions_held() if any(p.parent == HISTORY_DIR for p in paths) else set()
    for path in paths:
        # A database-history file never replaces an edition the table already
        # holds from a page as published (live or Wayback): it only fills holes.
        m = re.match(r"crisiswatch_(\d{4})-(\d{2})\.json$", path.name)
        if path.parent == HISTORY_DIR and m and (int(m.group(1)), int(m.group(2))) in held:
            outcome["per_file"][path.name] = "already held"
            continue
        outcome["files"] += 1
        try:
            rows = bulk_store_crisiswatch(path)
        except Exception as exc:  # noqa: BLE001 - one bad file is not the set
            log.warning("Could not store backfilled edition %s: %s", path, exc)
            outcome["per_file"][path.name] = f"error: {exc}"
            continue
        outcome["per_file"][path.name] = rows
        outcome["rows"] += int(rows or 0)
    log.info(
        "Stored %d backfilled CrisisWatch edition(s), %d rows held in total",
        outcome["files"], outcome["rows"],
    )
    return outcome


def _record_store_accounting(record: Dict[str, Any]) -> None:
    """Append the store's accounting to the run-log stream the bundle reads.

    Off unless ``PYTHIA_RUN_LOG_DIR`` is set (the resolver diagnostics
    contract); never raises.
    """

    try:
        from resolver.diagnostics import run_log

        run_log.record(STORE_ACCOUNTING_STREAM, record)
    except Exception:  # noqa: BLE001 - diagnostics never break a store
        pass


#: Run-log stream carrying one record per ``bulk_store_crisiswatch`` call.
STORE_ACCOUNTING_STREAM = "crisiswatch_store"


def load_crisiswatch_for_country(iso3: str) -> Dict[str, Any] | None:
    """Load the most recent CrisisWatch entry for a country from DuckDB."""
    try:
        from pythia.db.schema import connect
    except ImportError:
        return None

    try:
        con = connect(read_only=True)
    except Exception:
        return None

    try:
        row = con.execute(
            """
            SELECT iso3, month, year, arrow, alert_type, summary,
                   country_name, fetched_at
            FROM crisiswatch_entries
            WHERE iso3 = ?
            ORDER BY year DESC, month DESC
            LIMIT 1
            """,
            [iso3.upper()],
        ).fetchone()
        if not row:
            return None
        month_num = row[1]
        year = row[2]
        month_name = calendar.month_name[month_num] if 1 <= month_num <= 12 else ""
        return {
            "country": row[6] or "",
            "iso3": row[0],
            "arrow": row[3] or "",
            "alert_type": row[4] or "",
            "summary": row[5] or "",
            "month": f"{month_name} {year}" if month_name else "",
            "year": year,
        }
    except Exception as exc:
        log.debug("CrisisWatch DB load failed for %s: %s", iso3, exc)
        return None
    finally:
        try:
            con.close()
        except Exception:
            pass


def load_crisiswatch_from_db() -> Dict[str, Any] | None:
    """Load ALL CrisisWatch entries from DuckDB, keyed by ISO3.

    Returns the same dict format as :func:`_load_from_json` — one entry per
    ISO3, keeping only the most recent (year, month) row per country.  Returns
    ``None`` on DB errors or when the table is empty.
    """
    try:
        from pythia.db.schema import connect
    except ImportError:
        return None

    try:
        con = connect(read_only=True)
    except Exception:
        return None

    try:
        rows = con.execute(
            """
            SELECT iso3, month, year, arrow, alert_type, summary,
                   country_name, fetched_at
            FROM crisiswatch_entries
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY iso3 ORDER BY year DESC, month DESC
            ) = 1
            """
        ).fetchall()
        if not rows:
            return None

        result: Dict[str, Any] = {}
        for row in rows:
            iso3 = row[0]
            month_num = row[1]
            year = row[2]
            month_name = (
                calendar.month_name[month_num] if 1 <= month_num <= 12 else ""
            )
            result[iso3] = {
                "country": row[6] or "",
                "iso3": iso3,
                "arrow": row[3] or "",
                "alert_type": row[4] or "",
                "summary": row[5] or "",
                "month": f"{month_name} {year}" if month_name else "",
                "year": year,
            }

        if result:
            editions = sorted({(e.get("year"), _month_num_from_str(e.get("month") or ""))
                               for e in result.values()})
            log.info(
                "CrisisWatch: loaded %d entries from DuckDB (editions: %s).",
                len(result),
                ", ".join(f"{y}-{m:02d}" for y, m in editions if y and m) or "unknown",
            )
            stale = sum(
                1 for e in result.values()
                if (crisiswatch_edition_age_months(e) or 0) >= _STALE_EDITION_MONTHS
            )
            if stale:
                log.warning(
                    "CrisisWatch: %d of %d entries are %d+ editions old — prompts will "
                    "carry a staleness warning for them; the Wayback refresh has not "
                    "landed a newer edition.",
                    stale, len(result), _STALE_EDITION_MONTHS,
                )
        return result if result else None
    except Exception as exc:
        log.debug("CrisisWatch bulk DB load failed: %s", exc)
        return None
    finally:
        try:
            con.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------


# An entry this many editions old (or older) gets a staleness warning in the
# prompt. 1-2 is the normal publication lag; 3 means a whole edition was
# missed and the "current" picture is a quarter old.
_STALE_EDITION_MONTHS = 3


def crisiswatch_edition_age_months(
    entry: Dict[str, Any] | None, today: datetime | None = None
) -> int | None:
    """Months between the entry's edition month and *today* (None when the
    entry carries no parseable month/year)."""

    if not entry:
        return None
    month_str = str(entry.get("month") or "")
    month_num = _month_num_from_str(month_str)
    year = entry.get("year")
    if not year:
        m = re.search(r"(\d{4})", month_str)
        year = int(m.group(1)) if m else 0
    try:
        year = int(year or 0)
    except (TypeError, ValueError):
        year = 0
    if not month_num or not year:
        return None
    now = today or datetime.now(timezone.utc)
    return (now.year - year) * 12 + (now.month - month_num)


#: The day of the month by which ICG has normally published the previous
#: month's edition. Measured from the Wayback Machine in October 2026
#: (scripts/ci/crisiswatch_publication_days.py, Wayback plus ReliefWeb's
#: reposts): eleven of thirteen editions first seen by day 7, June 2026 on
#: 10 July (an upper bound with no earlier capture to narrow it), May 2026
#: never captured at all.
EDITION_PUBLISHED_BY_DAY = 10


def expected_edition(today: Any) -> tuple:
    """The newest edition a run on *today* should be able to hold.

    The previous calendar month from ``EDITION_PUBLISHED_BY_DAY`` onward, the
    month before that earlier: a forecast on the 1st cannot hold an edition
    ICG has not published yet, and a check that demanded it would fail every
    month for nothing.
    """
    y, m = today.year, today.month - 1
    if today.day < EDITION_PUBLISHED_BY_DAY:
        m -= 1
    while m <= 0:
        y, m = y - 1, m + 12
    return (y, m)


def expected_editions_window(today: Any, n: int = 12) -> List[tuple]:
    """The *n* editions ending at ``expected_edition(today)``, oldest first."""
    y, m = expected_edition(today)
    out = []
    for _ in range(n):
        out.append((y, m))
        m -= 1
        if m == 0:
            y, m = y - 1, 12
    return sorted(out)


def _edition_label(year: int, month: int) -> str:
    return f"{calendar.month_name[month]} {year}" if 1 <= month <= 12 and year else ""


def editions_held() -> List[tuple]:
    """Every ``(year, month)`` edition ``crisiswatch_entries`` holds, oldest first.

    ``[]`` when the table cannot be read; never raises.
    """
    try:
        from pythia.db.schema import connect
    except ImportError:
        return []
    try:
        con = connect(read_only=True)
    except Exception:
        return []
    try:
        rows = con.execute(
            "SELECT DISTINCT year, month FROM crisiswatch_entries "
            "WHERE year IS NOT NULL AND month IS NOT NULL ORDER BY year, month"
        ).fetchall()
        return [(int(y), int(m)) for y, m in rows]
    except Exception as exc:  # noqa: BLE001
        log.debug("CrisisWatch editions query failed: %s", exc)
        return []
    finally:
        try:
            con.close()
        except Exception:
            pass


_COUNTRY_NAMES: Dict[str, str] = {}


def _country_name(iso3: str) -> str:
    """A readable name for *iso3* from resolver/data/countries.csv, else the code."""
    if not _COUNTRY_NAMES:
        path = _CURRENT_DIR.parent / "resolver" / "data" / "countries.csv"
        try:
            import csv  # noqa: PLC0415

            with open(path, encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    code = (row.get("iso3") or "").strip().upper()
                    name = (row.get("country_name") or row.get("name") or "").strip()
                    if code and name:
                        _COUNTRY_NAMES.setdefault(code, name)
        except Exception:  # noqa: BLE001
            pass
    return _COUNTRY_NAMES.get(iso3.upper(), iso3.upper())


def format_crisiswatch_for_prompt(
    iso3: str,
    crisiswatch_data: Dict[str, Any] | None = None,
    today: datetime | None = None,
    editions: List[tuple] | None = None,
) -> str | None:
    """Format the CrisisWatch picture for one country, for RC/triage/SPD prompts.

    It always says which edition is the newest the system holds, so a reader
    can tell three different situations apart (until October 2026 the first
    two printed nothing, which 33 of 120 conflict RC prompts on 1 October did):

    * the country is in the newest edition: its arrow, alert and summary;
    * it has an entry, but not in the newest edition: "not listed in the
      <newest> edition; last entry <month>", followed by that older entry;
    * it has no entry in any edition held: one line saying ICG does not cover
      it.

    *editions* (``[(year, month), ...]``) and *today* are test seams; by
    default the editions come from ``crisiswatch_entries``, else from the
    months of *crisiswatch_data*. Returns None only when the system holds no
    edition at all, since then there is nothing true to say.
    """
    entry = None
    if crisiswatch_data:
        entry = crisiswatch_data.get(iso3.upper())
    if entry is None:
        entry = load_crisiswatch_for_country(iso3)

    held = list(editions) if editions is not None else editions_held()
    if not held and crisiswatch_data:
        held = sorted({
            (int(e.get("year") or 0), _month_num_from_str(str(e.get("month") or "")))
            for e in crisiswatch_data.values()
            if e.get("year") and _month_num_from_str(str(e.get("month") or ""))
        })
    if not held and entry:
        y, m = int(entry.get("year") or 0), _month_num_from_str(str(entry.get("month") or ""))
        if y and m:
            held = [(y, m)]
    if not held:
        return None

    newest = max(held)
    newest_label = _edition_label(*newest)
    header = f"ICG CRISISWATCH (newest edition held: {newest_label}):"
    parts = [header]

    # The newest edition itself can be stale: CrisisWatch covers month M and
    # is published early in M+1, so one or two editions old is the normal
    # cadence and three means an edition was missed.
    now = today or datetime.now(timezone.utc)
    newest_age = (now.year - newest[0]) * 12 + (now.month - newest[1])
    if newest_age >= _STALE_EDITION_MONTHS:
        parts.append(
            f"STALENESS WARNING: the newest edition held is {newest_label}, "
            f"{newest_age} months old; no newer CrisisWatch edition has been "
            "ingested. Treat it as background on the situation as of that month, "
            "not as a description of current conditions, and weight recent "
            "sources above it."
        )

    name = (entry or {}).get("country") or _country_name(iso3)
    if not entry:
        span = (
            f"{_edition_label(*min(held))} to {newest_label}"
            if len(held) > 1 else newest_label
        )
        parts.append(
            f"ICG does not cover {_country_name(iso3)}: no entry in any of the "
            f"{len(held)} edition(s) held ({span})."
        )
        return "\n".join(parts)

    arrow = (entry.get("arrow") or "").strip()
    alert_type = (entry.get("alert_type") or "").strip()
    summary = (entry.get("summary") or "").strip()
    month = entry.get("month") or ""
    entry_key = (int(entry.get("year") or 0), _month_num_from_str(str(month)))

    if entry_key != newest:
        parts.append(
            f"{_country_name(iso3)} is not listed in the {newest_label} edition; "
            f"its last entry is from {month or 'an undated edition'}. The lines "
            "below describe that month, not the present."
        )
    parts.append(f"{name} ({month}):")

    if arrow:
        parts.append(f"Arrow: {arrow.capitalize()}")

    if alert_type:
        if alert_type == "conflict_risk":
            parts.append(
                'Alert: CONFLICT RISK — ICG has flagged this country as an '
                '"On the Horizon" conflict risk for the coming months. '
                "This is a strong expert signal."
            )
        elif alert_type == "resolution_opportunity":
            parts.append(
                'Alert: RESOLUTION OPPORTUNITY — ICG has flagged this '
                'country as an "On the Horizon" resolution opportunity.'
            )

    if summary:
        parts.append(f"Context: {summary}")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Backwards-compat wrapper
# ---------------------------------------------------------------------------


def get_horizon_countries(
    crisiswatch_data: Dict[str, Any] | None,
) -> dict[str, str]:
    """Extract {COUNTRY_NAME.upper(): formatted_note} for flagged countries.

    Backwards-compatible wrapper matching the old ``crisiswatch_horizon.py``
    API. Only includes entries with a non-empty ``alert_type`` (i.e., countries
    that appear in "On the Horizon").
    """
    if not crisiswatch_data:
        return {}
    result: dict[str, str] = {}
    for iso3, entry in crisiswatch_data.items():
        alert_type = (entry.get("alert_type") or "").strip()
        if not alert_type:
            continue
        name = (entry.get("country") or "").strip()
        if not name:
            continue
        risk_label = (
            "Conflict Risk" if alert_type == "conflict_risk"
            else "Resolution Opportunity"
        )
        summary = entry.get("summary", "")
        note = (
            f'ICG "ON THE HORIZON" FLAG: International Crisis Group has '
            f"flagged {name} as a {risk_label} in their latest monthly "
            f'"On the Horizon" assessment. This is a strong expert signal — '
            f"ICG is very selective about what they flag here.\n"
            f"Context: {summary}"
        )
        result[name.upper()] = note
    return result


# ---------------------------------------------------------------------------
# Main fetch entry point
# ---------------------------------------------------------------------------


def fetch_crisiswatch(
    year: int | None = None,
    month: int | None = None,
) -> Dict[str, Any] | None:
    """Fetch CrisisWatch data — DB first, then JSON file, then Gemini fallback.

    Returns a dict keyed by ISO3 (uppercased), where each value is a
    CrisisWatch entry dict with keys: country, iso3, arrow, alert_type,
    summary, month, year.

    **Priority order:**
      1. DuckDB ``crisiswatch_entries`` table (populated by backfill or
         prior runs).
      2. Local JSON file (``crisiswatch_latest.json``) produced by the
         monthly Playwright scraper.  Used even if stale (>45 days — a
         warning is logged but data is still consumed).
      3. Gemini grounding calls (``_fetch_on_the_horizon`` +
         ``_fetch_global_overview``).  Only attempted when both DB and
         JSON are empty.

    Called ONCE per HS run; result is cached in-memory.
    """
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    if year is None:
        year = datetime.now().year
    if month is None:
        month = datetime.now().month

    month_name = calendar.month_name[month]

    # --- Phase 0: Try DuckDB (fastest, populated by backfill) ---
    merged = load_crisiswatch_from_db()

    # --- Phase 1: Try JSON file ---
    if not merged:
        merged = _load_from_json()

    # --- Phase 2: Gemini grounding fallback ---
    if not merged:
        log.info(
            "CrisisWatch: JSON file unavailable, "
            "falling back to Gemini grounding."
        )
        merged = _fetch_via_gemini(year, month_name)

    # --- Final summary ---
    if merged:
        log.info(
            "CrisisWatch: %d countries resolved. "
            "Deteriorated=%d, Improved=%d, Unchanged=%d, Alerts=%d",
            len(merged),
            sum(1 for e in merged.values()
                if e.get("arrow") == "deteriorated"),
            sum(1 for e in merged.values()
                if e.get("arrow") == "improved"),
            sum(1 for e in merged.values()
                if e.get("arrow") == "unchanged"),
            sum(1 for e in merged.values() if e.get("alert_type")),
        )
        # Persist to DuckDB for triage/SPD phases.
        store_crisiswatch_entries(merged)
    else:
        log.warning("CrisisWatch: no data available from any source.")

    _CACHE = merged if merged else None
    return _CACHE


def _fetch_via_gemini(year: int, month_name: str) -> Dict[str, Any] | None:
    """Fetch CrisisWatch via Gemini grounding (secondary / fallback path).

    Makes two Gemini grounding calls — "On the Horizon" flags and Global
    Overview arrows — then merges the results.
    """
    horizon_entries = _fetch_on_the_horizon(year, month_name)
    overview_entries = _fetch_global_overview(year, month_name)

    log.info(
        "CrisisWatch Gemini fetch: horizon=%d entries, overview=%d entries",
        len(horizon_entries), len(overview_entries),
    )

    merged: Dict[str, Any] = {}
    unmatched: list[str] = []

    # First, process overview entries (arrow + summary for all countries).
    for entry in overview_entries:
        country = entry["country"]
        iso3 = _resolve_iso3(country)
        if not iso3:
            unmatched.append(country)
            continue
        merged[iso3] = {
            "country": country,
            "iso3": iso3,
            "arrow": entry.get("arrow", ""),
            "alert_type": "",
            "summary": entry.get("summary", ""),
            "month": f"{month_name} {year}",
            "year": year,
        }

    # Then overlay horizon entries (add alert_type; update summary if richer).
    for entry in horizon_entries:
        country = entry["country"]
        iso3 = _resolve_iso3(country)
        if not iso3:
            unmatched.append(country)
            continue
        if iso3 in merged:
            merged[iso3]["alert_type"] = entry.get("alert_type", "")
            horizon_summary = entry.get("summary", "")
            if horizon_summary and not merged[iso3]["summary"]:
                merged[iso3]["summary"] = horizon_summary
        else:
            merged[iso3] = {
                "country": country,
                "iso3": iso3,
                "arrow": "",
                "alert_type": entry.get("alert_type", ""),
                "summary": entry.get("summary", ""),
                "month": f"{month_name} {year}",
                "year": year,
            }

    if unmatched:
        log.warning(
            "CrisisWatch Gemini: %d unmatched country names: %s",
            len(unmatched), sorted(set(unmatched)),
        )

    return merged if merged else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _month_num_from_str(month_str: str) -> int:
    """Extract month number from a string like 'March 2026'. Returns 0 on failure."""
    if not month_str:
        return 0
    for i, name in enumerate(calendar.month_name):
        if name and name.lower() in month_str.lower():
            return i
    return 0


def clear_cache() -> None:
    """Clear the in-memory cache (for testing or new HS run)."""
    global _CACHE
    _CACHE = None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    """Standalone CLI for testing/debugging the CrisisWatch connector."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Fetch ICG CrisisWatch data via Gemini grounding and display results.",
    )
    parser.add_argument("--year", type=int, default=None, help="CrisisWatch edition year (default: current)")
    parser.add_argument("--month", type=int, default=None, help="CrisisWatch edition month (default: current)")
    parser.add_argument("--output", type=str, default=None, help="Write full result dict as JSON to file")
    parser.add_argument("--prompt-context", type=str, default=None, metavar="ISO3",
                        help="Print formatted prompt text for a specific country (e.g. AFG)")
    parser.add_argument("--store", action="store_true", help="Persist entries to DuckDB")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable DEBUG logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # --- Fetch ---
    data = fetch_crisiswatch(year=args.year, month=args.month)

    if data is None:
        print(
            "\n[ERROR] CrisisWatch returned no data.\n"
            "Possible causes:\n"
            "  1. GEMINI_API_KEY / GOOGLE_API_KEY not set or invalid\n"
            "  2. Both Gemini grounding calls returned empty/unparseable results\n"
            "  3. Fallback JSON at horizon_scanner/data/crisiswatch_latest.json is empty\n"
            "\nRe-run with --verbose to see detailed Gemini request/response logging.",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- Summary to stderr ---
    arrows = [e.get("arrow", "") for e in data.values()]
    n_deteriorated = sum(1 for a in arrows if a == "deteriorated")
    n_improved = sum(1 for a in arrows if a == "improved")
    n_unchanged = sum(1 for a in arrows if a == "unchanged")
    n_no_arrow = sum(1 for a in arrows if not a)
    n_alerts = sum(1 for e in data.values() if e.get("alert_type"))
    print(
        f"\n=== CrisisWatch Summary ===\n"
        f"  Total countries : {len(data)}\n"
        f"  Deteriorated    : {n_deteriorated}\n"
        f"  Improved        : {n_improved}\n"
        f"  Unchanged       : {n_unchanged}\n"
        f"  No arrow        : {n_no_arrow}\n"
        f"  Alerts          : {n_alerts}\n",
        file=sys.stderr,
    )

    # --- Prompt context for a single country ---
    if args.prompt_context:
        iso3 = args.prompt_context.upper()
        text = format_crisiswatch_for_prompt(iso3, crisiswatch_data=data)
        if text:
            print(text)
        else:
            print(f"[WARN] No CrisisWatch entry for {iso3}.", file=sys.stderr)
            print(f"Available ISO3 codes: {', '.join(sorted(data.keys()))}", file=sys.stderr)
            sys.exit(1)
        return

    # --- JSON output ---
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        print(f"Wrote {len(data)} entries to {out_path}", file=sys.stderr)

    # --- Store to DuckDB ---
    if args.store:
        entries_list = list(data.values())
        store_crisiswatch_entries(entries_list)
        print(f"Stored {len(entries_list)} entries to crisiswatch_entries table.", file=sys.stderr)

    # --- Default: compact table to stdout ---
    if not args.output and not args.store:
        fmt = "{:<6s} {:<14s} {:<22s} {}"
        print(fmt.format("ISO3", "ARROW", "ALERT", "SUMMARY"))
        print(fmt.format("----", "-----", "-----", "-------"))
        for iso3 in sorted(data.keys()):
            e = data[iso3]
            arrow = e.get("arrow") or "-"
            alert = e.get("alert_type") or "-"
            summary = (e.get("summary") or "")[:80]
            print(fmt.format(iso3, arrow, alert, summary))


if __name__ == "__main__":
    main()
