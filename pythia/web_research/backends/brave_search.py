# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Brave Search API backend for web research grounding.

Provides deterministic direct web search via the Brave Web Search API.
Used as the primary grounding backend for RC and triage grounding calls.

Auth: ``BRAVE_SEARCH_API_KEY`` env var (X-Subscription-Token header).
Pricing: $5 per 1,000 queries.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Set

import requests

from pythia.web_research.brave_circuit_breaker import get_breaker as _get_brave_breaker
from pythia.web_research.types import EvidencePack, EvidenceSource

logger = logging.getLogger(__name__)

# Brave Search API endpoint
_BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"

#: What the ``country`` and ``search_lang`` parameters accept (Brave's Web
#: Search API reference, read 30 December 2026). Any other value is refused
#: with HTTP 422, and three refusals in a row trip the circuit breaker.
BRAVE_COUNTRIES = frozenset(
    "AR AU AT BE BR CA CL DK FI FR DE GR HK IN ID IT JP KR MY MX NL NZ NO CN PL PT PH RU SA ZA ES SE CH TW TR "
    "GB US ALL".split())
BRAVE_SEARCH_LANGS = frozenset(
    "ar eu bn bg ca zh-hans zh-hant hr cs da nl en en-gb et fi fr gl de el gu he hi hu is it ja jp kn ko lv lt ms "
    "ml mr nb pl pt-br pt-pt pa ro ru sr sk sl es sv ta te th tr uk vi".split())


def supported_hints(lang: str | None, country: str | None) -> tuple[str | None, str | None]:
    """(search_lang, country) as Brave accepts them.

    A country outside Brave's list becomes ``ALL``, because leaving it out
    means the United States. ``pt`` becomes Brazil's or Portugal's form. A
    language Brave does not list is left out.
    """
    region = (country or "").strip().upper()
    code = (lang or "").strip().lower()
    if code == "pt":
        code = "pt-br" if region == "BR" else "pt-pt"
    return (code if code in BRAVE_SEARCH_LANGS else None,
            (region if region in BRAVE_COUNTRIES else "ALL") if region else None)


# Cost per query in USD ($5 / 1000 queries)
BRAVE_COST_PER_QUERY = 0.005

# Maximum signal lines to extract from snippets
MAX_SIGNAL_LINES = 8

# Maximum retries on HTTP 429 responses
_MAX_429_RETRIES = 3


class _RateLimiter:
    """Thread-safe token-bucket rate limiter."""

    def __init__(self, max_per_second: float = 15.0):
        self._min_interval = 1.0 / max_per_second
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self):
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_call = time.monotonic()


_brave_limiter = _RateLimiter(
    max_per_second=float(os.getenv("PYTHIA_BRAVE_MAX_RPS", "15"))
)


# ---------------------------------------------------------------------------
# Query templates per hazard
# ---------------------------------------------------------------------------

_HAZARD_QUERY_TEMPLATES: Dict[str, List[str]] = {
    "ACE": [
        "{country} armed conflict violence displacement {year}",
        "{country} conflict security humanitarian crisis",
        "{country} conflict casualties attacks latest",
    ],
    "DR": [
        "{country} drought food insecurity famine {year}",
        "{country} food crisis humanitarian aid",
        "{country} food security situation update",
    ],
    "FL": [
        "{country} flooding displacement humanitarian {year}",
        "{country} floods damage humanitarian response",
        "{country} flood disaster latest",
    ],
    "TC": [
        "{country} cyclone typhoon hurricane {year}",
        "{country} tropical storm damage humanitarian",
    ],
}


def build_brave_queries(
    hazard_code: str,
    country_name: str,
    year: int | str | None = None,
) -> List[str]:
    """Build 2-3 search queries for a hazard using Brave Search templates.

    Parameters
    ----------
    hazard_code : str
        Hazard code (ACE, DR, FL, TC).
    country_name : str
        Human-readable country name.
    year : int or str or None
        Current year for temporal anchoring (default: current year).

    Returns
    -------
    list[str]
        2-3 query strings.
    """
    if year is None:
        year = datetime.now().year
    templates = _HAZARD_QUERY_TEMPLATES.get(
        hazard_code.upper(),
        ["{country} humanitarian crisis {year}", "{country} disaster latest"],
    )
    return [
        t.format(country=country_name, year=year)
        for t in templates
    ]


#: Grounding stages whose Brave use is configurable (Oct 2026).
GROUNDING_STAGES = ("RC", "TRIAGE", "ADVERSARIAL")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


def stage_grounding_limits(stage: str) -> Dict[str, int]:
    """Per-stage Brave limits: sources kept and queries sent.

    ``PYTHIA_<STAGE>_GROUNDING_MAX_SOURCES`` (default 10) caps the sources a
    pack keeps, which sets the prompt's length but not the Brave bill: Brave
    charges per query. ``PYTHIA_<STAGE>_GROUNDING_MAX_QUERIES`` (default 0,
    every template) caps the query formulations sent, which is what sets the
    bill. Stages: RC, TRIAGE, ADVERSARIAL.
    """
    stage = (stage or "").upper()
    sources = _env_int(f"PYTHIA_{stage}_GROUNDING_MAX_SOURCES", 10)
    queries = _env_int(f"PYTHIA_{stage}_GROUNDING_MAX_QUERIES", 0)
    return {"max_sources": max(1, sources), "max_queries": max(0, queries)}


def _map_freshness(recency_days: int) -> str:
    """Map recency_days to Brave freshness parameter.

    Brave freshness values: pd (past day), pw (past week), pm (past month),
    py (past year).
    """
    if recency_days <= 1:
        return "pd"
    if recency_days <= 7:
        return "pw"
    if recency_days <= 31:
        return "pm"
    return "py"


def _run_single_query(
    query: str,
    api_key: str,
    freshness: str,
    timeout_sec: int,
    count: int = 10,
    search_lang: str | None = None,
    country: str | None = None,
) -> tuple[List[Dict[str, Any]], int]:
    """Execute a single Brave Search API query.

    ``search_lang`` (ISO 639-1, e.g. "fr") and ``country`` (ISO 3166-1
    alpha-2, e.g. "ML") are passed to Brave only when set (Sibyl, Oct 2026).

    Returns
    -------
    tuple[list[dict], int]
        (results list, HTTP status code)
    """
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": api_key,
    }
    params: Dict[str, Any] = {
        "q": query,
        "count": count,
        "freshness": freshness,
        "extra_snippets": True,
        "text_decorations": False,
    }
    if search_lang:
        params["search_lang"] = search_lang
    if country:
        params["country"] = country

    breaker = _get_brave_breaker()
    resp = None
    try:
        for attempt in range(_MAX_429_RETRIES):
            _brave_limiter.wait()
            resp = requests.get(
                _BRAVE_SEARCH_URL,
                headers=headers,
                params=params,
                timeout=timeout_sec,
            )
            if resp.status_code == 429:
                wait_time = 2 ** attempt
                logger.warning(
                    "Brave 429 rate limit, retry %d/%d after %ds",
                    attempt + 1, _MAX_429_RETRIES, wait_time,
                )
                time.sleep(wait_time)
                continue
            if resp.status_code != 200:
                breaker.record_failure(resp.status_code, f"HTTP {resp.status_code}")
                return [], resp.status_code
            data = resp.json()
            web_results = data.get("web", {}).get("results", [])
            if web_results:
                breaker.record_success()
            return web_results, resp.status_code
        # All retries exhausted on 429
        logger.warning("Brave 429 rate limit: all %d retries exhausted", _MAX_429_RETRIES)
        breaker.record_failure(429, "429 retries exhausted")
        return [], 429
    except Exception as exc:
        logger.debug("Brave Search query failed: %s", exc)
        breaker.record_failure(None, str(exc))
        return [], 599


def fetch_via_brave_search(
    query: str,
    *,
    recency_days: int,
    include_structural: bool,
    timeout_sec: int,
    max_results: int,
    hazard_code: str | None = None,
    country_name: str | None = None,
    freshness_override: str | None = None,
    search_lang: str | None = None,
    country: str | None = None,
    max_queries: int | None = None,
) -> EvidencePack:
    """Fetch web research evidence via Brave Search API.

    When *hazard_code* and *country_name* are provided, runs 2-3 hazard-specific
    query formulations and deduplicates results by URL. Otherwise, runs a single
    query using the provided *query* string.

    Parameters
    ----------
    query : str
        Primary search query.
    recency_days : int
        Recency filter in days.
    include_structural : bool
        Whether to extract structural context from snippets.
    timeout_sec : int
        HTTP timeout per request.
    max_results : int
        Maximum results to return.
    hazard_code : str or None
        Hazard code for multi-query formulations.
    country_name : str or None
        Country name for multi-query formulations.
    freshness_override : str or None
        Explicit Brave ``freshness`` value (e.g. a date range
        ``YYYY-MM-DDtoYYYY-MM-DD``). When set it is passed through verbatim
        instead of the value mapped from *recency_days*. Used by Sibyl to
        cap searches at an ``asOf`` date (backtest leakage control).
    search_lang, country : str or None
        Optional Brave ``search_lang`` / ``country`` parameters, passed
        through only when set (Sibyl's language and country hints).

    Returns
    -------
    EvidencePack
        Evidence pack with sources, signals, and debug info.
    """
    pack = EvidencePack(query=query, recency_days=recency_days, backend="brave")

    # Circuit breaker: skip immediately if Brave budget is likely exhausted
    if _get_brave_breaker().is_tripped():
        pack.grounded = False
        pack.error = {
            "type": "circuit_breaker_tripped",
            "message": "Brave Search circuit breaker is open — budget likely exhausted",
        }
        pack.debug = {"grounding_backend": "brave_circuit_breaker_tripped"}
        return pack

    api_key = os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
    if not api_key:
        pack.error = {"type": "missing_api_key", "message": "BRAVE_SEARCH_API_KEY not set"}
        pack.debug = {"error": "missing_api_key"}
        return pack

    freshness = freshness_override or _map_freshness(recency_days)
    start_time = time.time()

    # Build query list: multi-query for hazard grounding, single query otherwise
    if hazard_code and country_name:
        queries = build_brave_queries(hazard_code, country_name)
    else:
        queries = [query]
    if max_queries and max_queries > 0:
        queries = queries[:max_queries]

    # Run the queries in order and stop once the pack is full. A pack keeps
    # the first ``max_results`` unique URLs in query order, so a query sent
    # after that point is paid for and never reaches the pack: until Oct
    # 2026 every formulation was sent regardless (998 RC and ~650 triage
    # queries a run). Stopping early keeps every pack byte-identical.
    all_results: List[Dict[str, Any]] = []
    seen_urls: Set[str] = set()
    results_per_query: List[int] = []
    total_queries = 0
    last_status_code = 0

    for q in queries:
        if len(all_results) >= max_results:
            break
        results, status_code = _run_single_query(
            q, api_key, freshness, timeout_sec, count=max_results,
            search_lang=search_lang, country=country,
        )
        total_queries += 1
        last_status_code = status_code
        results_per_query.append(len(results or []))
        for r in results or []:
            url = r.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                all_results.append(r)

    elapsed_ms = int((time.time() - start_time) * 1000)

    # Convert to EvidenceSource list
    sources: List[EvidenceSource] = []
    for r in all_results[:max_results]:
        url = r.get("url", "")
        title = r.get("title", url)
        description = r.get("description", "")
        # Brave returns extra_snippets as a list of additional snippet strings
        extra_snippets = r.get("extra_snippets") or []
        summary = description
        if extra_snippets:
            summary = description + " " + " ".join(extra_snippets[:2])
        publisher = r.get("meta_url", {}).get("hostname", "") if isinstance(r.get("meta_url"), dict) else ""
        page_age = r.get("page_age", "")

        sources.append(EvidenceSource(
            title=title,
            url=url,
            publisher=publisher,
            date=page_age if page_age else None,
            summary=summary.strip(),
        ))

    grounded = bool(sources)

    # Build recent_signals from top snippets
    recent_signals: List[str] = []
    for src in sources[:MAX_SIGNAL_LINES]:
        if src.summary:
            # Truncate long snippets to first 200 chars
            snippet = src.summary[:200].strip()
            if snippet:
                recent_signals.append(snippet)

    # Build structural_context from top results
    structural_context = ""
    if include_structural and sources:
        context_parts: List[str] = []
        for src in sources[:5]:
            if src.summary:
                context_parts.append(f"- {src.title}: {src.summary[:150]}")
        structural_context = "\n".join(context_parts[:MAX_SIGNAL_LINES])

    # Cost: $5 per 1000 queries
    cost_usd = total_queries * BRAVE_COST_PER_QUERY

    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "web_search_requests": total_queries,
        "elapsed_ms": elapsed_ms,
        "cost_usd": cost_usd,
    }

    pack.sources = sources
    pack.grounded = grounded
    pack.structural_context = structural_context if include_structural else ""
    pack.recent_signals = recent_signals
    pack.unverified_sources = []

    pack.debug = {
        "provider": "brave",
        "model_id": "brave-web-search",
        "selected_model_id": "brave-web-search",
        "grounding_backend": "brave_search",
        "max_results": max_results,
        "status_code": last_status_code,
        "n_sources": len(sources),
        "n_verified_sources": len(sources),
        "total_queries": total_queries,
        "results_per_query": results_per_query,
        "queries_skipped_pack_full": len(queries) - total_queries,
        "queries_used": queries[:total_queries],
        "freshness": freshness,
        "usage": usage,
        "fetched_at": datetime.utcnow().isoformat(),
    }

    if not grounded:
        pack.error = {"type": "no_results", "message": "Brave Search returned no results"}

    logger.info(
        "Brave grounding: %d queries, %d sources, %dms, $%.4f",
        total_queries, len(sources), elapsed_ms, cost_usd,
    )

    return pack
