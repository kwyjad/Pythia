# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""ICG CrisisWatch scraper (two acquisition paths, one parser).

Fetches the current CrisisWatch edition from
https://www.crisisgroup.org/crisiswatch and parses the HTML with
BeautifulSoup.  Two acquisition paths:

- ``--source live`` (default): headless Chromium via Playwright against
  the live site.  Works locally (system Chrome passes Cloudflare); CI
  datacenter IPs are blocked by Cloudflare.
- ``--source wayback`` (used in CI): the Internet Archive's copy of the
  page.  The page is fully server-rendered, so a Wayback snapshot
  contains all country entries.  Flow: best-effort Save Page Now capture
  request -> CDX snapshot listing (newest first) -> download raw
  ``id_`` HTML (gzip-sniffed) -> validate (size + entry count, rejecting
  Cloudflare-challenged captures) -> parse.  No browser needed.

The /crisiswatch/print endpoint is BROKEN (serves stale October 2019
data).  The main page renders the current edition correctly — a single
long page with all country entries in the DOM.

Output is written to ``horizon_scanner/data/crisiswatch_latest.json`` in
a format compatible with ``crisiswatch._load_fallback_json()``.

Exit codes: 0 = wrote a newer edition, or skipped because no newer
edition exists yet (``--only-if-newer`` no-op); 1 = fetch/parse/
validation failure, zero ISO3 resolution, or the ``--max-age-days``
staleness alarm tripped.

Usage::

    # Local (live site; install Playwright first)
    pip install playwright && playwright install chromium
    python -m scripts.refresh_crisiswatch [--output PATH] [--verbose]

    # CI (Wayback Machine; only needs requests + beautifulsoup4 + PyYAML)
    python -m scripts.refresh_crisiswatch --source wayback \\
        --only-if-newer --max-age-days 60 --verbose
"""

from __future__ import annotations

import argparse
import calendar
import gzip
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from bs4 import BeautifulSoup, Tag

# ---------------------------------------------------------------------------
# Country name → ISO3 mapping (imported from crisiswatch module)
# ---------------------------------------------------------------------------

try:
    from horizon_scanner.crisiswatch import (
        _ICG_COUNTRY_ISO3,
        MULTI_COUNTRY_HEADINGS,
        _resolve_iso3,
        multi_country_heading,
        unmapped_headings,
    )
except ImportError:
    # Fallback: if the import fails (e.g. running outside the project root),
    # provide a stub.  The script will still parse, but ISO3 resolution will
    # be limited.
    _ICG_COUNTRY_ISO3: dict[str, str] = {}  # type: ignore[no-redef]

    def _resolve_iso3(name: str) -> str | None:  # type: ignore[misc]
        return None

    MULTI_COUNTRY_HEADINGS: dict[str, list[tuple[str, str]]] = {}  # type: ignore[no-redef]

    def multi_country_heading(name: str) -> str | None:  # type: ignore[misc]
        return None

    def unmapped_headings() -> list[str]:  # type: ignore[misc]
        return []


log = logging.getLogger(__name__)

_CRISISWATCH_URL = "https://www.crisisgroup.org/crisiswatch"

# Realistic Chrome user-agent (must match a real browser to pass CF).
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_DEFAULT_OUTPUT = Path("horizon_scanner/data/crisiswatch_latest.json")

# Minimum HTML length to consider a successful page load.
# Cloudflare challenge pages are typically ~6-8 KB; the real CrisisWatch
# page is ~400-600 KB.
_MIN_HTML_LENGTH = 20_000

# Max retry attempts when Cloudflare blocks the page.
_MAX_ATTEMPTS = 3

# Seconds to wait between retry attempts (allows CF challenge cookie to
# settle in the reused browser context).
_RETRY_DELAY_SEC = 15

# ---- Wayback Machine (--source wayback) constants ----

_WAYBACK_CDX_URL = "https://web.archive.org/cdx/search/cdx"
# The `id_` suffix returns the raw archived HTML without Wayback's
# rewriting (original URLs, no toolbar chrome).
_WAYBACK_SNAPSHOT_URL = (
    "https://web.archive.org/web/{timestamp}id_/" + _CRISISWATCH_URL
)
_WAYBACK_SPN_URL = "https://web.archive.org/save/" + _CRISISWATCH_URL
_WAYBACK_SPN_API_URL = "https://web.archive.org/save"

# Identify ourselves politely to archive.org (generic UAs are throttled
# harder).
_WAYBACK_USER_AGENT = (
    "PythiaCrisisWatchRefresh/1.0 (+https://github.com/kwyjad/Pythia)"
)

# The real page has ~70-85 c-crisiswatch-entry divs; Cloudflare challenge
# captures have 0.
_MIN_ENTRY_COUNT = 20

# How far back to walk the CDX index for a valid snapshot.
_DEFAULT_LOOKBACK_DAYS = 120

# Save Page Now: seconds between CDX polls while waiting for the fresh
# capture to be indexed.
_SPN_POLL_INTERVAL_SEC = 30

# A freshly-created SPN capture is routinely INDEXED in CDX before it is
# SERVABLE — archive.org answers the id_ endpoint with "connection refused"
# for a minute or two afterwards. Falling back to an older snapshot is not
# equivalent to one more retry: older snapshots carry older monthly EDITIONS,
# so a transient refusal silently costs a whole month of CrisisWatch data.
# Observed 2026-08-03: the fresh 3-Aug capture was refused 3x, the run fell
# back to a 20-July snapshot still carrying the June edition, and went green.
# Be much more patient with the fresh capture than with the walk.
_FRESH_CAPTURE_ATTEMPTS = 6
_FRESH_CAPTURE_BACKOFF_SEC = 20
# Bounded per-attempt timeout so the extra patience cannot blow the job's
# wall clock: 6 x 45s + 5 x 20s backoff = 370s worst case. The observed
# failure mode (connection refused) returns immediately, so the realistic
# cost is ~100s of backoff. The snapshot is ~1.6 MB; 45s is ample.
_FRESH_CAPTURE_TIMEOUT_SEC = 45

#: Ceiling on a CDX index query. It was 30s, which is tight against an
#: archive that answers slowly under load: a CDX timeout costs the whole
#: edition the query was for, and the walk then reports that no capture
#: exists when the truth is that we never waited long enough to hear.
#: 60s still sits well inside the walk's own deadline.
_CDX_TIMEOUT_SEC = 60

# --- Edition backfill budget --------------------------------------------
#
# CrisisWatch publishes edition M in the first days of month M+1, so the
# captures that can carry edition M are the ones taken in month M+1 (and,
# when ICG publishes late or the archive missed the window, month M+2).
# The first backfill run to walk the archive at scale (2026-09-07) ignored
# that: it downloaded and fully parsed ~95 captures oldest-first, most of
# them carrying an edition it already had, was refused by archive.org part
# way through, and hit the step's 25-minute ceiling having recovered two of
# nine wanted editions. Probing the month AFTER each edition turns a walk
# over the whole archive into a handful of downloads per edition.
_BACKFILL_PROBES_PER_EDITION = 6


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


# A one-off deep backfill (Resolver Update dispatched with
# ``only_connector=crisiswatch_deep``, Dec 2026) raises the two budgets for
# that dispatch through these variables; the standing run keeps 40 and 1200.
_BACKFILL_MAX_DOWNLOADS = _env_int("PYTHIA_CRISISWATCH_BACKFILL_MAX_DOWNLOADS", 40)
_BACKFILL_DEADLINE_SEC = _env_int("PYTHIA_CRISISWATCH_BACKFILL_DEADLINE_SEC", 1200)
# archive.org starts refusing connections when a walk leans on it. Three
# downloads in a row that fetch nothing is the source saying stop; grinding
# on spends the remaining budget to learn the same thing.
_BACKFILL_MAX_CONSECUTIVE_FAILURES = 3
# Seconds between two snapshot downloads of the backfill, doubled after each
# download that fetched nothing (up to _MAX_BACKOFF_SEC) and reset by one that
# worked. 0 in code (tests); the workflow sets it.
_BACKFILL_PAUSE_SEC = _env_int("PYTHIA_CRISISWATCH_BACKFILL_PAUSE_SEC", 0)

# SVG xlink:href value → (arrow, alert_type) mapping.
# The CrisisWatch page encodes status via SVG <use xlink:href="#...">
# icons inside the <h3> heading of each country entry.
_SVG_STATUS_MAP: dict[str, tuple[str, str]] = {
    "#deteriorated": ("deteriorated", ""),
    "#improved": ("improved", ""),
    "#unchanged": ("unchanged", ""),
    "#risk-alert": ("", "conflict_risk"),
    "#resolution": ("", "resolution_opportunity"),
}

# Headings that name more than one country, expanded into one row per member
# state. Defined once, in horizon_scanner/crisiswatch.py, so the scraper and
# the loader that re-reads older JSON files cannot disagree.
_REGIONAL_ENTRY_MAP: dict[str, list[tuple[str, str]]] = MULTI_COUNTRY_HEADINGS


# ---------------------------------------------------------------------------
# Playwright page fetch (with Cloudflare bypass)
# ---------------------------------------------------------------------------


def _fetch_page_html(
    *,
    timeout_sec: int = 90,
    verbose: bool = False,
    channel: str | None = None,
) -> str:
    """Launch headless Chromium, load CrisisWatch, and return page HTML.

    When *channel* is provided (e.g. ``"chrome"`` or ``"msedge"``), the
    system browser is used directly — no stealth patches or retry loop,
    since system Chrome passes Cloudflare on the first try.

    When *channel* is ``None`` (default, for GitHub Actions), uses
    ``playwright-stealth`` (or manual init-script fallback) and retries
    up to ``_MAX_ATTEMPTS`` times against the Cloudflare JS challenge.

    Scrolls to the bottom repeatedly to trigger any lazy-loaded content.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        log.error(
            "Playwright is not installed.  "
            "Run: pip install playwright && playwright install chromium"
        )
        sys.exit(1)

    debug_dir = Path("horizon_scanner/data")
    debug_dir.mkdir(parents=True, exist_ok=True)

    # ---- System Chrome path (--channel): no stealth, single attempt ----
    if channel is not None:
        log.info("Using system browser channel=%s (no stealth)", channel)
        return _fetch_with_system_chrome(
            channel=channel,
            timeout_sec=timeout_sec,
            verbose=verbose,
            debug_dir=debug_dir,
        )

    # ---- Bundled Chromium path (GitHub Actions): stealth + retries ----
    try:
        from playwright_stealth import stealth_sync
        _has_stealth = True
    except (ImportError, Exception) as exc:
        log.warning(
            "playwright-stealth not available (%s); using manual stealth patches",
            exc,
        )
        stealth_sync = None  # type: ignore[assignment]
        _has_stealth = False

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-web-security",
            ],
        )
        context = browser.new_context(
            user_agent=_USER_AGENT,
            viewport={"width": 1920, "height": 1080},
            locale="en-US",
            timezone_id="America/New_York",
            color_scheme="light",
        )

        html = ""

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            # Reuse the same context across retries so the Cloudflare
            # challenge cookie persists.
            page = context.new_page()

            # Apply stealth patches BEFORE any navigation.
            if _has_stealth and stealth_sync is not None:
                stealth_sync(page)
            else:
                # Manual stealth: hide automation signals that Cloudflare
                # checks for.
                page.add_init_script("""
                    Object.defineProperty(navigator, 'webdriver', {
                        get: () => false,
                    });
                    Object.defineProperty(navigator, 'languages', {
                        get: () => ['en-US', 'en'],
                    });
                    Object.defineProperty(navigator, 'plugins', {
                        get: () => [1, 2, 3, 4, 5],
                    });
                    window.chrome = { runtime: {} };
                    const originalQuery = window.navigator.permissions.query;
                    window.navigator.permissions.query = (parameters) => (
                        parameters.name === 'notifications' ?
                        Promise.resolve({ state: Notification.permission }) :
                        originalQuery(parameters)
                    );
                """)

            log.info(
                "Attempt %d/%d: navigating to %s ...",
                attempt, _MAX_ATTEMPTS, _CRISISWATCH_URL,
            )

            try:
                page.goto(
                    _CRISISWATCH_URL,
                    wait_until="domcontentloaded",
                    timeout=timeout_sec * 1000,
                )
            except Exception as exc:
                log.warning("Navigation failed on attempt %d: %s", attempt, exc)
                page.close()
                if attempt < _MAX_ATTEMPTS:
                    log.info("Waiting %ds before retry ...", _RETRY_DELAY_SEC)
                    time.sleep(_RETRY_DELAY_SEC)
                continue

            # Wait for Cloudflare's JS challenge to resolve.
            # CF typically takes 3-8 seconds to verify the browser.
            # Try multiple selectors — whichever appears first means CF
            # passed and real content is loading.
            cf_passed = False
            try:
                page.wait_for_selector(
                    "text=Conflict Risk Alert", timeout=30_000,
                )
                cf_passed = True
                log.info("Cloudflare challenge passed, content detected")
            except Exception:
                # Fallback: try any <h3> (country entry headings).
                try:
                    page.wait_for_selector("h3", timeout=15_000)
                    cf_passed = True
                    log.info("Cloudflare challenge passed (<h3> detected)")
                except Exception:
                    log.warning(
                        "Content selectors not found after 45s on attempt %d",
                        attempt,
                    )

            if cf_passed:
                _scroll_to_bottom(page)

            # Extract HTML and page title.
            html = page.content()
            title = page.title()
            log.info(
                "Attempt %d: page title='%s', HTML length=%d chars",
                attempt, title, len(html),
            )

            if verbose or len(html) < _MIN_HTML_LENGTH:
                screenshot_path = debug_dir / "crisiswatch_debug.png"
                try:
                    page.screenshot(
                        path=str(screenshot_path), full_page=True,
                    )
                    log.info("Debug screenshot saved to %s", screenshot_path)
                except Exception as exc:
                    log.debug("Screenshot failed: %s", exc)

            page.close()

            if len(html) >= _MIN_HTML_LENGTH:
                log.info("Success on attempt %d", attempt)
                break

            # Cloudflare blocked — HTML is too small.
            log.warning(
                "Cloudflare block detected on attempt %d "
                "(HTML=%d chars < %d threshold)",
                attempt, len(html), _MIN_HTML_LENGTH,
            )
            if verbose:
                debug_html_path = (
                    debug_dir / f"crisiswatch_cf_block_attempt{attempt}.html"
                )
                debug_html_path.write_text(html, encoding="utf-8")
                log.info("Blocked HTML saved to %s", debug_html_path)

            if attempt < _MAX_ATTEMPTS:
                log.info("Waiting %ds before retry ...", _RETRY_DELAY_SEC)
                time.sleep(_RETRY_DELAY_SEC)

        browser.close()

    # Final check after all attempts.
    if len(html) < _MIN_HTML_LENGTH:
        log.error(
            "Cloudflare blocked all %d attempts (final HTML=%d chars).  "
            "The page structure or Cloudflare rules may have changed.  "
            "Consider running locally with --channel chrome.",
            _MAX_ATTEMPTS, len(html),
        )
        # Save the final blocked HTML for debugging.
        debug_html_path = debug_dir / "crisiswatch_debug.html"
        debug_html_path.write_text(html, encoding="utf-8")
        log.info("Final blocked HTML saved to %s", debug_html_path)
        sys.exit(1)

    log.info("Extracted HTML: %d chars", len(html))
    return html


def _scroll_to_bottom(page: Any) -> None:
    """Scroll to page bottom repeatedly to trigger lazy-loaded content."""
    # Wait for network to settle before scrolling.
    try:
        page.wait_for_load_state("networkidle", timeout=30_000)
    except Exception:
        log.debug("networkidle timed out, proceeding anyway")

    prev_height = 0
    scroll_rounds = 0
    max_rounds = 30
    while scroll_rounds < max_rounds:
        height = page.evaluate("document.body.scrollHeight")
        if height == prev_height:
            break
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(2500)
        prev_height = height
        scroll_rounds += 1

    log.info("Scroll complete after %d rounds.", scroll_rounds)


def _fetch_with_system_chrome(
    *,
    channel: str,
    timeout_sec: int,
    verbose: bool,
    debug_dir: Path,
) -> str:
    """Fetch CrisisWatch using a system browser (Chrome/Edge).

    System browsers pass Cloudflare without stealth patches, so this
    path uses a single attempt with no retry loop.
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel=channel)
        page = browser.new_page()

        log.info("Navigating to %s via %s ...", _CRISISWATCH_URL, channel)
        page.goto(
            _CRISISWATCH_URL,
            wait_until="domcontentloaded",
            timeout=timeout_sec * 1000,
        )

        # Wait for real content selectors.
        try:
            page.wait_for_selector(
                "text=Conflict Risk Alert", timeout=30_000,
            )
            log.info("Content detected (Conflict Risk Alert)")
        except Exception:
            try:
                page.wait_for_selector("h3", timeout=15_000)
                log.info("Content detected (<h3>)")
            except Exception:
                log.warning("Content selectors not found after 45s")

        _scroll_to_bottom(page)

        html = page.content()
        title = page.title()
        log.info(
            "Page title='%s', HTML length=%d chars", title, len(html),
        )

        if verbose:
            screenshot_path = debug_dir / "crisiswatch_debug.png"
            try:
                # Viewport-only screenshot (full_page crashes Chrome on
                # large pages like CrisisWatch ~3 MB HTML).
                page.screenshot(path=str(screenshot_path), full_page=False)
                log.info("Debug screenshot saved to %s", screenshot_path)
            except Exception as exc:
                log.debug("Screenshot failed: %s", exc)

        browser.close()

    if len(html) < _MIN_HTML_LENGTH:
        log.error(
            "Page too small (%d chars < %d threshold).  "
            "The page structure may have changed.",
            len(html), _MIN_HTML_LENGTH,
        )
        debug_html_path = debug_dir / "crisiswatch_debug.html"
        debug_html_path.write_text(html, encoding="utf-8")
        sys.exit(1)

    log.info("Extracted HTML: %d chars", len(html))
    return html


# ---------------------------------------------------------------------------
# Wayback Machine fetch (--source wayback; no browser needed)
# ---------------------------------------------------------------------------


#: The last refusal ``_get_with_retries`` gave up on, so a long walk can stop
#: cleanly rather than keep asking a host that has said no: ``{"url",
#: "reason", "retry_after"}`` or empty. Cleared by the caller before each
#: request it wants to judge (Dec 2026: archive.org refused the five-year
#: backfill after 11 downloads and the walk went on asking).
_LAST_REFUSAL: dict[str, Any] = {}

#: Statuses that mean "not now, not for you": the walk stops on them once the
#: retries are spent. 404 is not one: it says the capture does not exist.
_REFUSAL_STATUSES = (403, 429, 503)

#: The longest Retry-After the walk will sleep through. Longer than this and it
#: stops and leaves the rest to the next run, with the wait recorded.
_MAX_RETRY_AFTER_SEC = 300

#: Ceiling on one exponential back-off step.
_MAX_BACKOFF_SEC = 300


def _retry_after_seconds(value: str | None) -> float | None:
    """Seconds a ``Retry-After`` header asks for (integer or HTTP date)."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(int(value)))
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime

        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


def _get_with_retries(
    url: str,
    *,
    params: dict[str, str] | None = None,
    timeout_sec: int = 60,
    max_attempts: int = 3,
    backoff_sec: int = 15,
) -> requests.Response | None:
    """GET with a polite UA and retries on connection errors/429/5xx.

    The wait between attempts doubles each time (``backoff_sec``, then twice
    it, ...) up to ``_MAX_BACKOFF_SEC``, and a ``Retry-After`` the server
    sends is honoured when it is longer. A Retry-After beyond
    ``_MAX_RETRY_AFTER_SEC``, a 403, or a refusal that outlasts the retries
    is recorded in ``_LAST_REFUSAL`` so a long walk can stop cleanly.

    Returns ``None`` when all attempts fail — callers decide fatality.
    """
    headers = {"User-Agent": _WAYBACK_USER_AGENT}
    refusal: dict[str, Any] = {}
    for attempt in range(1, max_attempts + 1):
        retry_after: float | None = None
        try:
            resp = requests.get(
                url, params=params, headers=headers, timeout=timeout_sec,
            )
        except requests.RequestException as exc:
            log.warning(
                "GET %s failed on attempt %d/%d: %s",
                url, attempt, max_attempts, exc,
            )
            resp = None
            if isinstance(exc, requests.ConnectionError):
                refusal = {"url": url, "reason": "connection refused", "retry_after": None}
        if resp is not None:
            if resp.status_code < 400:
                return resp
            retry_after = _retry_after_seconds(resp.headers.get("Retry-After"))
            if resp.status_code == 403:
                log.warning("GET %s returned HTTP 403 (refused; not retrying)", url)
                _LAST_REFUSAL.update({"url": url, "reason": "HTTP 403", "retry_after": None})
                return None
            if resp.status_code not in (429,) and resp.status_code < 500:
                # Non-retryable client error (404, ...).
                log.warning(
                    "GET %s returned HTTP %d (not retrying)",
                    url, resp.status_code,
                )
                return None
            log.warning(
                "GET %s returned HTTP %d on attempt %d/%d%s",
                url, resp.status_code, attempt, max_attempts,
                f" (Retry-After {retry_after:.0f}s)" if retry_after is not None else "",
            )
            if resp.status_code in _REFUSAL_STATUSES:
                refusal = {"url": url, "reason": f"HTTP {resp.status_code}",
                           "retry_after": retry_after}
            else:
                refusal = {}
            if retry_after is not None and retry_after > _MAX_RETRY_AFTER_SEC:
                log.warning(
                    "GET %s asks us to wait %.0fs, longer than %ds: stopping here",
                    url, retry_after, _MAX_RETRY_AFTER_SEC,
                )
                _LAST_REFUSAL.update(refusal or {"url": url, "reason": f"HTTP {resp.status_code}",
                                                 "retry_after": retry_after})
                return None
        if attempt < max_attempts:
            delay = min(_MAX_BACKOFF_SEC, backoff_sec * (2 ** (attempt - 1)))
            if retry_after is not None:
                delay = max(delay, retry_after)
            time.sleep(delay)
    if refusal:
        _LAST_REFUSAL.update(refusal)
    return None


def _maybe_gunzip(raw: bytes) -> bytes:
    """Decompress gzip payloads (Wayback serves stored gzip bytes raw).

    The ``id_`` snapshot endpoint returns the stored gzip payload without
    a ``Content-Encoding`` header, so ``requests`` does not decompress
    it.  Sniff the magic bytes; a bounded loop covers accidental
    double-compression.
    """
    for _ in range(3):
        if raw[:2] != b"\x1f\x8b":
            break
        try:
            raw = gzip.decompress(raw)
        except OSError:
            # Corrupt gzip — return as-is; validation will reject it.
            break
    return raw


def _validate_snapshot_html(
    html: str,
    *,
    min_length: int | None = None,
    min_entries: int | None = None,
) -> str | None:
    """Return a rejection reason, or ``None`` if the HTML looks real.

    Cloudflare-challenged captures ("Just a moment...") fail both the
    size check (~6 KB) and the entry-count check (0 entry divs).

    Defaults are read from the module constants at call time so tests
    can tune them via monkeypatch.
    """
    if min_length is None:
        min_length = _MIN_HTML_LENGTH
    if min_entries is None:
        min_entries = _MIN_ENTRY_COUNT
    if len(html) < min_length:
        return f"too small ({len(html)} chars < {min_length})"
    n_entries = html.count("c-crisiswatch-entry")
    if n_entries < min_entries:
        return f"only {n_entries} entry divs (< {min_entries})"
    return None


def _list_wayback_snapshots(
    *,
    lookback_days: int = _DEFAULT_LOOKBACK_DAYS,
    timeout_sec: int = 30,
) -> list[str]:
    """Return snapshot timestamps (newest first) from the CDX index.

    ``limit=-100`` (the last 100 captures) plus the ``from=`` window
    sidesteps CDX pagination entirely — the page gets a handful of
    captures per month.
    """
    from_date = (
        datetime.now(timezone.utc) - timedelta(days=lookback_days)
    ).strftime("%Y%m%d")
    timestamps = _cdx_timestamps(
        from_date=from_date, to_date=None, limit="-100", timeout_sec=timeout_sec,
    )
    # 14-digit timestamps sort chronologically as strings.
    timestamps.sort(reverse=True)
    log.info(
        "CDX: %d snapshots in the last %d days (newest: %s)",
        len(timestamps), lookback_days,
        timestamps[0] if timestamps else "none",
    )
    return timestamps


def _cdx_timestamps(
    *,
    from_date: str,
    to_date: str | None,
    limit: str,
    timeout_sec: int = 30,
) -> list[str]:
    """Timestamps of successful HTML captures in a date window, unsorted.

    One place that talks to CDX, so the whole-window listing and the
    per-month probe of ``backfill_editions`` cannot drift apart.
    """
    params = {
        "url": "crisisgroup.org/crisiswatch",
        "output": "json",
        "from": from_date,
        "fl": "timestamp,statuscode,mimetype",
        "filter": "mimetype:text/html",
        "limit": limit,
    }
    if to_date:
        params["to"] = to_date
    resp = _get_with_retries(
        _WAYBACK_CDX_URL, params=params, timeout_sec=timeout_sec,
    )
    if resp is None:
        log.warning("CDX snapshot listing failed (%s..%s)", from_date, to_date or "now")
        return []
    try:
        rows = resp.json()
    except ValueError as exc:
        log.warning("CDX response is not JSON: %s", exc)
        return []
    # Row 0 of output=json is the header row (["timestamp", ...]).
    return [row[0] for row in rows[1:] if len(row) >= 2 and row[1] == "200"]


def _add_months(year: int, month: int, delta: int) -> tuple[int, int]:
    """``(2026, 12) + 1 -> (2027, 1)``."""
    index = (year * 12 + (month - 1)) + delta
    return index // 12, index % 12 + 1


def _month_window(year: int, month: int) -> tuple[str, str]:
    """CDX ``from``/``to`` bounds covering one calendar month."""
    last_day = calendar.monthrange(year, month)[1]
    return f"{year:04d}{month:02d}01", f"{year:04d}{month:02d}{last_day:02d}"


def _candidate_snapshots_for_edition(
    year: int,
    month: int,
    *,
    timeout_sec: int = 30,
) -> list[str]:
    """Captures that could carry edition ``year-month``, oldest first.

    CrisisWatch publishes an edition in the first days of the FOLLOWING
    month, so month+1 is where its captures live; month+2 is the fallback
    for a late publication or a month the archive barely crawled. A capture
    from the first days of month+1 may still be showing month-1's edition,
    which costs a probe and is usually not wasted — the missing editions
    are typically contiguous, so that capture answers a neighbour.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for delta in (1, 2):
        y, m = _add_months(year, month, delta)
        start, end = _month_window(y, m)
        for timestamp in sorted(
            _cdx_timestamps(
                from_date=start, to_date=end, limit="200", timeout_sec=timeout_sec,
            )
        ):
            if timestamp not in seen:
                seen.add(timestamp)
                ordered.append(timestamp)
    return ordered


def _download_snapshot_html(
    timestamp: str,
    *,
    timeout_sec: int = 120,
    max_attempts: int = 3,
    backoff_sec: int = 15,
) -> str | None:
    """Raw snapshot text; ``None`` when the DOWNLOAD itself failed.

    Kept separate from validation so callers can distinguish "archive.org
    would not serve it yet" (retryable — the capture may become available
    shortly) from "it served us a Cloudflare challenge" (not retryable).
    """
    url = _WAYBACK_SNAPSHOT_URL.format(timestamp=timestamp)
    resp = _get_with_retries(
        url,
        timeout_sec=timeout_sec,
        max_attempts=max_attempts,
        backoff_sec=backoff_sec,
    )
    if resp is None:
        log.warning(
            "Snapshot %s download failed after %d attempt(s)",
            timestamp, max_attempts,
        )
        return None
    return _maybe_gunzip(resp.content).decode("utf-8", errors="replace")


def _accept_snapshot_html(html: str, timestamp: str) -> str | None:
    """Validate downloaded snapshot text; ``None`` on rejection."""
    reason = _validate_snapshot_html(html)
    if reason:
        log.warning("Snapshot %s rejected: %s", timestamp, reason)
        return None
    log.info(
        "Snapshot %s valid: %d chars, %d entry divs",
        timestamp, len(html), html.count("c-crisiswatch-entry"),
    )
    return html


def _fetch_snapshot_html(
    timestamp: str,
    *,
    timeout_sec: int = 120,
    max_attempts: int = 3,
    backoff_sec: int = 15,
) -> str | None:
    """Download and validate one raw snapshot; ``None`` on rejection."""
    html = _download_snapshot_html(
        timestamp,
        timeout_sec=timeout_sec,
        max_attempts=max_attempts,
        backoff_sec=backoff_sec,
    )
    if html is None:
        return None
    return _accept_snapshot_html(html, timestamp)


def _trigger_save_page_now(*, timeout_sec: int = 120) -> bool:
    """Ask archive.org to capture a fresh snapshot (best-effort).

    Uses the authenticated SPN2 API when ``IA_S3_ACCESS_KEY`` /
    ``IA_S3_SECRET_KEY`` are set (higher rate limits from shared CI
    IPs; free keys at https://archive.org/account/s3.php), else the
    anonymous endpoint.  Never raises — a failed capture request just
    means we fall back to existing snapshots.

    Note the anonymous endpoint renders the capture synchronously and
    often exceeds any client timeout even when the capture succeeds
    server-side — callers should still poll CDX afterwards regardless
    of the return value.
    """
    access = os.environ.get("IA_S3_ACCESS_KEY", "").strip()
    secret = os.environ.get("IA_S3_SECRET_KEY", "").strip()
    try:
        if access and secret:
            resp = requests.post(
                _WAYBACK_SPN_API_URL,
                data={"url": _CRISISWATCH_URL},
                headers={
                    "User-Agent": _WAYBACK_USER_AGENT,
                    "Accept": "application/json",
                    "Authorization": f"LOW {access}:{secret}",
                },
                timeout=timeout_sec,
            )
            mode = "authenticated"
        else:
            resp = requests.get(
                _WAYBACK_SPN_URL,
                headers={"User-Agent": _WAYBACK_USER_AGENT},
                timeout=timeout_sec,
            )
            mode = "anonymous"
    except requests.RequestException as exc:
        log.warning("Save Page Now request failed: %s", exc)
        return False
    ok = resp.status_code < 400
    log.log(
        logging.INFO if ok else logging.WARNING,
        "Save Page Now (%s): HTTP %d", mode, resp.status_code,
    )
    return ok


def _wait_for_new_snapshot(
    baseline: str | None,
    *,
    wait_sec: int,
    timeout_sec: int = 30,
) -> str | None:
    """Poll CDX for a snapshot newer than *baseline*; ``None`` on timeout."""
    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        time.sleep(_SPN_POLL_INTERVAL_SEC)
        snapshots = _list_wayback_snapshots(timeout_sec=timeout_sec)
        if snapshots and (baseline is None or snapshots[0] > baseline):
            log.info("Fresh snapshot indexed: %s", snapshots[0])
            return snapshots[0]
    log.info(
        "No fresh snapshot indexed within %ds — using existing captures",
        wait_sec,
    )
    return None


def _fetch_wayback_html(
    *,
    timeout_sec: int = 120,
    spn: bool = True,
    spn_wait_sec: int = 240,
    lookback_days: int = _DEFAULT_LOOKBACK_DAYS,
) -> tuple[str, str]:
    """Fetch CrisisWatch HTML from the Wayback Machine.

    Returns ``(html, snapshot_timestamp)`` or exits(1) when no valid
    snapshot exists in the lookback window.
    """
    snapshots = _list_wayback_snapshots(
        lookback_days=lookback_days, timeout_sec=timeout_sec,
    )
    baseline = snapshots[0] if snapshots else None

    if spn:
        # Poll CDX even when the SPN request itself failed or timed
        # out: the anonymous endpoint renders the capture synchronously,
        # so the capture frequently succeeds server-side after the
        # client has given up (verified 2026-07-10).
        if not _trigger_save_page_now():
            log.info(
                "SPN request did not confirm — polling CDX anyway in "
                "case the capture succeeded server-side",
            )
        fresh_ts = _wait_for_new_snapshot(baseline, wait_sec=spn_wait_sec)
        if fresh_ts:
            # Two failure modes, two responses. A capture archive.org will
            # not serve YET is worth waiting for (see
            # _FRESH_CAPTURE_ATTEMPTS); a capture it serves but that fails
            # validation is Cloudflare-challenged and will never improve.
            raw = _download_snapshot_html(
                fresh_ts,
                timeout_sec=min(timeout_sec, _FRESH_CAPTURE_TIMEOUT_SEC),
                max_attempts=_FRESH_CAPTURE_ATTEMPTS,
                backoff_sec=_FRESH_CAPTURE_BACKOFF_SEC,
            )
            if raw is None:
                log.warning(
                    "Fresh SPN capture %s could not be downloaded after %d "
                    "attempts — walking existing snapshots, which may carry "
                    "an OLDER edition",
                    fresh_ts, _FRESH_CAPTURE_ATTEMPTS,
                )
            else:
                html = _accept_snapshot_html(raw, fresh_ts)
                if html is not None:
                    return html, fresh_ts
                log.warning(
                    "Fresh SPN capture %s invalid — walking existing snapshots",
                    fresh_ts,
                )

    for timestamp in snapshots:
        html = _fetch_snapshot_html(timestamp, timeout_sec=timeout_sec)
        if html is not None:
            return html, timestamp

    log.error(
        "No valid Wayback snapshot in the last %d days "
        "(%d candidates tried).  crisisgroup.org may be blocking "
        "archive.org's crawler; try a manual local run "
        "(--source live --channel chrome).",
        lookback_days, len(snapshots),
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Edition comparison / staleness (--only-if-newer, --max-age-days)
# ---------------------------------------------------------------------------


def _edition_key(month_str: str, year: int) -> tuple[int, int] | None:
    """Parse ``"April 2026"`` -> ``(2026, 4)``; ``None`` if unparseable."""
    month_str = (month_str or "").strip()
    for fmt in ("%B %Y", "%b %Y"):
        try:
            dt = datetime.strptime(month_str, fmt)
            return (dt.year, dt.month)
        except ValueError:
            pass
    # Fallback: scan month names within the string.
    lowered = month_str.lower()
    for idx, name in enumerate(calendar.month_name):
        if idx and name.lower() in lowered:
            m = re.search(r"(\d{4})", month_str)
            y = int(m.group(1)) if m else year
            if y:
                return (y, idx)
    return None


def _load_existing_edition(output_path: Path) -> tuple[int, int] | None:
    """Edition key of the JSON already on disk; ``None`` if absent/corrupt."""
    try:
        data = json.loads(output_path.read_text(encoding="utf-8"))
        return _edition_key(
            str(data.get("month", "")), int(data.get("year", 0) or 0),
        )
    except Exception as exc:
        log.debug("No existing edition at %s: %s", output_path, exc)
        return None


def entries_content_hash(entries: list[dict[str, Any]]) -> str:
    """sha256 over the entries' content, order-independent.

    Only the fields a consumer reads take part (country, iso3, arrow,
    alert_type, summary, regional_source) — ``fetched_at`` and the source
    snapshot id do not, or every capture would look like a revision.
    """
    import hashlib

    keys = ("country", "iso3", "arrow", "alert_type", "summary", "regional_source")
    canonical = sorted(
        json.dumps({k: str(e.get(k) or "") for k in keys}, sort_keys=True)
        for e in entries
    )
    return hashlib.sha256("\n".join(canonical).encode("utf-8")).hexdigest()


def _load_existing_content_hash(output_path: Path) -> str | None:
    """The on-disk edition's content hash, computed from its entries when the
    file predates the field. ``None`` if absent/corrupt."""
    try:
        data = json.loads(output_path.read_text(encoding="utf-8"))
        stored = str(data.get("content_hash") or "")
        if stored:
            return stored
        return entries_content_hash(list(data.get("entries") or []))
    except Exception as exc:
        log.debug("No existing content hash at %s: %s", output_path, exc)
        return None


def _check_staleness(
    edition: tuple[int, int] | None,
    max_age_days: int,
    *,
    now: datetime | None = None,
) -> None:
    """exit(1) when *edition* ended more than *max_age_days* ago.

    Keyed on the edition month (not ``fetched_at``, which no longer
    advances on --only-if-newer no-op runs) so a rotting refresh
    eventually turns scheduled runs red instead of silently serving
    months-old data.
    """
    if max_age_days <= 0 or edition is None:
        return
    year, month = edition
    last_day = calendar.monthrange(year, month)[1]
    end_of_month = datetime(year, month, last_day, tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    age_days = (now - end_of_month).days
    if age_days > max_age_days:
        log.error(
            "On-disk CrisisWatch edition %04d-%02d is %d days old "
            "(> %d) — the refresh is rotting.  Investigate Wayback "
            "snapshot availability or run a manual local refresh.",
            year, month, age_days, max_age_days,
        )
        sys.exit(1)


def _expected_edition(now: datetime) -> tuple[int, int]:
    """The edition that should be on disk: the previous complete month."""
    if now.month == 1:
        return (now.year - 1, 12)
    return (now.year, now.month - 1)


def _check_edition_currency(
    edition: tuple[int, int] | None,
    expect_by_day: int,
    *,
    now: datetime | None = None,
) -> None:
    """exit(1) when a whole monthly edition has been missed.

    ``--max-age-days`` measures the age of the edition's END date, so on a
    monthly publication it cannot see a single missed edition for two months:
    on 2026-08-03 the on-disk June edition was 34 days old and sailed past a
    60-day threshold while July was simply absent. This guard asks the
    question that actually matters — is the previous month's edition here? —
    and gives ICG until ``expect_by_day`` of the month to publish before
    turning the run red.
    """
    if expect_by_day <= 0 or edition is None:
        return
    now = now or datetime.now(timezone.utc)
    expected = _expected_edition(now)
    if edition >= expected:
        return
    if now.day <= expect_by_day:
        log.warning(
            "On-disk CrisisWatch edition is %04d-%02d but %04d-%02d is "
            "expected; still within the day-%d grace period for ICG to "
            "publish.",
            edition[0], edition[1], expected[0], expected[1], expect_by_day,
        )
        return
    log.error(
        "On-disk CrisisWatch edition is %04d-%02d but %04d-%02d was expected "
        "by day %d of the month — an edition has been missed. Check Wayback "
        "snapshot availability for crisisgroup.org/crisiswatch, or run a "
        "manual local refresh (--source live).",
        edition[0], edition[1], expected[0], expected[1], expect_by_day,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# HTML parsing
# ---------------------------------------------------------------------------


def _parse_overview_section(
    soup: BeautifulSoup,
) -> dict[str, Any]:
    """Parse the Global Overview section at the top of the page.

    Returns a dict with keys:
        outlook_month, conflict_risk_alerts, resolution_opportunities,
        deteriorated, improved, report_month

    The overview lives inside ``<div class="c-in-focus">``.  It has two
    ``<section class="c-in-focus__state">`` blocks, each headed by an
    ``<h3>`` ("Outlook for This Month" / "Trends for Last Month") with
    the month in a child ``<span>``.  Category ``<h4>`` headings
    (Conflict Risk Alerts, etc.) are inside
    ``<div class="c-crisiswatch--regional__trend">`` blocks; country
    links sit in ``<p>`` siblings of the ``<h4>``.
    """
    result: dict[str, Any] = {
        "outlook_month": "",
        "report_month": "",
        "conflict_risk_alerts": [],
        "resolution_opportunities": [],
        "deteriorated": [],
        "improved": [],
    }

    # --- Extract report month from <h1> → <time> as primary source ---
    h1 = soup.find("h1")
    if h1:
        time_tag = h1.find("time")
        if time_tag:
            result["report_month"] = time_tag.get_text(strip=True)

    # --- Extract outlook/trends months from <h3> headings ---
    # The overview uses <h3> (not <h2>) for "Outlook for This Month" /
    # "Trends for Last Month".  The month is in a child <span>.
    in_focus = soup.find("div", class_="c-in-focus")
    if in_focus:
        for h3 in in_focus.find_all("h3"):
            text = h3.get_text(strip=True)
            text_lower = text.lower()

            # Month is in a child <span> of the <h3>.
            month_span = h3.find("span")
            month_text = month_span.get_text(strip=True) if month_span else ""

            if "outlook for this month" in text_lower:
                result["outlook_month"] = month_text or text.replace(
                    "Outlook for This Month", ""
                ).strip()
            elif "trends for last month" in text_lower:
                if month_text:
                    result["report_month"] = month_text

    # --- Parse <h4> category headings and collect country links ---
    category_map = {
        "conflict risk alert": "conflict_risk_alerts",
        "resolution opportunit": "resolution_opportunities",
        "deteriorated situation": "deteriorated",
        "improved situation": "improved",
    }

    # Scope to the overview container to avoid picking up stray <h4>s.
    search_root = in_focus or soup
    all_h4 = search_root.find_all("h4")
    for h4 in all_h4:
        h4_text = h4.get_text(strip=True).lower()
        target_key = None
        for pattern, key in category_map.items():
            if pattern in h4_text:
                target_key = key
                break
        if not target_key:
            continue

        # Country links are in <p> or <div> siblings within the same
        # <div class="c-crisiswatch--regional__trend"> parent.
        countries: list[str] = []
        parent = h4.parent
        if parent:
            for link in parent.find_all("a"):
                country_name = link.get_text(strip=True)
                if country_name:
                    iso3 = _resolve_iso3(country_name)
                    if iso3:
                        countries.append(iso3)
                    else:
                        log.warning(
                            "Overview: unmatched country '%s' in %s",
                            country_name, target_key,
                        )
        if not countries:
            # Fallback: scan siblings after the h4
            for sib in h4.find_next_siblings():
                if isinstance(sib, Tag) and sib.name in ("h4", "h2", "h3"):
                    break
                if isinstance(sib, Tag):
                    for link in sib.find_all("a"):
                        country_name = link.get_text(strip=True)
                        if country_name:
                            iso3 = _resolve_iso3(country_name)
                            if iso3:
                                countries.append(iso3)

        result[target_key] = countries

    return result


def _parse_country_entries(
    soup: BeautifulSoup,
) -> tuple[list[dict[str, Any]], str, int]:
    """Parse per-country entries from the Latest Updates section.

    Returns (entries, month_name, year).

    Each entry is a ``<div class="c-crisiswatch-entry"
    data-entry-country="..." id="...">`` containing:
    - ``<h3>`` with SVG status icons and country name text
    - ``<time>`` with the edition month (e.g. "February 2026")
    - ``<div class="o-crisis-states__detail">`` with narrative ``<p>`` tags
    """
    entries: list[dict[str, Any]] = []
    detected_month = ""
    detected_year = 0

    # Country entries use <div class="c-crisiswatch-entry" data-entry-country="...">.
    entry_divs = soup.find_all("div", class_="c-crisiswatch-entry")
    log.info("Found %d c-crisiswatch-entry divs", len(entry_divs))

    for entry_div in entry_divs:
        country_slug = entry_div.get("data-entry-country", "")
        if not country_slug:
            continue

        # Country name is the text content of the <h3> (stripping SVG icons).
        h3 = entry_div.find("h3")
        if not h3:
            continue
        country_name = h3.get_text(strip=True)
        if not country_name:
            continue

        # A regional heading is not a country and is never meant to resolve:
        # _REGIONAL_ENTRY_MAP expands it into its member states a few lines
        # below. Warning here made "Nile Waters" and "Korean Peninsula" look
        # like parse failures in every single run, which is how a real
        # unmatched country goes unread.
        regional_key = multi_country_heading(country_name)
        is_regional = regional_key is not None
        # _resolve_iso3 strips a bracketed qualifier itself and logs an
        # unmapped heading by name; there is no substring guess any more.
        iso3 = "" if is_regional else (_resolve_iso3(country_name) or "")
        if not iso3 and not is_regional:
            log.warning(
                "Unmatched country: '%s' (slug=%s)",
                country_name, country_slug,
            )

        # --- Extract arrow/status from SVG icons in the <h3> ---
        # Icons: <span class="o-icon ..."><svg><use xlink:href="#deteriorated"></use></svg></span>
        arrow = "unchanged"
        alert_type = ""

        for use_tag in h3.find_all("use"):
            href = (
                use_tag.get("xlink:href")
                or use_tag.get("href")
                or ""
            )
            if href in _SVG_STATUS_MAP:
                a, at = _SVG_STATUS_MAP[href]
                if a:
                    arrow = a
                if at:
                    alert_type = at

        # --- Extract month from <time> tag ---
        time_tag = entry_div.find("time")
        if time_tag:
            time_text = time_tag.get_text(strip=True)
            if time_text and not detected_month:
                m = re.match(r"(\w+)\s+(\d{4})", time_text)
                if m:
                    detected_month = f"{m.group(1)} {m.group(2)}"
                    try:
                        detected_year = int(m.group(2))
                    except ValueError:
                        pass

        # --- Extract summary from narrative div ---
        detail_div = entry_div.find(
            "div", class_=re.compile(r"o-crisis-states__detail"),
        )
        summary_parts: list[str] = []
        headline = ""

        if detail_div:
            for p_tag in detail_div.find_all("p"):
                # Skip "Click here for past entries" links
                if p_tag.find("a", href=re.compile(r"/crisiswatch/database")):
                    continue
                text = p_tag.get_text(strip=True)
                if text:
                    summary_parts.append(text)

            # The first <strong> is typically the headline.
            strong = detail_div.find("strong")
            if strong:
                headline = strong.get_text(strip=True)

        # Build summary: prefer headline, fall back to first paragraph.
        summary = headline or (summary_parts[0] if summary_parts else "")
        # Truncate to ~500 chars.
        if len(summary) > 500:
            summary = summary[:497] + "..."

        # --- Expand regional entries into per-country rows ---
        # Each expanded row is stamped with the heading it came from, so the
        # consumer can tell a country's own entry from a regional one and
        # merge rather than overwrite (see crisiswatch._merge_country_rows).
        if is_regional:
            for sub_country, sub_iso3 in _REGIONAL_ENTRY_MAP[regional_key]:
                entries.append({
                    "country": sub_country,
                    "iso3": sub_iso3,
                    "arrow": arrow,
                    "alert_type": alert_type,
                    "summary": summary,
                    "regional_source": country_name,
                    "iso3_reason": "regional_expansion",
                })
            log.info(
                "Expanded regional entry '%s' into %d countries",
                country_name, len(_REGIONAL_ENTRY_MAP[regional_key]),
            )
        else:
            entries.append({
                "country": country_name,
                "iso3": iso3 or "",
                "arrow": arrow,
                "alert_type": alert_type,
                "summary": summary,
                "regional_source": "",
                # Why this entry will or will not become its own row: the
                # consumer (horizon_scanner.crisiswatch._load_from_json)
                # accounts for merges; the scraper can only say whether
                # the name resolved.
                "iso3_reason": "resolved" if iso3 else "unresolved_country_name",
            })

    return entries, detected_month, detected_year


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


#: Where ``--backfill-editions`` puts a recovered edition. Deliberately NOT
#: ``crisiswatch_latest.json``: that file is the LATEST edition and a
#: recovered March must never overwrite it.
_DEFAULT_BACKFILL_DIR = Path("horizon_scanner/data/crisiswatch_editions")


def _wanted_editions(spec: str) -> list[tuple[int, int]]:
    """Parse ``"2026-03,2026-04"`` into ``[(2026, 3), (2026, 4)]``."""

    wanted: list[tuple[int, int]] = []
    for chunk in str(spec or "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = re.fullmatch(r"(\d{4})-(\d{1,2})", chunk)
        if not m:
            raise ValueError(f"not a YYYY-MM edition: {chunk!r}")
        year, month = int(m.group(1)), int(m.group(2))
        if not 1 <= month <= 12:
            raise ValueError(f"month out of range: {chunk!r}")
        wanted.append((year, month))
    return wanted


#: The run-log stream the backfill's accounting goes to, so the run issue
#: register can report a recovery rate rather than leaving it in a log.
BACKFILL_STREAM = "crisiswatch_backfill"


def _record_backfill_accounting(result: dict[str, Any]) -> None:
    """Put the accounting where the bundle can read it. Never raises.

    Run 34222175003 spent 915 seconds and its entire 40-download budget and
    recovered 0 of 1 editions. That is a real answer — the archive's
    captures in that window carry a different edition, so no amount of
    downloading finds it — but it existed only as 28 warnings in a log, so
    the next run spent the same 15 minutes learning the same thing.
    """

    try:
        from resolver.diagnostics import run_log

        run_log.record(BACKFILL_STREAM, {
            "wanted": result.get("wanted", []),
            "recovered": result.get("recovered", []),
            "still_missing": result.get("still_missing", []),
            "snapshots_tried": result.get("snapshots_tried", 0),
            "snapshots_downloaded": result.get("snapshots_downloaded", 0),
            "stopped_early": result.get("stopped_early", ""),
        })
    except Exception:  # noqa: BLE001 - a diagnostic never costs the fetch
        pass


def backfill_editions(
    spec: str,
    *,
    backfill_dir: Path = _DEFAULT_BACKFILL_DIR,
    lookback_days: int = 730,
    timeout_sec: int = 120,
    max_downloads: int = _BACKFILL_MAX_DOWNLOADS,
    probes_per_edition: int = _BACKFILL_PROBES_PER_EDITION,
    deadline_sec: int = _BACKFILL_DEADLINE_SEC,
    pause_sec: float | None = None,
) -> dict[str, Any]:
    """Recover named editions from the Wayback archive, one JSON each.

    The monthly refresh only ever takes the newest snapshot, so a month
    whose refresh never ran is a permanent hole: nothing in the pipeline
    goes back for it.

    The walk is TARGETED, not exhaustive. An edition is published in the
    first days of the following month, so for each wanted edition only the
    captures from month+1 and month+2 are probed, oldest-first — oldest
    because the earliest capture of an edition is the one least likely to
    have been superseded on the page by the next month. A capture that
    turns out to carry a DIFFERENT wanted edition is written for that one
    instead of thrown away, and no capture is downloaded twice however many
    editions ask for it.

    Three budgets bound the run, because the first at-scale walk spent 25
    minutes and was refused by archive.org before it finished: probes per
    edition, total downloads, and a wall clock. Hitting one stops the walk
    cleanly and reports what is still missing rather than being killed by
    the step timeout with nothing written.

    Editions are walked in the order ``spec`` gives them (Dec 2026), so the
    caller decides where a run starts: ``crisiswatch.backfill_order`` puts
    the editions no earlier run reached first. The walk is polite: it pauses
    ``pause_sec`` between downloads, doubling the pause after a download
    that fetched nothing, and it stops at the first refusal the retries
    could not ride out (HTTP 403/429/503, a refused connection, a
    Retry-After longer than ``_MAX_RETRY_AFTER_SEC``), naming it in
    ``refused``. ``tried`` lists the editions whose candidate captures were
    walked to the end, ``not_reached`` the ones a stop left unwalked: only
    the first count as a fruitless attempt.

    Writes ``crisiswatch_YYYY-MM.json`` per recovered edition and never
    touches ``crisiswatch_latest.json``. Returns the accounting; never
    raises on a single snapshot's failure.
    """

    wanted_list: list[tuple[int, int]] = []
    for key in _wanted_editions(spec):
        if key not in wanted_list:
            wanted_list.append(key)
    wanted = set(wanted_list)
    pause = float(_BACKFILL_PAUSE_SEC if pause_sec is None else pause_sec)
    result: dict[str, Any] = {
        "wanted": [f"{y:04d}-{m:02d}" for y, m in wanted_list],
        "recovered": [],
        "written": {},
        "snapshots_tried": 0,
        "snapshots_downloaded": 0,
        "still_missing": [],
        "tried": [],
        "not_reached": [],
        "refused": {},
        "stopped_early": "",
    }
    if not wanted:
        log.warning("--backfill-editions given no editions; nothing to do")
        return result

    backfill_dir.mkdir(parents=True, exist_ok=True)
    outstanding = set(wanted)
    started = time.monotonic()
    # timestamp -> edition key it carried (None when it parsed to nothing).
    probed: dict[str, tuple[int, int] | None] = {}
    consecutive_failures = 0
    tried: set[tuple[int, int]] = set()
    downloads_done = 0

    def budget_spent() -> str:
        """The budget that has run out, or ``""`` while there is room."""
        if not outstanding:
            return ""
        if result["snapshots_downloaded"] >= max_downloads:
            return f"download budget of {max_downloads} spent"
        if time.monotonic() - started >= deadline_sec:
            return f"deadline of {deadline_sec}s reached"
        if result["refused"]:
            r = result["refused"]
            wait = r.get("retry_after")
            return (
                f"archive.org refused ({r.get('reason')}"
                + (f", Retry-After {wait:.0f}s" if isinstance(wait, (int, float)) else "")
                + "); the next run resumes on what is still missing"
            )
        if consecutive_failures >= _BACKFILL_MAX_CONSECUTIVE_FAILURES:
            return (
                f"{consecutive_failures} downloads in a row fetched nothing "
                "— archive.org is refusing us"
            )
        return ""

    def probe(timestamp: str) -> tuple[int, int] | None:
        """Download, parse and bank one capture. Returns its edition key."""
        nonlocal consecutive_failures, downloads_done
        if timestamp in probed:
            return probed[timestamp]
        if downloads_done and pause > 0:
            # Polite: a pause between downloads, doubled after each one that
            # fetched nothing, so a host under strain is asked less often.
            time.sleep(min(_MAX_BACKOFF_SEC, pause * (2 ** consecutive_failures)))
        downloads_done += 1
        result["snapshots_tried"] += 1
        result["snapshots_downloaded"] += 1
        _LAST_REFUSAL.clear()
        try:
            html = _fetch_snapshot_html(timestamp, timeout_sec=timeout_sec)
        except Exception as exc:  # noqa: BLE001 - one bad capture is not fatal
            log.warning("Snapshot %s could not be fetched: %s", timestamp, exc)
            html = None
        if html is None:
            consecutive_failures += 1
            probed[timestamp] = None
            if _LAST_REFUSAL:
                result["refused"] = dict(_LAST_REFUSAL)
                log.warning(
                    "archive.org refused snapshot %s (%s): stopping the walk",
                    timestamp, _LAST_REFUSAL.get("reason"),
                )
            return None
        consecutive_failures = 0
        try:
            data = parse_edition(html, provenance=f"wayback:{timestamp}")
        except Exception as exc:  # noqa: BLE001
            log.warning("Snapshot %s could not be parsed: %s", timestamp, exc)
            probed[timestamp] = None
            return None
        key = _edition_key(data.get("month", ""), int(data.get("year") or 0))
        probed[timestamp] = key
        if key is None:
            log.info("Snapshot %s carries no parseable edition month", timestamp)
            return None
        if key not in outstanding:
            log.debug(
                "Snapshot %s carries edition %04d-%02d — not wanted",
                timestamp, key[0], key[1],
            )
            return key
        entries = data.get("entries") or []
        resolved = int(data.get("parse_accounting", {}).get("resolved_iso3", 0))
        if not entries or resolved == 0:
            log.warning(
                "Snapshot %s parsed edition %04d-%02d with %d entries and %d "
                "resolved ISO3s — refusing to write an empty edition",
                timestamp, key[0], key[1], len(entries), resolved,
            )
            return key
        dest = backfill_dir / f"crisiswatch_{key[0]:04d}-{key[1]:02d}.json"
        dest.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        outstanding.discard(key)
        label = f"{key[0]:04d}-{key[1]:02d}"
        result["recovered"].append(label)
        result["written"][label] = str(dest)
        log.info(
            "Recovered edition %s from snapshot %s: %d entries (%d resolved) -> %s",
            label, timestamp, len(entries), resolved, dest,
        )
        return key

    # Pass 1: for each wanted edition, in the order given, probe the months
    # that can carry it.
    for year, month in wanted_list:
        if (year, month) not in outstanding:
            continue  # a neighbour's probe already banked it
        stop = budget_spent()
        if stop:
            result["stopped_early"] = stop
            break
        _LAST_REFUSAL.clear()
        candidates = _candidate_snapshots_for_edition(
            year, month, timeout_sec=min(timeout_sec, _CDX_TIMEOUT_SEC),
        )
        if not candidates and _LAST_REFUSAL:
            result["refused"] = dict(_LAST_REFUSAL)
            result["stopped_early"] = budget_spent()
            break
        if not candidates:
            tried.add((year, month))
            log.warning(
                "No archive captures in %04d-%02d or the month after it — "
                "edition %04d-%02d cannot be recovered",
                *_add_months(year, month, 1), year, month,
            )
            continue
        log.info(
            "Edition %04d-%02d: %d candidate capture(s) in the following "
            "two months", year, month, len(candidates),
        )
        probes = 0
        walked = True
        for timestamp in candidates:
            if (year, month) not in outstanding:
                break
            if timestamp in probed:
                continue
            if probes >= probes_per_edition:
                log.warning(
                    "Edition %04d-%02d: gave up after %d probes",
                    year, month, probes,
                )
                break
            stop = budget_spent()
            if stop:
                result["stopped_early"] = stop
                walked = False
                break
            probes += 1
            probe(timestamp)
            if result["refused"]:
                walked = False
                result["stopped_early"] = budget_spent()
                break
        if walked:
            # Every candidate looked at, or the probe cap reached: a genuine
            # walk, which is what counts toward giving the edition up.
            tried.add((year, month))
        if result["stopped_early"]:
            break

    # Pass 2: whatever the targeted probe could not place, look for in the
    # general listing — bounded by the same budgets, and skipping every
    # capture pass 1 already downloaded.
    if outstanding and not result["stopped_early"]:
        snapshots = _list_wayback_snapshots(
            lookback_days=lookback_days, timeout_sec=min(timeout_sec, _CDX_TIMEOUT_SEC),
        )
        if not snapshots:
            log.error(
                "No Wayback snapshots in the last %d days — cannot backfill %s",
                lookback_days, ", ".join(sorted(
                    f"{y:04d}-{m:02d}" for y, m in outstanding
                )),
            )
        # Oldest first: 14-digit timestamps sort chronologically as strings.
        for timestamp in sorted(snapshots):
            if not outstanding:
                break
            if timestamp in probed:
                continue
            stop = budget_spent()
            if stop:
                result["stopped_early"] = stop
                break
            probe(timestamp)
            if result["refused"]:
                result["stopped_early"] = budget_spent()
                break

    result["still_missing"] = [f"{y:04d}-{m:02d}" for y, m in wanted_list if (y, m) in outstanding]
    result["tried"] = [f"{y:04d}-{m:02d}" for y, m in wanted_list
                       if (y, m) in outstanding and (y, m) in tried]
    result["not_reached"] = [e for e in result["still_missing"] if e not in result["tried"]]
    _record_backfill_accounting(result)
    if result["stopped_early"]:
        log.warning(
            "Backfill stopped early (%s) with %d of %d editions recovered; "
            "the next run resumes on what is still missing: %s",
            result["stopped_early"], len(result["recovered"]), len(wanted),
            ", ".join(result["still_missing"]) or "nothing",
        )
    elif result["still_missing"]:
        log.warning(
            "Backfill recovered %d of %d editions in %d download(s); no "
            "capture carried %s",
            len(result["recovered"]), len(wanted),
            result["snapshots_downloaded"], ", ".join(result["still_missing"]),
        )
    else:
        log.info(
            "Backfill recovered every wanted edition in %d download(s): %s",
            result["snapshots_downloaded"], ", ".join(result["recovered"]),
        )
    return result


# ---------------------------------------------------------------------------
# Historical mode (Dec 2026, prompt 8 Part F): CrisisWatch's own database
# pages, month by month, through the system Chrome the local refresh uses.
# ---------------------------------------------------------------------------

_HISTORY_URL = (
    "https://www.crisisgroup.org/crisiswatch/database?date_range=custom"
    "&from_month={m}&from_year={y}&to_month={m}&to_year={y}&page={page}"
)
#: Tracked, so a run on the owner's machine reaches CI through a commit; every
#: store of backfilled editions reads it (horizon_scanner.crisiswatch.HISTORY_DIR).
_DEFAULT_HISTORY_DIR = Path("horizon_scanner/data/crisiswatch_history")
_HISTORY_PAUSE_SEC = 6.0
_HISTORY_MAX_PAGES = 12


def _history_months(spec: str) -> list[tuple[int, int]]:
    """'2021-01:2025-12' -> [(2021, 1), ..., (2025, 12)]."""
    a, _, b = spec.partition(":")
    y, m = int(a[:4]), int(a[5:7])
    y2, m2 = (int(b[:4]), int(b[5:7])) if b else (y, m)
    out = []
    while (y, m) <= (y2, m2):
        out.append((y, m))
        y, m = _add_months(y, m, 1)
    return out


def _history_page_entries(html: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    entries, _month, _year = _parse_country_entries(soup)
    return entries


def history_editions(
    spec: str,
    *,
    history_dir: Path = _DEFAULT_HISTORY_DIR,
    channel: str = "chrome",
    timeout_sec: int = 90,
    pause_sec: float = _HISTORY_PAUSE_SEC,
    fetch: Any = None,
    sleep: Any = time.sleep,
) -> dict[str, Any]:
    """Read past editions from CrisisWatch's database, one month at a time.

    Resumable: a month whose file exists is skipped. Polite: one page every
    ``pause_sec`` seconds, through one browser session. Stops cleanly on a
    refusal (a page with no entries where the previous month had some, a
    challenge page, or an exception), naming where it stopped, so the next run
    starts there. ``fetch(url) -> html`` is injectable for tests.
    """
    history_dir.mkdir(parents=True, exist_ok=True)
    months = _history_months(spec)
    done: list[str] = []
    skipped: list[str] = []
    stopped: str | None = None
    browser_ctx = None
    if fetch is None:
        from playwright.sync_api import sync_playwright

        browser_ctx = sync_playwright().start()
        browser = browser_ctx.chromium.launch(headless=True, channel=channel)
        page_obj = browser.new_page()

        def fetch(url: str) -> str:  # type: ignore[no-redef]
            page_obj.goto(url, wait_until="domcontentloaded", timeout=timeout_sec * 1000)
            try:
                page_obj.wait_for_selector("div.c-crisiswatch-entry", timeout=30_000)
            except Exception:  # noqa: BLE001 - an empty month is possible
                pass
            return page_obj.content()

    try:
        for y, m in months:
            key = f"{y:04d}-{m:02d}"
            dest = history_dir / f"crisiswatch_{key}.json"
            if dest.exists():
                skipped.append(key)
                continue
            entries: list[dict[str, Any]] = []
            seen: set[str] = set()
            for page in range(_HISTORY_MAX_PAGES):
                try:
                    html = fetch(_HISTORY_URL.format(m=m, y=y, page=page))
                except Exception as exc:  # noqa: BLE001
                    stopped = f"{key} page {page}: {exc!r}"
                    break
                if "cf-challenge" in html or "Just a moment" in html[:4000]:
                    stopped = f"{key} page {page}: challenge page"
                    break
                got = [e for e in _history_page_entries(html)
                       if (e.get("country"), e.get("summary")) not in seen]
                if not got:
                    break
                for e in got:
                    seen.add((e.get("country"), e.get("summary")))
                entries.extend(got)
                sleep(pause_sec)
            if stopped:
                break
            if not entries:
                stopped = f"{key}: no entries (refused, or the page changed)"
                break
            month_name = datetime(y, m, 1).strftime("%B")
            for e in entries:
                e["month"] = f"{month_name} {y}"
            payload = {
                "month": f"{month_name} {y}", "year": y,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "source": "crisiswatch_database_history",
                "content_hash": entries_content_hash(entries),
                "outlook_month": "", "conflict_risk_alerts": [], "resolution_opportunities": [],
                "deteriorated": [], "improved": [], "entries": entries,
            }
            dest.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            done.append(key)
            log.info("[history] %s: %d entries written to %s", key, len(entries), dest)
    finally:
        if browser_ctx is not None:
            try:
                browser_ctx.stop()
            except Exception:  # noqa: BLE001
                pass
    return {"written": done, "already_held": skipped, "stopped": stopped,
            "remaining": [f"{y:04d}-{m:02d}" for y, m in months
                          if f"{y:04d}-{m:02d}" not in done and f"{y:04d}-{m:02d}" not in skipped]}


def parse_edition(html: str, *, provenance: str) -> dict[str, Any]:
    """Parse one CrisisWatch page into the JSON payload. No gates, no write.

    Shared by the monthly refresh and by ``--backfill-editions``, so a
    recovered edition is parsed by exactly the same code as a live one.
    """

    soup = BeautifulSoup(html, "html.parser")

    # Parse overview section.
    overview = _parse_overview_section(soup)
    log.info(
        "Overview: outlook=%s, report=%s, "
        "conflict_risk_alerts=%d, resolution_opportunities=%d, "
        "deteriorated=%d, improved=%d",
        overview.get("outlook_month"),
        overview.get("report_month"),
        len(overview.get("conflict_risk_alerts", [])),
        len(overview.get("resolution_opportunities", [])),
        len(overview.get("deteriorated", [])),
        len(overview.get("improved", [])),
    )

    # Parse country entries.
    entries, month_str, year = _parse_country_entries(soup)
    log.info("Parsed %d country entries (month=%s, year=%d)", len(entries), month_str, year)

    # Use overview report_month as the canonical month if available.
    if overview.get("report_month"):
        month_str = overview["report_month"]
        m = re.match(r"(\w+)\s+(\d{4})", month_str)
        if m:
            try:
                year = int(m.group(2))
            except ValueError:
                pass

    # Count entries with valid ISO3.
    n_resolved = sum(1 for e in entries if e.get("iso3"))
    n_unresolved = len(entries) - n_resolved

    now = datetime.now(timezone.utc).isoformat()
    return {
        "month": month_str,
        "year": year,
        "fetched_at": now,
        "source": provenance,
        "content_hash": entries_content_hash(entries),
        "parse_accounting": {
            "entries": len(entries),
            "resolved_iso3": n_resolved,
            "unresolved_iso3": n_unresolved,
            "unresolved_names": sorted(
                {str(e.get("country") or "") for e in entries if not e.get("iso3")}
            ),
        },
        "outlook_month": overview.get("outlook_month", ""),
        "conflict_risk_alerts": overview.get("conflict_risk_alerts", []),
        "resolution_opportunities": overview.get("resolution_opportunities", []),
        "deteriorated": overview.get("deteriorated", []),
        "improved": overview.get("improved", []),
        "entries": entries,
    }


def run(
    *,
    output_path: Path = _DEFAULT_OUTPUT,
    timeout_sec: int = 90,
    verbose: bool = False,
    channel: str | None = None,
    auto_push: bool = False,
    source: str = "live",
    only_if_newer: bool = False,
    force: bool = False,
    spn: bool = True,
    spn_wait_sec: int = 240,
    max_age_days: int = 0,
    expect_edition_by_day: int = 0,
) -> dict[str, Any]:
    """Fetch and parse CrisisWatch, write JSON, return the data dict."""

    if source == "wayback":
        html, snapshot_ts = _fetch_wayback_html(
            timeout_sec=timeout_sec, spn=spn, spn_wait_sec=spn_wait_sec,
        )
        provenance = f"wayback:{snapshot_ts}"
    else:
        html = _fetch_page_html(
            timeout_sec=timeout_sec, verbose=verbose, channel=channel,
        )
        provenance = "live"

    if verbose:
        debug_html_path = Path("horizon_scanner/data/crisiswatch_debug.html")
        debug_html_path.parent.mkdir(parents=True, exist_ok=True)
        debug_html_path.write_text(html, encoding="utf-8")
        log.info("Raw HTML saved to %s (%d bytes)", debug_html_path, len(html))

    data = parse_edition(html, provenance=provenance)
    entries = data["entries"]
    month_str = data["month"]
    year = data["year"]

    if not entries:
        log.error(
            "No country entries parsed!  The page structure may have changed.  "
            "Re-run with --verbose to inspect the debug HTML."
        )
        sys.exit(1)

    n_resolved = int(data["parse_accounting"]["resolved_iso3"])
    n_unresolved = int(data["parse_accounting"]["unresolved_iso3"])
    if n_unresolved:
        log.warning("%d entries have unresolved ISO3 codes", n_unresolved)
    if n_resolved == 0:
        log.error(
            "0 of %d entries resolved to ISO3 — the "
            "horizon_scanner.crisiswatch import likely failed and the "
            "_resolve_iso3 stub is active (missing PyYAML?).  Refusing "
            "to write useless data.",
            len(entries),
        )
        sys.exit(1)

    # Only-if-newer gate: never regress to an older edition, and skip
    # the write (no fetched_at churn, no commit) when the parsed
    # edition is not strictly newer than what is already on disk.
    if only_if_newer and not force:
        candidate = _edition_key(month_str, year)
        existing = _load_existing_edition(output_path)
        if candidate is None:
            log.error(
                "Cannot parse candidate edition month %r — refusing "
                "--only-if-newer write (page structure may have changed).",
                month_str,
            )
            sys.exit(1)
        if existing is not None and candidate < existing:
            log.info(
                "Candidate edition %04d-%02d is older than existing "
                "%04d-%02d — skipping write (never regress an edition).",
                candidate[0], candidate[1], existing[0], existing[1],
            )
            _check_staleness(existing, max_age_days)
            _check_edition_currency(existing, expect_edition_by_day)
            return {}
        if existing is not None and candidate == existing:
            # ICG revises entries after publication, so the same edition
            # month can carry different content. A republication with a
            # different content hash is written; an identical one is not.
            candidate_hash = entries_content_hash(entries)
            existing_hash = _load_existing_content_hash(output_path)
            if candidate_hash == existing_hash:
                log.info(
                    "Candidate edition %04d-%02d matches existing %04d-%02d with "
                    "identical content (hash %s) — skipping write.",
                    candidate[0], candidate[1], existing[0], existing[1],
                    candidate_hash[:12],
                )
                _check_staleness(existing, max_age_days)
                _check_edition_currency(existing, expect_edition_by_day)
                return {}
            log.info(
                "Candidate edition %04d-%02d matches existing %04d-%02d but its "
                "content differs (hash %s vs %s) — writing the revised edition.",
                candidate[0], candidate[1], existing[0], existing[1],
                candidate_hash[:12], (existing_hash or "none")[:12],
            )

    # Write JSON.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    log.info("Wrote %d entries to %s", len(entries), output_path)

    # Summary statistics.
    arrows = [e.get("arrow", "") for e in entries]
    n_deteriorated = sum(1 for a in arrows if a == "deteriorated")
    n_improved = sum(1 for a in arrows if a == "improved")
    n_unchanged = sum(1 for a in arrows if a == "unchanged")
    n_alerts = sum(1 for e in entries if e.get("alert_type"))
    log.info(
        "Summary: total=%d, deteriorated=%d, improved=%d, "
        "unchanged=%d, alerts=%d, resolved_iso3=%d",
        len(entries), n_deteriorated, n_improved, n_unchanged,
        n_alerts, n_resolved,
    )

    # Staleness alarm (trivially passes right after a fresh write unless
    # even the newest available edition is old).
    _check_staleness(_edition_key(month_str, year), max_age_days)
    _check_edition_currency(_edition_key(month_str, year), expect_edition_by_day)

    # Auto-push: git add, commit, push the output JSON.
    if auto_push:
        import subprocess

        subprocess.run(["git", "add", "-f", str(output_path)], check=True)
        result = subprocess.run(["git", "diff", "--cached", "--quiet"])
        if result.returncode != 0:
            subprocess.run([
                "git", "commit", "-m",
                "chore(crisiswatch): refresh monthly data",
            ], check=True)
            subprocess.run(["git", "push"], check=True)
            log.info("Committed and pushed updated JSON")
        else:
            log.info("No changes to commit")

    return data


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Fetch ICG CrisisWatch data and write JSON.",
    )
    parser.add_argument(
        "--output", type=str, default=str(_DEFAULT_OUTPUT),
        help="Output JSON path (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout", type=int, default=90,
        help="Page load timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable DEBUG logging and save debug artifacts",
    )
    parser.add_argument(
        "--channel", type=str, default=None,
        help="Use system browser: 'chrome' or 'msedge' (bypasses Cloudflare)",
    )
    parser.add_argument(
        "--history", type=str, default="",
        help="Historical mode: read past editions from CrisisWatch's database "
             "pages through the system browser, e.g. 2021-12:2026-10. "
             "Resumable and polite; writes one JSON per month into --history-dir.",
    )
    parser.add_argument(
        "--history-dir", type=str, default=str(_DEFAULT_HISTORY_DIR),
        help="Where --history writes (tracked; default: %(default)s)",
    )
    parser.add_argument(
        "--auto-push", action="store_true",
        help="Git add, commit and push the output JSON after success",
    )
    parser.add_argument(
        "--source", choices=["live", "wayback"], default="live",
        help="Acquisition path: 'live' = Playwright against "
             "crisisgroup.org (default), 'wayback' = Internet Archive "
             "snapshots (no browser needed; used in CI)",
    )
    parser.add_argument(
        "--only-if-newer", action="store_true",
        help="Skip the write when the parsed edition is not strictly "
             "newer than the existing JSON",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Write even when --only-if-newer would skip",
    )
    parser.add_argument(
        "--no-spn", action="store_true",
        help="Wayback only: skip the Save Page Now capture trigger",
    )
    parser.add_argument(
        "--spn-wait", type=int, default=240,
        help="Wayback only: seconds to poll for a fresh snapshot after "
             "Save Page Now (default: %(default)s)",
    )
    parser.add_argument(
        "--max-age-days", type=int, default=0,
        help="Exit non-zero when the resulting on-disk edition is older "
             "than this many days (0 = disabled)",
    )
    parser.add_argument(
        "--backfill-editions", type=str, default="",
        help="Comma-separated YYYY-MM editions to recover from the Wayback "
             "archive into --backfill-dir. Writes one JSON per edition and "
             "never touches the latest-edition file; skips the live fetch",
    )
    parser.add_argument(
        "--backfill-dir", type=str, default=str(_DEFAULT_BACKFILL_DIR),
        help="Where --backfill-editions writes recovered editions "
             "(default: %(default)s)",
    )
    parser.add_argument(
        "--backfill-lookback-days", type=int, default=730,
        help="How far back --backfill-editions walks the CDX index "
             "(default: %(default)s)",
    )
    parser.add_argument(
        "--backfill-max-downloads", type=int, default=_BACKFILL_MAX_DOWNLOADS,
        help="Stop --backfill-editions after this many snapshot downloads. "
             "The next run resumes on whatever is still missing "
             "(default: %(default)s)",
    )
    parser.add_argument(
        "--backfill-deadline-sec", type=int, default=_BACKFILL_DEADLINE_SEC,
        help="Wall-clock ceiling for --backfill-editions, kept under the "
             "workflow step's own timeout so the walk stops cleanly and "
             "reports rather than being killed (default: %(default)s)",
    )
    parser.add_argument(
        "--backfill-report", type=str, default="",
        help="Also write the backfill accounting (recovered, tried, "
             "not_reached, refused, stopped_early) to this JSON file",
    )
    parser.add_argument(
        "--expect-edition-by-day", type=int, default=0,
        help="Exit non-zero when the previous month's edition is still "
             "missing after this day of the month. Catches a single missed "
             "edition, which --max-age-days cannot (0 = disabled)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.history:
        outcome = history_editions(
            args.history,
            history_dir=Path(args.history_dir),
            channel=args.channel or "chrome",
            timeout_sec=args.timeout,
        )
        print(json.dumps(outcome, indent=2, sort_keys=True))
        return

    if args.backfill_editions:
        outcome = backfill_editions(
            args.backfill_editions,
            backfill_dir=Path(args.backfill_dir),
            lookback_days=args.backfill_lookback_days,
            timeout_sec=args.timeout,
            max_downloads=args.backfill_max_downloads,
            deadline_sec=args.backfill_deadline_sec,
        )
        # A hole nobody could fill is a fact about the archive, not a
        # failure of this run: the editions we DID recover are written and
        # the missing ones are named. Exiting non-zero here would take a
        # best-effort recovery step down with it.
        print(json.dumps(outcome, indent=2, sort_keys=True))
        if args.backfill_report:
            try:
                Path(args.backfill_report).parent.mkdir(parents=True, exist_ok=True)
                Path(args.backfill_report).write_text(
                    json.dumps(outcome, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8",
                )
            except OSError as exc:
                log.warning("Could not write the backfill report: %s", exc)
        return

    run(
        output_path=Path(args.output),
        timeout_sec=args.timeout,
        verbose=args.verbose,
        channel=args.channel,
        auto_push=args.auto_push,
        source=args.source,
        only_if_newer=args.only_if_newer,
        force=args.force,
        spn=not args.no_spn,
        spn_wait_sec=args.spn_wait,
        max_age_days=args.max_age_days,
        expect_edition_by_day=args.expect_edition_by_day,
    )


if __name__ == "__main__":
    main()
