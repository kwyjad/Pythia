# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Known conflict triggers on the calendar (Dec 2026, prompt 8 Part D).

``conflict_triggers``: one row per (country, event type, scheduled date,
source URL) with the line that states the date (``quote``), whether a check
found the date in that line (``quote_verified``), and ``date_first_known``, the
earliest day Fred could have known it. Types (``EVENT_TYPES``): national
elections and referendums, constitutional deadlines and term limits,
ceasefire and peace-agreement expiry or review dates, UN peacekeeping and
political mission mandate ends and drawdowns, scheduled transitions of power.

Sources, each a document with a date and a URL:

* ``crisiswatch``  Fred's own CrisisWatch entries (``crisiswatch_entries``).
  Known from the 10th of the month after the edition (ICG publishes by then:
  ``crisiswatch.EDITION_PUBLISHED_BY_DAY``). URL: the CrisisWatch database
  page for the country and edition.
* ``unsc_forecast`` (answers 403 to GitHub's runners on every page, measured on
  5 Dec 2026; kept for a run from elsewhere) Security Council Report's Monthly Forecast for month M
  (``https://www.securitycouncilreport.org/monthly-forecast/YYYY-MM/``), which
  names the mandates expiring and the reviews due. Known from the 1st of M (it
  is published on the last working day of M-1).
* ``election_calendar`` Wikipedia's "National electoral calendar YYYY" pages
  (CC BY-SA), read through the MediaWiki API. The page gives the event date
  only, not when it was first scheduled, so a row is marked known three months
  before its date (``ELECTION_ASSUMED_LEAD_DAYS``), as the prompt directs, with
  ``date_first_known_basis = 'assumed_3_months'``.

A model may extract dates from text (role ``hazard_extraction``, the
Haiku-class transcriber the PA machine uses), but it transcribes only: every
row carries a quote, the quote must be found in the document sent, and the
date must be found in the quote (``quote_holds_date``). A row failing either
check is stored with ``quote_verified = FALSE`` and the scorer ignores it.
Spend is capped per run (``--max-usd``) and logged to ``llm_calls``
(phase ``hazard_extraction``, call type ``conflict_trigger_extraction``).
The extraction prompt is versioned and a document already extracted under the
same version is never sent again (``conflict_trigger_docs``).

CLI::

    python -m pythia.tools.conflict_triggers --db <duckdb> --sources crisiswatch,unsc_forecast,election_calendar \
        --since 2018-01 [--max-usd 15]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

PROMPT_VERSION = "triggers_v1"
EVENT_TYPES = ("election", "referendum", "constitutional_deadline", "ceasefire_expiry",
               "mandate_end", "transition_of_power")
ELECTION_ASSUMED_LEAD_DAYS = 92
CHUNK_CHARS = 18000
UNSC_URL = "https://www.securitycouncilreport.org/monthly-forecast/{ym}/"
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_PAGE = "National_electoral_calendar_{year}"
USER_AGENT = "Pythia-research/1.0 (humanitarian forecasting; non-commercial)"

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")

CallFn = Callable[[str], Tuple[str, Dict[str, Any], str]]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def ensure_tables(con) -> None:
    con.execute("""CREATE TABLE IF NOT EXISTS conflict_triggers (
        iso3 VARCHAR, event_type VARCHAR, scheduled_date DATE, date_precision VARCHAR,
        source_kind VARCHAR, source_url VARCHAR, quote VARCHAR, quote_verified BOOLEAN,
        date_first_known DATE, date_first_known_basis VARCHAR, document_date DATE,
        prompt_version VARCHAR, created_at TIMESTAMP,
        PRIMARY KEY (iso3, event_type, scheduled_date, source_url))""")
    con.execute("""CREATE TABLE IF NOT EXISTS conflict_trigger_docs (
        doc_key VARCHAR, prompt_version VARCHAR, source_kind VARCHAR, source_url VARCHAR,
        n_rows INTEGER, cost_usd DOUBLE, error VARCHAR, extracted_at TIMESTAMP,
        PRIMARY KEY (doc_key, prompt_version))""")


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def _norm(s: str) -> str:
    s = (s or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_in_text(quote: str, text: str) -> bool:
    q = _norm(quote)
    return bool(q) and q in _norm(text)


def quote_holds_date(quote: str, d: date, precision: str = "day") -> bool:
    """The quote names the date: its month (by name or number) and year, and
    its day for day precision. A year may be left implicit only where the
    month and day are given (CrisisWatch writes "on 24 June")."""
    q = _norm(quote)
    month = MONTHS[d.month - 1]
    has_month = month in q or month[:3] + " " in q or month[:3] + "." in q
    numeric = bool(re.search(rf"\b0?{d.day}[/.-]0?{d.month}[/.-](\d{{2}})?{d.year % 100:02d}\b", q)) or \
        d.isoformat() in q
    has_year = str(d.year) in q
    if numeric:
        return True
    if precision == "day":
        has_day = bool(re.search(rf"(?<!\d){d.day}(st|nd|rd|th)?(?!\d)", q))
        return has_month and has_day
    if precision == "month":
        return has_month and has_year
    return has_year


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

PROMPT = """You transcribe scheduled political and security events from a document. Do not infer or estimate.

Document: {source} ({doc_date}). Country context: {country}.

List every FUTURE-DATED or DATED scheduled event of these types that the text names with a date:
election, referendum, constitutional_deadline (term limits, constitutional deadlines), ceasefire_expiry
(ceasefire or peace-agreement expiry or review date), mandate_end (UN peacekeeping or political
mission mandate end or drawdown), transition_of_power (scheduled handover).

Return JSON only: {{"events": [{{"country_iso3": "XXX", "event_type": "...", "date": "YYYY-MM-DD",
"precision": "day|month|year", "quote": "the exact sentence or line from the text that states the date"}}]}}
Rules: the quote must be copied word for word from the text and must contain the date. Use precision
"month" (date YYYY-MM-01) when the text gives only a month, "year" (YYYY-01-01) when only a year.
Return {{"events": []}} when there are none.

TEXT:
{text}
"""


def parse_events(text: str) -> List[Dict[str, Any]]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return []
    out = []
    for e in obj.get("events") or []:
        if not isinstance(e, dict):
            continue
        typ = str(e.get("event_type") or "").strip().lower()
        iso = str(e.get("country_iso3") or "").strip().upper()
        try:
            d = date.fromisoformat(str(e.get("date"))[:10])
        except ValueError:
            continue
        prec = str(e.get("precision") or "day").lower()
        if typ not in EVENT_TYPES or len(iso) != 3 or prec not in ("day", "month", "year"):
            continue
        out.append({"iso3": iso, "event_type": typ, "date": d, "precision": prec,
                    "quote": str(e.get("quote") or "")[:600]})
    return out


def _default_call(prompt: str) -> Tuple[str, Dict[str, Any], str]:
    import asyncio

    from forecaster.providers import ModelSpec, call_chat_ms
    from pythia.llm_profiles import get_role_model, split_model_ref

    provider, model_id = split_model_ref(get_role_model("hazard_extraction"))
    spec = ModelSpec(name=model_id, provider=provider, model_id=model_id,
                     purpose="hazard_extraction", temperature=0.0)
    try:
        return asyncio.run(call_chat_ms(spec, prompt, temperature=0.0,
                                        prompt_key="pythia.conflict_triggers",
                                        component="ConflictTriggers", log_call=False,
                                        max_output_tokens=4000, timeout_sec=120.0))
    except Exception as exc:  # noqa: BLE001
        return "", {}, str(exc)


def _log_call(prompt: str, response: str, usage: Dict[str, Any], error: str, iso3: str) -> None:
    try:
        import asyncio

        from forecaster.llm_logging import log_forecaster_llm_call
        from pythia.llm_profiles import get_role_model, split_model_ref

        provider, model_id = split_model_ref(get_role_model("hazard_extraction"))
        asyncio.run(log_forecaster_llm_call(
            run_id=f"triggers_{date.today():%Y%m}", question_id="", prompt_text=prompt,
            model_name=model_id, provider=provider, model_id=model_id, phase="hazard_extraction",
            call_type="conflict_trigger_extraction", iso3=(iso3 or "").upper()[:3] or None,
            hazard_code="ACE", metric=None, response_text=response, usage=usage or {},
            error_text=error or None))
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[triggers] llm_calls row not written: %s", exc)


def _cost(usage: Mapping[str, Any]) -> float:
    """The call's cost: the usage's own figure, else priced from its tokens.
    ``call_chat_ms`` returns tokens and no price, so without the second branch
    the spend cap never binds (the first backfill recorded USD 0 for 1,647 calls)."""
    try:
        c = float(usage.get("cost_usd") or 0.0)
        if c > 0:
            return c
        from forecaster.providers import estimate_cost_usd
        from pythia.llm_profiles import get_role_model, split_model_ref

        _p, model_id = split_model_ref(get_role_model("hazard_extraction"))
        return float(estimate_cost_usd(model_id, dict(usage)) or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


class Budget:
    def __init__(self, max_usd: float):
        self.max_usd = max_usd
        self.spent = 0.0
        self.calls = 0

    def exhausted(self) -> bool:
        return self.max_usd > 0 and self.spent >= self.max_usd


def extract_document(con, *, doc_key: str, source_kind: str, source_url: str, text: str,
                     doc_date: date, country: str, known: Callable[[Dict[str, Any]], Tuple[date, str]],
                     budget: Budget, call: Optional[CallFn] = None) -> Dict[str, Any]:
    """Extract one document (chunked), verify, store. Skips a document already
    extracted under this prompt version."""
    ensure_tables(con)
    if con.execute("SELECT 1 FROM conflict_trigger_docs WHERE doc_key = ? AND prompt_version = ?",
                   [doc_key, PROMPT_VERSION]).fetchone():
        return {"status": "cached"}
    if budget.exhausted():
        return {"status": "budget"}
    fn = call or _default_call
    rows: List[Dict[str, Any]] = []
    cost, err = 0.0, ""
    for i in range(0, max(len(text), 1), CHUNK_CHARS):
        chunk = text[i:i + CHUNK_CHARS]
        prompt = PROMPT.format(source=source_kind, doc_date=doc_date.isoformat(), country=country, text=chunk)
        resp, usage, e = fn(prompt)
        budget.calls += 1
        c = _cost(usage)
        cost += c
        budget.spent += c
        if call is None:
            _log_call(prompt, resp, usage, e, country if len(country) == 3 else "")
        if e:
            err = e
            continue
        for ev in parse_events(resp):
            ev["verified"] = quote_in_text(ev["quote"], chunk) and quote_holds_date(ev["quote"], ev["date"], ev["precision"])
            rows.append(ev)
        if budget.exhausted():
            break
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    n = 0
    for ev in rows:
        k, basis = known(ev)
        con.execute(
            "INSERT OR IGNORE INTO conflict_triggers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [ev["iso3"], ev["event_type"], ev["date"], ev["precision"], source_kind, source_url,
             ev["quote"], ev["verified"], k, basis, doc_date, PROMPT_VERSION, now])
        n += 1
    if not err or rows:
        con.execute("INSERT OR REPLACE INTO conflict_trigger_docs VALUES (?,?,?,?,?,?,?,?)",
                    [doc_key, PROMPT_VERSION, source_kind, source_url, n, cost, err or None, now])
    return {"status": "error" if err and not rows else "ok", "rows": n, "cost_usd": cost, "error": err}


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def crisiswatch_documents(con, since: str) -> Iterable[Dict[str, Any]]:
    """One document per country and edition from ``crisiswatch_entries``."""
    try:
        rows = con.execute(
            "SELECT upper(iso3), year, month, summary, country_name FROM crisiswatch_entries "
            "WHERE summary IS NOT NULL AND length(summary) > 40 ORDER BY year, month, iso3").fetchall()
    except Exception:  # noqa: BLE001
        return []
    out = []
    for iso, y, m, text, name in rows:
        ed = f"{int(y):04d}-{int(m):02d}"
        if ed < since:
            continue
        nxt = date(int(y) + (int(m) // 12), int(m) % 12 + 1, 10)
        out.append({
            "doc_key": f"cw:{iso}:{ed}:{hashlib.sha1(text.encode()).hexdigest()[:10]}",
            "source_kind": "crisiswatch",
            "source_url": f"https://www.crisisgroup.org/crisiswatch/database?location%5B%5D={iso}&date_range=custom&from_month={int(m)}&from_year={int(y)}&to_month={int(m)}&to_year={int(y)}",
            "text": str(text), "doc_date": date(int(y), int(m), 1), "country": iso,
            "known_from": nxt,
        })
    return out


def _http_get(url: str, params: Optional[dict] = None, timeout: int = 60) -> str:
    import requests

    r = requests.get(url, params=params, timeout=timeout,
                     headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/json"})
    r.raise_for_status()
    return r.text


def html_text(html: str) -> str:
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for t in soup(["script", "style", "nav", "header", "footer"]):
            t.decompose()
        main = soup.find("main") or soup.find("article") or soup
        return re.sub(r"\n\s*\n+", "\n", main.get_text("\n"))
    except Exception:  # noqa: BLE001
        return re.sub(r"<[^>]+>", " ", html)


def unsc_documents(months: Sequence[str], get: Callable[[str], str] = _http_get) -> Iterable[Dict[str, Any]]:
    for ym in months:
        url = UNSC_URL.format(ym=ym)
        try:
            text = html_text(get(url))
        except Exception as exc:  # noqa: BLE001
            LOG.warning("[triggers] Security Council Report %s not read: %s", ym, exc)
            continue
        if len(text) < 500:
            continue
        yield {"doc_key": f"unsc:{ym}:{hashlib.sha1(text.encode()).hexdigest()[:10]}",
               "source_kind": "unsc_forecast", "source_url": url, "text": text,
               "doc_date": date(int(ym[:4]), int(ym[5:7]), 1), "country": "several",
               "known_from": date(int(ym[:4]), int(ym[5:7]), 1)}


def election_documents(years: Sequence[int], get: Callable[..., str] = _http_get) -> Iterable[Dict[str, Any]]:
    for y in years:
        page = WIKI_PAGE.format(year=y)
        try:
            raw = get(WIKI_API, params={"action": "parse", "page": page, "prop": "text",
                                        "redirects": "1", "format": "json", "formatversion": "2"})
            obj = json.loads(raw)
            if "parse" not in obj:
                raise RuntimeError((obj.get("error") or {}).get("code") or "no parse in answer")
            html = obj["parse"]["text"]
        except Exception as exc:  # noqa: BLE001
            LOG.warning("[triggers] election calendar %s not read: %s", y, exc)
            continue
        text = html_text(html)
        yield {"doc_key": f"wiki:{page}:{hashlib.sha1(text.encode()).hexdigest()[:10]}",
               "source_kind": "election_calendar",
               "source_url": f"https://en.wikipedia.org/wiki/{page}", "text": text,
               "doc_date": date(y, 1, 1), "country": "several", "known_from": None}


def known_rule(doc: Mapping[str, Any]) -> Callable[[Dict[str, Any]], Tuple[date, str]]:
    def known(ev: Dict[str, Any]) -> Tuple[date, str]:
        if doc.get("known_from") is not None:
            return doc["known_from"], f"{doc['source_kind']}_publication"
        return ev["date"] - timedelta(days=ELECTION_ASSUMED_LEAD_DAYS), "assumed_3_months"
    return known


def run(con, *, sources: Sequence[str], since: str, max_usd: float, today: Optional[date] = None,
        call: Optional[CallFn] = None, get: Optional[Callable[..., str]] = None,
        deadline: Optional[float] = None) -> Dict[str, Any]:
    ensure_tables(con)
    today = today or datetime.now(timezone.utc).date()
    budget = Budget(max_usd)
    docs: List[Dict[str, Any]] = []
    if "crisiswatch" in sources:
        docs += list(crisiswatch_documents(con, since))
    if "unsc_forecast" in sources:
        months, ym = [], since
        last = f"{today.year:04d}-{today.month:02d}"
        while ym <= last:
            months.append(ym)
            y, m = int(ym[:4]), int(ym[5:7])
            ym = f"{y + m // 12:04d}-{m % 12 + 1:02d}"
        docs += list(unsc_documents(months, get or _http_get))
    if "election_calendar" in sources:
        docs += list(election_documents(range(int(since[:4]), today.year + 2), get or _http_get))
    out: Dict[str, Any] = {"documents": len(docs), "by_source": {}, "stopped": None}
    for doc in docs:
        if deadline is not None and time.time() > deadline:
            out["stopped"] = "wall_clock"
            break
        if budget.exhausted():
            out["stopped"] = "budget"
            break
        r = extract_document(con, doc_key=doc["doc_key"], source_kind=doc["source_kind"],
                             source_url=doc["source_url"], text=doc["text"], doc_date=doc["doc_date"],
                             country=doc["country"], known=known_rule(doc), budget=budget, call=call)
        s = out["by_source"].setdefault(doc["source_kind"], {"ok": 0, "cached": 0, "error": 0, "rows": 0})
        s[r["status"] if r["status"] in s else "error"] = s.get(r["status"], 0) + 1
        s["rows"] += int(r.get("rows") or 0)
    out["calls"] = budget.calls
    out["cost_usd"] = round(budget.spent, 4)
    out["rows_total"] = con.execute("SELECT COUNT(*) FROM conflict_triggers").fetchone()[0]
    out["rows_verified"] = con.execute(
        "SELECT COUNT(*) FROM conflict_triggers WHERE quote_verified").fetchone()[0]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    from resolver.common.logs import env_log_level

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--sources", default="crisiswatch,unsc_forecast,election_calendar")
    ap.add_argument("--since", default=None, help="first month (YYYY-MM); default the last 3 months")
    ap.add_argument("--max-usd", type=float, default=5.0)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--summary-out")
    args = ap.parse_args(argv)
    logging.basicConfig(level=env_log_level())
    import duckdb

    today = datetime.now(timezone.utc).date()
    since = args.since
    if not since:
        y, m = today.year, today.month - 3
        while m < 1:
            y, m = y - 1, m + 12
        since = f"{y:04d}-{m:02d}"
    con = duckdb.connect(args.db.replace("duckdb:///", ""))
    deadline = time.time() + args.max_minutes * 60 if args.max_minutes else None
    try:
        out = run(con, sources=[s.strip() for s in args.sources.split(",") if s.strip()],
                  since=since, max_usd=args.max_usd, deadline=deadline)
    except Exception as exc:  # noqa: BLE001
        print(f"::error title=Conflict triggers::{exc!r}")
        return 1
    finally:
        con.close()
    text = json.dumps(out, indent=1, default=str)
    if args.summary_out:
        Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
