# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Local-language news on new fighting, live only (Dec 2026, prompt 10 Part B5).

Each forecast run, for the ``TOP_N`` (15) countries the uncertainty routing
ranks highest among the epoch's ACE/FATALITIES questions, the grounding search
(Brave) is run in the country's main languages with the country's own search
region, over the last ``RECENCY_DAYS`` (14). A cheap model (role
``local_news_signal``, Haiku-class) reads the results and lists reports of new
fighting, new armed actors, or attacks in new areas, each with the result's
URL and a line quoted from its title or snippet. Code keeps an item only when
its URL is one of the results and its quote is found in that result's text
(the prompt 8 rule for model-read evidence); the rest are counted as
rejected. The country's count of verified reports is the signal.

There is no history: it runs from the next forecast run, is stored in
``local_news_signal`` (excluded from the release: it holds third-party
quotes) and is scored once its target months resolve (register
``local_news_signal``). It reaches no prompt and no forecast. Spend is capped
at ``PYTHIA_LOCAL_NEWS_MAX_USD`` (3) a run, Brave queries included.

CLI: ``python -m pythia.tools.local_news_signal --db <duckdb> [--max-usd 3] [--out <json>]``
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import unicodedata
from datetime import date, datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

TABLE = "local_news_signal"
ROLE = "local_news_signal"
TOP_N = 15
RECENCY_DAYS = 14
MAX_RESULTS = 12
BRAVE_COST_USD = 0.005
DEFAULT_MAX_USD = 3.0
PROMPT_VERSION = "local_news_v1"

#: Main languages per country: (Brave search_lang or None where Brave does not
#: support the language, the words searched). English is not listed: the
#: grounding search already reads English.
_WORDS = {
    "fr": "combats affrontements attaque groupe armé",
    "ar": "اشتباكات هجوم قتال مسلحين",
    "es": "enfrentamientos ataque combates grupo armado",
    "pt": "confrontos ataque combates grupo armado",
    "ru": "бои столкновения нападение обстрел",
    "uk": "бої обстріл атака наступ",
    "tr": "çatışma saldırı silahlı grup",
    "fa": "درگیری حمله مسلحانه",
    "am": "ውጊያ ጥቃት ታጣቂ",
    "so": "dagaal weerar maleeshiyaad",
    "ha": "hari fada 'yan bindiga",
    "my": "တိုက်ပွဲ တိုက်ခိုက်",
    "ur": "جھڑپ حملہ مسلح",
    "ps": "نښته برید وسله وال",
    "sw": "mapigano shambulio wanamgambo",
    "hi": "झड़प हमला हथियारबंद",
    "bn": "সংঘর্ষ হামলা সশস্ত্র",
    "he": "קרבות התקפה",
}
_BRAVE_LANGS = {"fr", "ar", "es", "ru", "uk", "tr", "hi", "bn", "he", "pt"}
LANGS: Dict[str, Tuple[str, ...]] = {
    "AFG": ("fa", "ps"), "BFA": ("fr",), "BDI": ("fr",), "CAF": ("fr",), "CMR": ("fr",), "COD": ("fr", "sw"),
    "COG": ("fr",), "CIV": ("fr",), "DZA": ("ar", "fr"), "EGY": ("ar",), "ETH": ("am",), "HTI": ("fr",),
    "IRN": ("fa",), "IRQ": ("ar",), "ISR": ("he", "ar"), "LBN": ("ar",), "LBY": ("ar",), "MLI": ("fr",),
    "MOZ": ("pt",), "MMR": ("my",), "NER": ("fr", "ha"), "NGA": ("ha",), "PAK": ("ur",), "PSE": ("ar",),
    "SDN": ("ar",), "SOM": ("so", "ar"), "SSD": ("ar",), "SYR": ("ar",), "TCD": ("fr", "ar"), "TUR": ("tr",),
    "UKR": ("uk", "ru"), "RUS": ("ru",), "YEM": ("ar",), "COL": ("es",), "MEX": ("es",), "VEN": ("es",),
    "ECU": ("es",), "PER": ("es",), "HND": ("es",), "GTM": ("es",), "SLV": ("es",), "NIC": ("es",),
    "BRA": ("pt",), "KEN": ("sw",), "TZA": ("sw",), "IND": ("hi",), "BGD": ("bn",), "BEN": ("fr",),
    "TGO": ("fr",), "GIN": ("fr",), "SEN": ("fr",), "MRT": ("ar", "fr"), "TUN": ("ar", "fr"),
    "MAR": ("ar", "fr"), "JOR": ("ar",), "SAU": ("ar",), "AZE": ("ru",), "ARM": ("ru",), "GEO": ("ru",),
}
#: ISO3 -> Brave's two-letter search region, for the countries above.
def _iso2(iso3: str) -> Optional[str]:
    try:
        import pycountry

        c = pycountry.countries.get(alpha_3=iso3)
        return c.alpha_2 if c else None
    except Exception:  # noqa: BLE001
        return None


SearchFn = Callable[[str, Optional[str], Optional[str]], List[Dict[str, str]]]
CallFn = Callable[[str], Tuple[str, Dict[str, Any], str]]


def ensure_table(con) -> None:
    con.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE} (
        epoch VARCHAR, iso3 VARCHAR, lang VARCHAR, routing_rank INTEGER, n_results INTEGER,
        n_reports INTEGER, n_rejected INTEGER, items_json VARCHAR, cost_usd DOUBLE,
        prompt_version VARCHAR, status VARCHAR, created_at TIMESTAMP, is_test BOOLEAN)""")


# ---------------------------------------------------------------------------
# choosing the countries
# ---------------------------------------------------------------------------
def top_countries(con, *, n: int = TOP_N, known_at: Optional[date] = None) -> Tuple[Optional[str], List[str]]:
    """(epoch window month, the ``n`` most uncertain countries among the newest
    epoch's ACE/FATALITIES questions, by the chosen routing rule)."""
    from pythia.tools import ace_routing as ar

    row = con.execute(
        "SELECT MAX(substr(CAST(window_start_date AS VARCHAR), 1, 7)) FROM questions "
        "WHERE upper(hazard_code) = 'ACE' AND upper(metric) = 'FATALITIES'").fetchone()
    epoch = row[0] if row else None
    if not epoch:
        return None, []
    isos = [str(r[0]).upper() for r in con.execute(
        "SELECT DISTINCT iso3 FROM questions WHERE upper(hazard_code) = 'ACE' AND upper(metric) = 'FATALITIES' "
        "AND substr(CAST(window_start_date AS VARCHAR), 1, 7) = ?", [epoch]).fetchall()]
    known_at = known_at or datetime.now(timezone.utc).date()
    rows = []
    for iso in sorted(isos):
        try:
            sig = ar.signals_for(con, iso, epoch, known_at)
        except Exception:  # noqa: BLE001
            sig = None
        if sig:
            rows.append({"iso3": iso, **sig})
    if not rows:
        return epoch, []
    sc = ar.scores(rows, ar.CHOSEN_RULE)
    order = sorted(range(len(rows)), key=lambda i: -sc[i])
    return epoch, [rows[i]["iso3"] for i in order[:n]]


# ---------------------------------------------------------------------------
# search, read, verify
# ---------------------------------------------------------------------------
def default_search(query: str, lang: Optional[str], country: Optional[str]) -> List[Dict[str, str]]:
    from pythia.web_research.backends.brave_search import fetch_via_brave_search

    pack = fetch_via_brave_search(query, recency_days=RECENCY_DAYS, include_structural=False, timeout_sec=30,
                                  max_results=MAX_RESULTS, search_lang=lang, country=country, max_queries=1)
    return [{"url": s.url, "title": s.title or "", "snippet": s.summary or "", "date": s.date or ""}
            for s in (pack.sources or [])]


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"\s+", " ", t).strip()


def build_prompt(country: str, lang: str, results: Sequence[Mapping[str, str]]) -> str:
    lines = [
        f"You read search results in the local language about {country}, from the last {RECENCY_DAYS} days.",
        "List every result that reports NEW fighting, a NEW armed group or actor, or an attack in an area "
        "not usually hit. Ignore commentary, history and anything outside the country.",
        "For each, give the result's URL exactly as listed, a short line copied WORD FOR WORD from that "
        "result's title or snippet, the date if the result states one (YYYY-MM-DD), and the kind.",
        'Answer JSON only: {"reports": [{"url": "...", "quote": "...", "date": "...", '
        '"kind": "new_fighting|new_armed_actor|attack_new_area"}]}. Give {"reports": []} when none qualify.',
        "",
        "RESULTS:",
    ]
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] URL: {r.get('url')}\nTitle: {r.get('title')}\nSnippet: {r.get('snippet')}\n")
    return "\n".join(lines)


def verify(answer: str, results: Sequence[Mapping[str, str]]) -> Tuple[List[Dict[str, Any]], int]:
    """(verified items, rejected count). An item stands only when its URL is a
    listed result and its quote is in that result's title or snippet."""
    try:
        txt = answer.strip()
        if txt.startswith("```"):
            txt = txt.strip("`").split("\n", 1)[1] if "\n" in txt else txt
        start, end = txt.find("{"), txt.rfind("}")
        obj = json.loads(txt[start:end + 1]) if start >= 0 else {}
    except (ValueError, TypeError):
        return [], 0
    by_url = {str(r.get("url")): _norm(f"{r.get('title', '')} {r.get('snippet', '')}") for r in results}
    ok, bad = [], 0
    seen = set()
    for it in obj.get("reports") or []:
        url, quote = str((it or {}).get("url") or ""), str((it or {}).get("quote") or "")
        q = _norm(quote)
        if url in by_url and len(q) >= 8 and q in by_url[url] and url not in seen:
            seen.add(url)
            ok.append({"url": url, "quote": quote[:300], "date": str(it.get("date") or "")[:10],
                       "kind": str(it.get("kind") or "")[:40]})
        else:
            bad += 1
    return ok, bad


def _model() -> Tuple[str, str]:
    from pythia.llm_profiles import get_role_model, split_model_ref

    return split_model_ref(get_role_model(ROLE))


def default_call(prompt: str) -> Tuple[str, Dict[str, Any], str]:
    import asyncio

    from forecaster.providers import ModelSpec, call_chat_ms

    provider, model_id = _model()
    spec = ModelSpec(name=model_id, provider=provider, model_id=model_id, purpose=ROLE, temperature=0.0)
    try:
        return asyncio.run(call_chat_ms(spec, prompt, temperature=0.0, prompt_key=f"pythia.{ROLE}",
                                        component="LocalNewsSignal", log_call=False,
                                        max_output_tokens=2000, timeout_sec=90.0))
    except Exception as exc:  # noqa: BLE001
        return "", {}, str(exc)


def _cost(usage: Mapping[str, Any]) -> float:
    try:
        c = float(usage.get("cost_usd") or 0.0)
        if c > 0:
            return c
        from forecaster.providers import estimate_cost_usd

        return float(estimate_cost_usd(_model()[1], dict(usage)) or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


def _log(prompt: str, answer: str, usage: Mapping[str, Any], error: str, iso3: str, epoch: str) -> None:
    try:
        import asyncio

        from forecaster.llm_logging import log_forecaster_llm_call

        provider, model_id = _model()
        asyncio.run(log_forecaster_llm_call(
            run_id=f"local_news_{epoch}", question_id="", prompt_text=prompt, model_name=model_id,
            provider=provider, model_id=model_id, phase="escalation", call_type="local_news_signal",
            iso3=iso3, hazard_code="ACE", metric=None, response_text=answer, usage=dict(usage or {}),
            error_text=error or None))
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[local-news] llm_calls row not written: %s", exc)


def run(con, *, max_usd: float = DEFAULT_MAX_USD, search: Optional[SearchFn] = None,
        call: Optional[CallFn] = None, log_calls: bool = True, known_at: Optional[date] = None) -> Dict[str, Any]:
    from pythia.test_mode import is_test_mode

    ensure_table(con)
    search = search or default_search
    call = call or default_call
    epoch, countries = top_countries(con, known_at=known_at)
    spent = 0.0
    out: Dict[str, Any] = {"epoch": epoch, "countries": countries, "rows": [], "stopped_by": None}
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for rank, iso in enumerate(countries, 1):
        langs = LANGS.get(iso, ())
        if not langs:
            out["rows"].append({"iso3": iso, "status": "no_language_listed"})
            continue
        for lang in langs:
            if max_usd > 0 and spent >= max_usd:
                out["stopped_by"] = f"spend cap USD {max_usd}"
                break
            words = _WORDS.get(lang)
            if not words:
                continue
            try:
                results = search(words, lang if lang in _BRAVE_LANGS else None, _iso2(iso))
            except Exception as exc:  # noqa: BLE001
                results, status = [], f"search_failed:{type(exc).__name__}"
            else:
                status = "ok"
            spent += BRAVE_COST_USD
            items, rejected, cost = [], 0, 0.0
            if results:
                prompt = build_prompt(iso, lang, results)
                answer, usage, err = call(prompt)
                cost = _cost(usage)
                spent += cost
                if log_calls:
                    _log(prompt, answer, usage, err, iso, epoch or "")
                if err:
                    status = "model_failed"
                else:
                    items, rejected = verify(answer, results)
            con.execute(f"INSERT INTO {TABLE} VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        [epoch, iso, lang, rank, len(results), len(items), rejected, json.dumps(items),
                         cost + BRAVE_COST_USD, PROMPT_VERSION, status, now, bool(is_test_mode())])
            out["rows"].append({"iso3": iso, "lang": lang, "results": len(results), "reports": len(items),
                                "rejected": rejected, "status": status})
        if out["stopped_by"]:
            break
    out["spent_usd"] = round(spent, 4)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--max-usd", type=float, default=float(os.getenv("PYTHIA_LOCAL_NEWS_MAX_USD", DEFAULT_MAX_USD)))
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    con = duckdb.connect(args.db.replace("duckdb:///", ""))
    try:
        out = run(con, max_usd=args.max_usd)
    except Exception as exc:  # noqa: BLE001
        out = {"error": repr(exc)}
        print(f"::warning title=Local news signal::{exc!r}")
    finally:
        con.close()
    text = json.dumps(out, indent=1, default=str)
    if args.out:
        from pathlib import Path

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text[:3000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
