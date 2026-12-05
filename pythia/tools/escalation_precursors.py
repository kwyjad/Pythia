# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Precursor coding by a model (Dec 2026, prompt 9 Part B).

A fixed checklist per country and month, answered ``yes``, ``no`` or
``not_stated``; each ``yes`` carries a quote copied from the source and the
date it is about. Sources: the month's CrisisWatch entry
(``crisiswatch_entries.summary``) and, for live months, the horizon
scanner's grounded evidence for ACE (``hs_hazard_tail_packs``).

**The check.** A ``yes`` stands only when (1) the quote is found in the
source text, normalised for case, spaces and typographic quotes, and (2) the
date it is about falls inside the month: the quote names a day and month (or
a numeric date) inside the month, or the quote names none and the source
itself is dated to the month (a CrisisWatch entry is the month's own
record). Anything else is stored as ``not_stated`` with the reason, so a
failed check never reads as a "no".

**Models.** Role ``escalation_precursors`` (Haiku-class) codes; role
``escalation_precursors_check`` (a different family) codes a sample of 100
items for the agreement check (``agreement``). The cheapest model that passes
the check is the role's default; ``--check`` reports agreement per item.

**Leakage.** A model reading old text may know what came next. The coder
accepts only claims stated in the text, and ``contamination`` compares the
coded features' value (log loss added beside the reference pool, and the
event rate when a precursor is present against absent) on editions before
and after the coding model's documented training-data cutoff
(``llm.knowledge_cutoffs`` in config). Clearly higher value before the cutoff
means the history is contaminated, and evaluation uses post-cutoff months only.

**Features** (``cw:<item>``, ``cw:count``): from the edition of month M-1,
known on the 13th of M (CrisisWatch publishes by the 10th). Read by
``escalation_features.precursors_group``; the screen's second version adds
them.

CLI::

    python -m pythia.tools.escalation_precursors code --db <duckdb> [--since 2021-12] [--max-usd 5]
    python -m pythia.tools.escalation_precursors check --db <duckdb> [--n 100] [--max-usd 2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import time
from datetime import date, datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythia.tools.conflict_triggers import MONTHS, _norm, quote_in_text

LOG = logging.getLogger(__name__)

PROMPT_VERSION = "precursors_v1"
ROLE = "escalation_precursors"
CHECK_ROLE = "escalation_precursors_check"
CHECKLIST: Dict[str, str] = {
    "new_armed_actor": "a new armed actor (group, militia, foreign force) became active in the country",
    "mobilisation": "mobilisation, troop build-up or troop movement was reported",
    "ceasefire_broken": "a ceasefire or peace deal was broken, violated, suspended or abandoned",
    "disputed_transition": "an election, vote or transfer of power was disputed",
    "mission_leaving": "a peacekeeping mission or external force left, began leaving or was told to leave",
    "capital_attack": "the capital or a major city was attacked",
    "territory_seized": "an armed group seized or captured territory, a town or a base",
    "incitement": "leaders or commanders called for violence or war",
}
ANSWERS = ("yes", "no", "not_stated")
MAX_SOURCE_CHARS = 12000

CallFn = Callable[[str], Tuple[str, Dict[str, Any], str]]

PROMPT = """You code a fixed checklist from ONE source text about {country} for the month {month}.
Answer only from the text. Do not use anything you know from elsewhere, and do not infer what happened later.

For each item answer "yes" only if the text states it happened in {month}; "no" only if the text states it did not;
otherwise "not_stated". For every "yes" copy the exact words from the text that state it (one sentence or less)
and give the date it is about (YYYY-MM-DD, or YYYY-MM-01 when the text gives no day).

Items:
{items}

Return JSON only:
{{"items": {{"<item>": {{"answer": "yes|no|not_stated", "quote": "...", "date": "YYYY-MM-DD"}}}}}}

TEXT ({source}, dated {month}):
{text}
"""


def ensure_tables(con) -> None:
    con.execute("""CREATE TABLE IF NOT EXISTS escalation_precursors (
        iso3 TEXT NOT NULL, month TEXT NOT NULL, item TEXT NOT NULL, source TEXT NOT NULL,
        answer TEXT, raw_answer TEXT, quote TEXT, stated_date DATE, verified BOOLEAN,
        verify_reason TEXT, model_id TEXT, prompt_version TEXT, known_at DATE,
        created_at TIMESTAMP,
        PRIMARY KEY (iso3, month, item, source, model_id, prompt_version))""")
    con.execute("""CREATE TABLE IF NOT EXISTS escalation_precursor_docs (
        doc_key TEXT NOT NULL, model_id TEXT NOT NULL, prompt_version TEXT NOT NULL,
        iso3 TEXT, month TEXT, source TEXT, n_yes INTEGER, n_verified INTEGER, cost_usd DOUBLE,
        error_text TEXT, created_at TIMESTAMP,
        PRIMARY KEY (doc_key, model_id, prompt_version))""")


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

def _month_bounds(month: str) -> Tuple[date, date]:
    y, m = int(month[:4]), int(month[5:7])
    start = date(y, m, 1)
    end = date(y + (m // 12), m % 12 + 1, 1)
    return start, end


def date_in_month(d: Optional[date], month: str) -> bool:
    if d is None:
        return False
    a, b = _month_bounds(month)
    return a <= d < b


def quote_names_a_date(quote: str) -> bool:
    q = _norm(quote)
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b", q):
        return True
    for mname in MONTHS:
        if re.search(rf"\b\d{{1,2}}(st|nd|rd|th)?\s+{mname[:3]}|{mname[:3]}[a-z]*\.?\s+\d{{1,2}}\b", q):
            return True
    return False


def quote_dates_in_month(quote: str, month: str) -> bool:
    """Whether some day-and-month the quote names lies inside ``month``."""
    q = _norm(quote)
    y, m = int(month[:4]), int(month[5:7])
    mname = MONTHS[m - 1]
    if re.search(rf"\b\d{{1,2}}(st|nd|rd|th)?\s+{mname[:3]}|{mname[:3]}[a-z]*\.?\s+\d{{1,2}}\b", q):
        return True
    return bool(re.search(rf"\b{y}-{m:02d}-\d{{2}}\b", q))


def verify(item: Mapping[str, Any], source_text: str, month: str, source_dated_to_month: bool) -> Tuple[bool, str]:
    quote = str(item.get("quote") or "")
    if not quote.strip():
        return False, "no_quote"
    if not quote_in_text(quote, source_text):
        return False, "quote_not_in_source"
    d = item.get("date")
    if not date_in_month(d, month):
        return False, "stated_date_outside_month"
    if quote_names_a_date(quote):
        return (True, "quote_dated") if quote_dates_in_month(quote, month) else (False, "quote_dated_outside_month")
    if source_dated_to_month:
        return True, "source_dated_to_month"
    return False, "no_date_in_quote_or_source"


def parse(text: str) -> Dict[str, Dict[str, Any]]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    items = obj.get("items") if isinstance(obj, dict) else None
    if not isinstance(items, dict):
        return {}
    for key in CHECKLIST:
        v = items.get(key)
        if not isinstance(v, dict):
            continue
        ans = str(v.get("answer") or "").strip().lower().replace(" ", "_")
        if ans not in ANSWERS:
            ans = "not_stated"
        try:
            d = date.fromisoformat(str(v.get("date") or "")[:10])
        except ValueError:
            d = None
        out[key] = {"answer": ans, "quote": str(v.get("quote") or "")[:600], "date": d}
    return out


# ---------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------

def _model_of(role: str) -> Tuple[str, str]:
    from pythia.llm_profiles import get_role_model, split_model_ref

    return split_model_ref(get_role_model(role))


def default_call(role: str = ROLE) -> CallFn:
    def call(prompt: str) -> Tuple[str, Dict[str, Any], str]:
        import asyncio

        from forecaster.providers import ModelSpec, call_chat_ms

        provider, model_id = _model_of(role)
        spec = ModelSpec(name=model_id, provider=provider, model_id=model_id, purpose=role, temperature=0.0)
        try:
            return asyncio.run(call_chat_ms(spec, prompt, temperature=0.0, prompt_key=f"pythia.{role}",
                                            component="EscalationPrecursors", log_call=False,
                                            max_output_tokens=3000, timeout_sec=120.0))
        except Exception as exc:  # noqa: BLE001
            return "", {}, str(exc)
    return call


def _log(role: str, prompt: str, response: str, usage: Mapping[str, Any], error: str, iso3: str) -> None:
    try:
        import asyncio

        from forecaster.llm_logging import log_forecaster_llm_call

        provider, model_id = _model_of(role)
        asyncio.run(log_forecaster_llm_call(
            run_id=f"precursors_{date.today():%Y%m}", question_id="", prompt_text=prompt,
            model_name=model_id, provider=provider, model_id=model_id, phase="hazard_extraction",
            call_type="escalation_precursor_coding", iso3=(iso3 or "").upper()[:3] or None,
            hazard_code="ACE", metric=None, response_text=response, usage=dict(usage or {}),
            error_text=error or None))
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[precursors] llm_calls row not written: %s", exc)


def _cost(role: str, usage: Mapping[str, Any]) -> float:
    try:
        c = float(usage.get("cost_usd") or 0.0)
        if c > 0:
            return c
        from forecaster.providers import estimate_cost_usd

        return float(estimate_cost_usd(_model_of(role)[1], dict(usage)) or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


class Budget:
    def __init__(self, max_usd: float):
        self.max_usd, self.spent, self.calls = float(max_usd), 0.0, 0

    def exhausted(self) -> bool:
        return self.max_usd > 0 and self.spent >= self.max_usd


# ---------------------------------------------------------------------------
# Sources and coding
# ---------------------------------------------------------------------------

def known_at(month: str) -> date:
    """A CrisisWatch edition of month M is read from the 10th of M+1."""
    y, m = int(month[:4]), int(month[5:7])
    return date(y + (m // 12), m % 12 + 1, 10)


def sources(con, since: str = "2000-01", until: str = "9999-12") -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        rows = con.execute(
            "SELECT upper(iso3), year, month, summary FROM crisiswatch_entries "
            "WHERE summary IS NOT NULL AND length(summary) > 40 ORDER BY year, month, iso3").fetchall()
    except Exception:  # noqa: BLE001
        rows = []
    for iso, y, m, text in rows:
        ym = f"{int(y):04d}-{int(m):02d}"
        if since <= ym <= until:
            out.append({"iso3": iso, "month": ym, "source": "crisiswatch", "text": str(text),
                        "dated_to_month": True,
                        "doc_key": f"cw:{iso}:{ym}:{hashlib.sha1(str(text).encode()).hexdigest()[:10]}"})
    try:
        rows = con.execute(
            "SELECT upper(p.iso3), substr(CAST(h.generated_at AS VARCHAR), 1, 7), p.report_markdown "
            "FROM hs_hazard_tail_packs p JOIN hs_runs h ON h.hs_run_id = p.hs_run_id "
            "WHERE upper(p.hazard_code) = 'ACE' AND NOT COALESCE(p.is_test, FALSE) "
            "AND p.report_markdown IS NOT NULL").fetchall()
    except Exception:  # noqa: BLE001
        rows = []
    for iso, ym, text in rows:
        if ym and since <= ym <= until:
            out.append({"iso3": iso, "month": ym, "source": "hs_grounding", "text": str(text),
                        "dated_to_month": False,
                        "doc_key": f"hs:{iso}:{ym}:{hashlib.sha1(str(text).encode()).hexdigest()[:10]}"})
    return out


def code_document(con, doc: Mapping[str, Any], *, budget: Budget, call: Optional[CallFn] = None,
                  role: str = ROLE, store: bool = True) -> Dict[str, Any]:
    """Code one source; verify every yes; store (unless ``store`` is False)."""
    ensure_tables(con)
    model_id = _model_of(role)[1]
    if store and con.execute(
            "SELECT 1 FROM escalation_precursor_docs WHERE doc_key = ? AND model_id = ? AND prompt_version = ?",
            [doc["doc_key"], model_id, PROMPT_VERSION]).fetchone():
        return {"status": "cached"}
    if budget.exhausted():
        return {"status": "budget"}
    fn = call or default_call(role)
    items = "\n".join(f"- {k}: {v}" for k, v in CHECKLIST.items())
    text = doc["text"][:MAX_SOURCE_CHARS]
    prompt = PROMPT.format(country=doc["iso3"], month=doc["month"], items=items, source=doc["source"], text=text)
    resp, usage, err = fn(prompt)
    budget.calls += 1
    cost = _cost(role, usage)
    budget.spent += cost
    if call is None:
        _log(role, prompt, resp, usage, err, doc["iso3"])
    parsed = parse(resp) if not err else {}
    coded: Dict[str, Dict[str, Any]] = {}
    for key in CHECKLIST:
        it = parsed.get(key) or {"answer": "not_stated", "quote": "", "date": None}
        raw = it["answer"]
        ok, reason = (True, "") if raw != "yes" else verify(it, text, doc["month"], doc["dated_to_month"])
        ans = raw if (raw != "yes" or ok) else "not_stated"
        coded[key] = {"answer": ans, "raw_answer": raw, "quote": it["quote"], "date": it["date"],
                      "verified": bool(raw == "yes" and ok), "reason": reason or None}
    if store:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        for key, c in coded.items():
            con.execute("INSERT OR REPLACE INTO escalation_precursors VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        [doc["iso3"], doc["month"], key, doc["source"], c["answer"], c["raw_answer"], c["quote"],
                         c["date"], c["verified"], c["reason"], model_id, PROMPT_VERSION, known_at(doc["month"]), now])
        if not err or parsed:
            con.execute("INSERT OR REPLACE INTO escalation_precursor_docs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        [doc["doc_key"], model_id, PROMPT_VERSION, doc["iso3"], doc["month"], doc["source"],
                         sum(1 for c in coded.values() if c["raw_answer"] == "yes"),
                         sum(1 for c in coded.values() if c["verified"]), cost, err or None, now])
    return {"status": "error" if err and not parsed else "ok", "coded": coded, "cost_usd": cost, "error": err}


def run(con, *, since: str = "2000-01", until: str = "9999-12", max_usd: float = 5.0,
        call: Optional[CallFn] = None) -> Dict[str, Any]:
    budget = Budget(max_usd)
    out = {"documents": 0, "cached": 0, "coded": 0, "errors": 0, "budget_stopped": False}
    for doc in sources(con, since, until):
        out["documents"] += 1
        r = code_document(con, doc, budget=budget, call=call)
        if r["status"] == "budget":
            out["budget_stopped"] = True
            break
        out[{"cached": "cached", "ok": "coded"}.get(r["status"], "errors")] += 1
    out.update({"calls": budget.calls, "cost_usd": budget.spent})
    return out


# ---------------------------------------------------------------------------
# Agreement (step 4) and contamination (step 5)
# ---------------------------------------------------------------------------

def agreement(con, *, n_items: int = 100, max_usd: float = 2.0, call: Optional[CallFn] = None,
              seed: int = 20261205, max_minutes: float = 0.0, max_docs: int = 0) -> Dict[str, Any]:
    """Re-code a seeded sample of coded documents with the check model and
    compare the two answers, item by item, until ``n_items`` items with a
    yes from either model have been compared (every item of a document is
    compared, so the per-item counts carry the no/not_stated agreements too)."""
    ensure_tables(con)
    model_id = _model_of(ROLE)[1]
    keys = [r[0] for r in con.execute(
        "SELECT DISTINCT doc_key FROM escalation_precursor_docs WHERE model_id = ? AND prompt_version = ? "
        "AND COALESCE(n_yes, 0) > 0 ORDER BY doc_key", [model_id, PROMPT_VERSION]).fetchall()]
    t0 = time.monotonic()
    stopped = None
    rng = random.Random(seed)
    rng.shuffle(keys)
    docs = {d["doc_key"]: d for d in sources(con)}
    budget = Budget(max_usd)
    per_item: Dict[str, Dict[str, int]] = {k: {"n": 0, "agree": 0, "yes_a": 0, "yes_b": 0, "yes_both": 0}
                                           for k in CHECKLIST}
    n_yes_items, n_docs = 0, 0
    for key in keys:
        if n_yes_items >= n_items:
            stopped = "items"
            break
        if budget.exhausted():
            stopped = "budget"
            break
        if max_minutes and (time.monotonic() - t0) > max_minutes * 60:
            stopped = "time"
            break
        if max_docs and n_docs >= max_docs:
            stopped = "documents"
            break
        if key not in docs:
            continue
        doc = docs[key]
        mine = {r[0]: r[1] for r in con.execute(
            "SELECT item, answer FROM escalation_precursors WHERE iso3 = ? AND month = ? AND source = ? "
            "AND model_id = ? AND prompt_version = ?",
            [doc["iso3"], doc["month"], doc["source"], model_id, PROMPT_VERSION]).fetchall()}
        other = code_document(con, doc, budget=budget, call=call, role=CHECK_ROLE, store=False)
        if other.get("status") != "ok":
            continue
        n_docs += 1
        for item in CHECKLIST:
            a = mine.get(item, "not_stated")
            b = other["coded"][item]["answer"]
            s = per_item[item]
            s["n"] += 1
            s["agree"] += int((a == "yes") == (b == "yes"))
            s["yes_a"] += int(a == "yes")
            s["yes_b"] += int(b == "yes")
            s["yes_both"] += int(a == "yes" and b == "yes")
            n_yes_items += int(a == "yes" or b == "yes")
    for s in per_item.values():
        s["agreement"] = s["agree"] / s["n"] if s["n"] else None
        u = s["yes_a"] + s["yes_b"] - s["yes_both"]
        s["yes_overlap"] = s["yes_both"] / u if u else None
    tot = sum(s["n"] for s in per_item.values())
    return {"documents": n_docs, "items_with_a_yes": n_yes_items, "items_compared": tot, "stopped_by": stopped,
            "agreement": sum(s["agree"] for s in per_item.values()) / tot if tot else None,
            "per_item": per_item, "cost_usd": budget.spent,
            "coder": model_id, "checker": _model_of(CHECK_ROLE)[1]}


def training_cutoff(model_id: str) -> Optional[str]:
    """The coding model's documented training-data cutoff (YYYY-MM) from
    ``llm.knowledge_cutoffs``; None when undocumented."""
    try:
        from pythia.config import load

        kc = ((load().get("llm") or {}).get("knowledge_cutoffs") or {}).get(model_id) or {}
        return kc.get("training_cutoff") or kc.get("cutoff")
    except Exception:  # noqa: BLE001
        return None


def contamination(frame: Sequence[Mapping[str, Any]], cutoff: Optional[str]) -> Dict[str, Any]:
    """The coded features' predictive value before and after ``cutoff``.
    Per event: the event rate among at-risk rows with any verified precursor
    in the level month against rows with none, before and after; and the
    rows and episodes behind each. A clearly larger lift before the cutoff
    reads as contamination."""
    from pythia.tools import escalation_signals as es
    from pythia.tools import escalation_events as ee

    if not cutoff:
        return {"status": "no_cutoff", "reason": "the coding model's training cutoff is not documented in config"}
    out: Dict[str, Any] = {"cutoff": cutoff, "status": "ok", "events": {}}
    for kind in (ee.ONSET, ee.ESCALATION):
        res = {}
        for side in ("before", "after"):
            rows = [d for d in frame if es.at_risk(d, kind) and d.get("cw:count") is not None
                    and ((ee.ym_add(d["month"], -1) <= cutoff) == (side == "before"))]
            yes = [d for d in rows if (d.get("cw:count") or 0) > 0]
            no = [d for d in rows if (d.get("cw:count") or 0) == 0]
            ry = sum(es.is_event(d, kind) for d in yes) / len(yes) if yes else None
            rn = sum(es.is_event(d, kind) for d in no) / len(no) if no else None
            eps = {d["episode"][kind] for d in rows if es.is_event(d, kind) and d["episode"].get(kind)}
            res[side] = {"rows": len(rows), "rows_with_precursor": len(yes), "episodes": len(eps),
                         "event_rate_with": ry, "event_rate_without": rn,
                         "lift": (ry / rn) if ry is not None and rn else None}
        b, a = res["before"], res["after"]
        if b["episodes"] < 3 or a["episodes"] < 3:
            verdict = (f"cannot be judged: {b['episodes']} episode(s) before and {a['episodes']} after "
                       "the cutoff in months with coded editions")
        elif (b["lift"] or 0) > 2 * max(a["lift"] or 0, 1e-9):
            verdict = "contaminated: the precursors predict far better before the cutoff; evaluate on post-cutoff months only"
        else:
            verdict = "no sign of contamination"
        res["verdict"] = verdict
        out["events"][kind] = res
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("code", "check"))
    ap.add_argument("--db", required=True)
    ap.add_argument("--since", default="2000-01")
    ap.add_argument("--until", default="9999-12")
    ap.add_argument("--max-usd", type=float, default=5.0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import duckdb

    try:
        con = duckdb.connect(args.db)
        rep = (run(con, since=args.since, until=args.until, max_usd=args.max_usd) if args.command == "code"
               else agreement(con, n_items=args.n, max_usd=args.max_usd, max_minutes=args.max_minutes))
        text = json.dumps(rep, indent=1, default=str)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text)
        print(text)
    except Exception as exc:  # noqa: BLE001
        print(f"::warning title=Escalation precursors::{exc!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
