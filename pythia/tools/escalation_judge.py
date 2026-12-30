# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""A narrow question for the top of the screen's list (Dec 2026, prompt 9
Part C). SHADOW: the answers are stored and scored, never used.

Each forecast run, the ``judge_top_n`` (12) countries the escalation screen
ranks highest on either event are put to two models, one call each:

    Here is the screen's probability that <country> sees <event> in the next
    three months, with its main reasons, the precursor checklist, the recent
    monthly counts and the evidence. Is there evidence that the escalation has
    started, or is starting, that the data do not yet show? Give your
    probability for the same event.

The answer is a number, then at most three reasons, each with a dated
source. Role ``escalation_judge`` is the strongest ensemble member (Claude
Opus 5.5); role ``escalation_judge_second`` is meant to be Sibyl's model, but
Sibyl's model IS Claude Opus 5.5, so the second reader is Sibyl's shadow
model (GPT-6.1 Sol). Stored in ``escalation_judgements``; scored on the binary
outcome against the screen's probability by ``escalation_followup``.
Promotion: after 60 scored country-months, if a model's probability beats
the screen's with the 90% interval clear of zero, the experiment row reads
``decide_now`` with the proposal to blend (register entry
``escalation_judge_shadow``).

CLI::

    python -m pythia.tools.escalation_judge --db <duckdb> [--month YYYY-MM] [--max-usd 5]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from datetime import date, datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

PROMPT_VERSION = "judge_v1"
ROLES = ("escalation_judge", "escalation_judge_second")
MAX_REASONS = 3
EVIDENCE_CHARS = 6000

CallFn = Callable[[str, str], Tuple[str, Dict[str, Any], str]]

EVENT_WORDS = {
    "onset": ("conflict onset: at least one month with 25 or more conflict deaths (ACLED, all event types), "
              "after twelve months each below 5"),
    "escalation": ("major escalation: two consecutive months at least two size bands above the six-month "
                   "median of conflict deaths (ACLED, all event types), or three times the median where no "
                   "band two higher exists"),
}

PROMPT = """Here is the screen's probability that {country} sees {event_name} in the next three months ({targets}), with its main reasons, the precursor checklist, the recent monthly counts and the evidence. Is there evidence that the escalation has started, or is starting, that the data do not yet show? Give your probability for the same event.

The event: {event_words}.

Screen's probability: {prob:.1%}
The screen's main reasons:
{reasons}

Precursor checklist ({level_month}, coded from CrisisWatch; only verified yes items are listed as yes):
{checklist}

Conflict deaths per month (ACLED, all event types), the last twelve complete months:
{counts}

Evidence:
{evidence}

Answer in exactly this form and nothing else:
PROBABILITY: <a number between 0 and 1>
REASONS:
1. <reason> (<source>, <YYYY-MM-DD>)
At most three reasons, each with a dated source. Write "REASONS: none" if you have none.
"""


def ensure_table(con) -> None:
    con.execute("""CREATE TABLE IF NOT EXISTS escalation_judgements (
        iso3 TEXT NOT NULL, month TEXT NOT NULL, event TEXT NOT NULL, role TEXT NOT NULL,
        model_id TEXT, screen_probability DOUBLE, screen_rank_any INTEGER, probability DOUBLE,
        reasons_json TEXT, n_dated_reasons INTEGER, response_text TEXT, error_text TEXT,
        cost_usd DOUBLE, model_version TEXT, prompt_version TEXT, is_test BOOLEAN,
        created_at TIMESTAMP,
        PRIMARY KEY (iso3, month, event, role, prompt_version))""")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse(text: str) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    """The stated probability (a share; ``45%`` reads 0.45) and at most three
    reasons, each with its source and date where given."""
    t = text or ""
    m = re.search(r"PROBABILITY\s*:\s*([0-9]*\.?[0-9]+)\s*(%?)", t, re.IGNORECASE)
    p: Optional[float] = None
    if m:
        v = float(m.group(1))
        if m.group(2) == "%" or v > 1.0:
            v = v / 100.0
        if 0.0 <= v <= 1.0:
            p = v
    reasons: List[Dict[str, Any]] = []
    body = t[m.end():] if m else t
    for line in body.splitlines():
        r = re.match(r"\s*(\d+)[.)]\s+(.*)", line)
        if not r:
            continue
        txt = r.group(2).strip()
        d = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", txt)
        src = re.search(r"\(([^()]*)\)\s*$", txt)
        reasons.append({"text": txt, "date": d.group(1) if d else None,
                        "source": src.group(1).split(",")[0].strip() if src else None})
        if len(reasons) >= MAX_REASONS:
            break
    return p, reasons


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------

def _counts(con, iso3: str, month: str) -> str:
    from pythia.tools import escalation_events as ee

    try:
        s = ee.load_series(con)
    except Exception:  # noqa: BLE001
        return "(unavailable)"
    level = ee.ym_add(month, -1)
    out = []
    for k in range(11, -1, -1):
        ym = ee.ym_add(level, -k)
        v = s.value(iso3, ym)
        out.append(f"{ym}: {'unknown' if v is None else int(v)}")
    return "; ".join(out)


def _checklist(con, iso3: str, level: str) -> str:
    from pythia.tools.escalation_precursors import CHECKLIST

    try:
        rows = con.execute("SELECT item, MAX(CAST(verified AS INTEGER)) FROM escalation_precursors "
                           "WHERE upper(iso3) = ? AND month = ? GROUP BY 1", [iso3, level]).fetchall()
    except Exception:  # noqa: BLE001
        rows = []
    if not rows:
        return "(not coded for this month)"
    got = {str(i): int(v or 0) for i, v in rows}
    return "\n".join(f"- {desc}: {'yes' if got.get(k) else 'no or not stated'}" for k, desc in CHECKLIST.items())


def _evidence(con, iso3: str, level: str) -> str:
    parts = []
    try:
        r = con.execute("SELECT summary FROM crisiswatch_entries WHERE upper(iso3) = ? AND year = ? AND month = ?",
                        [iso3, int(level[:4]), int(level[5:7])]).fetchone()
        if r and r[0]:
            parts.append(f"CrisisWatch, {level} edition: {str(r[0])[:EVIDENCE_CHARS // 2]}")
    except Exception:  # noqa: BLE001
        pass
    try:
        r = con.execute(
            "SELECT p.report_markdown FROM hs_hazard_tail_packs p JOIN hs_runs h ON h.hs_run_id = p.hs_run_id "
            "WHERE upper(p.iso3) = ? AND upper(p.hazard_code) = 'ACE' AND NOT COALESCE(p.is_test, FALSE) "
            "ORDER BY h.generated_at DESC LIMIT 1", [iso3]).fetchone()
        if r and r[0]:
            parts.append("Horizon scanner grounded evidence (newest run):\n" + str(r[0])[:EVIDENCE_CHARS // 2])
    except Exception:  # noqa: BLE001
        pass
    return "\n\n".join(parts) or "(no stored evidence for this country this month)"


def _country_name(iso3: str) -> str:
    try:
        from interpreter.names import country_name

        return country_name(iso3)
    except Exception:  # noqa: BLE001
        return iso3


def _reasons(top: Sequence[Mapping[str, Any]]) -> str:
    from pythia.tools import escalation_signals as es

    if not top:
        return "- (none recorded)"
    lines = []
    for t in top:
        name = "the reference pool's own probability" if t.get("feature") == "pool" else es.label_of(str(t.get("feature")))
        v = t.get("value")
        lines.append(f"- {name}" + (f" (value {float(v):.3g})" if v is not None else "")
                     + f", adds {float(t.get('effect') or 0):.1%}")
    return "\n".join(lines)


def build_prompt(con, row: Mapping[str, Any]) -> str:
    from pythia.tools import escalation_events as ee

    month = str(row["month"])
    level = ee.ym_add(month, -1)
    targets = f"{ee.ym_add(month, 1)} to {ee.ym_add(month, 3)}"
    return PROMPT.format(
        country=_country_name(row["iso3"]), event_name=row["event"].replace("escalation", "major escalation"),
        targets=targets, event_words=EVENT_WORDS.get(row["event"], row["event"]),
        prob=float(row["probability"]), reasons=_reasons(row.get("top_features") or []),
        level_month=level, checklist=_checklist(con, row["iso3"], level),
        counts=_counts(con, row["iso3"], month), evidence=_evidence(con, row["iso3"], level))


# ---------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------

def _model(role: str) -> Tuple[str, str]:
    from pythia.llm_profiles import get_role_model, split_model_ref

    return split_model_ref(get_role_model(role))


def default_call(role: str, prompt: str) -> Tuple[str, Dict[str, Any], str]:
    import asyncio

    from forecaster.providers import ModelSpec, call_chat_ms

    provider, model_id = _model(role)
    spec = ModelSpec(name=model_id, provider=provider, model_id=model_id, purpose=role)
    try:
        return asyncio.run(call_chat_ms(spec, prompt, prompt_key=f"pythia.{role}", component="EscalationJudge",
                                        log_call=False, max_output_tokens=16000, timeout_sec=300.0))
    except Exception as exc:  # noqa: BLE001
        return "", {}, str(exc)


def _log(role: str, run_id: str, prompt: str, response: str, usage: Mapping[str, Any], error: str, iso3: str) -> None:
    try:
        import asyncio

        from forecaster.llm_logging import log_forecaster_llm_call

        provider, model_id = _model(role)
        asyncio.run(log_forecaster_llm_call(
            run_id=run_id, question_id="", prompt_text=prompt, model_name=model_id, provider=provider,
            model_id=model_id, phase="escalation", call_type="escalation_judge", iso3=iso3 or None,
            hazard_code="ACE", metric="FATALITIES", response_text=response, usage=dict(usage or {}),
            error_text=error or None))
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[escalation-judge] llm_calls row not written: %s", exc)


def _cost(role: str, usage: Mapping[str, Any]) -> float:
    try:
        c = float(usage.get("cost_usd") or 0.0)
        if c > 0:
            return c
        from forecaster.providers import estimate_cost_usd

        return float(estimate_cost_usd(_model(role)[1], dict(usage)) or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


def run(con, *, month: Optional[str] = None, top_n: Optional[int] = None, max_usd: float = 5.0,
        call: Optional[CallFn] = None, roles: Sequence[str] = ROLES) -> Dict[str, Any]:
    """Ask both roles about the screen's top countries for ``month`` and
    store the answers. Never raises; a call that fails is stored with its error."""
    from pythia import escalation_flags
    from pythia.test_mode import is_test_mode
    from pythia.tools import escalation_screen as sc

    ensure_table(con)
    n = top_n or escalation_flags.setting("judge_top_n", 12)
    rows = sc.latest(con, month)
    if not rows:
        return {"status": "no_screen", "month": month, "asked": 0}
    month = rows[0]["month"]
    top = sorted(rows, key=lambda r: -float(r["probability"]))[:n]
    run_id = f"escalation_judge_{month}"
    if call is None and ROLES[1] in roles:
        from pythia import cycle_budget

        if not cycle_budget.ask("judge_second", con=con, run_id=run_id).run:
            roles = [r for r in roles if r != ROLES[1]]
    spent, asked, failed = 0.0, 0, 0
    is_test = is_test_mode()
    for r in top:
        prompt = build_prompt(con, r)
        for role in roles:
            if max_usd > 0 and spent >= max_usd:
                break
            resp, usage, err = (call or default_call)(role, prompt)
            c = _cost(role, usage)
            spent += c
            if call is None:
                _log(role, run_id, prompt, resp, usage, err, r["iso3"])
            p, reasons = parse(resp) if not err else (None, [])
            asked += 1
            failed += int(p is None)
            con.execute(
                "INSERT OR REPLACE INTO escalation_judgements VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [r["iso3"], month, r["event"], role, _model(role)[1], float(r["probability"]), r.get("rank_any"),
                 p, json.dumps(reasons), sum(1 for x in reasons if x.get("date")), resp, err or None, c,
                 r.get("model_version"), PROMPT_VERSION, is_test, datetime.now(timezone.utc).replace(tzinfo=None)])
    return {"status": "ok", "month": month, "countries": len(top), "asked": asked, "unparsed": failed,
            "cost_usd": spent, "roles": list(roles)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--month", default=None)
    ap.add_argument("--max-usd", type=float, default=float(os.getenv("PYTHIA_ESCALATION_JUDGE_MAX_USD", "5")))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    from pythia import escalation_flags

    if escalation_flags.flag("judge") == "off":
        print("escalation judge: off (PYTHIA_ESCALATION_JUDGE / forecaster.escalation.judge)")
        return 0
    try:
        import duckdb

        con = duckdb.connect(args.db)
        rep = run(con, month=args.month, max_usd=args.max_usd)
    except Exception as exc:  # noqa: BLE001
        rep = {"status": "error", "error": repr(exc)}
        print(f"::warning title=Escalation judge::{exc!r}")
    text = json.dumps(rep, indent=1, default=str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
