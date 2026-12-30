# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The cycle guard: one monthly cycle stays under a budget (January 2027).

Owner decision, 30 December 2026: a full cycle, from the Resolver on the 11th
to the last published report, stays under USD 100, and the ensemble is never
cut to save money. Before this module each optional part knew only its own cap
and nothing added them up.

It answers three questions from the database: what this cycle has spent
(``llm_calls``, web searches included, plus batches submitted and not yet
collected), what the required parts still to come should cost (the last
production cycle's tokens at today's prices), and what is left for optional
work. An optional part asks before it starts and runs only if

    spent + required work still to come + optional work ranked above it
          + its own estimate  <=  cycle_budget_usd

One-off work (a backfill, a hindcast, a replay) is totalled apart and named.
It never uses the cycle's allowance and never vanishes from the report.

A cost check that fails never stops a forecast: every public entry point
returns "run, under your own cap" when the database or the estimate cannot be
read, and prints a warning. Required parts never ask.

CLI: ``python -m pythia.cycle_budget --db data/resolver.duckdb`` prints the
cost table (``--summary FILE`` appends it, ``--json FILE`` writes it).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

LOG_TABLE = "cycle_budget_log"
CYCLE_START_DAY = 11  # the Resolver Update's cron day (resolver_update.yml)
DEFAULT_BUDGET_USD = 100.0
DEFAULT_WARN_USD = 80.0
NOT_RUN_BUDGET = "not run, budget"

REQUIRED, OPTIONAL, UNRANKED = "required", "optional", "unranked"


@dataclass(frozen=True)
class Part:
    key: str
    label: str
    stage: int                  # where in the chain it runs
    kind: str
    drop_rank: int = 0          # optional parts: 1 is dropped first


#: Every part of a cycle, in the order it runs. ``unranked`` parts are paid
#: work the owner's list of 30 December 2026 names neither as required nor as
#: optional: the guard counts them and leaves them to their own caps.
PARTS: Dict[str, Part] = {p.key: p for p in (
    Part("outcomes", "Outcome extraction for grading", 1, REQUIRED),
    Part("escalation_news", "Escalation news reading", 1, UNRANKED),
    Part("sibyl_postmortem", "Sibyl post-mortems", 2, UNRANKED),
    Part("scored_report", "Scored report", 3, REQUIRED),
    Part("scan", "Horizon scan", 4, REQUIRED),
    Part("second_reader", "Second scan reader", 4, OPTIONAL, 1),
    Part("ensemble", "Ensemble and binary forecasts", 5, REQUIRED),
    Part("lane_legacy", "Old conflict prompt (ace_legacy)", 5, REQUIRED),
    Part("lanes_no_evidence", "Prompt lanes without evidence", 5, OPTIONAL, 3),
    Part("lanes", "Prompt lanes with evidence", 5, OPTIONAL, 4),
    Part("evidence_desks", "Evidence desks", 5, OPTIONAL, 5),
    Part("scenarios", "Scenarios", 6, OPTIONAL, 6),
    Part("sibyl_controls", "Sibyl control questions", 7, REQUIRED),
    Part("sibyl_picks", "Sibyl selected questions", 7, OPTIONAL, 7),
    Part("sibyl_shadow", "Sibyl GPT shadow trials", 8, UNRANKED),
    Part("critic", "Sibyl critic", 8, OPTIONAL, 2),
    Part("judge", "Escalation judge, first model", 9, UNRANKED),
    Part("judge_second", "Escalation judge, second model", 9, OPTIONAL, 1),
    Part("local_news", "Local news signal", 9, UNRANKED),
    Part("combined_report", "Combined report", 10, REQUIRED),
    Part("other", "Not recognised", 10, UNRANKED),
)}

#: The experiments that lose their run when a part is dropped
#: (docs/experiments_register.yml ids; lanes are named per variant).
PART_EXPERIMENTS: Dict[str, Tuple[str, ...]] = {
    "second_reader": ("rc_shadow_arm", "rc_conditional_shadow_vs_production"),
    "judge_second": ("escalation_judge_second_shadow",),
    "critic": ("sibyl_critic_shadow",),
    "sibyl_picks": ("sibyl_pack_paired", "sibyl_gpt_sol_shadow", "sibyl_conflict_vs_reference",
                    "sibyl_conflict_vs_ref_pool_v2"),
}


# ---------------------------------------------------------------------------
# Settings and the calendar
# ---------------------------------------------------------------------------

def _setting(name: str, env: str, default: float) -> float:
    raw = (os.getenv(env) or "").strip()
    if not raw:
        try:
            from pythia.config import load as load_cfg

            raw = str((load_cfg().get("app") or {}).get(name) or "")
        except Exception:  # noqa: BLE001 - config unreadable: the default stands
            raw = ""
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def budget_usd() -> float:
    return _setting("cycle_budget_usd", "PYTHIA_CYCLE_BUDGET_USD", DEFAULT_BUDGET_USD)


def warn_usd() -> float:
    return _setting("cycle_warn_usd", "PYTHIA_CYCLE_WARN_USD", DEFAULT_WARN_USD)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def cycle_bounds(when: Optional[datetime] = None) -> Tuple[datetime, datetime]:
    """[start, end) of the cycle ``when`` falls in: the 11th of one month to
    the 11th of the next, UTC."""
    when = when or _utcnow()
    y, m = when.year, when.month
    if when.day < CYCLE_START_DAY:
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    start = datetime(y, m, CYCLE_START_DAY)
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return start, datetime(ny, nm, CYCLE_START_DAY)


def cycle_label(when: Optional[datetime] = None) -> str:
    return cycle_bounds(when)[0].strftime("%Y-%m")


def _parse_label(label: str) -> datetime:
    return datetime(int(label[:4]), int(label[5:7]), CYCLE_START_DAY)


# ---------------------------------------------------------------------------
# What a stored call belongs to
# ---------------------------------------------------------------------------

def one_off_stamp() -> Optional[str]:
    """What a new ``llm_calls`` row says of itself: the name a backfill, a
    hindcast or a replay sets in ``PYTHIA_ONE_OFF``, or None."""
    return (os.getenv("PYTHIA_ONE_OFF") or "").strip()[:80] or None


_HAZRES = re.compile(r"^hazres_(\d{4})-(\d{2})")
#: The resolution machine works on the trailing months; a month older than
#: this is a re-extraction somebody asked for, or the nightly backcast.
OLD_MONTHS = 6

_FAMILY_PART = {
    "hs_rc": "scan", "hs_triage": "scan", "hs_rc_shadow": "second_reader",
    "hs_triage_shadow": "scan",
    "spd_v2": "ensemble", "track2_spd": "ensemble", "binary_v2": "ensemble", "spd_lane": "lanes",
}


def one_off_name(*, stamp: Optional[str], run_id: Optional[str], cycle_start: datetime) -> Optional[str]:
    """The name of the one-off work a call belongs to, or None."""
    if stamp:
        return str(stamp)
    rid = str(run_id or "")
    m = _HAZRES.match(rid)
    if m:
        age = (cycle_start.year - int(m.group(1))) * 12 + cycle_start.month - int(m.group(2))
        if age > OLD_MONTHS:
            return "re-extraction of old months"
    for mark, name in (("hindcast", "hindcast"), ("backfill", "backfill"), ("replay", "replay")):
        if mark in rid.lower():
            return name
    return None


def classify(call: Mapping[str, Any], lane_pools: Mapping[str, str] = {}) -> str:
    """The part one ``llm_calls`` row (or group of rows) belongs to."""
    phase = str(call.get("phase") or "").lower()
    ctype = str(call.get("call_type") or "").lower()
    model = str(call.get("model_id") or "").lower()
    if phase == "interpreter":
        return "scored_report" if ctype.startswith("interpreter_scored") else "combined_report"
    if phase == "hazard_extraction":
        return "escalation_news" if ctype in ("escalation_precursor_coding", "conflict_trigger_extraction") \
            else "outcomes"
    if phase == "escalation":
        if ctype == "local_news_signal":
            return "local_news"
        # The first judge is the Claude one (escalation_judge.ROLES).
        return "judge" if "claude" in model else "judge_second"
    if "sibyl" in phase:
        if ctype.startswith("sibyl_postmortem"):
            return "sibyl_postmortem"
        if ctype.startswith("sibyl_critic"):
            return "critic"
        if call.get("is_control"):
            return "sibyl_controls"
        return "sibyl_shadow" if model.startswith("gpt") else "sibyl_picks"
    if ctype == "triage_shadow":  # one scan's comparison (February 2027), about USD 1.40
        return "scan"
    if call.get("is_shadow") or ctype == "rc_shadow":
        return "second_reader"
    if phase.startswith("hs") or "triage" in phase:
        return "scan"
    if "scenario" in phase:
        return "scenarios"
    if ctype.startswith("spd_lane_") or phase == "spd_lane_dating":
        variant = ctype[len("spd_lane_"):]
        if variant == "ace_legacy":
            return "lane_legacy"
        return "lanes_no_evidence" if lane_pools.get(variant) == "explore" else "lanes"
    if any(k in phase for k in ("spd", "binary", "forecast", "ensemble", "research", "web", "market")):
        return "ensemble"
    return "other"


# ---------------------------------------------------------------------------
# Reading the database
# ---------------------------------------------------------------------------

def _cols(con, table: str) -> set:
    return {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = ?", [table]).fetchall()}


@dataclass
class Spend:
    """One group of stored calls: what it was, what it cost, what it used."""
    part: str
    one_off: Optional[str]
    model_id: str
    usd: float
    calls: int
    usage: Dict[str, Any]
    run_id: str = ""
    call_type: str = ""


def _lane_pools(con) -> Dict[str, str]:
    """{variant: the pool that admitted it} in the newest stored selection."""
    try:
        row = con.execute(
            "SELECT decisions_json FROM prompt_lane_selection WHERE NOT COALESCE(is_test, FALSE) "
            "ORDER BY created_at DESC LIMIT 1").fetchone()
        out: Dict[str, str] = {}
        for variant, d in (json.loads(row[0]) if row and row[0] else {}).items():
            pools = {s.get("pool") for s in d.get("slots") or [] if s.get("admitted")}
            if pools:
                out[variant.lower()] = "main" if "main" in pools else str(sorted(pools)[0])
        return out
    except Exception:  # noqa: BLE001 - no selection stored yet
        return {}


def read_spend(con, start: datetime, end: datetime) -> List[Spend]:
    """Production calls in [start, end), grouped and classified. Raises when
    ``llm_calls`` cannot be read: the caller must not take that for nothing."""
    cols = _cols(con, "llm_calls")
    if not cols:
        raise RuntimeError("llm_calls does not exist")
    shadow = "COALESCE(c.is_shadow, FALSE)" if "is_shadow" in cols else "FALSE"
    stamp = "c.one_off" if "one_off" in cols else "NULL"
    test = "COALESCE(c.is_test, FALSE)" if "is_test" in cols else "FALSE"
    controls = (
        "SELECT DISTINCT sibyl_run_id, question_id FROM sibyl_forecasts WHERE selection_pass = 'control'"
        if "selection_pass" in _cols(con, "sibyl_forecasts")
        else "SELECT NULL AS sibyl_run_id, NULL AS question_id WHERE FALSE"
    )

    def _tok(key: str) -> str:
        return f"SUM(COALESCE(TRY_CAST(json_extract_string(TRY_CAST(c.usage_json AS JSON), '$.{key}') AS BIGINT), 0))"

    rows = con.execute(f"""
        WITH ctl AS ({controls})
        SELECT c.phase, c.call_type, c.model_id, COALESCE(c.run_id, ''), {shadow} AS is_shadow,
               {stamp} AS one_off, ctl.question_id IS NOT NULL AS is_control,
               COALESCE(json_extract_string(TRY_CAST(c.usage_json AS JSON), '$.service_tier'), '') AS tier,
               CASE WHEN c.phase = 'interpreter' THEN date_trunc('hour', c.timestamp) END AS hour,
               COUNT(*), SUM(COALESCE(c.cost_usd, 0)),
               SUM(COALESCE(c.prompt_tokens, 0)), SUM(COALESCE(c.completion_tokens, 0)),
               {_tok('cached_tokens')}, {_tok('cache_read_input_tokens')}, {_tok('cache_creation_input_tokens')}
        FROM llm_calls c
        LEFT JOIN ctl ON ctl.sibyl_run_id = c.run_id AND ctl.question_id = c.question_id
        WHERE c.timestamp >= ? AND c.timestamp < ? AND NOT {test}
        GROUP BY ALL
        ORDER BY hour NULLS FIRST
    """, [start, end]).fetchall()
    pools = _lane_pools(con)
    first_combined: Dict[str, datetime] = {}
    out: List[Spend] = []
    for (phase, ctype, model, run_id, is_shadow, stamped, is_control, tier, hour,
         n, usd, p, c, cached, read, created) in rows:
        call = {"phase": phase, "call_type": ctype, "model_id": model, "is_shadow": is_shadow,
                "is_control": is_control}
        part = classify(call, pools)
        name = one_off_name(stamp=stamped, run_id=run_id, cycle_start=start)
        if part == "combined_report" and not name:
            # Rows written before one-off work was stamped: a second combined
            # report for a run, hours after the first, was asked for by hand.
            first = first_combined.setdefault(run_id, hour)
            if hour - first > timedelta(hours=6):
                name = "report rewritten by hand"
        usage = {"prompt_tokens": int(p or 0), "completion_tokens": int(c or 0),
                 "cached_tokens": int(cached or 0), "cache_read_input_tokens": int(read or 0),
                 "cache_creation_input_tokens": int(created or 0)}
        if tier:
            usage["service_tier"] = tier
        out.append(Spend(part, name, str(model or ""), float(usd or 0.0), int(n), usage,
                         str(run_id), str(ctype or "")))
    return out


def _price(model_id: str, usage: Mapping[str, Any], recorded: float) -> float:
    """What these tokens cost at today's prices; the recorded cost where the
    price is not a matter of tokens (a web search) or is not known."""
    if not (usage.get("prompt_tokens") or usage.get("completion_tokens")):
        return recorded
    try:
        from forecaster.providers import compute_cost_split_usd

        return float(compute_cost_split_usd(model_id, dict(usage))[2]) or recorded
    except Exception:  # noqa: BLE001
        return recorded


def pending_batches(con, start: datetime, end: datetime, per_call: Mapping[Tuple[str, str], float]) -> Dict[str, float]:
    """{part: estimated USD} of requests handed to a provider batch and not
    collected. A collected request has an ``llm_calls`` row and is not counted
    here, so nothing is counted twice."""
    if not _cols(con, "llm_batch_requests"):
        return {}
    rows = con.execute(
        "SELECT family, model_id, COUNT(*), SUM(LENGTH(COALESCE(request_body_json, ''))) "
        "FROM llm_batch_requests WHERE status IN ('pending', 'submitted') AND created_at >= ? "
        "AND created_at < ? AND NOT COALESCE(is_test, FALSE) GROUP BY 1, 2", [start, end]).fetchall()
    out: Dict[str, float] = {}
    for family, model, n, chars in rows:
        if str(family or "") == "hindcast":  # its own batch, one-off work
            continue
        part = _FAMILY_PART.get(str(family or ""), "other")
        each = per_call.get((part, str(model or "")))
        if each is None:
            each = _price(str(model or ""), {
                "prompt_tokens": int((chars or 0) / max(n, 1) / 3.5), "completion_tokens": 3000,
                "service_tier": "batch"}, 0.0)
        out[part] = out.get(part, 0.0) + n * each
    return out


def _n_questions(con, start: datetime, end: datetime) -> int:
    """Questions the newest production scan of a window asked."""
    try:
        row = con.execute(
            "SELECT COUNT(DISTINCT q.question_id) FROM questions q WHERE NOT COALESCE(q.is_test, FALSE) "
            "AND q.hs_run_id = (SELECT hs_run_id FROM hs_runs WHERE NOT COALESCE(is_test, FALSE) "
            "AND generated_at >= ? AND generated_at < ? ORDER BY generated_at DESC LIMIT 1)",
            [start, end]).fetchone()
        return int(row[0] or 0)
    except Exception:  # noqa: BLE001 - not known yet: last month's count stands
        return 0


#: Parts whose cost follows the number of questions.
_PER_QUESTION = {"ensemble", "lane_legacy", "scenarios"}


def _planned(part: str, last: float, estimate: Mapping[str, float], when: datetime) -> float:
    """The estimate of a part whose design this month is wider than last
    month's: its own cap, where that is higher."""
    def _env(name: str, default: float) -> float:
        try:
            return float(os.getenv(name) or default)
        except ValueError:
            return default

    if part == "critic":
        try:
            from sibyl import config as scfg

            if not (str(scfg.CRITIC_FROM) <= when.strftime("%Y-%m") <= str(scfg.CRITIC_UNTIL)):
                return 0.0
            # The loop spends inside Sibyl's own run cap, after everything else.
            others = sum(estimate.get(k, 0.0) for k in ("sibyl_controls", "sibyl_picks", "sibyl_shadow"))
            room = max(0.0, float(scfg.RUN_HARD_CAP_USD) - others)
            return max(last, min(float(scfg.CRITIC_MAX_USD), room))
        except Exception:  # noqa: BLE001
            return max(last, 6.0)
    if part == "lanes":
        return max(last, _env("PYTHIA_PROMPT_LANES_MAX_USD", 8.0))
    if part == "lanes_no_evidence":
        return max(last, _env("PYTHIA_PROMPT_LANES_EXPLORE_USD", 1.5))
    if part == "local_news":  # its first run, December 2026, found nothing to read
        return last or _env("PYTHIA_LOCAL_NEWS_MAX_USD", 3.0)
    return last


@dataclass
class State:
    """What the module knows about one cycle."""
    cycle: str
    budget: float
    warn: float
    spent: Dict[str, float] = field(default_factory=dict)      # by part, in the cycle
    pending: Dict[str, float] = field(default_factory=dict)    # submitted, not collected
    one_off: Dict[str, float] = field(default_factory=dict)    # by name, apart
    estimate: Dict[str, float] = field(default_factory=dict)   # by part, whole cycle
    estimate_from: Optional[str] = None                        # the cycle it rests on
    n_picks_last: int = 0
    dropped: Tuple[str, ...] = ()                              # already dropped this cycle, whole or in part

    @property
    def total(self) -> float:
        return sum(self.spent.values()) + sum(self.pending.values())

    def left(self, part: str, stage: int) -> float:
        """What ``part`` should still cost, seen from ``stage`` of the chain."""
        if PARTS[part].stage < stage:
            return 0.0
        done = self.spent.get(part, 0.0) + self.pending.get(part, 0.0)
        return max(0.0, self.estimate.get(part, 0.0) - done)


def _by_part(rows: Sequence[Spend]) -> Tuple[Dict[str, float], Dict[str, float]]:
    inside: Dict[str, float] = {}
    apart: Dict[str, float] = {}
    for r in rows:
        where, key = (apart, r.one_off) if r.one_off else (inside, r.part)
        where[key] = where.get(key, 0.0) + r.usd
    return inside, apart


def _last_cycle(con, start: datetime) -> Tuple[Optional[str], List[Spend]]:
    """The newest earlier cycle in which the ensemble ran."""
    prev = start
    for _ in range(6):
        prev, end = cycle_bounds(prev - timedelta(days=1))
        rows = [r for r in read_spend(con, prev, end) if not r.one_off]
        if any(r.part == "ensemble" and r.usd > 0 for r in rows):
            return prev.strftime("%Y-%m"), rows
    return None, []


def read_state(con, *, now: Optional[datetime] = None) -> State:
    """The cycle ``now`` falls in. Raises when it cannot be read."""
    start, end = cycle_bounds(now)
    st = State(cycle=start.strftime("%Y-%m"), budget=budget_usd(), warn=warn_usd())
    st.spent, st.one_off = _by_part(read_spend(con, start, end))
    st.estimate_from, last = _last_cycle(con, start)
    per_call: Dict[Tuple[str, str], List[float]] = {}
    reports = {"scored_report": 0, "combined_report": 0}
    for r in last:
        usd = _price(r.model_id, r.usage, r.usd)
        st.estimate[r.part] = st.estimate.get(r.part, 0.0) + usd
        acc = per_call.setdefault((r.part, r.model_id), [0.0, 0.0])
        acc[0] += usd
        acc[1] += r.calls
        if r.part in reports and r.call_type in ("interpreter_scored", "interpreter_combined"):
            reports[r.part] += r.calls
    for part, n in reports.items():  # one of each is required, however many ran
        if n > 1:
            st.estimate[part] /= n
    if last:
        p_start = _parse_label(st.estimate_from)
        n_last, n_now = _n_questions(con, *cycle_bounds(p_start)), _n_questions(con, start, end)
        if n_last and n_now:
            for part in _PER_QUESTION & set(st.estimate):
                st.estimate[part] *= n_now / n_last
        for part in ("critic", "lanes", "lanes_no_evidence", "local_news"):
            st.estimate[part] = _planned(part, st.estimate.get(part, 0.0), st.estimate, now or _utcnow())
        st.n_picks_last = _count_picks(con, *cycle_bounds(p_start))
    st.dropped = tuple(sorted({d["part"] for d in dropped_in(con, st.cycle)}))
    st.pending = pending_batches(con, start, end, {k: v[0] / v[1] for k, v in per_call.items() if v[1]})
    return st


def _count_picks(con, start: datetime, end: datetime) -> int:
    try:
        return int(con.execute(
            "SELECT COUNT(DISTINCT question_id) FROM sibyl_forecasts WHERE status = 'ok' "
            "AND COALESCE(selection_pass, '') <> 'control' AND NOT COALESCE(is_test, FALSE) "
            "AND created_at >= ? AND created_at < ?", [start, end]).fetchone()[0] or 0)
    except Exception:  # noqa: BLE001
        return 0


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------

@dataclass
class Decision:
    part: str
    run: bool
    reason: str
    checked: bool                       # False: own caps, the guard could not say
    cycle: str = ""
    estimate_usd: float = 0.0
    allowance_usd: float = math.inf     # what this part may spend
    spent_usd: float = 0.0
    required_left_usd: float = 0.0
    reserved_usd: float = 0.0           # optional work ranked above it
    budget_usd: float = 0.0


def allowance(state: State, part: str) -> Tuple[float, float, float]:
    """(allowance, required work still to come, optional work ranked above).

    Work the owner's list does not name is counted with the required work:
    it will be spent whatever this part decides.
    """
    me = PARTS[part]
    must = sum(state.left(k, me.stage) for k, p in PARTS.items() if p.kind != OPTIONAL and k != part)
    above = sum(state.left(k, me.stage) for k, p in PARTS.items()
                if p.kind == OPTIONAL and p.drop_rank > me.drop_rank)
    return state.budget - state.total - must - above, must, above


def decide(state: State, part: str, estimate: Optional[float] = None) -> Decision:
    """May this optional part start? Pure: ``state`` holds everything."""
    p = PARTS[part]
    own = state.left(part, p.stage) if estimate is None else max(0.0, float(estimate))
    room, must, above = allowance(state, part)
    # What a costlier part freed by not running is not a cheaper one's to take:
    # the order says who goes first.
    better = [k for k in state.dropped if k in PARTS and PARTS[k].drop_rank > p.drop_rank]
    run = p.kind != OPTIONAL or (own <= room + 1e-9 and not better)
    said = (
        f"spent {state.total:.2f} + still required {must:.2f} + ranked above {above:.2f} "
        f"+ its own {own:.2f} = {state.total + must + above + own:.2f} of {state.budget:.2f}"
        + (f"; {PARTS[better[0]].label} ranks above it and was already dropped" if better else "")
    )
    return Decision(part, run, said if run else f"{NOT_RUN_BUDGET}: {said}", True, state.cycle, own,
                    room, state.total, must, above, state.budget)


def _is_test() -> bool:
    try:
        from pythia.test_mode import is_test_mode

        return bool(is_test_mode())
    except Exception:  # noqa: BLE001
        return False


def _own_caps(part: str, why: str) -> Decision:
    LOG.warning("[cycle-budget] %s runs under its own cap: %s", part, why)
    print(f"::warning title=Cycle guard::{PARTS[part].label} runs under its own cap: {why}")
    return Decision(part, True, f"own cap: {why}", False)


def ask(part: str, *, estimate: Optional[float] = None, con: Any = None, run_id: str = "",
        now: Optional[datetime] = None) -> Decision:
    """Ask before an optional part starts. Never raises.

    The answer is stored, and a second question for the same part, cycle and
    ``run_id`` gets the same answer: a stage that resumes does not reopen it.
    """
    if _is_test():
        return Decision(part, True, "test run: not part of a cycle", False)
    own_con = con is None
    try:
        if own_con:
            from pythia.db.schema import connect

            con = connect(read_only=False)
        have = _stored(con, part, run_id, now) if run_id else None
        if have is not None:
            return have
        state = read_state(con, now=now)
        if state.estimate_from is None:
            return _own_caps(part, "no earlier production cycle to estimate from")
        d = decide(state, part, estimate)
        log_decision(con, d, run_id=run_id, now=now)
        print(f"[cycle-budget] {PARTS[part].label}: {'run' if d.run else 'DROPPED'}; {d.reason}")
        if not d.run:
            print(f"::warning title=Cycle guard::{PARTS[part].label} {d.reason}")
        return d
    except Exception as exc:  # noqa: BLE001 - a cost check never stops a forecast
        from pythia.secret_scrub import scrub_text

        return _own_caps(part, scrub_text(f"{type(exc).__name__}: {exc}")[:200])
    finally:
        if own_con and con is not None:
            try:
                con.close()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------

_DDL = f"""
CREATE TABLE IF NOT EXISTS {LOG_TABLE} (
    cycle TEXT, part TEXT, decision TEXT, reason TEXT, run_id TEXT,
    estimate_usd DOUBLE, allowance_usd DOUBLE, spent_usd DOUBLE,
    required_left_usd DOUBLE, reserved_usd DOUBLE, budget_usd DOUBLE,
    detail_json TEXT, created_at TIMESTAMP, is_test BOOLEAN DEFAULT FALSE
)
"""


def ensure_table(con) -> None:
    con.execute(_DDL)


def log_decision(con, d: Decision, *, run_id: str = "", decision: Optional[str] = None,
                 detail: Optional[Mapping[str, Any]] = None, now: Optional[datetime] = None) -> None:
    ensure_table(con)
    con.execute(
        f"INSERT INTO {LOG_TABLE} (cycle, part, decision, reason, run_id, estimate_usd, allowance_usd, "
        "spent_usd, required_left_usd, reserved_usd, budget_usd, detail_json, created_at, is_test) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [d.cycle or cycle_label(now), d.part, decision or ("run" if d.run else "drop"), d.reason, run_id,
         d.estimate_usd, d.allowance_usd if math.isfinite(d.allowance_usd) else None, d.spent_usd,
         d.required_left_usd, d.reserved_usd, d.budget_usd,
         json.dumps(detail, default=str) if detail else None, now or _utcnow(), _is_test()])


def record_partial(con, part: str, *, dropped: Sequence[str], reason: str, run_id: str = "",
                   now: Optional[datetime] = None) -> None:
    """A part that shrank rather than stopped: what it left out, by name."""
    d = Decision(part, False, f"{NOT_RUN_BUDGET}: {reason}", True)
    log_decision(con, d, run_id=run_id, decision="partial", detail={"dropped": list(dropped)}, now=now)


def _stored(con, part: str, run_id: str, now: Optional[datetime]) -> Optional[Decision]:
    if not _cols(con, LOG_TABLE):
        return None
    row = con.execute(
        f"SELECT decision, reason, estimate_usd, allowance_usd, cycle FROM {LOG_TABLE} WHERE cycle = ? "
        "AND part = ? AND run_id = ? AND decision IN ('run', 'drop') ORDER BY created_at LIMIT 1",
        [cycle_label(now), part, run_id]).fetchone()
    if not row:
        return None
    return Decision(part, row[0] == "run", row[1], True, row[4], float(row[2] or 0),
                    float(row[3]) if row[3] is not None else math.inf)


def dropped_in(con, cycle: Optional[str] = None) -> List[Dict[str, Any]]:
    """What the guard dropped, newest first; [] when it never dropped anything."""
    try:
        if not _cols(con, LOG_TABLE):
            return []
        rows = con.execute(
            f"SELECT cycle, part, decision, reason, detail_json, created_at FROM {LOG_TABLE} "
            "WHERE decision IN ('drop', 'partial') AND NOT COALESCE(is_test, FALSE)"
            + (" AND cycle = ?" if cycle else "") + " ORDER BY created_at DESC",
            [cycle] if cycle else []).fetchall()
    except Exception:  # noqa: BLE001 - a reader never fails a run
        return []
    return [{"cycle": r[0], "part": r[1], "label": PARTS[r[1]].label if r[1] in PARTS else r[1],
             "decision": r[2], "reason": r[3], "detail": json.loads(r[4]) if r[4] else {},
             "at": str(r[5])} for r in rows]


def experiments_not_run(con) -> Dict[str, List[str]]:
    """{experiment id or lane variant: [cycles it lost to the budget]}."""
    out: Dict[str, List[str]] = {}
    for d in dropped_in(con):
        names = list(PART_EXPERIMENTS.get(d["part"], ())) if d["decision"] == "drop" else []
        if d["part"].startswith("lanes"):
            names += [str(x) for x in d["detail"].get("dropped") or []]
        for name in names:
            if d["cycle"] not in out.setdefault(name, []):
                out[name].append(d["cycle"])
    return out


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

def cycle_report(con, *, now: Optional[datetime] = None) -> Dict[str, Any]:
    """The cycle's cost by part, what was dropped, the total against both
    marks, and one-off work apart. ``{"error": ...}`` when unreadable."""
    try:
        st = read_state(con, now=now)
    except Exception as exc:  # noqa: BLE001
        from pythia.secret_scrub import scrub_text

        return {"cycle": cycle_label(now), "error": scrub_text(f"{type(exc).__name__}: {exc}")[:200]}
    status = "over budget" if st.total > st.budget else "over the warning mark" if st.total > st.warn else "ok"
    return {
        "cycle": st.cycle, "total_usd": round(st.total, 2), "budget_usd": st.budget, "warn_usd": st.warn,
        "status": status, "one_off_usd": round(sum(st.one_off.values()), 2),
        "estimate_from": st.estimate_from,
        "parts": [{
            "part": k, "label": p.label, "kind": p.kind, "drop_rank": p.drop_rank or None,
            "spent_usd": round(st.spent.get(k, 0.0), 2), "pending_usd": round(st.pending.get(k, 0.0), 2),
            "estimate_usd": round(st.estimate[k], 2) if k in st.estimate else None,
        } for k, p in PARTS.items() if any(k in d for d in (st.spent, st.pending, st.estimate))],
        "one_off": [{"name": n, "usd": round(v, 2)} for n, v in sorted(st.one_off.items(), key=lambda x: -x[1])],
        "dropped": dropped_in(con, st.cycle),
    }


def render(report: Mapping[str, Any]) -> str:
    """The report as Markdown."""
    head = f"### Cycle cost, {report['cycle']}\n\n"
    if report.get("error"):
        return head + f"The cycle's cost could not be read ({report['error']}). Optional parts used their own caps.\n"
    lines = [
        head + f"USD {report['total_usd']:.2f} spent of a budget of {report['budget_usd']:.0f} "
        f"(warning at {report['warn_usd']:.0f}): {report['status']}. "
        f"One-off work, counted apart: USD {report['one_off_usd']:.2f}.\n",
        f"| part | place | spent USD | in batches, estimated | expected (from {report.get('estimate_from') or 'n/a'}) |",
        "|---|---|---:|---:|---:|",
    ]
    for p in report["parts"]:
        place = f"optional, dropped {p['drop_rank']}" if p["kind"] == OPTIONAL else p["kind"]
        est = f"{p['estimate_usd']:.2f}" if p["estimate_usd"] is not None else ""
        lines.append(f"| {p['label']} | {place} | {p['spent_usd']:.2f} | {p['pending_usd']:.2f} | {est} |")
    for o in report["one_off"]:
        lines.append(f"| {o['name']} | one-off | {o['usd']:.2f} |  |  |")
    lines.append("")
    if report["dropped"]:
        lines.append("Dropped by the cycle guard:\n")
        for d in report["dropped"]:
            names = ", ".join(d["detail"].get("dropped") or [])
            lines.append(f"- {d['label']}: {d['reason']}" + (f" ({names})" if names else ""))
    else:
        lines.append("Nothing was dropped to stay inside the budget.")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Print the monthly cycle's cost table (read-only).")
    ap.add_argument("--db", required=True)
    ap.add_argument("--cycle", default=None, help="YYYY-MM of the cycle's Resolver month (default: now)")
    ap.add_argument("--summary", default=None, help="append the table to this file")
    ap.add_argument("--json", dest="json_out", default=None)
    a = ap.parse_args(argv)
    now = _parse_label(a.cycle) if a.cycle else None
    try:
        import duckdb

        con = duckdb.connect(a.db.replace("duckdb:///", ""), read_only=True)
        try:
            report = cycle_report(con, now=now)
        finally:
            con.close()
    except Exception as exc:  # noqa: BLE001
        report = {"cycle": a.cycle or cycle_label(), "error": f"{type(exc).__name__}"}
    text = render(report)
    print(text)
    if report.get("total_usd", 0) > report.get("warn_usd", math.inf):
        print(f"::warning title=Cycle cost::USD {report['total_usd']:.2f} is past the "
              f"{report['warn_usd']:.0f} mark of a {report['budget_usd']:.0f} budget")
    if a.summary:
        with open(a.summary, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
