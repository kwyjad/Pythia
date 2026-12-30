# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The critic loop: a cross-family critic challenges Sibyl's pool (Dec 2026, shadow only).

Why
---
Metaculus's Summer 2026 FutureEval was won by a bot whose main difference
was a critic loop: the forecaster forecasts, a critic proposes its own
number with reasons, and they go back and forth for up to five rounds, a
fresh critic each round, until the two forecasts are close. Self-critique
with one model has shown no effect in the bot-maker survey (r = -0.04); a
deliberation study found gains only when models from different families
shared information. So the critic here is a second model family, and the
loop is a SHADOW: nothing Sibyl publishes changes.

How it runs
-----------
After the production pool and after the shadow arm, every non-control
question whose production pool is valid (status ok, evidence gate passed)
gets a loop, in descending RC level. Each round has two calls.

1. The critic (``SIBYL_CRITIC_MODEL``, default the registry alias ``gpt``,
   at ``SIBYL_CRITIC_EFFORT``). A fresh critic each round: its prompt carries
   no earlier critic's text. It sees the question and its resolution worded
   exactly as the trials saw them (``agent.question_text``), the defender's
   current forecast (per month ``p_zero``, median, 0.05 and 0.95 positive
   quantiles), and the merged evidence ledger of the pooled trials, rendered
   by ``reconcile.render_ledger`` under the same character cap as the lane R
   brief. It may make up to ``SIBYL_CRITIC_MAX_SEARCHES`` searches or fetches
   through Sibyl's own tools (every URL safety rule applies), and returns its
   own forecast in the trial quantile schema with a short list of factual
   objections, each naming the evidence it rests on (an objection that names
   none is dropped and counted).
2. The defender (the production ``SIBYL_MODEL`` at ``SIBYL_EFFORT``). It sees
   its current forecast, the critic's forecast and objections, and what the
   critic read. It revises or keeps its forecast and says, per objection,
   whether it accepts it and why. It may not search.

The loop stops when the month-1 JSD between the defender's forecast and the
critic's is at most ``SIBYL_CRITIC_STOP_JSD`` (checked after the critic and
again after the defender), or after ``SIBYL_CRITIC_MAX_ROUNDS`` rounds (2: three rounds on every pick
would project past the spend limit, see ``projected_round_usd``).

The critic series
-----------------
The defender's final forecast passed through production's own post-steps:
the outlier guard where it applies (one forecast, so it does not), the
monthly pool, the mix with the reference at the run's weight and the bucket
floor. The defender starts from the production pool read as one month-1 and
one month-6 belief (``aggregate.dist_from_vector``); a defender that never
revised leaves the production pool itself, so its series equals ``sibyl``
exactly. Production and critic series differ only in the loop.

Stored in ``sibyl_forecasts.critic_json`` (with every round's two forecasts,
the objections and which the defender accepted, the month-1 JSDs, rounds
used, whether it converged, and the share of the gap each side closed) and
NEVER in ``forecasts_raw`` or ``forecasts_ensemble``; ``sibyl.score_variants``
scores it as ``__ext_sibyl_critic``.

The gap shares are measured on the month-1 expected bucket index: the
defender closed (D_final - D_start) / (C_first - D_start), the critics
closed (C_first - C_last) / (C_first - D_start). A defender share near 1
with a critic share near 0 is the failure seen with Gemini in FutureEval:
the defender gave way.

When it does not run
--------------------
``sibyl_runs.critic_status``: ``off`` (``SIBYL_CRITIC_MODEL=off``, or a test
injected the production model and not the critic's, so the critic would
have gone to the network), ``backtest``, ``not_started`` (before
``SIBYL_CRITIC_FROM``, 2027-01), ``expired`` (after ``SIBYL_CRITIC_UNTIL``,
2027-06), ``unknown_model``, ``unsupported_provider`` (only OpenAI is wired),
``no_key`` (``OPENAI_API_KEY`` missing), ``budget`` (the monthly cycle guard,
``pythia/cycle_budget.py``, left no room: "not run, budget"). Once it ran: ``ok``, ``cap`` (a
question was skipped or a loop cut short for spend or headroom) or
``error`` (the phase raised; production is untouched, it was already
written).

Cost
----
Every dollar (critic, defender, the critic's searches) is cost kind
``critic``; it counts toward the run's hard cap like any other and is
limited on its own by ``SIBYL_CRITIC_MAX_USD`` (6). No loop starts within
``SIBYL_SHADOW_HEADROOM_USD`` plus one projected loop of the run's hard cap,
or within ``SIBYL_SHADOW_HEADROOM_MIN`` of its time cap: the critic runs
after the shadow arm and stops before the shadow arm would have. A round
does not start when it would take critic spend past its limit.

Reading it
----------
``critic_comparison`` reports critic minus ``sibyl`` per score type, a mean
of per-question differences with a 90% interval that resamples questions,
"not yet" below ``SIBYL_CRITIC_MIN_QUESTIONS`` (20), and the mean rounds
used, the convergence rate and the mean share each side closed. It is a
finding; adopting the loop is the owner's decision.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sibyl import config as _cfg

logger = logging.getLogger(__name__)

CRITIC_MODEL_NAME = "__ext_sibyl_critic"
SCORE_TYPES = ("brier", "log", "crps")
#: Every value sibyl_runs.critic_status can take.
CRITIC_STATUSES = ("ok", "off", "backtest", "not_started", "expired", "unknown_model",
                   "unsupported_provider", "no_key", "cap", "error", "budget")
MAX_OBJECTIONS = 6
DOC_CHARS_FOR_DEFENDER = 2500

ModelCall = Callable[[str], Tuple[str, Dict[str, Any], str]]


# ---------------------------------------------------------------------------
# Whether the loop runs, and on what
# ---------------------------------------------------------------------------


@dataclass
class CriticSetup:
    status: str  # on | off | backtest | not_started | expired | unknown_model | ...
    provider: str = ""
    model_id: str = ""
    critic_call: Optional[ModelCall] = None
    defender_call: Optional[ModelCall] = None

    @property
    def on(self) -> bool:
        return self.status == "on" and self.critic_call is not None


def _ym(value: str) -> Optional[Tuple[int, int]]:
    m = re.fullmatch(r"(\d{4})-(\d{2})", (value or "").strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


def resolve_critic_model(ref: Optional[str] = None) -> Optional[Tuple[str, str]]:
    """(provider, model_id) for ``SIBYL_CRITIC_MODEL``; None when it does not resolve."""
    from sibyl.shadow import resolve_shadow_model  # noqa: PLC0415

    return resolve_shadow_model(_cfg.CRITIC_MODEL if ref is None else ref)


def openai_critic_call(model_id: str) -> ModelCall:
    """One critic call through ``forecaster.providers.call_openai``."""

    def call(prompt: str) -> Tuple[str, Dict[str, Any], str]:
        from forecaster.providers import call_openai, estimate_cost_usd  # noqa: PLC0415

        effort = _cfg.CRITIC_EFFORT if _cfg.CRITIC_EFFORT not in ("", "off", "none") else None
        result = call_openai(
            prompt, model_id, 1.0,
            reasoning_effort=effort,
            prompt_cache_key="pythia:sibyl:critic",
        )
        usage = dict(result.usage or {})
        if not usage.get("cost_usd"):
            usage["cost_usd"] = estimate_cost_usd(model_id, usage)
        return result.text or "", usage, result.error or ""

    return call


def _default_defender_call(prompt: str) -> Tuple[str, Dict[str, Any], str]:
    from sibyl.agent import _call_model  # noqa: PLC0415

    return _call_model(prompt)


def critic_setup(
    *,
    today: Optional[date] = None,
    backtest: Optional[bool] = None,
    model_call_injected: bool = False,
    critic_call: Optional[ModelCall] = None,
    defender_call: Optional[ModelCall] = None,
) -> CriticSetup:
    """Decide whether the critic loop runs this run, and with which calls."""
    today = today or date.today()
    backtest = _cfg.BACKTEST_MODE if backtest is None else backtest
    if (_cfg.CRITIC_MODEL or "").lower() in ("", "off", "none"):
        return CriticSetup("off")
    if backtest:
        return CriticSetup("backtest")
    start, end = _ym(_cfg.CRITIC_FROM), _ym(_cfg.CRITIC_UNTIL)
    if start is None or end is None:
        logger.warning("sibyl.critic: SIBYL_CRITIC_FROM=%r / SIBYL_CRITIC_UNTIL=%r are not "
                       "YYYY-MM; the loop is off", _cfg.CRITIC_FROM, _cfg.CRITIC_UNTIL)
        return CriticSetup("off")
    now = (today.year, today.month)
    if now < start:
        return CriticSetup("not_started")
    if now > end:
        return CriticSetup("expired")
    resolved = resolve_critic_model()
    if resolved is None:
        logger.warning("sibyl.critic: SIBYL_CRITIC_MODEL=%r does not resolve; the loop is off",
                       _cfg.CRITIC_MODEL)
        return CriticSetup("unknown_model")
    provider, model_id = resolved
    defender = defender_call or _default_defender_call
    if critic_call is not None:
        return CriticSetup("on", provider, model_id, critic_call, defender)
    if provider != "openai":
        logger.warning("sibyl.critic: provider %r is not wired for the critic", provider)
        return CriticSetup("unsupported_provider", provider, model_id)
    if not (os.getenv("OPENAI_API_KEY") or "").strip():
        logger.warning("sibyl.critic: OPENAI_API_KEY is not set; the critic loop is skipped "
                       "(critic_status=no_key). Production is unaffected.")
        return CriticSetup("no_key", provider, model_id)
    if model_call_injected:
        logger.info("sibyl.critic: the production model is injected and the critic is not; "
                    "the loop is off so the critic cannot reach the network")
        return CriticSetup("off", provider, model_id)
    return CriticSetup("on", provider, model_id, openai_critic_call(model_id), defender)


# ---------------------------------------------------------------------------
# What a question hands the loop
# ---------------------------------------------------------------------------


@dataclass
class CriticContext:
    """Built by ``process_question`` for a non-control question with a valid pool."""

    question: Any  # SibylQuestion
    forecast_months: List[str]
    country_name: str
    as_of: date
    metric: str
    trials: List[Any]  # the pooled production trials
    pool_vectors: Dict[int, List[float]]  # the raw production pool
    final_vectors: Dict[int, List[float]]  # what production published
    reference: Optional[Dict[int, List[float]]]
    weight: float
    rc_level: Optional[int] = None

    @property
    def question_id(self) -> str:
        return self.question.question_id


Forecast = Dict[int, Any]  # {1: MonthDist, 6: MonthDist}


def start_forecast(ctx: CriticContext) -> Forecast:
    """The production pool read as one month-1 and one month-6 belief."""
    from sibyl.aggregate import dist_from_vector  # noqa: PLC0415

    return {m: dist_from_vector(ctx.pool_vectors[m], ctx.metric) for m in (1, 6)}


# ---------------------------------------------------------------------------
# Rendering and parsing
# ---------------------------------------------------------------------------


def _fmt(x: Optional[float]) -> str:
    from sibyl.reconcile import _fmt as fmt  # noqa: PLC0415

    return fmt(x)


def forecast_summary(fc: Forecast) -> str:
    """Per month: p_zero, median, 0.05 and 0.95 positive quantiles."""
    from sibyl.trials import month_median  # noqa: PLC0415

    lines = []
    for m in (1, 6):
        d = fc[m]
        med = month_median(d.p_zero, d.qpos)
        lines.append(
            f"  month {m}: p_zero {d.p_zero:.2f}, median {_fmt(med)}, positive 0.05 "
            f"{_fmt(d.qpos.get(0.05))}, 0.95 {_fmt(d.qpos.get(0.95))}"
        )
    return "\n".join(lines)


def forecast_dict(fc: Forecast) -> Dict[str, Any]:
    return {
        f"month_{m}": {
            "p_zero": round(float(fc[m].p_zero), 6),
            "quantiles_positive": {str(k): round(float(v), 3) for k, v in sorted(fc[m].qpos.items())},
        }
        for m in (1, 6)
    }


def parse_forecast(raw: Any) -> Forecast:
    """{"month_1": {...}, "month_6": {...}} in the trial quantile schema."""
    from sibyl.belief_state import BeliefStateError, _parse_month  # noqa: PLC0415

    if not isinstance(raw, dict):
        raise BeliefStateError("forecast missing or not an object")
    out: Forecast = {}
    for m in (1, 6):
        mb, _rep = _parse_month(raw.get(f"month_{m}"), f"month_{m}")
        out[m] = mb.dist()
    return out


def parse_objections(raw: Any) -> Tuple[List[Dict[str, str]], int]:
    """(objections that name their evidence, objections dropped for naming none)."""
    out: List[Dict[str, str]] = []
    dropped = 0
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            dropped += 1
            continue
        point = str(item.get("point") or "").strip()
        evidence = str(item.get("evidence") or "").strip()
        if not point or not evidence:
            dropped += 1
            continue
        out.append({"point": point[:600], "evidence": evidence[:400]})
    if len(out) > MAX_OBJECTIONS:
        dropped += len(out) - MAX_OBJECTIONS
        out = out[:MAX_OBJECTIONS]
    return out, dropped


def month1_jsd(a: Forecast, b: Forecast, metric: str) -> float:
    from sibyl.aggregate import month_vector  # noqa: PLC0415
    from sibyl.trials import _js  # noqa: PLC0415

    return float(_js(month_vector(a[1], metric), month_vector(b[1], metric)))


def expected_bucket(fc: Forecast, metric: str) -> float:
    from sibyl.aggregate import month_vector  # noqa: PLC0415

    return float(sum(i * p for i, p in enumerate(month_vector(fc[1], metric))))


def _quantile_keys() -> str:
    from sibyl.agent import _quantile_keys_hint  # noqa: PLC0415

    return _quantile_keys_hint()


_CRITIC_HEAD = """You are the critic in a forecasting debate. Another forecaster (the defender) has made the forecast below after researching the question. Your job is to make your OWN forecast of the same question and to name the factual points where the defender's forecast is wrong. You are not asked to agree or to split the difference: if the evidence supports the defender, say so by forecasting close to it; if it does not, forecast what it does support.

FORECAST AS-OF DATE: {as_of}. Treat this as "today". Do not use information published after it."""

_CRITIC_TASK = """=== YOUR TASK ===
You may make up to {max_searches} tool call(s) in all before you answer ({searches_left} left):
- "brave_search": action_input = {{"query": "...", "lane": "news" | "reference"}}
- "reliefweb_search": action_input = {{"query": "..."}}
- "fetch_url": action_input = {{"url": "..."}}

To use a tool, respond with ONLY: {{"actions": [{{"action": "...", "action_input": {{...}}}}]}}
To answer, respond with ONLY:
{{
  "forecast": {{
    "month_1": {{"p_zero": <probability>, "quantiles_positive": {{{quantile_keys}}}}},
    "month_6": {{"p_zero": <probability>, "quantiles_positive": {{{quantile_keys}}}}}
  }},
  "objections": [{{"point": "a factual point where the defender is wrong, and which way it moves the forecast", "evidence": "the ledger item, URL or document it rests on"}}]
}}
p_zero is the probability the resolving source records ZERO for that month; quantiles_positive are the 0.05..0.95 quantiles of the {metric} count GIVEN it is positive, in raw units, each at least 1, non-decreasing. At most {max_objections} objections; each must name the evidence it rests on, or it is dropped. No objections is a valid answer."""


def build_critic_prompt(ctx: CriticContext, defender: Forecast, ledger_text: str, *,
                        research: Sequence[Dict[str, Any]], searches_left: int,
                        feedback: str = "") -> str:
    from sibyl.agent import question_text  # noqa: PLC0415

    parts = [
        _CRITIC_HEAD.format(as_of=ctx.as_of.isoformat()),
        question_text(ctx.question, ctx.forecast_months, ctx.country_name),
        "=== THE DEFENDER'S FORECAST ===\n" + forecast_summary(defender),
        "=== THE EVIDENCE THE DEFENDER'S RESEARCH RECORDED ===\n" + ledger_text,
    ]
    if research:
        lines = ["=== YOUR OWN RESEARCH SO FAR ==="]
        for r in research:
            lines.append(f"[{r['action']}: {r['target']}] ({'ok' if r['ok'] else 'failed'})\n"
                         f"{r['text']}")
        parts.append("\n".join(lines))
    parts.append(_CRITIC_TASK.format(
        max_searches=_cfg.CRITIC_MAX_SEARCHES, searches_left=searches_left,
        quantile_keys=_quantile_keys(), metric=ctx.metric, max_objections=MAX_OBJECTIONS))
    if feedback:
        parts.append(feedback)
    return "\n\n".join(parts) + "\n"


_DEFENDER_HEAD = """You made the forecast below after researching this question. A critic, a forecaster from a different model family, has read your evidence, may have searched further, and proposes its own forecast with objections. Weigh each objection on its evidence. Revise your forecast where an objection is right and keep it where it is not. Do not move toward the critic only because it disagrees: a forecast that splits the difference with no reason is worse than either. You may not search.

FORECAST AS-OF DATE: {as_of}."""

_DEFENDER_TASK = """=== YOUR TASK ===
Respond with ONLY:
{{
  "decision": "revise" | "keep",
  "forecast": {{
    "month_1": {{"p_zero": <probability>, "quantiles_positive": {{{quantile_keys}}}}},
    "month_6": {{"p_zero": <probability>, "quantiles_positive": {{{quantile_keys}}}}}
  }},
  "responses": [{{"objection": <its number>, "accept": true | false, "why": "one or two sentences"}}]
}}
With "keep", "forecast" may be left out. Answer every objection by its number."""


def build_defender_prompt(ctx: CriticContext, defender: Forecast, critic: Forecast,
                          objections: Sequence[Dict[str, str]],
                          documents: Sequence[Dict[str, Any]], feedback: str = "") -> str:
    from sibyl.agent import question_text  # noqa: PLC0415

    obj_lines = [f"{i}. {o['point']} (evidence: {o['evidence']})"
                 for i, o in enumerate(objections, start=1)] or ["(none)"]
    parts = [
        _DEFENDER_HEAD.format(as_of=ctx.as_of.isoformat()),
        question_text(ctx.question, ctx.forecast_months, ctx.country_name),
        "=== YOUR CURRENT FORECAST ===\n" + json.dumps(forecast_dict(defender), indent=2),
        "=== THE CRITIC'S FORECAST ===\n" + forecast_summary(critic),
        "=== THE CRITIC'S OBJECTIONS ===\n" + "\n".join(obj_lines),
    ]
    if documents:
        lines = ["=== WHAT THE CRITIC READ ==="]
        for d in documents:
            lines.append(f"[{d['action']}: {d['target']}]\n{d['text'][:DOC_CHARS_FOR_DEFENDER]}")
        parts.append("\n".join(lines))
    parts.append(_DEFENDER_TASK.format(quantile_keys=_quantile_keys()))
    if feedback:
        parts.append(feedback)
    return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# One critic, one defender
# ---------------------------------------------------------------------------


@dataclass
class _Spend:
    """Where a loop's calls are logged and costed."""

    tracker: Any
    sibyl_run_id: str
    question: Any
    write_log: Optional[Callable[..., None]]
    provider: str
    model_id: str
    total: float = 0.0

    def add(self, cost: float) -> None:
        from sibyl.cost import COST_KIND_CRITIC  # noqa: PLC0415

        cost = max(0.0, float(cost or 0.0))
        self.total += cost
        self.tracker.add(self.question.question_id, COST_KIND_CRITIC, cost)

    def log(self, *, prompt: str, response: str, provider: str, model_id: str,
            usage: Dict[str, Any], error: str, call_type: str) -> None:
        if self.write_log is None:
            return
        try:
            self.write_log(
                run_id=self.sibyl_run_id, question_id=self.question.question_id,
                prompt_text=prompt, response_text=response, provider=provider,
                model_id=model_id, usage=usage, iso3=self.question.iso3,
                hazard_code=self.question.hazard_code, metric=self.question.metric,
                error_text=error or "", hs_run_id=self.question.hs_run_id,
                call_type=call_type,
            )
        except Exception as exc:  # noqa: BLE001 - the ledger never stops a loop
            logger.warning("sibyl.critic: llm_calls write failed: %s", exc)


@dataclass
class CriticTurn:
    forecast: Optional[Forecast] = None
    objections: List[Dict[str, str]] = field(default_factory=list)
    objections_dropped: int = 0
    research: List[Dict[str, Any]] = field(default_factory=list)
    n_tool_calls: int = 0
    n_calls: int = 0
    error: Optional[str] = None
    prompts: List[str] = field(default_factory=list)


def run_critic(ctx: CriticContext, defender: Forecast, ledger_text: str, call: ModelCall,
               spend: _Spend, *, round_no: int) -> CriticTurn:
    """One fresh critic: up to MAX_SEARCHES tool calls, then its forecast."""
    from sibyl.agent import _execute_tool, _search_terms  # noqa: PLC0415
    from sibyl.belief_state import BeliefStateError, _extract_json, _parse_actions  # noqa: PLC0415

    turn = CriticTurn()
    searches_left = max(0, int(_cfg.CRITIC_MAX_SEARCHES))
    feedback = ""
    terms = _search_terms(ctx.question, ctx.country_name)
    max_calls = searches_left + 2
    while turn.n_calls < max_calls:
        prompt = build_critic_prompt(ctx, defender, ledger_text, research=turn.research,
                                     searches_left=searches_left, feedback=feedback)
        turn.prompts.append(prompt)
        turn.n_calls += 1
        text, usage, error = call(prompt)
        spend.add(usage.get("cost_usd") or 0.0)
        spend.log(prompt=prompt, response=text, provider=spend.provider,
                  model_id=spend.model_id, usage=usage, error=error,
                  call_type=f"sibyl_critic_r{round_no}_critic{turn.n_calls}")
        if error:
            turn.error = f"provider error: {error[:200]}"
            feedback = f"NOTE: your previous response failed ({error[:120]}). Respond again."
            continue
        try:
            obj = _extract_json(text)
        except BeliefStateError as exc:
            turn.error = f"unparseable: {exc}"
            feedback = f"NOTE: your previous response was rejected ({exc}). Respond with ONLY JSON."
            continue
        if "forecast" in obj:
            try:
                turn.forecast = parse_forecast(obj.get("forecast"))
            except BeliefStateError as exc:
                turn.error = f"bad forecast: {exc}"
                feedback = f"NOTE: your forecast was rejected ({exc}). Respond again."
                continue
            turn.objections, turn.objections_dropped = parse_objections(obj.get("objections"))
            turn.error = None
            return turn
        try:
            calls, _dropped, _trunc = _parse_actions(obj)
        except BeliefStateError as exc:
            turn.error = f"no forecast and no action: {exc}"
            feedback = "NOTE: give your forecast now, in the answer shape."
            continue
        if not calls or searches_left <= 0:
            feedback = ("NOTE: you have no tool calls left. Give your forecast now, "
                        "in the answer shape.")
            continue
        for tcall in calls[:searches_left]:
            searches_left -= 1
            turn.n_tool_calls += 1
            try:
                res = _execute_tool(tcall, ctx.as_of, question=ctx.question, terms=terms)
            except Exception as exc:  # noqa: BLE001 - a bad tool call costs the critic only
                turn.research.append({"action": tcall.action, "target": tcall.action_input,
                                      "ok": False, "text": f"(tool failed: {exc})"[:300]})
                continue
            spend.add(res.cost_usd)
            if res.tool == "brave_search" and res.cost_usd > 0:
                spend.log(prompt=tcall.action_input, response=(res.text or "")[:2000],
                          provider="brave", model_id="brave-web-search",
                          usage={"prompt_tokens": 0, "completion_tokens": 0,
                                 "total_tokens": 0, "cost_usd": res.cost_usd},
                          error=res.error or "", call_type=f"sibyl_critic_r{round_no}_search")
            turn.research.append({
                "action": tcall.action, "target": tcall.action_input, "ok": bool(res.ok),
                "text": (res.text or "")[: _cfg.EXTRACTION_SKIP_CHARS],
            })
        feedback = ""
    turn.error = turn.error or "no forecast within the call limit"
    return turn


@dataclass
class DefenderTurn:
    forecast: Forecast
    revised: bool = False
    responses: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None


def run_defender(ctx: CriticContext, current: Forecast, critic: CriticTurn, call: ModelCall,
                 spend: _Spend, *, round_no: int) -> DefenderTurn:
    """The defender revises or keeps. A failure keeps the current forecast."""
    from sibyl.belief_state import BeliefStateError, _extract_json  # noqa: PLC0415
    from sibyl.config import MODEL  # noqa: PLC0415

    docs = [r for r in critic.research if r.get("ok")]
    feedback = ""
    last_error = None
    for attempt in (1, 2):
        prompt = build_defender_prompt(ctx, current, critic.forecast, critic.objections, docs,
                                       feedback)
        text, usage, error = call(prompt)
        spend.add(usage.get("cost_usd") or 0.0)
        spend.log(prompt=prompt, response=text, provider="anthropic", model_id=MODEL,
                  usage=usage, error=error, call_type=f"sibyl_critic_r{round_no}_defender")
        if error:
            last_error = f"provider error: {error[:200]}"
            try:
                from sibyl.agent import note_provider_refusal  # noqa: PLC0415

                note_provider_refusal("anthropic", error)
            except Exception:  # noqa: BLE001
                pass
            feedback = "NOTE: your previous response failed. Respond again."
            continue
        try:
            obj = _extract_json(text)
            responses = _responses(obj.get("responses"), len(critic.objections))
            decision = str(obj.get("decision") or "").strip().lower()
            if decision == "revise":
                return DefenderTurn(parse_forecast(obj.get("forecast")), True, responses)
            if decision == "keep":
                return DefenderTurn(current, False, responses)
            raise BeliefStateError(f"decision must be 'revise' or 'keep', got {decision!r}")
        except BeliefStateError as exc:
            last_error = f"unparseable: {exc}"
            feedback = f"NOTE: your previous response was rejected ({exc}). Respond with ONLY JSON."
    return DefenderTurn(current, False, [], last_error)


def _responses(raw: Any, n: int) -> List[Dict[str, Any]]:
    out = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            k = int(item.get("objection"))
        except (TypeError, ValueError):
            continue
        if 1 <= k <= n:
            out.append({"objection": k, "accept": bool(item.get("accept")),
                        "why": str(item.get("why") or "")[:400]})
    return out


# ---------------------------------------------------------------------------
# The loop and its series
# ---------------------------------------------------------------------------


def build_critic_series(ctx: CriticContext, final: Forecast, revised: bool) -> Dict[str, Any]:
    """The defender's final forecast through production's post-steps.

    A defender that never revised leaves the production pool itself, so the
    series equals what Sibyl published. One forecast: the outlier guard
    (three or more members) does not apply.
    """
    from sibyl.aggregate import pool_months, publish_vectors  # noqa: PLC0415
    from sibyl.spd import apply_bucket_floor  # noqa: PLC0415

    if not revised:
        return {"raw_by_month": {"vectors": {str(m): v for m, v in sorted(ctx.pool_vectors.items())}},
                "final_by_month": {str(m): list(v) for m, v in sorted(ctx.final_vectors.items())},
                "outlier_guard": "not applicable (one forecast)", "revised": False}
    pool = pool_months([final], ctx.metric)
    out = {
        m: apply_bucket_floor(v)
        for m, v in publish_vectors(pool.vectors, ctx.reference, ctx.weight).items()
    }
    return {"raw_by_month": pool.to_dict(),
            "final_by_month": {str(m): v for m, v in sorted(out.items())},
            "outlier_guard": "not applicable (one forecast)", "revised": True}


def _share(num: float, gap: float) -> Optional[float]:
    return None if abs(gap) < 1e-9 else round(num / gap, 4)


def run_loop(ctx: CriticContext, setup: CriticSetup, spend: _Spend, *,
             round_allowed: Callable[[], Optional[str]]) -> Dict[str, Any]:
    """One question's debate. *round_allowed* returns a stop reason or None."""
    from sibyl.reconcile import render_ledger  # noqa: PLC0415

    ledger_text, n_items, n_dropped = render_ledger(ctx.trials)
    start = start_forecast(ctx)
    current = start
    revised_ever = False
    rounds: List[Dict[str, Any]] = []
    critic_eb: List[float] = []
    converged = False
    stop_reason = "max_rounds"
    for r in range(1, max(1, int(_cfg.CRITIC_MAX_ROUNDS)) + 1):
        why_not = round_allowed()
        if why_not:
            stop_reason = why_not
            break
        critic = run_critic(ctx, current, ledger_text, setup.critic_call, spend, round_no=r)
        rec: Dict[str, Any] = {
            "round": r,
            "defender_before": forecast_dict(current),
            "critic_forecast": forecast_dict(critic.forecast) if critic.forecast else None,
            "objections": critic.objections,
            "objections_dropped": critic.objections_dropped,
            "critic_research": [{k: v for k, v in x.items() if k != "text"} for x in critic.research],
            "critic_calls": critic.n_calls,
            "critic_tool_calls": critic.n_tool_calls,
            "critic_error": critic.error,
        }
        if critic.forecast is None:
            rounds.append(rec)
            stop_reason = "critic_failed"
            break
        critic_eb.append(expected_bucket(critic.forecast, ctx.metric))
        jsd_before = month1_jsd(current, critic.forecast, ctx.metric)
        rec["jsd_before_defender"] = round(jsd_before, 6)
        if jsd_before <= _cfg.CRITIC_STOP_JSD:
            rec["defender_asked"] = False
            rec["jsd_month1"] = rec["jsd_before_defender"]
            rounds.append(rec)
            converged, stop_reason = True, "converged"
            break
        d = run_defender(ctx, current, critic, setup.defender_call, spend, round_no=r)
        current = d.forecast
        revised_ever = revised_ever or d.revised
        jsd_after = month1_jsd(current, critic.forecast, ctx.metric)
        rec.update({
            "defender_asked": True,
            "defender_revised": d.revised,
            "defender_after": forecast_dict(current),
            "responses": d.responses,
            "objections_accepted": [x["objection"] for x in d.responses if x["accept"]],
            "defender_error": d.error,
            "jsd_month1": round(jsd_after, 6),
        })
        rounds.append(rec)
        if jsd_after <= _cfg.CRITIC_STOP_JSD:
            converged, stop_reason = True, "converged"
            break
    payload: Dict[str, Any] = {
        "model": f"{setup.provider}:{setup.model_id}",
        "rounds": rounds,
        "rounds_used": len(rounds),
        "converged": converged,
        "stop_reason": stop_reason,
        "ledger_items": n_items,
        "ledger_items_dropped": n_dropped,
        "stop_jsd": _cfg.CRITIC_STOP_JSD,
        "max_rounds": _cfg.CRITIC_MAX_ROUNDS,
    }
    if not critic_eb:
        payload["status"] = stop_reason if stop_reason != "max_rounds" else "no_round"
        payload["cost_usd"] = round(spend.total, 6)
        return payload
    d0 = expected_bucket(start, ctx.metric)
    gap = critic_eb[0] - d0
    payload["gap"] = {
        "measure": "month-1 expected bucket index",
        "defender_start": round(d0, 4),
        "defender_final": round(expected_bucket(current, ctx.metric), 4),
        "critic_first": round(critic_eb[0], 4),
        "critic_last": round(critic_eb[-1], 4),
        "share_closed_by_defender": _share(expected_bucket(current, ctx.metric) - d0, gap),
        "share_closed_by_critic": _share(critic_eb[0] - critic_eb[-1], gap),
    }
    payload["final_forecast"] = forecast_dict(current)
    payload.update(build_critic_series(ctx, current, revised_ever))
    payload["reference_weight"] = ctx.weight if ctx.reference else 0.0
    payload["status"] = "ok"
    payload["cost_usd"] = round(spend.total, 6)
    return payload


# ---------------------------------------------------------------------------
# The phase
# ---------------------------------------------------------------------------


@dataclass
class CriticCounters:
    status: str
    model: str = ""
    n_series: int = 0
    n_skipped: int = 0
    cost_usd: float = 0.0
    skip_reasons: Dict[str, int] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return {
            "critic_status": self.status,
            "critic_model": self.model or None,
            "n_critic_series": self.n_series,
            "n_critic_skipped": self.n_skipped,
        }


def projected_round_usd(provider_model: Optional[Tuple[str, str]] = None) -> float:
    """A round's cost from the price table and typical token counts.

    Critic: up to MAX_SEARCHES + 1 calls of ~4,000 prompt tokens (the
    ledger at its 12,000-character cap) growing by ~1,500 a search, ~3,000
    output tokens each (reasoning included); defender: one ~3,000-token
    prompt and ~3,000 output tokens; $0.005 a search. Measured from the
    test prompts (tests/test_sibyl_critic.py) and a little above them; the
    real reasoning length is the uncertain part. About $0.21 a round with
    GPT-6.1 Sol and Claude Opus 5.5.
    """
    try:
        from forecaster.providers import estimate_cost_usd  # noqa: PLC0415
        from sibyl.config import MODEL  # noqa: PLC0415

        model_id = (provider_model or resolve_critic_model() or ("openai", "gpt-6.1-sol"))[1]
        n = max(0, int(_cfg.CRITIC_MAX_SEARCHES))
        critic = sum(
            estimate_cost_usd(model_id, {"prompt_tokens": 4000 + 1500 * i,
                                         "completion_tokens": 3000})
            for i in range(n + 1)
        )
        defender = estimate_cost_usd(MODEL, {"prompt_tokens": 3000, "completion_tokens": 3000})
        return float(critic + defender + 0.005 * n)
    except Exception:  # noqa: BLE001
        return 0.25


def _store(con, sibyl_run_id: str, question_id: str, payload: Dict[str, Any]) -> None:
    try:
        con.execute(
            "UPDATE sibyl_forecasts SET critic_json = ?, critic_cost_usd = ? "
            "WHERE sibyl_run_id = ? AND question_id = ?",
            [json.dumps(payload, default=str), float(payload.get("cost_usd") or 0.0),
             sibyl_run_id, question_id],
        )
    except Exception as exc:  # noqa: BLE001 - the critic record never stops a run
        logger.warning("sibyl.critic: could not store the critic series of %s: %s",
                       question_id, exc)


def _rc_order(ctx: CriticContext) -> Tuple[int, str]:
    lvl = ctx.rc_level if ctx.rc_level is not None else -1
    return (-int(lvl), ctx.question_id)


def run_critic_phase(
    con: Any,
    contexts: Sequence[CriticContext],
    setup: CriticSetup,
    *,
    sibyl_run_id: str,
    tracker: Any,
    minutes_left: Callable[[], float],
    write_log: Optional[Callable[..., None]] = None,
) -> CriticCounters:
    """Run the loop on every context, highest RC level first. Never raises."""
    counters = CriticCounters(status=setup.status,
                              model=f"{setup.provider}:{setup.model_id}" if setup.model_id else "")
    if not setup.on:
        return counters
    counters.status = "ok"
    try:
        per_round = projected_round_usd((setup.provider, setup.model_id))
        per_loop = per_round * max(1, int(_cfg.CRITIC_MAX_ROUNDS))
        spent = {"total": 0.0}

        def _headroom(projected: float) -> Optional[str]:
            if spent["total"] + projected > _cfg.CRITIC_MAX_USD:
                return "critic spend limit"
            if (tracker.run_cost_usd + _cfg.SHADOW_HEADROOM_USD + projected
                    >= tracker.run_hard_cap_usd):
                return "run budget headroom"
            if minutes_left() <= _cfg.SHADOW_HEADROOM_MIN:
                return "run time headroom"
            return None

        def _skip(ctx: CriticContext, reason: str) -> None:
            counters.n_skipped += 1
            counters.skip_reasons[reason] = counters.skip_reasons.get(reason, 0) + 1
            if counters.status != "error":
                counters.status = "cap"
            _store(con, sibyl_run_id, ctx.question_id,
                   {"status": "skipped", "reason": reason, "model": counters.model,
                    "cost_usd": 0.0})

        for ctx in sorted(contexts, key=_rc_order):
            # A loop starts only with room for one round; its rounds then
            # check again, so the limit binds on the round, not the question.
            reason = _headroom(per_round)
            if reason:
                logger.warning("sibyl.critic: %s; %s not started", reason, ctx.question_id)
                _skip(ctx, reason)
                continue
            spend = _Spend(tracker, sibyl_run_id, ctx.question, write_log,
                           setup.provider, setup.model_id)
            base = spent["total"]

            def _round_allowed(_spend=spend, _base=base) -> Optional[str]:
                spent["total"] = _base + _spend.total
                return _headroom(per_round)

            try:
                payload = run_loop(ctx, setup, spend, round_allowed=_round_allowed)
            except Exception as exc:  # noqa: BLE001 - one question's loop must not sink the rest
                logger.exception("sibyl.critic: loop failed on %s: %s", ctx.question_id, exc)
                counters.status = "error"
                payload = {"status": "error", "error": str(exc)[:300], "model": counters.model,
                           "cost_usd": round(spend.total, 6)}
            spent["total"] = base + spend.total
            payload.setdefault("model", counters.model)
            if payload.get("stop_reason") in ("critic spend limit", "run budget headroom",
                                              "run time headroom"):
                if counters.status != "error":
                    counters.status = "cap"
                counters.skip_reasons[payload["stop_reason"]] = (
                    counters.skip_reasons.get(payload["stop_reason"], 0) + 1)
            if payload.get("status") == "ok":
                counters.n_series += 1
            _store(con, sibyl_run_id, ctx.question_id, payload)
        counters.cost_usd = round(spent["total"], 6)
        logger.info("sibyl.critic: %d series, %d skipped, $%.2f %s (projected $%.2f a loop)",
                    counters.n_series, counters.n_skipped, counters.cost_usd,
                    counters.skip_reasons or "", per_loop)
    except Exception as exc:  # noqa: BLE001 - the critic never touches production
        logger.exception("sibyl.critic: phase failed: %s", exc)
        counters.status = "error"
    return counters


# ---------------------------------------------------------------------------
# Reading it back: critic minus sibyl, paired over questions
# ---------------------------------------------------------------------------


def _mean(vals: Sequence[float]) -> Optional[float]:
    vals = [float(v) for v in vals if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def critic_comparison(con: Any, *, include_test: bool = False,
                      min_questions: Optional[int] = None) -> Dict[str, Any]:
    """Critic minus production, per score type, over the questions both scored.

    ``__ext_sibyl_critic`` against ``sibyl`` on the latest Sibyl forecast of
    each question; per-question value is the mean over resolved horizons,
    the 90% interval resamples questions; "not yet" below *min_questions*.
    Also the loop's own measures over every stored loop: mean rounds used,
    convergence rate, mean share of the gap each side closed. Negative
    differences: the critic series scored better. Never raises.
    """
    from sibyl.shadow import _paired  # noqa: PLC0415

    min_q = int(_cfg.CRITIC_MIN_QUESTIONS if min_questions is None else min_questions)
    empty_loop = {"n_loops": 0, "mean_rounds_used": None, "convergence_rate": None,
                  "mean_share_closed_by_defender": None, "mean_share_closed_by_critic": None}
    out: Dict[str, Any] = {"series": _paired({}, min_q), "min_questions": min_q,
                           "model": None, "loop": dict(empty_loop)}
    try:
        cols = {str(r[1]).lower() for r in con.execute(
            "PRAGMA table_info('sibyl_forecasts')").fetchall()}
        if "critic_json" not in cols:
            return out
        has_scores = bool(con.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_name = 'scores'").fetchone())
        test_f = (" AND NOT COALESCE(f.is_test, FALSE)"
                  if not include_test and "is_test" in cols else "")
        ev = " AND COALESCE(f.evidence_ok, TRUE)" if "evidence_ok" in cols else ""
        order = "f.created_at DESC NULLS LAST, " if "created_at" in cols else ""
        rows = con.execute(
            f"""
            SELECT question_id, run_id, critic_json FROM (
                SELECT f.question_id, f.run_id, f.critic_json,
                       ROW_NUMBER() OVER (PARTITION BY f.question_id
                           ORDER BY {order}f.sibyl_run_id DESC) AS rn
                FROM sibyl_forecasts f
                WHERE f.status = 'ok'{ev}{test_f}
            ) WHERE rn = 1
            """
        ).fetchall()
        from pythia.tools.scoring_class import scored_only_clause  # noqa: PLC0415

        s_test = "" if include_test else " AND NOT COALESCE(a.is_test, FALSE)"
        s_test += scored_only_clause(con, "a")
        diffs: Dict[str, Dict[str, float]] = {}
        rounds, conv, d_share, c_share = [], [], [], []
        model = None
        for qid, run_id, cj in rows:
            payload = json.loads(cj) if cj else {}
            if payload.get("status") != "ok":
                continue
            model = model or payload.get("model")
            rounds.append(payload.get("rounds_used"))
            conv.append(1.0 if payload.get("converged") else 0.0)
            gap = payload.get("gap") or {}
            d_share.append(gap.get("share_closed_by_defender"))
            c_share.append(gap.get("share_closed_by_critic"))
            if not has_scores:
                continue
            for st, v in con.execute(
                f"""
                SELECT a.score_type, AVG(a.value - b.value)
                FROM scores a JOIN scores b
                  ON a.question_id = b.question_id AND a.horizon_m = b.horizon_m
                 AND a.score_type = b.score_type
                WHERE a.question_id = ? AND a.model_name = ? AND a.run_id IS NULL
                  AND b.model_name = 'sibyl' AND b.run_id = ?
                  {s_test}
                GROUP BY 1
                """,
                [qid, CRITIC_MODEL_NAME, run_id],
            ).fetchall():
                if v is not None:
                    diffs.setdefault(str(qid), {})[str(st)] = float(v)
        out["series"] = _paired(diffs, min_q)
        out["model"] = model
        out["loop"] = {
            "n_loops": len(rounds),
            "mean_rounds_used": _mean(rounds),
            "convergence_rate": _mean(conv),
            "mean_share_closed_by_defender": _mean(d_share),
            "mean_share_closed_by_critic": _mean(c_share),
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("sibyl.critic: comparison failed: %s", exc)
    return out
