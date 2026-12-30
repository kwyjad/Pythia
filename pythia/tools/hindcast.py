# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Hindcast harness: test a prompt variant on past questions with known outcomes (Dec 2026).

"Hindcast", never "replay" (the batch layer's word for serving a stored
answer). For each resolved past question whose SPD prompt was logged
(``llm_calls.prompt_text``), the harness sends to a model, today:

* ``control`` — the OLD conflict prompt (``legacy``): the prompt as it was sent,
  unchanged, or, for a Track 1 question of a run from January 2027, whose
  members were sent ``ace_v2b``, the old prompt the run built and stored beside
  it (``pythia/conflict_prompt.py``). Nothing is rebuilt from today's database;
  a question with no stored old prompt is left out and counted;
* each variant — the control prompt with the variant's named sections replaced
  (``forecaster.prompt_lanes.build_variant_prompt``, the SAME function the
  live lanes use), with any data the variant needs computed as of the
  original forecast date (``variant_data(known_at=...)``).

Variants are compared with the control, paired on (question, horizon), never
with the original live forecast. Control against the live forecast is
reported too: a control that beats the live forecast by more than its
paired interval allows is flagged as possibly LEAKED.

Leakage has three guards:

1. a documented knowledge cutoff per model (``pythia/config.yaml``
   ``llm.knowledge_cutoffs``, each with its source URL); a model with none is
   not eligible;
2. a question-horizon is eligible for a model only when its target month
   starts at least one month after that cutoff;
3. no web search or self-search in any hindcast call (:func:`ensure_no_search`).

Rows go to ``hindcast_forecasts`` only: never ``forecasts_raw``,
``forecasts_ensemble`` or ``scores``, so nothing here reaches weights, advice,
recalibration, the dashboard or the public release (``build_release_db``
drops the table). Idempotent on (question, horizon, model, variant, source
call). Hindcast evidence may choose which lanes run live; it cannot promote a
prompt on its own (``docs/experiments_register.yml``).

CLI::

    python -m pythia.tools.hindcast --variants ace_v2a,ace_v2b \\
        --models claude-opus-5-5 --hazard ACE --metric FATALITIES --max-usd 10
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

TABLE = "hindcast_forecasts"
CONTROL = "control"
BATCH_FAMILY = "hindcast"
SUMMARY_FILE = "hindcast_summary.csv"
SUMMARY_COLUMNS = [
    "variant", "model", "track", "n_eligible_pairs", "n_questions", "rps_diff_vs_control",
    "lo90", "hi90", "rps_diff_vs_v2b", "v2b_lo90", "v2b_hi90", "n_pairs_vs_v2b",
    "mass_on_anchor_modal", "entropy", "share_no_update", "share_updates_citing_group_a",
    "mean_cost_usd", "n_calls",
    "control_minus_live", "control_live_lo90", "control_live_hi90", "n_live_pairs", "live_models",
    "leak_flag",
    # Pre-13 December follow-up (Dec 2026): the references, the anchored
    # lane, breaks/stays and the leak verdict (pythia/tools/hindcast_rescore.py).
    "n_ref_questions",
]
try:
    from pythia.tools.hindcast_rescore import RESCORE_COLUMNS as _RESCORE_COLUMNS

    SUMMARY_COLUMNS += [c for c in _RESCORE_COLUMNS if c not in SUMMARY_COLUMNS]
except Exception:  # pragma: no cover - defensive
    pass
#: The variant every batch 3 variant is also compared with, paired.
V2B = "ace_v2b"
DATING_CHECK_FILE = "dating_check.csv"
ROWS_FILE = "hindcast_forecasts.csv"
TRACK2_LIVE_NAME = "track2_flash"
NO_SEARCH_ENV = {
    "PYTHIA_FORECASTER_SELF_SEARCH": "0",
    "PYTHIA_SPD_WEB_SEARCH_ENABLED": "0",
    "PYTHIA_MODEL_SELF_SEARCH_ENABLED": "0",
    "PYTHIA_WEB_RESEARCH_ENABLED": "0",
    "PYTHIA_RETRIEVER_ENABLED": "0",
}
MEMBER_NOTE_MARKER = "\n\nCALIBRATION NOTE FOR THIS MODEL"


def ensure_no_search() -> None:
    """Switch off every web-search and self-search path for this process."""
    for k, v in NO_SEARCH_ENV.items():
        os.environ[k] = v


# ---------------------------------------------------------------------------
# Cutoffs and eligibility
# ---------------------------------------------------------------------------

def knowledge_cutoffs() -> Dict[str, Dict[str, str]]:
    """``{model_id: {cutoff: 'YYYY-MM', source: url, ...}}`` from config."""
    try:
        from pythia.config import load

        return dict(((load() or {}).get("llm") or {}).get("knowledge_cutoffs") or {})
    except Exception:  # noqa: BLE001
        return {}


def _ym_add(ym: str, n: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7]) + n
    y += (m - 1) // 12
    m = (m - 1) % 12 + 1
    return f"{y:04d}-{m:02d}"


def first_eligible_month(cutoff_ym: str) -> str:
    """The first target month that starts at least one month after the
    cutoff. A month-only cutoff is read as the END of that month: Jun 2026
    gives 2026-08 (1 August is a month after 30 June; 1 July is not)."""
    return _ym_add(cutoff_ym[:7], 2)


def horizon_eligible(target_ym: str, cutoff_ym: Optional[str]) -> bool:
    if not cutoff_ym:
        return False
    return str(target_ym)[:7] >= first_eligible_month(cutoff_ym)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def ensure_table(con) -> None:
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            hindcast_run_id TEXT,
            question_id TEXT,
            horizon_m INTEGER,
            model_id TEXT,
            variant TEXT,
            probs_json TEXT,
            source_call_id TEXT,
            source_run_id TEXT,
            source_model_id TEXT,
            forecast_date DATE,
            cutoff_used TEXT,
            eligible BOOLEAN,
            cost_usd DOUBLE,
            no_update BOOLEAN,
            anchor_modal INTEGER,
            applied_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_test BOOLEAN DEFAULT FALSE
        )
        """
    )


def _table_exists(con, name: str) -> bool:
    try:
        return bool(con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0])
    except Exception:  # noqa: BLE001
        return False


def _cols(con, t: str) -> set:
    try:
        return {str(r[1]).lower() for r in con.execute(f"PRAGMA table_info('{t}')").fetchall()}
    except Exception:  # noqa: BLE001
        return set()


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

@dataclass
class Source:
    call_id: str
    run_id: str
    question_id: str
    iso3: str
    window_ym: str
    track: Optional[int]
    model_id: str
    prompt: str
    forecast_date: date
    resolved: Dict[int, int] = field(default_factory=dict)  # horizon -> outcome bucket
    #: The prompt the live members answered: ``legacy`` or ``ace_v2b``.
    #: ``prompt`` is the old prompt in both cases.
    sent_version: str = "legacy"


def source_prompt_version(applied_json: Any) -> str:
    """The prompt version a stored hindcast row's source question was sent."""
    try:
        return str((json.loads(applied_json or "{}") or {}).get("source_prompt_version") or "legacy")
    except (TypeError, ValueError):
        return "legacy"


def load_sources(con, *, hazard: str, metric: str, prefer_model: Optional[str] = None,
                 dropped: Optional[Dict[str, int]] = None) -> List[Source]:
    """One logged SPD prompt per (production run, resolved question).

    The sent prompt is shared by every member except a member's own
    calibration note at its tail, which is cut off. The call of
    ``prefer_model`` is used where there is one, else the first by model id.
    """
    from pythia import conflict_prompt as cp
    from pythia.buckets import n_buckets_for  # noqa: F401
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    if not _table_exists(con, "llm_calls") or not _table_exists(con, "resolutions"):
        return []
    cols = _cols(con, "llm_calls")
    id_col = "call_id" if "call_id" in cols else ("id" if "id" in cols else None)
    ts_col = "timestamp" if "timestamp" in cols else "created_at"
    id_expr = f"CAST(c.{id_col} AS VARCHAR)" if id_col else "md5(c.prompt_text)"
    test_sql = " AND NOT COALESCE(c.is_test, FALSE)" if "is_test" in cols else ""
    track_sel = "q.track" if "track" in _cols(con, "questions") else "NULL"
    rows = con.execute(
        f"""
        SELECT {id_expr}, c.run_id, c.question_id, upper(q.iso3),
               CAST(q.window_start_date AS VARCHAR), {track_sel}, c.model_id, c.prompt_text,
               c.{ts_col}
        FROM llm_calls c JOIN questions q ON q.question_id = c.question_id
        WHERE c.call_type = 'spd_v2' AND c.phase = 'spd_v2'
          AND upper(q.hazard_code) = ? AND upper(q.metric) = ?
          AND NOT COALESCE(q.is_test, FALSE){test_sql}
          AND c.prompt_text IS NOT NULL AND length(c.prompt_text) > 1000
          AND (c.error_text IS NULL OR c.error_text = '')
          AND EXISTS (SELECT 1 FROM resolutions r WHERE r.question_id = c.question_id)
        ORDER BY c.run_id, c.question_id, c.model_id
        """,
        [hazard.upper(), metric.upper()],
    ).fetchall()
    # One source per question: its latest production run (a question
    # re-asked in the same epoch counts once, as the forecast of record does).
    latest: Dict[str, str] = {}
    for r in rows:
        q, run = str(r[2]), str(r[1])
        if run > latest.get(q, ""):
            latest[q] = run
    rows = [r for r in rows if str(r[1]) == latest.get(str(r[2]))]
    chosen: Dict[Tuple[str, str], tuple] = {}
    for r in rows:
        key = (str(r[1]), str(r[2]))
        if key not in chosen or (prefer_model and str(r[6]) == prefer_model and str(chosen[key][6]) != prefer_model):
            chosen[key] = r
    res: Dict[str, Dict[int, int]] = {}
    for qid, h, v in con.execute(
        "SELECT question_id, horizon_m, value FROM resolutions WHERE value IS NOT NULL"
    ).fetchall():
        j = _bucket_index_for_value(float(v), metric.upper())
        if j is not None:
            res.setdefault(str(qid), {})[int(h)] = j
    out = []
    for (run, qid), r in sorted(chosen.items()):
        prompt = str(r[7])
        cut = prompt.find(MEMBER_NOTE_MARKER)
        if cut > 0:
            prompt = prompt[:cut]
        ts = r[8]
        fdate = ts.date() if isinstance(ts, datetime) else (ts if isinstance(ts, date) else None)
        if fdate is None or not r[4]:
            continue
        sent = cp.LEGACY
        if cp.V2B_MARKER in prompt:
            sent = cp.V2B
            row = cp.load(con, run, qid)
            prompt = ((row or {}).get("legacy_prefix") or "") + ((row or {}).get("legacy_suffix") or "")
            if not prompt:
                if dropped is not None:
                    k = "sent ace_v2b with no stored old prompt"
                    dropped[k] = dropped.get(k, 0) + 1
                continue
        out.append(Source(
            call_id=str(r[0]), run_id=run, question_id=qid, iso3=str(r[3]), window_ym=str(r[4])[:7],
            track=int(r[5]) if r[5] is not None else None, model_id=str(r[6]), prompt=prompt,
            forecast_date=fdate, resolved=res.get(qid, {}), sent_version=sent,
        ))
    return out


def eligible_horizons(src: Source, cutoff_ym: Optional[str]) -> List[int]:
    return [h for h in sorted(src.resolved) if horizon_eligible(_ym_add(src.window_ym, h - 1), cutoff_ym)]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def variant_prompt(con, src: Source, variant: str,
                   dated: Optional[List[Dict[str, Any]]] = None) -> Tuple[Optional[str], Dict[str, Any]]:
    """The prompt for ``variant`` built from the SENT prompt; ``(None, report)``
    when the variant cannot be built (no reference pool as of that date).
    The report carries the variant's data under ``_data`` (the move-call
    lane composes its answer against the anchor in it)."""
    if variant == CONTROL:
        return src.prompt, {"variant": CONTROL, "applied": [], "missing": []}
    from forecaster.prompt_lanes import attach_dating, build_variant_prompt, variant_data

    keys = [_ym_add(src.window_ym, i) for i in range(6)]
    data = variant_data(con, iso3=src.iso3, window_ym=src.window_ym, known_at=src.forecast_date,
                        forecast_keys=keys, variant=variant)
    if not data.get("anchor_block"):
        return None, {"variant": variant, "reason": data.get("anchor_reason")}
    from forecaster.prompt_variants import VARIANTS

    if (VARIANTS.get(variant) or {}).get("dating"):
        if dated is None:
            return None, {"variant": variant, "reason": "evidence not dated"}
        attach_dating(data, dated)
    _p, text, report = build_variant_prompt("", src.prompt, variant, data)
    report["_data"] = {k: data.get(k) for k in ("anchor_spds", "level_ym", "dated_lane_ids")}
    return text, report


def date_source(con, src: Source, *, call=None) -> Tuple[Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Date the evidence items of one sent prompt (``ace_dated``): stored
    result first, else one cheap call. Never raises."""
    from forecaster.prompt_variants import date_items, extract_items, load_stored_dating, store_dating

    try:
        have = load_stored_dating(con, context="hindcast", question_id=src.question_id,
                                  source_call_id=src.call_id)
        if have is not None:
            return have, {"status": "cached", "cost_usd": 0.0}
        items = extract_items(src.prompt)
        dated, meta = asyncio.run(date_items(items, src.forecast_date.isoformat(), call=call))
        store_dating(con, context="hindcast", run_id=src.run_id, question_id=src.question_id,
                     level_ym="", items=dated, model_id=str(meta.get("model_id") or ""),
                     cost_usd=float(meta.get("cost_usd") or 0.0), status=str(meta.get("status") or "ok"),
                     source_call_id=src.call_id)
        return ([{**it, "question_id": src.question_id} for it in dated],
                {k: meta.get(k) for k in ("status", "cost_usd", "model_id", "error")})
    except Exception as exc:  # noqa: BLE001
        return None, {"status": "error", "error": str(exc), "cost_usd": 0.0}


# ---------------------------------------------------------------------------
# Parsing and scoring
# ---------------------------------------------------------------------------

def parse_answer(text: str, window_ym: str, k: int, variant: str,
                 data: Optional[Dict[str, Any]] = None) -> Tuple[Dict[int, List[float]], Optional[dict]]:
    """``({horizon: probs}, trace)`` for any variant: a move-call answer is
    composed against the anchor (the same function the live lane uses);
    every other answer is parsed as an SPD."""
    from forecaster.prompt_variants import cited_groups, compose_lane_answer, response_kind

    if response_kind(variant) == "move_call":
        keys = [_ym_add(window_ym, i) for i in range(6)]
        anchor = {int(h): v for h, v in ((data or {}).get("anchor_spds") or {}).items()}
        spds, trace = compose_lane_answer(text, anchor, keys)
        return {i + 1: spds[key] for i, key in enumerate(keys) if key in spds}, trace
    probs, trace = parse_probs(text, window_ym, k)
    if variant == "ace_dated" and isinstance(trace, dict):
        trace = {**trace, "lane_check": cited_groups(trace)}
    return probs, trace


def parse_probs(text: str, window_ym: str, k: int) -> Tuple[Dict[int, List[float]], Optional[dict]]:
    """``({horizon: probs}, reasoning_trace)`` from a model answer."""
    from forecaster.cli import _safe_json_loads, _salvage_spds_object

    obj = None
    try:
        obj = _safe_json_loads(text)
    except Exception:  # noqa: BLE001
        obj = _salvage_spds_object(text)
    if not isinstance(obj, dict):
        return {}, None
    spds = obj.get("spds") if isinstance(obj.get("spds"), dict) else {}
    out: Dict[int, List[float]] = {}
    for label, payload in spds.items():
        probs = payload.get("probs") if isinstance(payload, dict) else payload
        if not isinstance(probs, list) or len(probs) != k:
            continue
        lab = str(label)[:7]
        try:
            h = (int(lab[:4]) - int(window_ym[:4])) * 12 + int(lab[5:7]) - int(window_ym[5:7]) + 1
        except ValueError:
            continue
        if 1 <= h <= 6:
            vals = [max(0.0, float(x)) for x in probs]
            z = sum(vals)
            if z > 0:
                out[h] = [x / z for x in vals]
    trace = obj.get("reasoning_trace") if isinstance(obj.get("reasoning_trace"), dict) else None
    return out, trace


def rps(p: Sequence[float], j: int) -> float:
    from pythia.tools.anchored_pool import rps as _rps

    return _rps(p, j)


def _entropy(p: Sequence[float]) -> float:
    return -sum(x * math.log(x) for x in p if x > 0)


def _ci(by_q: Dict[str, List[float]]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    from scripts.ai_bundle.error_attribution import _cluster_mean_ci

    return _cluster_mean_ci(by_q, n_boot=2000)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

@dataclass
class Job:
    src: Source
    model_id: str
    provider: str
    variant: str
    prompt: str
    horizons: List[int]
    cutoff: str
    applied: Dict[str, Any]

    @property
    def key(self) -> str:
        raw = f"{self.src.question_id}|{self.src.call_id}|{self.model_id}|{self.variant}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    @property
    def data(self) -> Dict[str, Any]:
        return dict(self.applied.get("_data") or {})

    def spec(self):
        """The model spec, at one thinking level lower for a ``lower`` variant."""
        ms = _model_spec(self.model_id)
        from forecaster.prompt_variants import VARIANTS, lower_thinking

        if (VARIANTS.get(self.variant) or {}).get("thinking") == "lower":
            low = lower_thinking(ms)
            if low:
                ms = replace(ms, thinking=low)
        return ms


def _model_spec(model_id: str):
    from forecaster.providers import ModelSpec

    for ms in _ensemble_specs():
        if ms.model_id == model_id:
            return replace(ms, purpose="spd_v2", shadow=True)
    provider = "anthropic" if "claude" in model_id else ("google" if "gemini" in model_id else "openai")
    # A member absent from DEFAULT_ENSEMBLE (no API key in this process) still
    # takes its configured thinking level, so the hindcast asks the model the
    # way production does and the lower-effort sub-arm has a level to step from.
    thinking = None
    try:
        from pythia.llm_profiles import get_ensemble_resolved

        for e in get_ensemble_resolved():
            if e.get("model_id") == model_id:
                thinking = e.get("thinking")
                break
    except Exception:  # noqa: BLE001
        thinking = None
    return ModelSpec(name=model_id, provider=provider, model_id=model_id, weight=1.0, active=True,
                     purpose="spd_v2", thinking=thinking)


def _ensemble_specs():
    try:
        from forecaster.providers import DEFAULT_ENSEMBLE

        return list(DEFAULT_ENSEMBLE)
    except Exception:  # noqa: BLE001
        return []


def _done_keys(con, run_id: str) -> set:
    if not _table_exists(con, TABLE):
        return set()
    rows = con.execute(
        f"SELECT DISTINCT question_id, source_call_id, model_id, variant FROM {TABLE} "
        "WHERE probs_json IS NOT NULL"
    ).fetchall()
    return {hashlib.sha1(f"{q}|{c}|{m}|{v}".encode("utf-8")).hexdigest()[:16] for q, c, m, v in rows}


def plan(con, *, variants: Sequence[str], models: Sequence[str], hazard: str, metric: str,
         max_questions: Optional[int] = None, date_evidence: bool = True,
         dating_call=None) -> Tuple[List[Job], Dict[str, Any]]:
    """The jobs to run and a report of eligibility per model.

    ``ace_dated`` needs each source's evidence dated first (one cheap call
    per source, ``date_evidence``); with it off (a dry run) the variant is
    reported unbuildable rather than called on an undated prompt."""
    from forecaster.prompt_variants import VARIANTS, lower_thinking

    cutoffs = knowledge_cutoffs()
    report: Dict[str, Any] = {"models": {}, "variants": list(variants),
                              "dating": {"sources": 0, "cost_usd": 0.0, "failed": 0, "items": []}}
    dated_by_src: Dict[str, Optional[List[Dict[str, Any]]]] = {}
    jobs: List[Job] = []
    arms = [CONTROL] + [v for v in variants if v != CONTROL]
    for model_id in models:
        cut = (cutoffs.get(model_id) or {}).get("cutoff")
        mrep = {"cutoff": cut, "source": (cutoffs.get(model_id) or {}).get("source"),
                "eligible_question_horizons": 0, "eligible_questions": 0, "sources": 0,
                "variant_unbuildable": 0}
        report["models"][model_id] = mrep
        if not cut:
            mrep["reason"] = "no documented knowledge cutoff: not eligible"
            continue
        left_out: Dict[str, int] = {}
        sources = load_sources(con, hazard=hazard, metric=metric, prefer_model=model_id, dropped=left_out)
        mrep["sources"] = len(sources)
        mrep["sources_by_sent_prompt"] = {v: sum(1 for s in sources if s.sent_version == v)
                                          for v in sorted({s.sent_version for s in sources})}
        if left_out:
            mrep["sources_left_out"] = left_out
        n_q = 0
        for src in sources:
            hs = eligible_horizons(src, cut)
            if not hs:
                continue
            n_q += 1
            if max_questions and n_q > max_questions:
                break
            mrep["eligible_question_horizons"] += len(hs)
            ms = _model_spec(model_id)
            dated = None
            if date_evidence and any((VARIANTS.get(a) or {}).get("dating") for a in arms):
                if src.call_id not in dated_by_src:
                    d, meta = date_source(con, src, call=dating_call)
                    dated_by_src[src.call_id] = d
                    report["dating"]["sources"] += 1
                    report["dating"]["cost_usd"] += float(meta.get("cost_usd") or 0.0)
                    if meta.get("status") == "error" or d is None:
                        report["dating"]["failed"] += 1
                    elif d:
                        report["dating"]["items"].extend(d)
                dated = dated_by_src[src.call_id]
            for v in arms:
                if (VARIANTS.get(v) or {}).get("thinking") == "lower" and not lower_thinking(ms):
                    sk = mrep.setdefault("skipped", {})
                    sk[f"{v}: no lower thinking level"] = sk.get(f"{v}: no lower thinking level", 0) + 1
                    continue
                # Only ace_dated takes the dated items (the three-argument
                # form is the test seam every other variant keeps).
                text, rep = (variant_prompt(con, src, v, dated=dated) if (VARIANTS.get(v) or {}).get("dating")
                             else variant_prompt(con, src, v))
                if text is None:
                    mrep["variant_unbuildable"] += 1
                    mrep.setdefault("unbuildable_by_variant", {}).setdefault(v, 0)
                    mrep["unbuildable_by_variant"][v] += 1
                    continue
                jobs.append(Job(src=src, model_id=model_id, provider=ms.provider, variant=v,
                                prompt=text, horizons=hs, cutoff=cut, applied=rep))
        mrep["eligible_questions"] = min(n_q, max_questions or n_q)
    return jobs, report


#: Seed for the source draw when the USD cap cannot pay for every source
#: (prompt 13 Part E).
CAP_SEED = 20261208


def cap_by_source(jobs: Sequence["Job"], max_usd: float, *, batch: bool = True,
                  seed: int = CAP_SEED) -> Tuple[List["Job"], Dict[str, Any]]:
    """The jobs the cap admits, as whole sources (prompt 13 Part E).

    A source (one sent prompt, on one model) is admitted with every variant
    the plan built for it, or not at all, so every lane is compared on the same
    questions. Sources are drawn in a fixed random order (``seed``), not the
    plan's order (oldest run first), so a cap that binds keeps a random sample
    of sources rather than the oldest ones. Until prompt 13 the runners walked
    the plan job by job and skipped any job that would overshoot, then carried
    on: a source at the boundary got some lanes and not others, and a cheaper
    prompt later in the list could slip in after a dearer one was refused."""
    import random

    groups: Dict[Tuple[str, str], List[Job]] = {}
    for j in jobs:
        groups.setdefault((str(j.src.call_id), j.model_id), []).append(j)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    spent, kept, dropped = 0.0, [], 0
    for k in keys:
        cost = sum(_cost(j.model_id, j.prompt, batch=batch) for j in groups[k])
        if spent + cost > max_usd:
            dropped += 1
            continue
        spent += cost
        kept.extend(groups[k])
    order = {id(j): i for i, j in enumerate(jobs)}
    kept.sort(key=lambda j: order[id(j)])
    return kept, {"sources": len(keys), "sources_admitted": len(keys) - dropped, "sources_dropped": dropped,
                  "jobs_admitted": len(kept), "jobs": len(jobs), "estimated_usd": round(spent, 4),
                  "seed": seed}


def _cost(model_id: str, prompt: str, out_tokens: int = 4000, batch: bool = True) -> float:
    try:
        from forecaster.providers import estimate_cost_usd

        u = {"prompt_tokens": max(1, len(prompt) // 4), "completion_tokens": out_tokens}
        if batch:
            u["service_tier"] = "batch"
        return float(estimate_cost_usd(model_id, u) or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


def _applied_record(job: Job, trace: Optional[dict]) -> Dict[str, Any]:
    """What was replaced, plus the trace checks a summary reads (the dated
    lane's cited groups, the move-call flag); never the anchor vectors."""
    rec = {k: v for k, v in job.applied.items() if k != "_data"}
    rec["source_prompt_version"] = job.src.sent_version
    if isinstance(trace, dict):
        if trace.get("lane_check"):
            rec["lane_check"] = trace["lane_check"]
        mc = trace.get("move_call")
        if isinstance(mc, dict):
            rec["move_call"] = {k: mc.get(k) for k in ("month_1", "month_3", "point_outside_most_likely_class")}
    return rec


def _write_result(con, run_id: str, job: Job, probs: Dict[int, List[float]], trace: Optional[dict],
                  cost: float) -> None:
    from forecaster.prompt_lanes import ANCHOR_BLOCK_START  # noqa: F401

    ensure_table(con)
    no_update = None
    anchor_modal = None
    if isinstance(trace, dict):
        ups = trace.get("updates")
        no_update = (not ups) if isinstance(ups, list) else None
        spd = (trace.get("prior") or {}).get("spd")
        if isinstance(spd, dict):
            spd = next(iter(spd.values()), None)
        if isinstance(spd, list) and spd:
            try:
                vals = [float(x) for x in spd]
                anchor_modal = max(range(len(vals)), key=lambda i: vals[i])
            except (TypeError, ValueError):
                anchor_modal = None
    con.execute(
        f"DELETE FROM {TABLE} WHERE question_id = ? AND source_call_id = ? AND model_id = ? AND variant = ?",
        [job.src.question_id, job.src.call_id, job.model_id, job.variant],
    )
    for h in range(1, 7):
        con.execute(
            f"""INSERT INTO {TABLE} (hindcast_run_id, question_id, horizon_m, model_id, variant,
                probs_json, source_call_id, source_run_id, source_model_id, forecast_date,
                cutoff_used, eligible, cost_usd, no_update, anchor_modal, applied_json, is_test)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [run_id, job.src.question_id, h, job.model_id, job.variant,
             json.dumps(probs.get(h)) if h in probs else None, job.src.call_id, job.src.run_id,
             job.src.model_id, job.src.forecast_date, job.cutoff, h in job.horizons,
             cost if h == 1 else 0.0, no_update, anchor_modal, json.dumps(_applied_record(job, trace)),
             os.getenv("PYTHIA_TEST_MODE", "0") in ("1", "true", "yes")],
        )


async def _run_sync(jobs: Sequence[Job], *, call: Callable, con, run_id: str, k: int,
                    max_usd: float) -> Dict[str, Any]:
    spent = 0.0
    stats = {"ok": 0, "failed": 0, "stopped_by_cap": 0}
    for job in jobs:
        est = _cost(job.model_id, job.prompt, batch=False)
        if spent + est > max_usd:
            stats["stopped_by_cap"] += 1
            continue
        text, usage, error = await call(job.spec(), job.prompt)
        cost = float((usage or {}).get("cost_usd") or est)
        spent += cost
        if error or not text:
            stats["failed"] += 1
            continue
        probs, trace = parse_answer(text, job.src.window_ym, k, job.variant, job.data)
        if not probs:
            stats["failed"] += 1
            continue
        _write_result(con, run_id, job, probs, trace, cost)
        stats["ok"] += 1
    stats["spent_usd"] = round(spent, 4)
    return stats


async def _default_call(ms, prompt: str):
    from forecaster.providers import call_chat_ms

    return await call_chat_ms(ms, prompt, 0.2, log_call=False, component="Hindcast",
                              prompt_key="hindcast.spd")


def _run_batch(jobs: Sequence[Job], *, con, run_id: str, k: int, max_usd: float,
               wait_hours: float = 20.0, poll_sec: int = 120) -> Dict[str, Any]:
    """Submit the jobs as one batch family under this run's own pipeline id,
    wait (bounded), collect, write. Jobs the cap excludes are not submitted."""
    from forecaster.providers import build_body_for_spec
    from pythia import llm_batch

    from pythia.db.schema import ensure_schema

    ensure_schema(con)
    spent = 0.0
    queued: List[Job] = []
    for job in jobs:
        est = _cost(job.model_id, job.prompt, batch=True)
        if spent + est > max_usd:
            continue
        spent += est
        body = build_body_for_spec(job.spec(), job.prompt, 0.2)
        llm_batch.enqueue_request(
            con, family=BATCH_FAMILY, provider=job.provider, model_id=job.model_id,
            request_body=body, prompt_text=job.prompt, question_id=job.key, model_key="h",
            pipeline_id=run_id,
        )
        queued.append(job)
    rep = llm_batch.submit_pending_report(con, family=BATCH_FAMILY, pipeline_id=run_id, stage="hindcast",
                                          run_id=run_id)
    deadline = time.time() + wait_hours * 3600
    while time.time() < deadline:
        pend = [b for b in llm_batch.pending_batches(con, run_id) if b.get("family") == BATCH_FAMILY]
        if not pend:
            break
        for b in pend:
            st = llm_batch.poll_batch(con, b["batch_id"])
            if st is not None and (st.state == "ended" or st.terminal):
                llm_batch.collect_batch(con, b["batch_id"])
        if [b for b in llm_batch.pending_batches(con, run_id) if b.get("family") == BATCH_FAMILY]:
            time.sleep(poll_sec)
    stats = {"queued": len(queued), "batches": len(rep.created), "ok": 0, "failed": 0,
             "estimated_usd": round(spent, 4)}
    for job in queued:
        hit = llm_batch.get_result(con, BATCH_FAMILY, question_id=job.key, model_key="h", pipeline_id=run_id)
        if not hit or hit.get("status", "succeeded") != "succeeded":
            stats["failed"] += 1
            continue
        probs, trace = parse_answer(hit.get("text") or "", job.src.window_ym, k, job.variant, job.data)
        if not probs:
            stats["failed"] += 1
            continue
        from forecaster.prompt_variants import usage_cost

        _write_result(con, run_id, job, probs, trace, usage_cost(job.model_id, hit.get("usage")))
        stats["ok"] += 1
    return stats


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _live_score(live: Dict[Tuple, float], qid, h, run, src_model, track) -> Tuple[Optional[float], Optional[str]]:
    names = []
    if src_model:
        names += [f"{src_model}__raw", str(src_model)]
    if str(track) == "2":
        names.append(TRACK2_LIVE_NAME)
    for name in names:
        v = live.get((qid, h, name, run))
        if v is not None:
            return v, name
    return None, None


def export_rows(con, path: Path, run_id: Optional[str] = None) -> int:
    """Write this hindcast run's rows to CSV, so the evidence outlives the
    runner (the DB the workflow writes is a copy and is never uploaded)."""
    if not _table_exists(con, TABLE):
        return 0
    where, params = ("WHERE hindcast_run_id = ?", [run_id]) if run_id else ("", [])
    rel = con.execute(f"SELECT * FROM {TABLE} {where} ORDER BY question_id, horizon_m, variant", params)
    cols = [d[0] for d in rel.description]
    data = rel.fetchall()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(data)
    return len(data)


def summarize(con, *, metric: str = "FATALITIES") -> List[Dict[str, Any]]:
    """Per (variant, model, track), and per (variant, model) over both tracks
    (``track`` "all"): variant minus control, paired; variant minus
    ``ace_v2b``, paired, for every batch 3 variant; and the control against
    the original live forecast of the same model and run."""
    if not _table_exists(con, TABLE):
        return []
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    rows = con.execute(
        f"""SELECT h.question_id, h.horizon_m, h.model_id, h.variant, h.probs_json, h.source_run_id,
                   h.no_update, h.anchor_modal, q.track, r.value, h.source_model_id, h.cost_usd,
                   h.applied_json
            FROM {TABLE} h JOIN questions q ON q.question_id = h.question_id
            JOIN resolutions r ON r.question_id = h.question_id AND r.horizon_m = h.horizon_m
            WHERE h.eligible AND h.probs_json IS NOT NULL"""
    ).fetchall()
    cell: Dict[Tuple, Dict[str, Any]] = {}
    for qid, h, model, variant, pj, src_run, nu, am, track, v, src_model, cost, aj in rows:
        j = _bucket_index_for_value(float(v), metric)
        if j is None:
            continue
        p = json.loads(pj)
        try:
            ap = json.loads(aj or "{}")
        except ValueError:
            ap = {}
        cell.setdefault((qid, h, model, src_run, track, src_model), {})[variant] = {
            "rps": rps(p, j), "p": p, "nu": nu, "am": am, "cost": float(cost or 0.0),
            "check": (ap or {}).get("lane_check"),
            "sent": source_prompt_version(aj)}
    live: Dict[Tuple, float] = {}
    if _table_exists(con, "scores"):
        for qid, h, model, run, val in con.execute(
            "SELECT question_id, horizon_m, model_name, run_id, value FROM scores WHERE score_type = 'crps'"
        ).fetchall():
            live[(qid, h, model, run)] = float(val)
    groups: Dict[Tuple[str, str, Any], Dict[str, Any]] = {}
    for (qid, h, model, run, track, src_model), per in cell.items():
        ctrl = per.get(CONTROL)
        if not ctrl:
            continue
        v2b = per.get(V2B)
        for variant, d in per.items():
            if variant == CONTROL:
                continue
            for tk in (track, "all"):
                g = groups.setdefault((variant, model, tk),
                                      {"diff": {}, "v2b": {}, "live": {}, "modal": [], "ent": [], "nu": [],
                                       "live_models": set(), "cost": [], "cite_a": [0, 0]})
                g["diff"].setdefault(qid, []).append(d["rps"] - ctrl["rps"])
                if v2b and variant != V2B:
                    g["v2b"].setdefault(qid, []).append(d["rps"] - v2b["rps"])
                if d["am"] is not None and d["am"] < len(d["p"]):
                    g["modal"].append(d["p"][d["am"]])
                g["ent"].append(_entropy(d["p"]))
                if d["nu"] is not None:
                    g["nu"].append(1.0 if d["nu"] else 0.0)
                if h == 1 or d["cost"]:
                    if d["cost"]:
                        g["cost"].append(d["cost"])
                chk = d.get("check") or {}
                if h == 1 and chk.get("groups") is not None:
                    g["cite_a"][0] += sum(1 for x in chk["groups"] if x == "A")
                    g["cite_a"][1] += len(chk["groups"])
                # The live forecast is the one the SENT prompt produced: the
                # model that answered it (its uncorrected copy where
                # recalibration stored one), or track2_flash on Track 2. It is
                # usually an older model than the hindcast's, so a gap mixes a
                # model change with any leak; the summary names the live
                # models beside it.
                # A question sent ace_v2b has no live answer to the control.
                lv, lname = ((None, None) if ctrl.get("sent") == "ace_v2b"
                             else _live_score(live, qid, h, run, src_model, track))
                if lv is not None:
                    g["live"].setdefault(qid, []).append(ctrl["rps"] - lv)
                    g["live_models"].add(lname)
    out = []
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
    for (variant, model, track), g in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        d, lo, hi = _ci(g["diff"])
        b, blo, bhi = _ci(g["v2b"]) if g["v2b"] else (None, None, None)
        cl, cllo, clhi = _ci(g["live"]) if g["live"] else (None, None, None)
        leak = bool(cl is not None and clhi is not None and clhi < 0)
        out.append({
            "variant": variant, "model": model, "track": track,
            "n_eligible_pairs": sum(len(v) for v in g["diff"].values()),
            "n_questions": len(g["diff"]),
            "rps_diff_vs_control": d, "lo90": lo, "hi90": hi,
            "rps_diff_vs_v2b": b, "v2b_lo90": blo, "v2b_hi90": bhi,
            "n_pairs_vs_v2b": sum(len(v) for v in g["v2b"].values()),
            "mass_on_anchor_modal": mean(g["modal"]), "entropy": mean(g["ent"]),
            "share_no_update": mean(g["nu"]),
            "share_updates_citing_group_a": (g["cite_a"][0] / g["cite_a"][1]) if g["cite_a"][1] else None,
            "mean_cost_usd": mean(g["cost"]), "n_calls": len(g["cost"]),
            "control_minus_live": cl, "control_live_lo90": cllo, "control_live_hi90": clhi,
            "n_live_pairs": sum(len(v) for v in g["live"].values()),
            "live_models": ";".join(sorted(g["live_models"])),
            "leak_flag": "possibly leaked: control beats the live forecast beyond its interval" if leak else "",
        })
    return out


def blind_summary(con, *, metric: str = "FATALITIES") -> Dict[str, Any]:
    """Per model: what the text adds (``prompt_variants.blind_report``) on the
    hindcast rows. The pair of full-prompt answers here is the control and
    ``ace_v2b`` of the same model, which a live run cannot give; the live
    follow-up pairs two production members instead."""
    if not _table_exists(con, TABLE):
        return {}
    from forecaster.prompt_variants import BLIND_NUMBERS, BLIND_TEXT, FULL, blind_report
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    rows = con.execute(
        f"""SELECT h.model_id, h.question_id, h.horizon_m, h.variant, h.probs_json, r.value
            FROM {TABLE} h JOIN resolutions r ON r.question_id = h.question_id AND r.horizon_m = h.horizon_m
            WHERE h.eligible AND h.probs_json IS NOT NULL
              AND h.variant IN (?, ?, ?, ?)""",
        [BLIND_NUMBERS, BLIND_TEXT, FULL, CONTROL],
    ).fetchall()
    by_model: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {}
    for model, qid, h, variant, pj, v in rows:
        j = _bucket_index_for_value(float(v), metric)
        if j is None:
            continue
        by_model.setdefault(model, {}).setdefault((qid, int(h)), {})[variant] = (json.loads(pj), j)
    out = {}
    for model, cells in by_model.items():
        pairs = {k: (a[CONTROL][0], a[FULL][0], a[FULL][1]) for k, a in cells.items()
                 if CONTROL in a and FULL in a}
        out[model] = blind_report(cells, pairs)
    return out


def write_summary(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in SUMMARY_COLUMNS})


def resolve_variants(raw: str) -> List[str]:
    """``all`` or a comma-separated list of known lane ids. ``ace_v2b`` is
    always run when a batch 3 variant is: every batch 3 variant is compared
    with it, paired."""
    from forecaster.prompt_lanes import BATCH3_LANES, LANE_IDS
    from forecaster.prompt_variants_p10 import hindcast_allowed

    parts = [v.strip() for v in (raw or "").split(",") if v.strip()]
    # A live-only variant (prompt 10's track record: the record a model would
    # have had then cannot be rebuilt for a model that was not live then) is
    # never hindcast, even when named.
    if not parts or "all" in parts:
        return [v for v in LANE_IDS if hindcast_allowed(v)]
    out = [v for v in parts if (v in LANE_IDS and hindcast_allowed(v)) or v == CONTROL]
    if any(v in BATCH3_LANES for v in out) and V2B not in out:
        out.insert(0, V2B)
    return out


def _write_rows_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Hindcast prompt variants on past resolved questions.")
    ap.add_argument("--db-url", default=os.getenv("PYTHIA_DB_URL", ""))
    ap.add_argument("--variants", default="all",
                    help="comma-separated, or 'all' (every lane in forecaster/prompt_lanes.py)")
    ap.add_argument("--models", default="claude-opus-5-5")
    ap.add_argument("--hazard", default="ACE")
    ap.add_argument("--metric", default="FATALITIES")
    ap.add_argument("--max-usd", type=float, default=10.0)
    ap.add_argument("--max-questions", type=int, default=None)
    ap.add_argument("--mode", choices=["batch", "sync"], default="batch")
    ap.add_argument("--wait-hours", type=float, default=20.0)
    ap.add_argument("--dry-run", action="store_true", help="plan and report eligibility; call nothing")
    ap.add_argument("--out-dir", default="diagnostics/hindcast")
    ap.add_argument("--rescore", action="store_true",
                    help="call nothing: score stored rows against the reference pools and write the "
                         "summary, hindcast_vs_reference.md and hindcast_leak.csv")
    ap.add_argument("--rows-csv", default=None,
                    help="with --rescore: import a run's hindcast_forecasts.csv first")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ensure_no_search()
    url = args.db_url
    if url and not url.startswith("duckdb:///"):
        url = "duckdb:///" + url
    if url:
        os.environ["PYTHIA_DB_URL"] = url
    from pythia.buckets import n_buckets_for
    from pythia.db.schema import connect

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = connect(read_only=False)
    if args.rescore:
        try:
            from pythia.tools.hindcast_rescore import rescore

            res = rescore(con, out, rows_csv=args.rows_csv, metric=args.metric)
            print(json.dumps({"imported": res["imported"], "summary_rows": len(res["rows"]),
                              "leak_verdicts": {f"{m}|{t}": v["verdict"] for (m, t), v in res["leaks"].items()}},
                             indent=2))
        finally:
            con.close()
        return 0
    try:
        variants = resolve_variants(args.variants)
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        jobs, report = plan(con, variants=variants, models=models, hazard=args.hazard,
                            metric=args.metric, max_questions=args.max_questions,
                            date_evidence=not args.dry_run)
        dating_items = report["dating"].pop("items", [])
        if dating_items:
            from forecaster.prompt_variants import check_sample

            chk = check_sample(dating_items, 50)
            report["dating"]["items"] = len(dating_items)
            report["dating"]["check"] = {k: v for k, v in chk.items() if k != "rows"}
            _write_rows_csv(out / DATING_CHECK_FILE, chk["rows"])
        run_id = "hc_" + datetime.now().strftime("%Y%m%dT%H%M%S")
        report.update({"hindcast_run_id": run_id, "jobs": len(jobs),
                       "estimated_usd": round(sum(_cost(j.model_id, j.prompt, batch=args.mode == "batch") for j in jobs), 2)})
        print(json.dumps(report, indent=2, default=str))
        if not args.dry_run and jobs:
            k = n_buckets_for(args.metric)
            budget = max(0.0, args.max_usd - float(report["dating"].get("cost_usd") or 0.0))
            jobs, report["cap"] = cap_by_source(jobs, budget, batch=args.mode == "batch")
            print(json.dumps({"cap": report["cap"]}))
            if args.mode == "batch":
                stats = _run_batch(jobs, con=con, run_id=run_id, k=k, max_usd=budget,
                                   wait_hours=args.wait_hours)
            else:
                stats = asyncio.run(_run_sync(jobs, call=_default_call, con=con, run_id=run_id, k=k,
                                              max_usd=budget))
            report["run"] = stats
            print(json.dumps(stats, indent=2))
        rows = summarize(con, metric=args.metric)
        write_summary(rows, out / SUMMARY_FILE)
        try:
            # The references, the anchored lane and the leak verdict; rewrites
            # the summary with the extra columns. Never fatal.
            from pythia.tools.hindcast_rescore import rescore

            rows = rescore(con, out, summary_rows=rows, metric=args.metric)["rows"]
        except Exception as exc:  # noqa: BLE001
            print(f"::warning title=Hindcast rescore::{exc}")
        try:
            report["blind_lanes"] = blind_summary(con, metric=args.metric)
        except Exception as exc:  # noqa: BLE001
            report["blind_lanes"] = {"error": str(exc)}
        export_rows(con, out / ROWS_FILE, None if args.dry_run else run_id)
        (out / "hindcast_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        n_pairs = max([int(r.get("n_eligible_pairs") or 0) for r in rows] or [0])
        if n_pairs < 30:
            print(f"[hindcast] {n_pairs} eligible paired question-horizons per variant: "
                  "the harness works but cannot yet judge (under 30).")
    finally:
        con.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
