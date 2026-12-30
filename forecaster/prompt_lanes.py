# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Paired prompt lanes for ACE/FATALITIES (Dec 2026).

A lane is the SAME model answering the SAME question under a variant
prompt. Its forecast is written as ``<model>__lane_<variant>`` with
``forecasts_raw.prompt_variant`` set, scored, and never pooled, weighted,
advised, recalibrated or shown to the Interpreter (``pythia.forecast_names``).
The comparison is paired: lane minus the same model's production forecast on
the same question and horizon.

One variant definition, two users. A variant is a set of named SECTION
REPLACEMENTS applied to the production prompt as it was built (live) or as it
was sent (``llm_calls.prompt_text``, the hindcast harness in
``pythia/tools/hindcast.py``). Data a variant needs is computed as of the
forecast date by :func:`variant_data`. Both callers go through
:func:`build_variant_prompt`, so a lane and its hindcast cannot drift apart.
The production prompt is never touched: with ``PYTHIA_PROMPT_LANES`` empty no
code here runs.

Variants:

* ``ace_v2a`` — anchor swap only. The BASE-RATE DISTRIBUTION block shows the
  reference pool (``base_rate_spd.reference_pool_spds``) in place of the
  level-and-volatility vector; block version ``prior_anchor_v3_refpool``.
* ``ace_v2b`` — the anchor swap, plus rewritten hazard guidance
  (``hazard_prompts._ACE_FATALITIES_V2``), a method that lets "no update" be
  a complete answer, the RC flag reduced to its facts and one measured line,
  and the trend direction/percentage replaced by the last twelve counts and
  a three-month change set against the country's own record.

Each replacement names the production text it expects. A replacement whose
anchor is missing is recorded in ``applied``/``missing`` rather than raising,
and a test holds every anchor to the current production prompt.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pythia.conflict_prompt import REFPOOL_BLOCK_VERSION

LOG = logging.getLogger(__name__)

BATCH1_LANES = ("ace_v2a", "ace_v2b")
#: Batch 3 variants (``forecaster/prompt_variants.py``), each built on ace_v2b.
BATCH3_LANES = (
    "ace_movecall", "ace_dated", "ace_hitrates", "ace_blind_numbers", "ace_blind_text",
    "ace_short", "ace_short_low",
    # prompt 10 Parts D to F (forecaster/prompt_variants_p10.py)
    "ace_count_history", "ace_track_record", "ace_v3", "ace_v3_plus",
)
#: The prompt production sent before the 13 January 2027 run, asked of the
#: Claude member on Track 1 while production sends ``ace_v2b`` (register entry
#: ``ace_v2b_live_t1``). No transform: it is the pair the other lanes start from.
LEGACY_LANE = "ace_legacy"
LANE_IDS = BATCH1_LANES + BATCH3_LANES + (LEGACY_LANE,)
#: ``PYTHIA_PROMPT_LANES=auto``: ace_v2a and ace_v2b plus the batch 3 variants
#: ``forecaster/lane_selection.py`` chose for this run.
AUTO_TOKEN = "auto"
LANE_BLOCK_VERSION = REFPOOL_BLOCK_VERSION
LANE_HAZARD = "ACE"
LANE_METRIC = "FATALITIES"
#: The lane batch family (non-blocking, like ``hs_rc_shadow``).
LANE_BATCH_FAMILY = "spd_lane"
DEFAULT_MAX_USD = 8.0
#: The Opus lane: ``ace_v2b`` on the ensemble's Claude member, Track 1 only.
STRONG_MEMBER_PROVIDER = "anthropic"
STRONG_MEMBER_LANE = "ace_v2b"


#: The run's selection when ``auto`` is configured (set by the forecaster at
#: run start from ``lane_selection.select_for_run``; None until then).
_SELECTION: Optional[Dict[str, Any]] = None


def set_selection(selection: Optional[Dict[str, Any]]) -> None:
    global _SELECTION
    _SELECTION = selection


def current_selection() -> Optional[Dict[str, Any]]:
    return _SELECTION


def auto_configured() -> bool:
    raw = os.getenv("PYTHIA_PROMPT_LANES", "") or ""
    return AUTO_TOKEN in [p.strip().lower() for p in raw.split(",")]


def configured_lanes() -> List[str]:
    """``PYTHIA_PROMPT_LANES`` as a list of known lane ids (empty = none).

    ``auto`` expands to ace_v2a, ace_v2b and the variants the run's selection
    admitted (only ace_v2a and ace_v2b before a selection exists)."""
    raw = os.getenv("PYTHIA_PROMPT_LANES", "") or ""
    out: List[str] = []
    for part in raw.split(","):
        p = part.strip().lower()
        if p == AUTO_TOKEN:
            picked = list((_SELECTION or {}).get("lanes") or BATCH1_LANES)
            for v in picked:
                if v in LANE_IDS and v not in out:
                    out.append(v)
            continue
        if p in LANE_IDS and p not in out:
            out.append(p)
    return out


def strong_member_lanes(lanes: Sequence[str]) -> List[str]:
    """The lanes the Claude member carries: ace_v2b, plus the batch 3
    variants the selection admitted on Opus (``auto``) or every
    ``opus_fallback`` variant listed explicitly."""
    from forecaster.prompt_variants import VARIANTS

    if auto_configured() and _SELECTION is not None:
        allowed = set(_SELECTION.get("opus_lanes") or [STRONG_MEMBER_LANE])
    else:
        allowed = {STRONG_MEMBER_LANE, LEGACY_LANE} | {v for v, d in VARIANTS.items() if d.get("opus_fallback")}
    return [v for v in lanes if v in allowed]


def lane_allowed_on(variant: str, provider: str, track: Any) -> bool:
    """Whether the run's ``auto`` selection admitted ``variant`` on this model
    and track (prompt 10b gate). True when no selection carries a per-track
    decision (explicit lanes, or a selection stored before the gate)."""
    if not auto_configured() or _SELECTION is None:
        return True
    lot = _SELECTION.get("live_on_track")
    if not isinstance(lot, dict) or not lot:
        return True
    on = (lot.get(variant) or {}).get(str(int(track)) if str(track).isdigit() else str(track)) or []
    return str(provider).lower() in [str(p).lower() for p in on]


def lanes_explore_usd() -> float:
    """``PYTHIA_PROMPT_LANES_EXPLORE_USD``: what lanes with no hindcast evidence
    of their own may spend per run (default USD 1.5)."""
    try:
        return max(0.0, float(os.getenv("PYTHIA_PROMPT_LANES_EXPLORE_USD", "1.5")))
    except ValueError:
        return 1.5


def lanes_max_usd() -> float:
    try:
        return max(0.0, float(os.getenv("PYTHIA_PROMPT_LANES_MAX_USD", str(DEFAULT_MAX_USD))))
    except ValueError:
        return DEFAULT_MAX_USD


def lane_applies(hazard: Optional[str], metric: Optional[str]) -> bool:
    return (hazard or "").upper() == LANE_HAZARD and (metric or "").upper() == LANE_METRIC


# ---------------------------------------------------------------------------
# Section texts (production anchors and their replacements)
# ---------------------------------------------------------------------------

ANCHOR_BLOCK_START = "BASE-RATE DISTRIBUTION (your Step 1 prior):\n"
ANCHOR_BLOCK_END = "  Months 2 to 5: interpolate linearly between month 1 and month 6.\n"
HS_TRIAGE_MARKER = "HS triage output:\n"
CONTEXT_SENTENCE_OLD = "Use as your prior anchor."
CONTEXT_SENTENCE_NEW = "Use as context; your prior is the BASE-RATE DISTRIBUTION below."
DERIVE_PRIOR_RE = re.compile(
    r"Derive this prior from the Resolver history summary (above|below)\..*?explain your reasoning\.\n",
    re.DOTALL,
)

HAZARD_BLOCK_RE = re.compile(
    r"HAZARD-SPECIFIC REASONING GUIDANCE: ARMED CONFLICT — FATALITIES\n.*?(?=\n\n(?:FORECASTING METHOD|Natural-language question|$))",
    re.DOTALL,
)

STEP2_OLD = (
    "STEP 2 — IDENTIFY AND RANK UPDATE SIGNALS\n"
    "List the 3–6 most decision-relevant pieces of evidence from the structured data, HS triage, "
    "and any other context provided. For each signal, state:\n"
)
STEP2_NEW = (
    "STEP 2 — IDENTIFY UPDATE SIGNALS (ZERO TO THREE)\n"
    "List at most three pieces of evidence that would move the distribution away from the prior. "
    "In most months the right answer is the prior unchanged, and \"no update\" is a complete "
    "answer: if nothing qualifies, list none. For each signal you do list, state:\n"
)
STEP3_OLD = (
    "You must show at least 2 explicit update steps (for your top 2 signals). "
    "Remaining signals can be incorporated in a single combined step if they are small.\n\n"
)
STEP3_NEW = (
    "Update only for the signals listed in Step 2. If you listed none, your posterior is your "
    "prior: write it out and go on.\n\n"
)
STEP5A_OLD = (
    "A) Construct a specific scenario where the outcome lands in your LOWEST-probability "
    "bucket. How plausible is this scenario? Estimate its probability (e.g. 2%, 5%, 10%). "
    "Does your SPD allocate at least this much probability to that bucket?\n"
)
STEP5D_OLD = "D) Based on A–C, do you need to adjust your posterior?"
STEP5D_NEW = "D) Based on B and C, do you need to adjust your posterior?"
STEP5B_RE = re.compile(r"STEP 5b — SCENARIO DECOMPOSITION CROSS-CHECK.*?Resolve any mismatch\.\n\n", re.DOTALL)
STEP5B_NEW = (
    "STEP 5b — MOVEMENT CHECK\n"
    "State the probability your month-1 posterior gives to the count leaving the prior's modal "
    "bucket, and compare it with the share of moves printed in the Spread line of the BASE-RATE "
    "DISTRIBUTION. If yours is higher, name the evidence that justifies the difference.\n\n"
)
TRACE_UPDATES_OLD = (
    "- `reasoning_trace.updates` MUST contain at least your top 2 update signals from Step 2, with"
)
TRACE_UPDATES_NEW = (
    "- `reasoning_trace.updates` lists each signal from Step 2 and may be EMPTY when you listed "
    "none; each entry carries"
)
RC_BLOCK_RE = re.compile(r"(REGIME CHANGE GUIDANCE \(RC\):\n(?:- RC [^\n]*\n){6})(.*?\n\n)", re.DOTALL)
RC_FACT_LINE = (
    "- An upward flag has been followed by an upward bucket move in 11 to 17% of resolved cases.\n\n"
)
TREND_LINE_RE = re.compile(
    r"(Fatalities \([^\n]*\)(?: — THIS QUESTION'S SERIES)?:\n(?:  [^\n]*\n)*?)(  Trend: [^\n]*\n)"
)

#: Every production anchor a variant reads, for the drift test.
PRODUCTION_ANCHORS = {
    "step2": STEP2_OLD,
    "step3": STEP3_OLD,
    "step5a": STEP5A_OLD,
    "step5d": STEP5D_OLD,
    "trace_updates_t1": TRACE_UPDATES_OLD,
}


# ---------------------------------------------------------------------------
# Data, as of the forecast date
# ---------------------------------------------------------------------------

def _pct(p: float) -> str:
    v = 100.0 * float(p)
    return f"{v:.1f}%" if v < 1 else f"{v:.0f}%"


def render_refpool_anchor_block(spds: Dict[int, List[float]], detail: Dict[str, Any],
                                forecast_keys: Sequence[str]) -> str:
    """The BASE-RATE DISTRIBUTION block over the reference pool.

    Same title and row format as production's, so a member reads it the same
    way. The Spread sentence reads its numbers off the vectors printed, as
    ``prior_anchor_v2`` does.
    """
    from pythia.buckets import labels_for
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    labels = labels_for(LANE_METRIC)
    cdet = detail.get("conflictology") or {}
    level_ym = str(cdet.get("level_month") or "")
    try:
        level_name = datetime.strptime(level_ym, "%Y-%m").strftime("%B %Y")
    except ValueError:
        level_name = level_ym
    level_value = float(cdet.get("level_value") or 0.0)
    lb = _bucket_index_for_value(level_value, LANE_METRIC) or 0

    def _split(vec: List[float]) -> Tuple[float, float, float]:
        return sum(vec[lb + 1:]), float(vec[lb]), sum(vec[:lb])

    up1, stay1, down1 = _split(spds[1])
    up6, stay6, down6 = _split(spds[6])
    w = float(detail.get("weight_conflictology") or 0.75)
    sentence = (
        f"Read off the distribution below: in month 1 the count stays in bucket {labels[lb]} with "
        f"probability {_pct(stay1)} and moves to a different bucket {_pct(up1 + down1)} "
        f"({_pct(up1)} higher, {_pct(down1)} lower); by month 6, {_pct(stay6)} stays and "
        f"{_pct(up6 + down6)} moves. It is {round(w * 100)}% the bucket shares of the last "
        f"{int(cdet.get('n_months') or 12)} complete months and {round((1 - w) * 100)}% how counts "
        f"that started in this bucket moved over the same gap."
    )

    def _row(h: int) -> str:
        key = forecast_keys[h - 1] if len(forecast_keys) >= h else f"month {h}"
        cells = "; ".join(f"{lab} {_pct(p)}" for lab, p in zip(labels, spds[h]))
        return f"  Month {h} ({key}): {cells}"

    return (
        ANCHOR_BLOCK_START
        + f"  Level: {int(round(level_value)):,} deaths in {level_name} (bucket {labels[lb]}), "
        "the last complete month in the record.\n"
        + f"  Spread: {sentence}\n"
        + f"{_row(1)}\n{_row(6)}\n"
        + ANCHOR_BLOCK_END
    )


def render_change_lines(ctx: Dict[str, Any]) -> str:
    """The ``ace_v2b`` replacement for the fatalities series' Trend line."""
    if not ctx or not ctx.get("months"):
        return "  Recent counts: unavailable.\n"
    pairs = ", ".join(f"{m} {int(round(v)):,}" for m, v in zip(ctx["months"], ctx["values"]))
    lines = [f"  Last twelve months: {pairs}\n"]
    if ctx.get("available"):
        recent = ctx["recent_3m_mean"]
        prior = ctx["prior_3m_mean"]
        pct = ctx.get("change_percentile")
        lines.append(
            f"  Latest three-month mean {recent:,.0f} against {prior:,.0f} for the three before it "
            f"({'+' if recent >= prior else ''}{recent - prior:,.0f}).\n"
        )
        if pct is not None:
            lines.append(
                f"  That change is larger than {pct:.0f}% of this country's three-month changes "
                f"over the last {int(ctx.get('n_changes_own') or 0) + 5} complete months.\n"
            )
        share = ctx.get("pooled_continuation_share")
        if share is not None:
            direction = "rise" if ctx["change"] > 0 else "fall"
            lines.append(
                f"  Across all countries, after a {direction} at least this large for the country, "
                f"the next month moved further the same way in {share:.0%} of "
                f"{int(ctx['pooled_n'])} cases.\n"
            )
    return "".join(lines)


def _as_date(x: Any) -> date:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    try:
        return date.fromisoformat(str(x)[:10])
    except ValueError:
        return date.today()


def variant_data(con, *, iso3: str, window_ym: str, known_at: Any,
                 forecast_keys: Sequence[str], variant: str) -> Dict[str, Any]:
    """What ``variant`` needs from the database, as of ``known_at``. Never raises.

    ``ace_dated`` also needs its evidence dated, which takes a model call:
    the caller runs ``prompt_variants.date_items`` and passes the result to
    :func:`attach_dating`."""
    from pythia.tools.base_rate_spd import conflict_change_context, reference_pool_spds

    out: Dict[str, Any] = {"variant": variant, "known_at": str(known_at)}
    detail: Dict[str, Any] = {}
    try:
        spds, _src, detail = reference_pool_spds(con, iso3, window_ym, known_at=known_at)
        if 1 in spds and 6 in spds:
            out["anchor_block"] = render_refpool_anchor_block(spds, detail, list(forecast_keys))
            out["block_version"] = LANE_BLOCK_VERSION
            out["anchor_spds"] = {int(h): list(v) for h, v in spds.items()}
            cdet = detail.get("conflictology") or {}
            out["level_ym"] = str(cdet.get("level_month") or "")
            out["level_value"] = float(cdet.get("level_value") or 0.0)
        else:
            out["anchor_reason"] = detail.get("reason") or "no reference pool"
    except Exception as exc:  # noqa: BLE001
        out["anchor_reason"] = f"reference pool failed: {exc}"
    if variant == "ace_v2b" or variant in BATCH3_LANES:
        try:
            out["change_lines"] = render_change_lines(
                conflict_change_context(con, iso3, window_ym, known_at=known_at)
            )
        except Exception as exc:  # noqa: BLE001
            out["change_reason"] = f"change context failed: {exc}"
    if variant in BATCH3_LANES:
        try:
            from forecaster.prompt_variants_p10 import variant_extras

            out.update(variant_extras(con, iso3=iso3, window_ym=window_ym, known_at=known_at, variant=variant))
        except Exception as exc:  # noqa: BLE001
            out["p10_reason"] = f"prompt 10 data failed: {exc}"
    from forecaster.prompt_variants import response_kind

    if response_kind(variant) == "move_call" and out.get("anchor_spds"):
        from forecaster.prompt_variants import render_move_classes

        out["move_classes_block"] = render_move_classes(out["anchor_spds"], list(forecast_keys))
    if variant == "ace_hitrates":
        from forecaster.prompt_variants import hitrate_line

        when = _as_date(known_at)
        if out.get("level_ym"):
            out["hitrate_line"] = hitrate_line(con, iso3=iso3, known_at=when, level_ym=out["level_ym"],
                                               level_value=out.get("level_value") or 0.0)
        try:
            from horizon_scanner.conflict_forecasts import format_conflict_forecasts_relative

            out["relative_forecasts"] = format_conflict_forecasts_relative(
                iso3, con=con, today=when, as_of=when
            )
        except Exception as exc:  # noqa: BLE001
            out["relative_reason"] = f"relative forecasts failed: {exc}"
    return out


def attach_dating(data: Dict[str, Any], items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Put the dated evidence block into ``data`` (ace_dated)."""
    from forecaster.prompt_variants import render_dated

    data["dated_items"] = list(items or [])
    if items and data.get("level_ym"):
        block, lane_ids = render_dated(items, data["level_ym"])
        data["dated_block"] = block
        data["dated_lane_ids"] = lane_ids
    return data


# ---------------------------------------------------------------------------
# The transforms
# ---------------------------------------------------------------------------

def _swap_anchor(text: str, block: str, applied: List[str]) -> str:
    i = text.find(ANCHOR_BLOCK_START)
    if i >= 0:
        j = text.find(ANCHOR_BLOCK_END, i)
        if j >= 0:
            applied.append("anchor_swapped")
            return text[:i] + block + text[j + len(ANCHOR_BLOCK_END):]
    k = text.find(HS_TRIAGE_MARKER)
    if k >= 0:
        applied.append("anchor_inserted")
        return text[:k] + block + "\n" + text[k:]
    return text


def _apply_one(text: str, variant: str, data: Dict[str, Any], applied: List[str]) -> str:
    block = data.get("anchor_block")
    if block:
        text = _swap_anchor(text, block, applied)
        if CONTEXT_SENTENCE_OLD in text:
            text = text.replace(CONTEXT_SENTENCE_OLD, CONTEXT_SENTENCE_NEW)
            applied.append("context_sentence")
        m = DERIVE_PRIOR_RE.search(text)
        if m:
            from forecaster.prompts import _PRIOR_ANCHOR_STEP1

            text = text[: m.start()] + _PRIOR_ANCHOR_STEP1.format(ref=m.group(1)) + text[m.end():]
            applied.append("step1_copy_prior")
    if variant != "ace_v2b" and variant not in BATCH3_LANES:
        return text
    from forecaster.hazard_prompts import _ACE_FATALITIES_V2

    if HAZARD_BLOCK_RE.search(text):
        text = HAZARD_BLOCK_RE.sub(lambda _m: _ACE_FATALITIES_V2, text, count=1)
        applied.append("hazard_guidance")
    for name, old, new in (
        ("step2", STEP2_OLD, STEP2_NEW),
        ("step3", STEP3_OLD, STEP3_NEW),
        ("step5a", STEP5A_OLD, ""),
        ("step5d", STEP5D_OLD, STEP5D_NEW),
        ("trace_updates_t1", TRACE_UPDATES_OLD, TRACE_UPDATES_NEW),
    ):
        if old in text:
            text = text.replace(old, new, 1)
            applied.append(name)
    if STEP5B_RE.search(text):
        text = STEP5B_RE.sub(lambda _m: STEP5B_NEW, text, count=1)
        applied.append("step5b")
    m = RC_BLOCK_RE.search(text)
    if m:
        text = text[: m.start(2)] + RC_FACT_LINE + text[m.end(2):]
        applied.append("rc_lines")
    lines = data.get("change_lines")
    if lines:
        m = TREND_LINE_RE.search(text)
        if m:
            text = text[: m.start(2)] + lines + text[m.end(2):]
            applied.append("trend_lines")
    if variant in BATCH3_LANES:
        from forecaster.prompt_variants import apply_variant

        text = apply_variant(text, variant, data, applied)
    return text


def build_variant_prompt(prefix: str, suffix: str, variant: str,
                         data: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    """``(prefix', suffix', report)``: ``variant`` applied to a production
    prompt's two halves. Either half may be ""; ``report['applied']`` names
    every replacement made and ``report['missing']`` the expected ones that
    found no anchor."""
    applied: List[str] = []
    new_prefix = _apply_one(prefix, variant, data, applied) if prefix else prefix
    new_suffix = _apply_one(suffix, variant, data, applied) if suffix else suffix
    expected = ["anchor_swapped|anchor_inserted"] if data.get("anchor_block") else []
    if variant == "ace_v2b" or variant in BATCH3_LANES:
        expected += ["hazard_guidance", "step2", "step3", "step5b", "rc_lines"]
        if data.get("change_lines") and variant not in ("ace_blind_text",):
            expected.append("trend_lines")
    if variant in BATCH3_LANES:
        from forecaster.prompt_variants import EXPECTED

        expected += list(EXPECTED.get(variant) or [])
        from forecaster.prompt_variants_p10 import expected_for

        expected += expected_for(variant, data)
        if variant == "ace_dated" and data.get("dated_block"):
            expected.append("dated_evidence")
    missing = [e for e in expected if not any(a in applied for a in e.split("|"))]
    return new_prefix, new_suffix, {"variant": variant, "applied": applied, "missing": missing}


def production_problems(text: str, report: Dict[str, Any], data: Dict[str, Any]) -> List[str]:
    """Why the ``ace_v2b`` transform of a Track 1 prompt may not be sent to
    production (empty = it may). Stricter than a lane's report: every
    replacement a Track 1 prompt carries must have been made, and no text the
    rewrite replaces may be left."""
    if not data.get("anchor_block"):
        return ["no_anchor_block: " + str(data.get("anchor_reason") or "unknown")]
    out = list(report.get("missing") or [])
    applied = set(report.get("applied") or [])
    out += [n for n in ("step5a", "step5d", "trace_updates_t1") if n not in applied]
    if data.get("change_reason"):
        out.append("trend_lines: " + str(data["change_reason"]))
    elif TREND_LINE_RE.search(text) and "trend_lines" not in applied:
        out.append("trend_lines")
    out += [f"left:{n}" for n, old in PRODUCTION_ANCHORS.items() if old in text]
    return list(dict.fromkeys(out))


def lane_prompt_cache_key(base_key: Optional[str], variant: str) -> Optional[str]:
    """A distinct cache key per variant, so a lane never shares production's."""
    return f"{base_key}:lane_{variant}" if base_key else None


def lane_specs(specs: Sequence[Any], track: int, lanes: Sequence[str],
               skipped: Optional[List[Dict[str, Any]]] = None,
               production: Optional[str] = None) -> List[Tuple[Any, str]]:
    """``[(model_spec, variant)]`` to run for one question.

    The flash model (the member or Track 2 model in the ``gemini_flash``
    family) carries every configured lane; the ensemble's Claude member
    carries ``strong_member_lanes`` on Track 1 only. A variant marked
    ``thinking: lower`` gets its model's level one below the usual; a model
    with no lower level known is skipped and the reason appended to
    ``skipped``.

    ``production`` is the prompt this question's members were sent. A lane is
    never asked what production already asked: with ``ace_v2b`` in production
    its lane does not run, and ``ace_legacy`` runs only then.
    """
    lanes = [v for v in lanes
             if v != production and (v != LEGACY_LANE or production == STRONG_MEMBER_LANE)]
    from dataclasses import replace as _replace

    from forecaster.prompt_variants import VARIANTS, lower_thinking

    out: List[Tuple[Any, str]] = []
    flash = None
    strong = None
    for ms in specs:
        mid = str(getattr(ms, "model_id", "") or "").lower()
        prov = str(getattr(ms, "provider", "") or "").lower()
        if getattr(ms, "shadow", False):
            continue
        if flash is None and prov == "google" and "flash" in mid:
            flash = ms
        if strong is None and prov == STRONG_MEMBER_PROVIDER:
            strong = ms

    def _add(ms, v):
        if (VARIANTS.get(v) or {}).get("thinking") == "lower":
            low = lower_thinking(ms)
            if not low:
                if skipped is not None:
                    skipped.append({"model": getattr(ms, "model_id", None), "variant": v,
                                    "reason": "no lower thinking level known"})
                return
            try:
                ms = _replace(ms, thinking=low)
            except Exception:  # noqa: BLE001
                return
        out.append((ms, v))

    if flash is not None:
        for v in lanes:
            if v == LEGACY_LANE:
                continue  # the Claude member's comparison only
            if lane_allowed_on(v, "google", track):
                _add(flash, v)
            elif skipped is not None:
                skipped.append({"model": getattr(flash, "model_id", None), "variant": v,
                                "reason": f"not admitted on this model for track {track} (lane gate)"})
    if int(track) < 2 and strong is not None:
        for v in strong_member_lanes(lanes):
            if lane_allowed_on(v, STRONG_MEMBER_PROVIDER, 1):
                _add(strong, v)
    return out


def order_for_cap(pairs: Sequence[Tuple[Any, str]]) -> List[Tuple[Any, str]]:
    """Flash lanes first, then Opus; within each, ace_v2a and ace_v2b first and
    the batch 3 variants in the selection's rank (registry order otherwise).
    When the per-run cap binds, the Opus lanes and the lowest-ranked
    variants are dropped first. ``ace_legacy`` is never dropped for another
    lane: it is the only measure of the prompt production sends."""
    rank: Dict[str, int] = {v: i for i, v in enumerate(BATCH1_LANES)}
    rank[LEGACY_LANE] = -1
    dec = (_SELECTION or {}).get("decisions") or {}
    for i, v in enumerate(BATCH3_LANES):
        rank[v] = 10 + int((dec.get(v) or {}).get("rank") or (50 + i))
    return sorted(
        pairs,
        key=lambda p: (0 if p[1] == LEGACY_LANE else
                       1 if str(getattr(p[0], "provider", "")).lower() == STRONG_MEMBER_PROVIDER else 0,
                       rank.get(p[1], 999)),
    )


# ---------------------------------------------------------------------------
# Batch housekeeping (the lane family is non-blocking)
# ---------------------------------------------------------------------------

def collect_lane_batches(con, pipeline_id: Optional[str], *, final: bool = False) -> Dict[str, int]:
    """Collect every lane batch that has ended; with ``final``, cancel the
    rest (no settle wait: an unfinished lane is recorded, never paid for at
    full price). ``drain_pending`` skips non-blocking families, so the
    forecaster's collect stage calls this before the per-question replay and
    again, final, after it. Never raises."""
    report = {"collected": 0, "left_running": 0, "cancelled": 0}
    if not pipeline_id:
        return report
    try:
        from pythia import llm_batch

        for binfo in llm_batch.pending_batches(con, pipeline_id):
            if binfo.get("family") != LANE_BATCH_FAMILY:
                continue
            bid = binfo["batch_id"]
            status = None
            try:
                status = llm_batch.poll_batch(con, bid)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("[prompt-lanes] poll failed for %s: %s", bid, exc)
            if status is not None and (status.state == "ended" or status.terminal):
                llm_batch.collect_batch(con, bid)
                report["collected"] += 1
            elif final:
                try:
                    llm_batch._adapter(binfo["provider"]).cancel(binfo["provider_batch_id"])
                except Exception:  # noqa: BLE001
                    pass
                con.execute("UPDATE llm_batches SET status = 'canceled' WHERE batch_id = ?", [bid])
                report["cancelled"] += 1
            else:
                report["left_running"] += 1
    except Exception as exc:  # noqa: BLE001
        LOG.warning("[prompt-lanes] lane batch collection failed: %s", exc)
    return report
