# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Batch 3 prompt variants for ACE/FATALITIES lanes (Dec 2026).

Each variant starts from ``ace_v2b`` (``forecaster.prompt_lanes``) and changes
ONE thing, so its effect can be read against ``ace_v2b`` as well as against
production. The transforms here are text replacements on a production prompt
as it was built (live lanes) or as it was sent (the hindcast harness); both
callers go through ``prompt_lanes.build_variant_prompt``, so a lane and its
hindcast cannot drift apart.

* ``ace_movecall`` — the member returns, for month 1 and month 3, five
  probabilities over the count landing two or more buckets below the
  anchor's modal bucket, one below, in it, one above, two or more above; the
  machine composes the six-month SPD (:func:`compose_from_call`).
* ``ace_dated`` — a separate cheap call dates every evidence item; the lane
  sees the evidence in three groups (inside the ACLED count, after it,
  undated or forward-looking) and must cite an item from the last two.
* ``ace_hitrates`` — the CrisisWatch tag carries its measured hit rate, the
  external forecasts are read against themselves, and one line above the
  counter-evidence block says what kind of search produced it.
* ``ace_blind_numbers`` / ``ace_blind_text`` — the numbers alone, or the text
  alone, to measure what the text adds.
* ``ace_short`` / ``ace_short_low`` — a three-step method, at the member's
  usual thinking level and one level lower.

Nothing here runs unless a lane is configured (``PYTHIA_PROMPT_LANES``), and
nothing here touches a production prompt.
"""

from __future__ import annotations

import calendar
import json
import logging
import math
import os
import random
import re
from datetime import date, datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

#: Every batch 3 variant, in the order used when no hindcast can rank them.
#: ``response``: what the member returns ("spd" or "move_call").
#: ``opus_fallback``: carried by the Claude member when the hindcast cannot rank.
#: ``thinking``: "usual" or "lower" (one level below the member's own).
VARIANTS: Dict[str, Dict[str, Any]] = {
    "ace_movecall": {"response": "move_call", "opus_fallback": True, "thinking": "usual",
                     "title": "Ask for a move relative to the anchor; the machine builds the buckets"},
    "ace_dated": {"response": "spd", "opus_fallback": False, "thinking": "usual", "dating": True,
                  "title": "Evidence grouped by whether ACLED has already counted it"},
    "ace_hitrates": {"response": "spd", "opus_fallback": False, "thinking": "usual",
                     "title": "What a CrisisWatch tag and an outside forecast have been worth"},
    "ace_blind_numbers": {"response": "spd", "opus_fallback": False, "thinking": "usual",
                          "title": "Numbers only: counts, distribution and trend"},
    "ace_blind_text": {"response": "spd", "opus_fallback": False, "thinking": "usual",
                       "title": "Text only: the evidence, the anchor's modal bucket, no counts"},
    "ace_short": {"response": "spd", "opus_fallback": True, "thinking": "usual",
                  "title": "A three-step method"},
    "ace_short_low": {"response": "spd", "opus_fallback": True, "thinking": "lower",
                      "sub_arm_of": "ace_short",
                      "title": "A three-step method, one thinking level lower"},
}
BATCH3_VARIANTS: Tuple[str, ...] = tuple(VARIANTS)

#: The variant every batch 3 variant is built on and compared with.
BASE_VARIANT = "ace_v2b"


def is_batch3(variant: str) -> bool:
    return variant in VARIANTS


def response_kind(variant: str) -> str:
    return str((VARIANTS.get(variant) or {}).get("response") or "spd")


# ---------------------------------------------------------------------------
# Locating regions of a prompt
# ---------------------------------------------------------------------------

Q_START = "Natural-language question:\n"
END_V3 = "END OF QUESTION DATA."
END_LEGACY = "Buckets:\n"
HS_TRIAGE_MARKER = "HS triage output:\n"
RC_HEADER = "REGIME CHANGE GUIDANCE (RC):\n"
HORIZON_KEYS_LINE = "You MUST use exactly these six keys in the `spds` object (no extra months).\n\n"
METHOD_START = "FORECASTING METHOD: STRUCTURED BAYESIAN UPDATING\n\n"
OUTPUT_START = "Output instructions:\n"
OUTPUT_END = "Do not include any text outside the JSON.\n"
FINAL_LINE_RE = re.compile(r"Now apply the FORECASTING METHOD above \(Steps 1[–-]7\)")
TASK_LINE_RE = re.compile(r"Your task is to produce a six-month PROBABILITY DISTRIBUTION over [^\n]*\n\n")
PRIOR_STEP1_RE = re.compile(
    r"Your prior MUST be the BASE-RATE DISTRIBUTION given (above|below), copied exactly:.*?with its delta\.\n",
    re.DOTALL,
)
STEP5B_NEW_RE = re.compile(r"STEP 5b — MOVEMENT CHECK\n.*?\n\n", re.DOTALL)

#: Evidence section headers as the SPD prompt prints them (forecaster/prompts.py
#: and the formatters it calls). A header counts only at the start of a block.
SECTION_HEADERS: Tuple[Tuple[str, str], ...] = (
    ("reliefweb", r"RECENT REPORTS \("),
    ("political", r"KEY POLITICAL EVENTS"),
    ("inform", r"INFORM SEVERITY \("),
    ("acaps_risks", r"ACAPS RISKS \("),
    ("acaps_monitoring", r"ACAPS MONITORING:"),
    ("food_security", r"[A-Z][A-Za-z .]{1,20} IPC PHASES \("),
    ("adversarial", r"ADVERSARIAL EVIDENCE CHECK"),
    ("crisiswatch", r"ICG CRISISWATCH"),
    ("grounding", r"HS GROUNDING EVIDENCE:"),
    ("conflict_forecasts", r"QUANTITATIVE CONFLICT FORECASTS:"),
    ("outside_relative", r"OUTSIDE CONFLICT FORECASTS"),
    ("gdelt", r"## GDELT Media Conflict Indicators"),
    ("hdx", r"## HDX Signals"),
    ("prediction_markets", r"PREDICTION MARKET SIGNALS:"),
    ("seasonal", r"SEASONAL CLIMATE OUTLOOK"),
)
_HEADER_RE = re.compile(r"(?m)^(?:" + "|".join(f"(?P<{n}>{p})" for n, p in SECTION_HEADERS) + ")")


def qdata_bounds(text: str) -> Optional[Tuple[int, int]]:
    """``(start, end)`` of the question data in ``text``, or None."""
    i = text.find(Q_START)
    if i < 0:
        return None
    j = text.find(END_V3, i)
    if j < 0:
        j = text.find(END_LEGACY, i)
    if j < 0:
        j = len(text)
    return i, j


def find_sections(text: str, start: int = 0, end: Optional[int] = None) -> List[Tuple[str, int, int]]:
    """``[(name, start, end)]`` of every evidence section in ``text[start:end]``."""
    end = len(text) if end is None else end
    starts: List[Tuple[int, str]] = []
    for m in _HEADER_RE.finditer(text, start, end):
        pos = m.start()
        if pos != start and text[max(0, pos - 2):pos] != "\n\n":
            continue
        starts.append((pos, m.lastgroup or "other"))
    out = []
    for k, (pos, name) in enumerate(starts):
        nxt = starts[k + 1][0] if k + 1 < len(starts) else end
        out.append((name, pos, nxt))
    return out


def evidence_bounds(text: str) -> Optional[Tuple[int, int]]:
    """``(start, end)`` of the evidence sections: from the first section
    header after the HS triage block to the end of the question data."""
    qb = qdata_bounds(text)
    if not qb:
        return None
    q0, q1 = qb
    after = max(text.find(HS_TRIAGE_MARKER, q0), text.find(RC_HEADER, q0), q0)
    secs = find_sections(text, after, q1)
    if not secs:
        return q1, q1
    return secs[0][1], q1


def history_bounds(text: str) -> Optional[Tuple[int, int]]:
    """``(start, end)`` of the Resolver history block (and, after an anchor
    swap, the BASE-RATE DISTRIBUTION block that follows it)."""
    qb = qdata_bounds(text)
    if not qb:
        return None
    q0, q1 = qb
    i = text.find(HORIZON_KEYS_LINE, q0, q1)
    if i >= 0:
        start = i + len(HORIZON_KEYS_LINE)
    else:
        meta = text.find("Question metadata:\n", q0, q1)
        fence = text.find("```\n\n", meta if meta >= 0 else q0, q1)
        if fence < 0:
            return None
        start = fence + len("```\n\n")
        nxt = text.find("Forecast horizon (months and JSON keys):\n", start, q1)
        if nxt == start:
            k = text.find("\n\n", start)
            start = k + 2 if k >= 0 else start
    end = text.find(HS_TRIAGE_MARKER, start, q1)
    if end < 0:
        end = text.find(RC_HEADER, start, q1)
    if end < 0:
        return None
    return start, end


# ---------------------------------------------------------------------------
# Data, as of the forecast date
# ---------------------------------------------------------------------------

def _labels() -> List[str]:
    from pythia.buckets import labels_for

    return list(labels_for("FATALITIES"))


def modal(vec: Sequence[float]) -> int:
    return max(range(len(vec)), key=lambda i: vec[i]) if vec else 0


CLASS_KEYS = ("two_or_more_below", "one_below", "same", "one_above", "two_or_more_above")
CLASS_WORDS = ("two or more buckets below", "one bucket below", "in it", "one bucket above",
               "two or more buckets above")


def class_of_bucket(b: int, m: int) -> int:
    """Class index 0..4 of bucket ``b`` relative to modal bucket ``m``."""
    d = b - m
    return 0 if d <= -2 else 1 if d == -1 else 2 if d == 0 else 3 if d == 1 else 4


def class_masses(vec: Sequence[float], m: int) -> List[Optional[float]]:
    """Mass per class; None for a class no bucket falls in."""
    out: List[Optional[float]] = [None] * 5
    for b, p in enumerate(vec):
        c = class_of_bucket(b, m)
        out[c] = (out[c] or 0.0) + float(p)
    return out


def _pct(p: float) -> str:
    v = 100.0 * float(p)
    return f"{v:.1f}%" if 0 < v < 1 else f"{v:.0f}%"


def render_move_classes(anchor: Dict[int, List[float]], keys: Sequence[str]) -> str:
    """The anchor's own five probabilities for month 1 and month 3."""
    labels = _labels()
    lines = ["MOVE CLASSES OF THE BASE-RATE DISTRIBUTION (what \"no view\" looks like):"]
    for h in (1, 3):
        vec = anchor.get(h)
        if not vec:
            continue
        m = modal(vec)
        cm = class_masses(vec, m)
        cells = "; ".join(
            f"{w} {_pct(x)}" if x is not None else f"{w}: no such bucket"
            for w, x in zip(CLASS_WORDS, cm)
        )
        key = keys[h - 1] if len(keys) >= h else f"month {h}"
        lines.append(f"  Month {h} ({key}), modal bucket \"{labels[m]}\": {cells}.")
    return "\n".join(lines) + "\n"


def compose_from_call(anchor_vec: Sequence[float], call: Sequence[float]) -> List[float]:
    """The anchor rescaled so each class carries the member's mass.

    Inside a class the anchor's shape is kept. Mass the member put on a class
    no bucket falls in (two or more above, from the top bucket) is dropped and
    the call renormalised over the classes that exist; with nothing left, the
    anchor comes back unchanged. A class the anchor gives zero mass to gets
    the member's mass spread evenly over its buckets.
    """
    vec = [max(0.0, float(x)) for x in anchor_vec]
    z = sum(vec)
    if z <= 0:
        return list(anchor_vec)
    vec = [x / z for x in vec]
    m = modal(vec)
    cm = class_masses(vec, m)
    target = [max(0.0, float(c)) if cm[i] is not None else 0.0 for i, c in enumerate(call)]
    t = sum(target)
    if t <= 0:
        return vec
    target = [x / t for x in target]
    members: Dict[int, List[int]] = {}
    for b in range(len(vec)):
        members.setdefault(class_of_bucket(b, m), []).append(b)
    out = [0.0] * len(vec)
    for c, buckets in members.items():
        have = cm[c] or 0.0
        if have > 0:
            for b in buckets:
                out[b] = vec[b] * target[c] / have
        else:
            for b in buckets:
                out[b] = target[c] / len(buckets)
    s = sum(out)
    return [x / s for x in out] if s > 0 else vec


def _mix(a: Sequence[float], b: Sequence[float], w: float) -> List[float]:
    """``w * a + (1 - w) * b``."""
    return [w * x + (1.0 - w) * y for x, y in zip(a, b)]


def compose_six_months(anchor: Dict[int, List[float]], call1: Sequence[float],
                       call3: Sequence[float]) -> Dict[int, List[float]]:
    """Month 1 and 3 composed from the calls; month 2 halfway between them;
    months 4 to 6 move linearly from the month-3 result back to the anchor,
    which month 6 equals. Every month is a mixture of valid distributions."""
    out: Dict[int, List[float]] = {}
    c1 = compose_from_call(anchor[1], call1)
    c3 = compose_from_call(anchor[3], call3)
    out[1] = c1
    out[3] = c3
    out[2] = _mix(c1, c3, 0.5)
    for h, w in ((4, 2.0 / 3.0), (5, 1.0 / 3.0), (6, 0.0)):
        moved = compose_from_call(anchor[h], call3)
        out[h] = _mix(moved, anchor[h], w)
    return out


def _floats(d: Any) -> Optional[List[float]]:
    if isinstance(d, dict):
        try:
            return [float(d.get(k, 0.0) or 0.0) for k in CLASS_KEYS]
        except (TypeError, ValueError):
            return None
    if isinstance(d, list) and len(d) == 5:
        try:
            return [float(x) for x in d]
        except (TypeError, ValueError):
            return None
    return None


def parse_move_call(text: str) -> Optional[Dict[str, Any]]:
    """The member's move call, or None when it does not parse."""
    try:
        from forecaster.cli import _safe_json_loads

        obj = _safe_json_loads(text)
    except Exception:  # noqa: BLE001
        m = re.search(r"\{.*\}", text or "", re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            return None
    if not isinstance(obj, dict):
        return None
    mc = obj.get("move_call") if isinstance(obj.get("move_call"), dict) else obj
    c1 = _floats(mc.get("month_1"))
    c3 = _floats(mc.get("month_3"))
    if c1 is None or c3 is None or sum(c1) <= 0 or sum(c3) <= 0:
        return None
    signals = obj.get("signals")
    if not isinstance(signals, list):
        signals = []
    pe = obj.get("point_estimate_month_1")
    try:
        pe = float(str(pe).replace(",", "").lstrip("~")) if pe is not None else None
    except ValueError:
        pe = None
    return {"month_1": c1, "month_3": c3, "signals": [str(s) for s in signals][:3],
            "point_estimate_month_1": pe, "reason": str(obj.get("reason") or "")}


def compose_lane_answer(text: str, anchor: Dict[int, List[float]],
                        keys: Sequence[str]) -> Tuple[Dict[str, List[float]], Optional[dict]]:
    """``({month_key: probs}, trace)`` for a move-call answer; ``({}, None)``
    when it does not parse or the anchor is incomplete."""
    from pythia.tools.base_rate_spd import _bucket_index_for_value

    call = parse_move_call(text)
    if call is None or any(h not in anchor for h in range(1, 7)) or len(keys) < 6:
        return {}, None
    by_h = compose_six_months(anchor, call["month_1"], call["month_3"])
    spds = {str(keys[h - 1]): by_h[h] for h in range(1, 7)}
    m1 = modal(anchor[1])
    norm1 = [x / sum(call["month_1"]) for x in call["month_1"]]
    likely_class = max(range(5), key=lambda i: norm1[i])
    outside = None
    pe_bucket = None
    if call["point_estimate_month_1"] is not None:
        pe_bucket = _bucket_index_for_value(call["point_estimate_month_1"], "FATALITIES")
        if pe_bucket is not None:
            outside = class_of_bucket(pe_bucket, m1) != likely_class
    trace = {
        "move_call": {**call, "anchor_modal_month_1": m1,
                      "anchor_classes_month_1": class_masses(anchor[1], m1),
                      "point_estimate_bucket": pe_bucket,
                      "point_outside_most_likely_class": outside},
        "prior": {"spd": list(anchor[1]), "rationale": "the BASE-RATE DISTRIBUTION"},
        "updates": [{"signal": s} for s in call["signals"]],
        "composed_by_machine": True,
    }
    return spds, trace


# ---------------------------------------------------------------------------
# Variant: ace_movecall
# ---------------------------------------------------------------------------

MOVECALL_TASK = (
    "Your task is to judge, for month 1 and month 3 of the window, where the count lands "
    "relative to the modal bucket of the BASE-RATE DISTRIBUTION. You return ten probabilities; "
    "the six-month distribution is built from them by the machine.\n\n"
)
MOVECALL_KEYS_LINE = (
    "Your answer covers month 1 and month 3 only; the other months are built from them.\n\n"
)
MOVECALL_METHOD = (
    "FORECASTING METHOD: ONE JUDGEMENT RELATIVE TO THE ANCHOR\n\n"
    "1. Read the BASE-RATE DISTRIBUTION and the MOVE CLASSES printed beside it: those five "
    "numbers per month are what \"no view\" looks like.\n"
    "2. Name at most three signals that would move the count away from the anchor. None is a "
    "valid answer, and then your call is the anchor's own five numbers.\n"
    "3. For month 1 and for month 3, give five probabilities that sum to 1: the count lands two "
    "or more buckets below the anchor's modal bucket, one below, in it, one above, two or more "
    "above. A class with no bucket (below the lowest, above the highest) gets 0.\n"
    "4. Give a point estimate of month 1's count and one sentence of reason.\n\n"
    "How your answer is used: each class of the anchor is rescaled to carry your probability, "
    "keeping the anchor's shape inside the class; month 2 lies halfway between months 1 and 3; "
    "months 4 to 6 return linearly to the anchor by month 6.\n\n"
)
MOVECALL_OUTPUT = (
    "Output instructions:\n"
    "- Return ONLY a single JSON object with this schema (no extra commentary):\n\n"
    "```json\n"
    "{\n"
    '  "move_call": {\n'
    '    "month_1": {"two_or_more_below": 0.03, "one_below": 0.10, "same": 0.60, "one_above": 0.20, "two_or_more_above": 0.07},\n'
    '    "month_3": {"two_or_more_below": 0.04, "one_below": 0.12, "same": 0.55, "one_above": 0.21, "two_or_more_above": 0.08}\n'
    "  },\n"
    '  "signals": ["at most three; may be empty"],\n'
    '  "point_estimate_month_1": 400,\n'
    '  "reason": "one sentence"\n'
    "}\n"
    "```\n"
    "Each month's five numbers must be between 0 and 1 and sum to ~1.0. The example numbers "
    "are placeholders, not a suggestion.\n"
    "Do not include any text outside the JSON.\n"
)
MOVECALL_FINAL = "Now apply the FORECASTING METHOD above (Steps 1–4)"


def _replace_method_and_output(text: str, method: str, output: Optional[str], applied: List[str],
                               name: str) -> str:
    """Replace from METHOD_START to OUTPUT_START (``output`` None keeps the
    output instructions) or to the end of them."""
    i = text.find(METHOD_START)
    if i < 0:
        return text
    if output is None:
        j = text.find(OUTPUT_START, i)
        if j < 0:
            return text
        applied.append(name)
        return text[:i] + method + text[j:]
    j = text.find(OUTPUT_END, i)
    if j < 0:
        return text
    applied.append(name)
    return text[:i] + method + output + text[j + len(OUTPUT_END):]


def _after_anchor_block(text: str, insert: str, applied: List[str], name: str) -> str:
    from forecaster.prompt_lanes import ANCHOR_BLOCK_END

    j = text.find(ANCHOR_BLOCK_END)
    if j < 0:
        return text
    k = j + len(ANCHOR_BLOCK_END)
    applied.append(name)
    return text[:k] + insert + text[k:]


def apply_movecall(text: str, data: Dict[str, Any], applied: List[str]) -> str:
    if TASK_LINE_RE.search(text):
        text = TASK_LINE_RE.sub(lambda _m: MOVECALL_TASK, text, count=1)
        applied.append("movecall_task")
    text = _replace_method_and_output(text, MOVECALL_METHOD, MOVECALL_OUTPUT, applied, "movecall_method")
    if HORIZON_KEYS_LINE in text:
        text = text.replace(HORIZON_KEYS_LINE, MOVECALL_KEYS_LINE, 1)
        applied.append("movecall_keys")
    if FINAL_LINE_RE.search(text):
        text = FINAL_LINE_RE.sub(MOVECALL_FINAL, text, count=1)
        applied.append("movecall_final")
    block = data.get("move_classes_block")
    if block:
        text = _after_anchor_block(text, block, applied, "movecall_classes")
    return text


# ---------------------------------------------------------------------------
# Variant: ace_short
# ---------------------------------------------------------------------------

SHORT_METHOD = (
    "FORECASTING METHOD: THREE STEPS\n\n"
    "STEP 1 — PRIOR\n"
    "Copy the BASE-RATE DISTRIBUTION as your prior: month 1 and month 6 as printed, months 2 "
    "to 5 interpolated linearly between them.\n\n"
    "STEP 2 — NEW DEVELOPMENTS\n"
    "Name at most two developments that happened after the last complete ACLED month (the "
    "month named in the Level line of the BASE-RATE DISTRIBUTION) and that would move the "
    "count, or name none. None is a complete answer.\n\n"
    "STEP 3 — FINAL SPD\n"
    "State the final SPD for each month and one sentence of reason. With no development named, "
    "the final SPD is the prior.\n\n"
    "No reference-class step, no stress test and no scenario step are wanted.\n\n"
)
SHORT_TRACE_NOTE = (
    "- `reasoning_trace.updates` has at most TWO entries, one per development named in STEP 2, "
    "and is empty when you named none.\n"
)
SHORT_FINAL = "Now apply the FORECASTING METHOD above (Steps 1–3)"


def apply_short(text: str, data: Dict[str, Any], applied: List[str]) -> str:
    text = _replace_method_and_output(text, SHORT_METHOD, None, applied, "short_method")
    j = text.find(OUTPUT_START)
    if j >= 0 and "short_method" in applied:
        k = j + len(OUTPUT_START)
        text = text[:k] + SHORT_TRACE_NOTE + text[k:]
        applied.append("short_trace_note")
    if FINAL_LINE_RE.search(text):
        text = FINAL_LINE_RE.sub(SHORT_FINAL, text, count=1)
        applied.append("short_final")
    return text


# ---------------------------------------------------------------------------
# Variants: ace_blind_numbers and ace_blind_text
# ---------------------------------------------------------------------------

BLIND_NUMBERS_NOTE = (
    "NO TEXT EVIDENCE IN THIS PROMPT. This forecast is made from the ACLED counts, the "
    "BASE-RATE DISTRIBUTION and the trend lines above, and nothing else: there is no news, no "
    "CrisisWatch entry, no regime-change flag, no outside forecast, no counter-evidence review "
    "and no triage output. Write `rc_assessment` as \"not shown\" and start the RC sentence of "
    "`human_explanation` with \"RC: not shown\".\n\n"
)
BLIND_TEXT_STEP1 = (
    "Your prior is centred on the BASE-RATE BUCKET named {ref}: put the most probability there "
    "and spread the rest over its neighbours as you judge. The counts behind it are not shown. "
    "Do not adjust the prior here. Every departure from it is an update: argue it in STEP 3 and "
    "record it in `updates[]` with its delta.\n"
)
BLIND_TEXT_STEP5B = (
    "STEP 5b — MOVEMENT CHECK\n"
    "State the probability your month-1 posterior gives to the count leaving the BASE-RATE "
    "BUCKET, and name the evidence that justifies it.\n\n"
)


def apply_blind_numbers(text: str, data: Dict[str, Any], applied: List[str]) -> str:
    qb = qdata_bounds(text)
    if not qb:
        return text
    q0, q1 = qb
    i = text.find(HS_TRIAGE_MARKER, q0, q1)
    if i < 0:
        i = text.find(RC_HEADER, q0, q1)
    if i < 0:
        return text
    applied.append("blind_numbers")
    return text[:i] + BLIND_NUMBERS_NOTE + text[q1:]


def blind_text_bucket_line(data: Dict[str, Any]) -> Optional[str]:
    anchor = data.get("anchor_spds") or {}
    vec = anchor.get(1)
    if not vec:
        return None
    label = _labels()[modal(vec)]
    return (
        f"BASE-RATE BUCKET: from this country's recent record, the most likely bucket for month 1 "
        f"is \"{label}\". The monthly counts and the distribution behind it are not shown in this "
        "prompt.\n\n"
    )


def apply_blind_text(text: str, data: Dict[str, Any], applied: List[str]) -> str:
    hb = history_bounds(text)
    line = blind_text_bucket_line(data)
    if hb and line:
        a, b = hb
        text = text[:a] + line + text[b:]
        applied.append("blind_text")
    m = PRIOR_STEP1_RE.search(text)
    if m:
        text = text[:m.start()] + BLIND_TEXT_STEP1.format(ref=m.group(1)) + text[m.end():]
        applied.append("blind_text_step1")
    if STEP5B_NEW_RE.search(text):
        text = STEP5B_NEW_RE.sub(lambda _m: BLIND_TEXT_STEP5B, text, count=1)
        applied.append("blind_text_step5b")
    old = "BASE-RATE DISTRIBUTION already holds the tail risk the record supports. Add mass to a tail only"
    if old in text:
        text = text.replace(old, "BASE-RATE BUCKET is where this country's record puts the count. Move mass "
                                 "away from it only", 1)
    if "BASE-RATE DISTRIBUTION" in text:
        text = text.replace("BASE-RATE DISTRIBUTION", "BASE-RATE BUCKET")
    return text


# ---------------------------------------------------------------------------
# Variant: ace_hitrates
# ---------------------------------------------------------------------------

ADVERSARIAL_PREFACE = (
    "(The search behind the next block looks only for reasons the regime-change flag is wrong, "
    "so finding some is expected and is weak evidence.)\n"
)
OUTSIDE_ABSENT = (
    "OUTSIDE CONFLICT FORECASTS, READ AGAINST THEMSELVES: none current (no VIEWS or "
    "conflictforecast.org issue within the last 90 days). Do not read this as a quiet outlook.\n\n"
)


def apply_hitrates(text: str, data: Dict[str, Any], applied: List[str]) -> str:
    qb = qdata_bounds(text)
    if not qb:
        return text
    # Work from the end so earlier positions stay valid.
    secs = find_sections(text, *evidence_bounds(text) or qb)
    for name, a, b in reversed(secs):
        if name == "conflict_forecasts":
            rel = data.get("relative_forecasts")
            block = (rel.rstrip("\n") + "\n\n") if rel else OUTSIDE_ABSENT
            text = text[:a] + block + text[b:]
            applied.append("hitrates_outside_forecasts")
        elif name == "crisiswatch":
            line = data.get("hitrate_line")
            if line:
                body = text[a:b].rstrip("\n")
                text = text[:a] + body + "\n" + line.rstrip("\n") + "\n\n" + text[b:]
                applied.append("hitrates_crisiswatch")
        elif name == "adversarial":
            text = text[:a] + ADVERSARIAL_PREFACE + text[a:]
            applied.append("hitrates_adversarial_line")
    return text


def _edition_of(known_at: date) -> Tuple[int, int]:
    from horizon_scanner.crisiswatch import expected_edition

    return expected_edition(known_at)


_TAG_WORDS = {
    "arrow:deteriorated": "a CrisisWatch \"deteriorated\" arrow",
    "arrow:improved": "a CrisisWatch \"improved\" arrow",
    "listed:no_arrow": "a CrisisWatch listing with no arrow",
    "alert:conflict_risk": "a CrisisWatch conflict-risk alert",
    "alert:resolution_opportunity": "a CrisisWatch resolution-opportunity alert",
    "untagged": "no CrisisWatch tag",
}
MIN_HITRATE_N = 30
_HIT_CACHE: Dict[str, Any] = {}


def within_three_months_counts(con, known_level_ym: str) -> Dict[Tuple[str, int], List[int]]:
    """``{(tag, band): [n, rose]}`` over every country-edition whose three
    following months were complete by ``known_level_ym``: ``rose`` counts a
    bucket rise in any of the three months after the edition month.

    Only editions and months knowable at the forecast date enter, so the
    hindcast reads the rate as it stood then (pure on the DB)."""
    key = known_level_ym
    if key in _HIT_CACHE:
        return _HIT_CACHE[key]
    from pythia.tools import base_rate_spd as brs
    from pythia.tools.signal_hit_rates import UNTAGGED, tags_for

    out: Dict[Tuple[str, int], List[int]] = {}
    try:
        ent = con.execute(
            "SELECT upper(iso3), year, month, arrow, alert_type FROM crisiswatch_entries "
            "WHERE iso3 IS NOT NULL"
        ).fetchall()
    except Exception:  # noqa: BLE001
        _HIT_CACHE[key] = out
        return out
    editions = sorted({f"{y:04d}-{m:02d}" for _i, y, m, _a, _al in ent})
    editions = [e for e in editions if brs._add_months(e, 3) <= known_level_ym]
    if not editions:
        _HIT_CACHE[key] = out
        return out
    by_iso, live = brs._acled_series_all(con, editions[0], known_level_ym)
    tagged = {(str(i), f"{y:04d}-{m:02d}"): tags_for(a, al) for i, y, m, a, al in ent}

    def value(iso: str, ym: str) -> Optional[float]:
        v = by_iso.get(iso, {}).get(ym)
        if v is not None:
            return float(v)
        return 0.0 if (ym in live and iso in by_iso) else None

    for e in editions:
        for iso in by_iso:
            start = value(iso, e)
            if start is None:
                continue
            band = brs.count_size_band(start)
            sb = brs._bucket_index_for_value(start, "FATALITIES")
            if band is None or sb is None:
                continue
            later = [value(iso, brs._add_months(e, k)) for k in (1, 2, 3)]
            if any(v is None for v in later):
                continue
            rose = any((brs._bucket_index_for_value(v, "FATALITIES") or 0) > sb for v in later)
            for t in tagged.get((iso, e)) or [UNTAGGED]:
                c = out.setdefault((t, band), [0, 0])
                c[0] += 1
                c[1] += int(rose)
    _HIT_CACHE[key] = out
    return out


def hitrate_line(con, *, iso3: str, known_at: date, level_ym: str, level_value: float) -> Optional[str]:
    """One sentence per tag the country carries in the edition knowable at
    ``known_at``: the share of cases where deaths rose a bucket within three
    months, against untagged cases of the same size band. Nothing below
    ``MIN_HITRATE_N`` cases. Never raises."""
    try:
        from pythia.tools import base_rate_spd as brs
        from pythia.tools.signal_hit_rates import BAND_LABELS, UNTAGGED, tags_for

        y, m = _edition_of(known_at)
        row = con.execute(
            "SELECT arrow, alert_type FROM crisiswatch_entries WHERE upper(iso3) = ? AND year = ? AND month = ?",
            [iso3.upper(), y, m],
        ).fetchone()
        tags = tags_for(row[0], row[1]) if row else [UNTAGGED]
        band = brs.count_size_band(float(level_value))
        if band is None:
            return None
        counts = within_three_months_counts(con, level_ym)
        un = counts.get((UNTAGGED, band), [0, 0])
        lines = []
        for t in tags:
            n, rose = counts.get((t, band), [0, 0])
            if n < MIN_HITRATE_N:
                continue
            if t == UNTAGGED:
                lines.append(
                    f"What no tag has meant: in this size band ({BAND_LABELS[band]} deaths a month), "
                    f"untagged countries' deaths rose a bucket within three months in {_pct(rose / n)} "
                    f"of {n} cases."
                )
            elif un[0] >= MIN_HITRATE_N:
                lines.append(
                    f"What this tag has meant: after {_TAG_WORDS.get(t, t)}, in this size band "
                    f"({BAND_LABELS[band]} deaths a month), deaths rose a bucket within three months "
                    f"in {_pct(rose / n)} of {n} cases, against {_pct(un[1] / un[0])} of {un[0]} "
                    "cases with no tag."
                )
        return "\n".join(lines) if lines else None
    except Exception as exc:  # noqa: BLE001
        LOG.debug("hit-rate line unavailable for %s: %s", iso3, exc)
        return None


# ---------------------------------------------------------------------------
# Variant: ace_dated
# ---------------------------------------------------------------------------

DATED_SECTIONS = ("grounding", "crisiswatch", "political", "adversarial")
SECTION_LABEL = {"grounding": "HS grounding", "crisiswatch": "CrisisWatch",
                 "political": "ACLED political events", "adversarial": "counter-evidence review"}
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_SKIP_LINE_RE = re.compile(
    r"^(?:Net assessment:|INSTRUCTION:|Counter-evidence:|Historical analogs:|Stabilizing factors:|"
    r"#+\s*Sources\s*$|Sources:\s*$)"
)
ITEM_MAX_CHARS = 600


def extract_items(text: str) -> List[Dict[str, Any]]:
    """Evidence items from the four dated sections, each with a stable id."""
    eb = evidence_bounds(text)
    if not eb:
        return []
    items: List[Dict[str, Any]] = []
    for name, a, b in find_sections(text, *eb):
        if name not in DATED_SECTIONS:
            continue
        body = text[a:b].split("\n", 1)
        head = body[0]
        rest = body[1] if len(body) > 1 else ""
        lines = [ln for ln in rest.split("\n") if ln.strip()]
        if name == "crisiswatch":
            chunks = [" ".join(ln.strip() for ln in lines)] if lines else []
        else:
            chunks = []
            cur: List[str] = []
            for ln in lines:
                if _SKIP_LINE_RE.match(ln.strip()) or ln.strip().startswith("#"):
                    continue
                if _BULLET_RE.match(ln):
                    if cur:
                        chunks.append(" ".join(cur))
                    cur = [_BULLET_RE.sub("", ln).strip()]
                elif ln.strip().startswith("→") or ln.startswith("  "):
                    cur.append(ln.strip())
                else:
                    if cur:
                        chunks.append(" ".join(cur))
                    cur = [ln.strip()]
            if cur:
                chunks.append(" ".join(cur))
            if name == "adversarial" and head:
                summ = [ln for ln in lines if ln.startswith("Summary:")]
                chunks = [c for c in chunks if not c.startswith("Summary:")] + \
                    [s[len("Summary:"):].strip() for s in summ if s[len("Summary:"):].strip()]
        for c in chunks:
            c = c.strip()
            if len(c) < 8:
                continue
            items.append({"id": f"E{len(items) + 1}", "section": name, "text": c[:ITEM_MAX_CHARS]})
    return items


DATING_PROMPT_HEAD = (
    "You date news and evidence items for a conflict forecasting system. For each item below, "
    "say when the event it describes happened, quoting the words you relied on.\n\n"
    "Rules:\n"
    "- `start` and `end` are the first and last day of the event as YYYY-MM-DD, or YYYY-MM when "
    "only the month is known. A single-day event has start = end.\n"
    "- An item about something planned, threatened, expected or forecast, or a statement with no "
    "datable event, is `undated` with kind \"forward\" or \"none\": give no dates.\n"
    "- `quote` is the exact words from the item that give the date (or, for an undated item, the "
    "words that show it is forward-looking). Copy them; do not paraphrase.\n"
    "- `confidence` is high, medium or low.\n"
    "- Do not use any knowledge beyond the item text, except the reference date below for words "
    "like \"last week\".\n\n"
    "Return ONLY JSON: {\"items\": [{\"id\": \"E1\", \"kind\": \"event|forward|none\", "
    "\"start\": \"YYYY-MM-DD|YYYY-MM|null\", \"end\": \"YYYY-MM-DD|YYYY-MM|null\", "
    "\"confidence\": \"high|medium|low\", \"quote\": \"...\"}]}\n\n"
)


def build_dating_prompt(items: Sequence[Dict[str, Any]], reference_date: str) -> str:
    lines = [DATING_PROMPT_HEAD, f"Reference date (the forecast was made on): {reference_date}\n\nItems:\n"]
    for it in items:
        lines.append(f"{it['id']} ({SECTION_LABEL.get(it['section'], it['section'])}): {it['text']}\n")
    return "".join(lines)


_YM_RE = re.compile(r"^(\d{4})-(\d{2})(?:-(\d{2}))?$")


def _norm_date(s: Any, end: bool) -> Optional[str]:
    """``YYYY-MM-DD`` (a month alone becomes its first or last day)."""
    if not s or str(s).lower() in ("null", "none", ""):
        return None
    m = _YM_RE.match(str(s).strip())
    if not m:
        return None
    y, mo = int(m.group(1)), int(m.group(2))
    if not 1 <= mo <= 12:
        return None
    if m.group(3):
        d = int(m.group(3))
    else:
        d = calendar.monthrange(y, mo)[1] if end else 1
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def parse_dating(text: str, items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge the dating answer into ``items``; an item the answer omits or
    garbles is undated (``dating_status`` says so)."""
    obj: Any = None
    try:
        from forecaster.cli import _safe_json_loads

        obj = _safe_json_loads(text)
    except Exception:  # noqa: BLE001
        obj = None
    got: Dict[str, Dict[str, Any]] = {}
    if isinstance(obj, dict) and isinstance(obj.get("items"), list):
        for d in obj["items"]:
            if isinstance(d, dict) and d.get("id"):
                got[str(d["id"])] = d
    out = []
    for it in items:
        d = got.get(it["id"])
        rec = dict(it)
        if not d:
            rec.update({"kind": "none", "start": None, "end": None, "confidence": None, "quote": "",
                        "dating_status": "missing"})
        else:
            start = _norm_date(d.get("start"), end=False)
            end = _norm_date(d.get("end") or d.get("start"), end=True)
            kind = str(d.get("kind") or ("event" if start else "none")).lower()
            rec.update({"kind": kind, "start": start, "end": end,
                        "confidence": str(d.get("confidence") or "").lower() or None,
                        "quote": str(d.get("quote") or ""),
                        "dating_status": "ok" if (start or kind != "event") else "unparsed"})
        out.append(rec)
    return out


def level_month_end(level_ym: str) -> str:
    y, m = int(level_ym[:4]), int(level_ym[5:7])
    return date(y, m, calendar.monthrange(y, m)[1]).isoformat()


def group_of(item: Dict[str, Any], level_end: str) -> str:
    """A: inside the ACLED count; B: after it; C: undated or forward-looking.
    A low-confidence date is treated as undated."""
    if item.get("kind") != "event" or not item.get("start") or item.get("confidence") == "low":
        return "C"
    end = item.get("end") or item["start"]
    if end <= level_end:
        return "A"
    return "B"


def render_dated(items: Sequence[Dict[str, Any]], level_ym: str) -> Tuple[str, Dict[str, str]]:
    """The grouped evidence block and ``{item_id: lane_id}`` (A1, B2, ...)."""
    level_end = level_month_end(level_ym)
    try:
        level_name = datetime.strptime(level_ym, "%Y-%m").strftime("%B %Y")
    except ValueError:
        level_name = level_ym
    groups: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": [], "C": []}
    for it in items:
        groups[group_of(it, level_end)].append(it)
    lane_ids: Dict[str, str] = {}
    titles = {
        "A": f"A. Already inside the ACLED count (events up to {datetime.fromisoformat(level_end).strftime('%d %B %Y').lstrip('0')}):",
        "B": "B. After the count:",
        "C": "C. Undated or forward-looking (plans, talks, forecasts):",
    }
    lines = [
        "EVIDENCE, SORTED BY WHEN IT HAPPENED (dated by a separate pass; the ACLED count in the "
        f"BASE-RATE DISTRIBUTION runs to the end of {level_name}):\n"
    ]
    for g in ("A", "B", "C"):
        lines.append(titles[g] + "\n")
        if not groups[g]:
            lines.append("  (none)\n")
        for k, it in enumerate(groups[g], start=1):
            lid = f"{g}{k}"
            lane_ids[it["id"]] = lid
            when = ""
            if it.get("start"):
                when = it["start"] if it.get("end") in (None, it["start"]) else f"{it['start']} to {it['end']}"
                when = f"; {when}"
            lines.append(f"  [{lid}] ({SECTION_LABEL.get(it['section'], it['section'])}{when}) {it['text']}\n")
    return "".join(lines) + "\n", lane_ids


DATED_STEP2_NOTE = (
    "The evidence is grouped A, B and C by when it happened. Group A describes events ACLED has "
    "already counted: it explains the level and justifies no update. Every signal you list must "
    "cite one item from group B or C by its id at the start of its `signal`, e.g. \"[B2] ...\".\n"
)


def apply_dated(text: str, data: Dict[str, Any], applied: List[str]) -> str:
    from forecaster.prompt_lanes import STEP2_NEW

    block = data.get("dated_block")
    if block:
        eb = evidence_bounds(text)
        if eb:
            secs = [s for s in find_sections(text, *eb) if s[0] in DATED_SECTIONS]
            if secs:
                for _name, a, b in reversed(secs):
                    text = text[:a] + text[b:]
                k = secs[0][1]
                text = text[:k] + block + text[k:]
                applied.append("dated_evidence")
    if STEP2_NEW in text:
        text = text.replace(STEP2_NEW, STEP2_NEW + DATED_STEP2_NOTE, 1)
        applied.append("dated_step2")
    return text


_CITE_RE = re.compile(r"\[([ABC])\d+\]")


def cited_groups(trace: Optional[dict]) -> Dict[str, Any]:
    """Per update, the group its cited item came from; the share of updates
    that cite group A anyway (pure)."""
    ups = (trace or {}).get("updates") if isinstance(trace, dict) else None
    if not isinstance(ups, list):
        return {"n_updates": 0, "groups": [], "share_citing_a": None}
    groups = []
    for u in ups:
        sig = str((u or {}).get("signal") or "") if isinstance(u, dict) else str(u)
        m = _CITE_RE.search(sig)
        groups.append(m.group(1) if m else None)
    n = len(groups)
    return {"n_updates": n, "groups": groups,
            "share_citing_a": (sum(1 for g in groups if g == "A") / n) if n else None,
            "share_uncited": (sum(1 for g in groups if g is None) / n) if n else None}


# The dating pass's check against the source text: a deterministic proxy,
# never a second model. An item is wrong when its quote is not in the item,
# when a date the quote states disagrees with the date assigned, or when a
# dated event's quote states no date at all; an item marked undated is wrong
# when its own text names a past day or month.
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_MONTHS["sept"] = 9
_DATE_PATTERNS = (
    re.compile(r"\b(\d{4})-(\d{2})(?:-(\d{2}))?\b"),
    re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(\d{4})\b"),
    re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})\b"),
    re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{4})\b"),
)


def months_in(text: str) -> List[str]:
    """Every ``YYYY-MM`` a text states explicitly."""
    out: List[str] = []
    t = text or ""
    for m in _DATE_PATTERNS[0].finditer(t):
        if 1 <= int(m.group(2)) <= 12:
            out.append(f"{m.group(1)}-{m.group(2)}")
    for m in _DATE_PATTERNS[1].finditer(t):
        mo = _MONTHS.get(m.group(2).lower())
        if mo:
            out.append(f"{m.group(3)}-{mo:02d}")
    for m in _DATE_PATTERNS[2].finditer(t):
        mo = _MONTHS.get(m.group(1).lower())
        if mo:
            out.append(f"{m.group(3)}-{mo:02d}")
    for m in _DATE_PATTERNS[3].finditer(t):
        mo = _MONTHS.get(m.group(1).lower())
        if mo:
            out.append(f"{m.group(2)}-{mo:02d}")
    return sorted(set(out))


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("’", "'").replace("“", '"').replace("”", '"')).strip().lower()


def check_item(it: Dict[str, Any]) -> Tuple[bool, str]:
    """``(ok, reason)`` for one dated item against its own text (pure)."""
    quote = _norm_text(it.get("quote") or "")
    text = _norm_text(it.get("text") or "")
    if it.get("kind") == "event" and it.get("start"):
        if not quote or quote not in text:
            return False, "quote_not_in_item"
        stated = months_in(it.get("quote") or "")
        if not stated:
            return False, "quote_states_no_date"
        lo = str(it["start"])[:7]
        hi = str(it.get("end") or it["start"])[:7]
        if not any(lo <= ym <= hi for ym in stated):
            return False, "date_disagrees_with_quote"
        return True, "ok"
    if quote and quote not in text:
        return False, "quote_not_in_item"
    if months_in(it.get("text") or "") and it.get("kind") == "none":
        return False, "undated_but_text_names_a_month"
    return True, "ok"


def check_sample(items: Sequence[Dict[str, Any]], n: int = 50, seed: int = 20261130) -> Dict[str, Any]:
    """Check a seeded sample of ``n`` dated items; the error rate and the rows."""
    pool = [it for it in items if it.get("dating_status") in ("ok", "unparsed", "missing")]
    rng = random.Random(seed)
    sample = pool if len(pool) <= n else rng.sample(pool, n)
    rows = []
    for it in sample:
        ok, why = check_item(it)
        rows.append({**{k: it.get(k) for k in ("id", "section", "kind", "start", "end", "confidence",
                                               "quote", "dating_status")},
                     "text": (it.get("text") or "")[:300], "ok": ok, "reason": why,
                     "question_id": it.get("question_id")})
    n_err = sum(1 for r in rows if not r["ok"])
    return {"n_checked": len(rows), "n_errors": n_err,
            "error_rate": (n_err / len(rows)) if rows else None, "rows": rows,
            "method": "deterministic: quote found in the item, and a date the quote states agrees "
                      "with the date assigned; a proxy for a human check, not a second model"}


DATING_TABLE = "lane_evidence_dating"


def ensure_dating_table(con) -> None:
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {DATING_TABLE} (
            context TEXT,
            run_id TEXT,
            question_id TEXT,
            source_call_id TEXT,
            level_ym TEXT,
            items_json TEXT,
            model_id TEXT,
            cost_usd DOUBLE,
            status TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_test BOOLEAN DEFAULT FALSE
        )
        """
    )


def store_dating(con, *, context: str, run_id: str, question_id: str, level_ym: str,
                 items: Sequence[Dict[str, Any]], model_id: str, cost_usd: float, status: str,
                 source_call_id: Optional[str] = None) -> None:
    try:
        ensure_dating_table(con)
        con.execute(
            f"DELETE FROM {DATING_TABLE} WHERE context = ? AND run_id = ? AND question_id = ? "
            "AND COALESCE(source_call_id, '') = COALESCE(?, '')",
            [context, run_id, question_id, source_call_id],
        )
        con.execute(
            f"INSERT INTO {DATING_TABLE} (context, run_id, question_id, source_call_id, level_ym, "
            "items_json, model_id, cost_usd, status, is_test) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [context, run_id, question_id, source_call_id, level_ym, json.dumps(list(items), default=str),
             model_id, cost_usd, status,
             os.getenv("PYTHIA_TEST_MODE", "0").strip().lower() in ("1", "true", "yes")],
        )
    except Exception as exc:  # noqa: BLE001
        LOG.warning("dating store failed for %s: %s", question_id, exc)


def load_stored_dating(con, *, context: str, question_id: str,
                       source_call_id: Optional[str] = None) -> Optional[List[Dict[str, Any]]]:
    try:
        row = con.execute(
            f"SELECT items_json FROM {DATING_TABLE} WHERE context = ? AND question_id = ? "
            "AND COALESCE(source_call_id, '') = COALESCE(?, '') AND status = 'ok' "
            "ORDER BY created_at DESC LIMIT 1",
            [context, question_id, source_call_id],
        ).fetchone()
    except Exception:  # noqa: BLE001
        return None
    return json.loads(row[0]) if row and row[0] else None


def usage_cost(model_id: str, usage: Optional[Mapping[str, Any]]) -> float:
    """What a call cost: the usage's own ``cost_usd`` where it carries one,
    else priced from its tokens. A batch replay and a ``call_chat_ms`` result
    carry tokens and no price, so reading ``cost_usd`` alone records them as
    free (the 30 Nov 2026 hindcast stored $0 on 6,654 rows)."""
    u = dict(usage or {})
    c = u.get("cost_usd")
    try:
        if c:
            return float(c)
        from forecaster.providers import estimate_cost_usd

        return float(estimate_cost_usd(model_id, u) or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


def dating_model_spec():
    from forecaster.providers import ModelSpec
    from pythia.llm_profiles import get_role_model, split_model_ref

    provider, model_id = split_model_ref(get_role_model("evidence_dating"))
    return ModelSpec(name=model_id, provider=provider, model_id=model_id, weight=1.0, active=True,
                     purpose="evidence_dating")


async def date_items(items: Sequence[Dict[str, Any]], reference_date: str, *,
                     call=None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """One cheap call dating every item. ``call(ms, prompt)`` returns
    ``(text, usage, error)`` (the test seam); by default ``call_chat_ms``."""
    if not items:
        return [], {"status": "no_items", "cost_usd": 0.0}
    ms = dating_model_spec()
    prompt = build_dating_prompt(items, reference_date)
    if call is None:
        from forecaster.providers import call_chat_ms

        async def call(spec, p):  # type: ignore[no-redef]
            return await call_chat_ms(spec, p, 0.0, log_call=False, component="LaneDating",
                                      prompt_key="lane.dating")
    try:
        text, usage, error = await call(ms, prompt)
    except Exception as exc:  # noqa: BLE001
        text, usage, error = "", {}, str(exc)
    cost = usage_cost(ms.model_id, usage)
    if error or not text:
        return parse_dating("", items), {"status": "error", "error": str(error)[:300], "cost_usd": cost,
                                         "model_id": ms.model_id, "usage": usage or {}, "prompt": prompt,
                                         "text": text or ""}
    return parse_dating(text, items), {"status": "ok", "cost_usd": cost, "model_id": ms.model_id,
                                       "usage": usage or {}, "prompt": prompt, "text": text}


# ---------------------------------------------------------------------------
# What the text adds: the two blind lanes against the full prompt
# ---------------------------------------------------------------------------

BLIND_NUMBERS = "ace_blind_numbers"
BLIND_TEXT = "ace_blind_text"
FULL = BASE_VARIANT


def _rps(p: Sequence[float], j: int) -> float:
    k = len(p)
    cum = 0.0
    tot = 0.0
    for i in range(k - 1):
        cum += float(p[i])
        tot += (cum - (1.0 if j <= i else 0.0)) ** 2
    return tot / (k - 1) if k > 1 else 0.0


def _expected_bucket(p: Sequence[float]) -> float:
    z = sum(p)
    return sum(i * x for i, x in enumerate(p)) / z if z else 0.0


def _corr(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 0 or vb <= 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def blind_report(cells: Dict[Tuple[str, int], Dict[str, Tuple[Sequence[float], int]]],
                 member_pairs: Optional[Dict[Tuple[str, int], Tuple[Sequence[float], Sequence[float], int]]] = None
                 ) -> Dict[str, Any]:
    """Three paired comparisons with the full prompt (``ace_v2b``):
    numbers-only, text-only and a 50/50 pool of the two blind lanes, each the
    mean RPS difference over (question, horizon) with a 90% interval that
    resamples questions; plus the correlation of signed errors (expected
    bucket minus outcome bucket) between the two blind lanes and, where
    ``member_pairs`` is given, between two full-prompt answers (pure).

    ``cells``: ``{(question, horizon): {arm: (probs, outcome_bucket)}}``."""
    try:
        from scripts.ai_bundle.error_attribution import _cluster_mean_ci
    except Exception:  # noqa: BLE001
        _cluster_mean_ci = None  # type: ignore[assignment]
    diffs: Dict[str, Dict[str, List[float]]] = {"numbers_minus_full": {}, "text_minus_full": {},
                                                "pool_minus_full": {}}
    err_n: List[float] = []
    err_t: List[float] = []
    for (qid, _h), arms in cells.items():
        full = arms.get(FULL)
        if not full:
            continue
        fp, j = full
        base = _rps(fp, j)
        n = arms.get(BLIND_NUMBERS)
        t = arms.get(BLIND_TEXT)
        if n:
            diffs["numbers_minus_full"].setdefault(qid, []).append(_rps(n[0], j) - base)
        if t:
            diffs["text_minus_full"].setdefault(qid, []).append(_rps(t[0], j) - base)
        if n and t:
            pool = [0.5 * x + 0.5 * y for x, y in zip(n[0], t[0])]
            diffs["pool_minus_full"].setdefault(qid, []).append(_rps(pool, j) - base)
            err_n.append(_expected_bucket(n[0]) - j)
            err_t.append(_expected_bucket(t[0]) - j)
    out: Dict[str, Any] = {}
    for k, by_q in diffs.items():
        n_pairs = sum(len(v) for v in by_q.values())
        if _cluster_mean_ci and by_q:
            mean, lo, hi = _cluster_mean_ci(by_q, n_boot=2000)
        else:
            mean = (sum(sum(v) for v in by_q.values()) / n_pairs) if n_pairs else None
            lo = hi = None
        out[k] = {"mean": mean, "lo90": lo, "hi90": hi, "n_pairs": n_pairs, "n_questions": len(by_q)}
    out["error_corr_blind_lanes"] = {"corr": _corr(err_n, err_t), "n": len(err_n)}
    if member_pairs:
        ea = [_expected_bucket(a) - j for a, _b, j in member_pairs.values()]
        eb = [_expected_bucket(b) - j for _a, b, j in member_pairs.values()]
        out["error_corr_full_prompt_pair"] = {"corr": _corr(ea, eb), "n": len(ea)}
    return out


# ---------------------------------------------------------------------------
# Thinking level one below the member's own
# ---------------------------------------------------------------------------

_LADDERS = {
    "anthropic": ("low", "medium", "high", "xhigh", "max"),
    "openai": ("low", "medium", "high", "xhigh", "max"),
    "google3": ("minimal", "low", "medium", "high"),
    "google4": ("low", "medium", "high"),
}


def usual_thinking(ms) -> Optional[str]:
    t = getattr(ms, "thinking", None)
    if t:
        return str(t).lower()
    prov = str(getattr(ms, "provider", "") or "").lower()
    mid = str(getattr(ms, "model_id", "") or "").lower()
    if prov == "google" and "flash" in mid:
        return (os.getenv("PYTHIA_GOOGLE_SPD_THINKING_LEVEL_FLASH", "low") or "low").lower()
    return None


def lower_thinking(ms) -> Optional[str]:
    """The level one below the member's usual, or None when it has none
    known or is already at the lowest."""
    cur = usual_thinking(ms)
    if not cur:
        return None
    prov = str(getattr(ms, "provider", "") or "").lower()
    mid = str(getattr(ms, "model_id", "") or "").lower()
    if prov == "google":
        ladder = _LADDERS["google4"] if "gemini-4" in mid else _LADDERS["google3"]
    else:
        ladder = _LADDERS.get(prov)
    if not ladder or cur not in ladder:
        return None
    i = ladder.index(cur)
    return ladder[i - 1] if i > 0 else None


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------

APPLIERS = {
    "ace_movecall": apply_movecall,
    "ace_dated": apply_dated,
    "ace_hitrates": apply_hitrates,
    "ace_blind_numbers": apply_blind_numbers,
    "ace_blind_text": apply_blind_text,
    "ace_short": apply_short,
    "ace_short_low": apply_short,
}

#: The replacements each variant must make on a full sent prompt (the
#: ``missing`` report); alternatives separated by "|".
EXPECTED = {
    "ace_movecall": ["movecall_task", "movecall_method", "movecall_classes"],
    "ace_dated": ["dated_step2"],
    "ace_hitrates": [],
    "ace_blind_numbers": ["blind_numbers"],
    "ace_blind_text": ["blind_text", "blind_text_step1"],
    "ace_short": ["short_method"],
    "ace_short_low": ["short_method"],
}


# Prompt 10 Parts D to F (Dec 2026): four more variants, registered here so
# every reader of VARIANTS (the CLI, the hindcast, the selection) sees them.
from forecaster import prompt_variants_p10 as _p10  # noqa: E402

VARIANTS.update(_p10.P10_VARIANTS)
APPLIERS.update(_p10.APPLIERS)
EXPECTED.update(_p10.EXPECTED)
BATCH3_VARIANTS = tuple(VARIANTS)


def apply_variant(text: str, variant: str, data: Dict[str, Any], applied: List[str]) -> str:
    fn = APPLIERS.get(variant)
    return fn(text, data, applied) if fn else text
