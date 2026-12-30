# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""When a second scored report in one cycle is worth its cost.

The scored report is written once per monthly cycle (the 11th to the 11th).
Until January 2027 any change to ``scores_flat.csv`` bought a new one, and on
11 December 2026 the only change was ``source_snapshot_ym``, the time the
outcomes were written down: 36,643 rows, every score and every outcome the
same, and a second report at USD 3.14.

Now a second report needs outcomes changed, or newly known, for at least
:func:`interpreter.config.rescore_min_share` of the scored questions. When
fewer changed, what changed is recorded, and the combined report says its
performance section predates a small revision.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from typing import Any, Iterable, Mapping

from . import config

LOGGER = logging.getLogger(__name__)

PART = "scored_report"
#: Written when the row was, not what it says.
_NOT_CONTENT = {"source_snapshot_ym"}
WRITTEN, SKIPPED = "written", "skipped"


def scores_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    """A hash of what the scores say: no write times, no row order."""
    lines = sorted(
        "\x1f".join(f"{k}={v}" for k, v in sorted(r.items(), key=lambda kv: str(kv[0])) if k not in _NOT_CONTENT)
        for r in rows
    )
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16] if lines else ""


def question_outcomes(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    """{question: {month ahead: the outcome it was scored on}}. A file with no
    outcome column is compared on its scores instead."""
    out: dict[str, dict[str, str]] = {}
    for r in rows:
        qid = str(r.get("question_id") or "")
        if not qid:
            continue
        if "resolved_value" in r:
            key, value = str(r.get("horizon_m")), str(r.get("resolved_value") or "")
        else:
            key = "|".join(str(r.get(k)) for k in ("horizon_m", "model_name", "score_type"))
            value = str(r.get("value") or "")
        out.setdefault(qid, {})[key] = value
    return out


def compare(old: Mapping[str, Mapping[str, str]], new: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
    """How many questions' outcomes were revised or newly known since ``old``."""
    revised, added = set(), set()
    for qid, cells in new.items():
        before = old.get(qid) or {}
        if any(before.get(k) != v for k, v in cells.items() if k in before) or set(before) - set(cells):
            revised.add(qid)
        elif set(cells) - set(before):
            added.add(qid)
    revised |= set(old) - set(new)
    n = len(new)
    return {
        "n_questions": n, "n_revised": len(revised), "n_new_outcomes": len(added),
        "share": round((len(revised) + len(added)) / n, 4) if n else 0.0,
        "examples": sorted(revised)[:20],
    }


def _in_this_cycle(con, *, is_test: bool, now: datetime | None) -> dict[str, Any] | None:
    """The newest ok scored report written in the current cycle."""
    from pythia.cycle_budget import cycle_bounds

    start, end = cycle_bounds(now)
    row = con.execute(
        "SELECT interpretation_id, version, created_at, outcomes_json FROM interpretations "
        "WHERE kind = 'scored' AND status = 'ok' AND COALESCE(is_test, FALSE) = ? "
        "AND created_at >= ? AND created_at < ? ORDER BY created_at DESC, version DESC LIMIT 1",
        [is_test, start, end]).fetchone()
    if not row:
        return None
    return {"interpretation_id": row[0], "version": row[1], "created_at": row[2],
            "outcomes": json.loads(row[3]) if row[3] else None}


def decide(con, outcomes: Mapping[str, Mapping[str, str]], *, is_test: bool,
           now: datetime | None = None) -> dict[str, Any]:
    """Write this cycle's scored report now, or let the earlier one stand?

    ``{"write": bool, "reason": str, "version": int | None, "changed": {...}}``
    """
    have = _in_this_cycle(con, is_test=is_test, now=now)
    if have is None:
        return {"write": True, "reason": "first scored report of the cycle", "version": None, "changed": {}}
    if have["outcomes"] is None:
        return {"write": False, "version": have["version"], "changed": {},
                "reason": "one report a cycle; the earlier one did not store its outcomes, so what changed is unknown"}
    changed = compare(have["outcomes"], outcomes)
    floor = config.rescore_min_share()
    n = changed["n_revised"] + changed["n_new_outcomes"]
    said = (f"outcomes changed or newly known for {n} of {changed['n_questions']} questions "
            f"({changed['share']:.1%}; a second report needs {floor:.0%})")
    return {"write": n > 0 and changed["share"] >= floor, "reason": said, "version": have["version"],
            "changed": changed}


def record(con, choice: Mapping[str, Any], *, scored_run_id: str | None) -> None:
    """Log why the report was written or skipped. Never raises."""
    try:
        from pythia import cycle_budget as cb

        d = cb.Decision(PART, bool(choice["write"]), str(choice["reason"]), True, budget_usd=cb.budget_usd())
        cb.log_decision(con, d, run_id=str(scored_run_id or ""),
                        decision=WRITTEN if choice["write"] else SKIPPED, detail=choice.get("changed") or None)
    except Exception as exc:  # noqa: BLE001 - a log line never costs a report
        LOGGER.warning("[interpreter] could not record the scored-report decision: %s", type(exc).__name__)


def revision_note(con, latest: Mapping[str, Any] | None) -> str | None:
    """What the combined report says when outcomes moved after its performance
    section was written and too little to write the section again."""
    if not latest or not latest.get("created_at"):
        return None
    try:
        row = con.execute(
            "SELECT detail_json FROM cycle_budget_log WHERE part = ? AND decision = ? AND created_at > ? "
            "ORDER BY created_at DESC LIMIT 1", [PART, SKIPPED, latest["created_at"]]).fetchone()
        d = json.loads(row[0]) if row and row[0] else {}
    except Exception:  # noqa: BLE001 - no log yet
        return None
    revised, new = int(d.get("n_revised") or 0), int(d.get("n_new_outcomes") or 0)
    if not revised + new:
        return None
    day = f"{latest['created_at'].day} {latest['created_at']:%B %Y}"
    what = " and ".join(x for x in (
        f"were revised for {revised}" if revised else "",
        f"became known for {new}" if new else "") if x)
    return (f"This section was written on {day}. Since then outcomes {what} of the "
            f"{int(d.get('n_questions') or 0)} scored questions, too few to write it again. "
            "The next monthly report will include them.")
