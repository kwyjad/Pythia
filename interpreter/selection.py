# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Which forecasts the report talks about, and under which heading.

Two questions a reader has, kept apart:

* **Potentially worsening situations** — where the forecast sits above what
  history would lead you to expect. A forecast BELOW its base rate is not
  news, so it cannot enter this section at all.
* **Major impact but roughly stable** — where the expected burden per head
  of population is large, but the forecast is not calling a departure from
  the usual. These are the places already in trouble.

Each is split into climate hazards (drought, flood, tropical cyclone) and
conflict, because the reasoning a reader needs differs.

**Which box a row belongs in is decided by the gate**, not here:
`gating.gate_rows` stamps every row `larger than usual`, `heavy burden`,
`unusual, small scale` or nothing, and this module only orders the gated rows
and cuts them to length. That is why a worsening entry can no longer be
relabelled "roughly stable" when a cap crowds it out: a row has one gate, and
the two sections read different gates.

**Two lists, two orderings, both unit-free (Dec 2026).** The worsening list
answers "what has changed", so it is ordered by how far the planning and
contingency figures sit above the usual level, as a multiple of the size that
would call for action for that kind of hazard (`gating.movement_rank_key`).
The stable-major list answers "where is the need", so it is ordered by the
expected impact as a multiple of the same action size
(`gating.burden_rank_key`). Dividing by the action size is what lets hunger
(millions of people), flood and storm (thousands) and conflict (deaths)
compete on one scale: in raw people a hunger movement outranked every other
hazard by construction, and the December 2026 report was five hunger entries.
It is NOT the ratio to the base rate, which is dominated by whichever anchor
sits closest to zero. Thin anchors are demoted in both, never dropped.
``PYTHIA_INTERPRETER_RANK_MODE=raw`` restores ordering by people or deaths.

The report carries at most `max_entries` entries in total, split between the
two categories. Fifteen pages with twelve entries is not a briefing, and the
sixth-most-notable forecast in a month has never changed anyone's plan.

Pure functions over plain dicts — no DB, no IO — so the policy is testable
without a pack.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from interpreter import gating

# How the total entry budget splits between the two categories. Worsening
# leads because a change is news and a standing crisis is not, but the split
# is deliberately not all-or-nothing: a report with no standing crises in it
# would mislead a reader about where the need actually is.
WORSENING_SHARE = 0.6

CATEGORY_WORSENING = "worsening"
CATEGORY_STABLE_MAJOR = "stable_major"

CATEGORY_LABELS = {
    CATEGORY_WORSENING: "Potentially worsening situations",
    CATEGORY_STABLE_MAJOR: "Major impact but roughly stable",
}

# What each section is ordered by, printed in its own heading. A reader who
# can see the ordering can check it; a reader who cannot has to take the
# sequence on trust.
CATEGORY_ORDERINGS = {
    CATEGORY_WORSENING: (
        "ranked by how many times the action size the planning figures sit "
        "above the usual level"
    ),
    CATEGORY_STABLE_MAJOR: "ranked by expected impact as a multiple of the action size",
}

# The same headings under the raw rollback (PYTHIA_INTERPRETER_RANK_MODE=raw).
CATEGORY_ORDERINGS_RAW = {
    CATEGORY_WORSENING: "ranked by how far the planning figures sit above the usual level",
    CATEGORY_STABLE_MAJOR: "ranked by the expected number of people affected",
}


def category_ordering(category: str, rank_mode: str = gating.RANK_MULTIPLE) -> str:
    """The ordering a section heading states, for the rank mode in force."""
    table = (
        CATEGORY_ORDERINGS_RAW
        if str(rank_mode or "").strip().lower() == gating.RANK_RAW
        else CATEGORY_ORDERINGS
    )
    return table.get(category, "")

# Section order in the report: what is changing comes before what is merely
# large, and within each, climate before conflict.
SECTION_ORDER = (
    (CATEGORY_WORSENING, "climate"),
    (CATEGORY_WORSENING, "conflict"),
    (CATEGORY_STABLE_MAJOR, "climate"),
    (CATEGORY_STABLE_MAJOR, "conflict"),
)


def ev_multiple(log_ev_ratio: float | None) -> float | None:
    """exp(log_ev_ratio): how many times the historical expectation.

    2.0 reads as "twice what history would suggest"; 0.5 as "half".
    """
    if log_ev_ratio is None:
        return None
    try:
        return math.exp(float(log_ev_ratio))
    except (TypeError, ValueError, OverflowError):
        return None


def direction(log_ev_ratio: float | None, *, deadband: float = 0.05) -> str | None:
    """``above`` | ``below`` | ``at``. None when there is no anchor at all.

    The deadband keeps forecasts that merely round off the base rate out of
    the worsening section; ~5% either way is noise, not a signal.
    """
    if log_ev_ratio is None:
        return None
    value = float(log_ev_ratio)
    if value > deadband:
        return "above"
    if value < -deadband:
        return "below"
    return "at"


def select_worsening(
    rows: Iterable[dict[str, Any]],
    *,
    max_entries: int,
    rank_mode: str = gating.RANK_MULTIPLE,
) -> list[dict[str, Any]]:
    """The rows the gate called ``larger than usual``, largest multiple first.

    Membership is the gate's, so this cannot admit a forecast sitting BELOW
    its anchor (clearing a positive movement threshold is the direction test)
    nor one whose planning figures barely moved. Ordering is the movement as
    a multiple of the action size, with thin anchors demoted:
    `gating.movement_rank_key`.
    """
    picked = [r for r in rows if r.get("gate") == gating.GATE_WORSENING]
    picked.sort(key=lambda r: gating.movement_rank_key(r, mode=rank_mode))
    return picked[:max(0, int(max_entries))]


def select_stable_major(
    rows: Iterable[dict[str, Any]],
    *,
    exclude_question_ids: set[str],
    max_entries: int,
    rank_mode: str = gating.RANK_MULTIPLE,
) -> list[dict[str, Any]]:
    """The rows the gate called ``heavy burden``, largest first.

    These are the places already in trouble: material enough to mobilise
    against, without a call that things are departing from the usual. Ordered
    by the expected burden as a multiple of the action size (thin anchors
    demoted, binary questions after the ranked rows), because the reason a
    reader needs them is the size of the caseload, not its novelty.

    A worsening entry can no longer leak in here even when the cap crowds it
    out of its own section: a row carries ONE gate, and the two sections read
    different gates.
    """
    eligible = [
        r for r in rows
        if r.get("gate") == gating.GATE_MAJOR
        and str(r.get("question_id")) not in exclude_question_ids
    ]
    # Rows with no impact centroid (binary questions) still belong; the key
    # sorts them after the ranked ones rather than dropping them.
    eligible.sort(key=lambda r: gating.burden_rank_key(r, mode=rank_mode))
    return eligible[:max(0, int(max_entries))]


def split_budget(max_entries: int, n_worsening: int, n_major: int) -> tuple[int, int]:
    """How the total entry budget divides between the two categories.

    Worsening takes the larger share, and whichever side has fewer candidates
    hands its unused slots to the other. A month with nothing worsening in it
    still fills the report with the heaviest burdens rather than printing a
    short page and a gap.
    """
    total = max(0, int(max_entries))
    want_worsening = min(n_worsening, math.ceil(total * WORSENING_SHARE))
    want_major = min(n_major, total - want_worsening)
    # Hand back whatever the other side could not use.
    want_worsening = min(n_worsening, total - want_major)
    return want_worsening, want_major


def assign_categories(
    rows: list[dict[str, Any]],
    *,
    max_entries: int,
    rank_mode: str = gating.RANK_MULTIPLE,
) -> list[dict[str, Any]]:
    """Stamp ``category`` and ``category_rank`` on the rows the report covers.

    Mutates and returns ``rows`` (every row keeps its place in the index;
    only the selected ones gain a category), so the pack still carries the
    full picture and the selection stays auditable. ``gating.gate_rows`` must
    have run first: this reads the gate, it does not re-derive it.

    ``category_rank`` is a single ordering across the whole category, not a
    per-family one, so the report's numbering runs 1..N down the page rather
    than restarting under each heading.
    """
    for row in rows:
        row.setdefault("category", None)
        row.setdefault("category_rank", None)

    worsening_pool = [r for r in rows if r.get("gate") == gating.GATE_WORSENING]
    major_pool = [
        r for r in rows if r.get("gate") == gating.GATE_MAJOR
    ]
    n_worsening, n_major = split_budget(
        max_entries, len(worsening_pool), len(major_pool)
    )

    worsening = select_worsening(rows, max_entries=n_worsening, rank_mode=rank_mode)
    selected_ids = {str(r.get("question_id")) for r in worsening}
    major = select_stable_major(
        rows, exclude_question_ids=selected_ids, max_entries=n_major,
        rank_mode=rank_mode,
    )

    for rank, row in enumerate(worsening, start=1):
        row["category"] = CATEGORY_WORSENING
        row["category_rank"] = rank
    for rank, row in enumerate(major, start=1):
        row["category"] = CATEGORY_STABLE_MAJOR
        row["category_rank"] = rank
    return rows


def selected_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The categorised rows, in report order."""
    order = {pair: i for i, pair in enumerate(SECTION_ORDER)}
    picked = [r for r in rows if r.get("category")]
    picked.sort(
        key=lambda r: (
            order.get((r.get("category"), r.get("hazard_family")), 99),
            r.get("category_rank") or 99,
        )
    )
    return picked


# --- Per-hazard highlights (Dec 2026) ----------------------------------------
# One entry per kind of hazard, so a month whose main list is all hunger still
# says what Fred thinks about conflict, floods and storms. Each slot lists the
# (hazard, metrics) pools it draws from, in preference order; a metric of None
# matches any metric of that hazard.
HIGHLIGHT_SLOTS: tuple[tuple[str, tuple[tuple[str, str | None], ...]], ...] = (
    ("hunger", (("DR", "PHASE3PLUS_IN_NEED"),)),
    ("conflict", (("ACE", "FATALITIES"), ("ACE", "PA"), ("ACO", None))),
    ("flood", (("FL", "PA"), ("FL", "EVENT_OCCURRENCE"), ("FL", None))),
    ("storm", (("TC", "PA"), ("TC", "EVENT_OCCURRENCE"), ("TC", None))),
)
# Drought proper: any DR metric other than crisis-level hunger. Shown only in
# a month that has such rows.
DROUGHT_SLOT = "drought"

HIGHLIGHT_GATED = "gated"
HIGHLIGHT_NONE = "none"
HIGHLIGHT_NO_FORECAST = "no_forecast"

_GATE_TIER = {
    gating.GATE_WORSENING: 0,
    gating.GATE_MAJOR: 1,
    gating.GATE_WATCHLIST: 2,
}


def _highlight_score(row: dict[str, Any]) -> tuple[float | None, str | None]:
    """The unit-free score a highlight is ranked and printed by.

    A heavy burden is a statement about size, so it reads the burden
    multiple; worsening and watchlist rows read the movement multiple. A
    binary heavy burden has no size and falls back to its movement.
    """
    if row.get("gate") == gating.GATE_MAJOR:
        value = row.get("burden_multiple")
        if value is None:
            value = gating.burden_multiple(row)
        if value is not None:
            return float(value), "burden_multiple"
    value = row.get("movement_multiple")
    if value is None:
        value = gating.movement_multiple(row)
    return (float(value), "movement_multiple") if value is not None else (None, None)


def _highlight_key(row: dict[str, Any]) -> tuple:
    score, _ = _highlight_score(row)
    return (
        _GATE_TIER.get(row.get("gate"), 3),
        1 if row.get("baserate_thin") else 0,
        1 if score is None else 0,
        -(score if score is not None else 0.0),
        str(row.get("question_id") or ""),
    )


def _pool(rows: list[dict[str, Any]], hazard: str, metric: str | None,
          exclude_metric: str | None = None) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        hz = str(r.get("hazard_code") or "").strip().upper()
        mt = str(r.get("metric") or "").strip().upper()
        if hz != hazard:
            continue
        if metric is not None and mt != metric:
            continue
        if exclude_metric is not None and mt == exclude_metric:
            continue
        out.append(r)
    return out


def _highlight_entry(slot: str, row: dict[str, Any] | None, status: str) -> dict[str, Any]:
    if row is None:
        return {"slot": slot, "status": status, "question_id": None, "iso3": None,
                "hazard_code": None, "metric": None, "gate": None, "score": None,
                "score_kind": None, "in_main_list": False}
    score, kind = _highlight_score(row)
    return {
        "slot": slot,
        "status": status,
        "question_id": row.get("question_id"),
        "iso3": row.get("iso3"),
        "hazard_code": row.get("hazard_code"),
        "metric": row.get("metric"),
        "gate": row.get("gate") or None,
        "score": score,
        "score_kind": kind,
        "in_main_list": bool(row.get("category")),
    }


def _pick_slot(slot: str, pools: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """The slot's entry from its pools, in preference order.

    The first pool holding a row that passed any gate supplies the entry:
    gate tier first, then the unit-free score, thin anchors demoted,
    question_id breaking ties. With no gated row anywhere, the entry is the
    row furthest above its usual level (largest movement multiple) from the
    first pool that has rows, marked ``none``. With no rows at all, the slot
    says so (``no_forecast``) rather than vanishing.
    """
    for pool in pools:
        gated = [r for r in pool if r.get("gate") in _GATE_TIER]
        if gated:
            gated.sort(key=_highlight_key)
            return _highlight_entry(slot, gated[0], HIGHLIGHT_GATED)
    for pool in pools:
        if pool:
            def _furthest(r: dict[str, Any]) -> tuple:
                m = r.get("movement_multiple")
                if m is None:
                    m = gating.movement_multiple(r)
                return (1 if m is None else 0, -(m or 0.0),
                        str(r.get("question_id") or ""))
            best = min(pool, key=_furthest)
            return _highlight_entry(slot, best, HIGHLIGHT_NONE)
    return _highlight_entry(slot, None, HIGHLIGHT_NO_FORECAST)


def select_hazard_highlights(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fred's top forecast for each kind of hazard, one entry per slot.

    Slots, in order: hunger (DR crisis-level hunger), conflict (ACE deaths,
    then ACE displacement, then ACO), flood (FL people affected, then the
    alert question), storm (TC, same rule), and drought (any other DR
    measure, only when this run has such rows). Reads the gate and the
    unit-free multiples ``gating.gate_rows`` stamped; changes nothing.
    """
    rows = list(rows)
    out = [
        _pick_slot(slot, [_pool(rows, hz, mt) for hz, mt in pools])
        for slot, pools in HIGHLIGHT_SLOTS
    ]
    drought_rows = _pool(rows, "DR", None, exclude_metric="PHASE3PLUS_IN_NEED")
    if drought_rows:
        out.append(_pick_slot(DROUGHT_SLOT, [drought_rows]))
    return out
