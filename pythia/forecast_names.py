# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Which stored ``model_name`` values are ensemble MEMBERS, and which are not.

A member is a model whose own forecast feeds the published aggregate and
earns a calibration weight, advice and a recalibration factor. Everything
else that ``forecasts_raw`` and ``scores`` carry is scored and never a member:

* aggregates (``ensemble_mean_v2``, ``ensemble_bayesmc_v2``, ``track2_flash``,
  ``sibyl``, and since Dec 2026 ``ensemble_anchored_v1`` / ``track2_anchored_v1``
  and their ``ref_pool_v2`` shadows ``ensemble_anchored_v2`` / ``track2_anchored_v2``);
* external references (``__ext_*``);
* family-recalibration copies (``<model>__raw``, ``<model>__recal``) and the
  relative-recalibration shadow (``<model>__recal_rel``, Dec 2026);
* prompt lanes (``<model>__lane_<variant>``, Dec 2026): the same model
  answering the same question under a variant prompt, a paired shadow.

One rule, imported rather than copied, so a new kind of non-member cannot be
added in one place and forgotten in another.
"""

from __future__ import annotations

from typing import Optional

#: Pooled forecasts that start from the reference pool (Part B, Dec 2026).
ANCHORED_T1 = "ensemble_anchored_v1"
ANCHORED_T2 = "track2_anchored_v1"
#: The same pooled forecast on ``ref_pool_v2`` (owner decision 2026-11-30): a
#: shadow beside v1 with its own weights and its own backfill.
ANCHORED_V2_T1 = "ensemble_anchored_v2"
ANCHORED_V2_T2 = "track2_anchored_v2"
ANCHORED_AGGREGATES = frozenset({ANCHORED_T1, ANCHORED_T2, ANCHORED_V2_T1, ANCHORED_V2_T2})
#: Backfilled copies (``pythia.tools.anchored_pool backfill``): a separate name
#: so a backfilled score can never be read as a live one.
ANCHORED_BACKFILL = frozenset(n + "_backfill" for n in ANCHORED_AGGREGATES)
#: Anchored aggregates for drought and cyclone events (binary) and drought
#: Phase 3+ (prompt 11 Part F, ``pythia.tools.anchored_events``), and their
#: backfilled copies.
EVENT_ANCHORED_AGGREGATES = frozenset({
    "ensemble_anchored_bin_v1", "track2_anchored_bin_v1",
    "ensemble_anchored_p3_v1", "track2_anchored_p3_v1",
})
EVENT_ANCHORED_BACKFILL = frozenset(n + "_backfill" for n in EVENT_ANCHORED_AGGREGATES)

#: The unpublished twins of a published blend, mixed with the FITTED member
#: weight alone (29 Dec 2026, ``pythia/member_share.py``): used minus earned is
#: the price of the minimum member share. Scored; never published or counted.
EARNED_SUFFIX = "_earned"
EARNED_AGGREGATES = frozenset(n + EARNED_SUFFIX for n in ANCHORED_AGGREGATES | EVENT_ANCHORED_AGGREGATES)

#: Every stored aggregate name. Never weighted, advised, fitted or counted.
AGGREGATE_NAMES = frozenset(
    {
        "ensemble",
        "ensemble_mean_v2",
        "ensemble_bayesmc_v2",
        "track2_flash",
        "sibyl",
    }
) | ANCHORED_AGGREGATES | ANCHORED_BACKFILL | EVENT_ANCHORED_AGGREGATES | EVENT_ANCHORED_BACKFILL | EARNED_AGGREGATES

#: Family-recalibration copies.
DERIVED_SUFFIXES = ("__raw", "__recal", "__recal_rel")
#: Prompt-lane copies: ``<model>__lane_<variant>``.
LANE_MARKER = "__lane_"
EXT_PREFIX = "__ext_"


def lane_name(model_name: str, variant: str) -> str:
    """The stored name of ``model_name`` answering under prompt ``variant``."""
    return f"{model_name}{LANE_MARKER}{variant}"


def is_lane_name(model_name: Optional[str]) -> bool:
    return LANE_MARKER in str(model_name or "")


def lane_parts(model_name: Optional[str]) -> Optional[tuple]:
    """``(base_model, variant)`` for a lane name, else None."""
    name = str(model_name or "")
    if LANE_MARKER not in name:
        return None
    base, _, variant = name.partition(LANE_MARKER)
    return base, variant


def is_derived_or_lane(model_name: Optional[str]) -> bool:
    """A copy of a member: recalibration copy or prompt lane."""
    name = str(model_name or "")
    return name.endswith(DERIVED_SUFFIXES) or LANE_MARKER in name


def is_non_member(model_name: Optional[str]) -> bool:
    """True for anything that must never be weighted, advised or fitted."""
    name = str(model_name or "")
    if not name:
        return True
    return (
        name in AGGREGATE_NAMES
        or name.startswith(EXT_PREFIX)
        or is_derived_or_lane(name)
    )


#: SQL fragment excluding lane rows; ``col`` is the model-name column.
def sql_not_lane(col: str = "model_name") -> str:
    return f"{col} NOT LIKE '%\\_\\_lane\\_%' ESCAPE '\\'"
