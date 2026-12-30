# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The smallest share the models carry in a PUBLISHED blended forecast.

Owner decision of 29 December 2026: Fred exists to use the models, so a
published figure that blends them with a historical reference gives them at
least ``forecaster.min_member_weight`` (0.25) of it, whatever their fitted
weight. It is a floor set by design. It is not something the models earned:
on past Track 1 conflict questions the reference alone scored better, and the
cost is measured every month by the unpublished ``*_earned`` twins, which use
the fitted weight alone.

* Config: ``forecaster.min_member_weight.default`` and optional entries keyed
  ``"HAZARD/METRIC/TRACK"``. ``PYTHIA_MIN_MEMBER_WEIGHT`` wins over all of
  them when set; ``0`` restores the fitted weights and writes no twin.
* Which aggregates it applies to is read from the primary-aggregate map with
  the question's own window, so a group published later gets the floor with
  no further edit, and one not yet published keeps its fitted weight.
* It is applied where a live forecast reads its weights. The fit and the
  stored weight tables never see it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

ENV = "PYTHIA_MIN_MEMBER_WEIGHT"


def _share(value: Any, where: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{where} must be a number from 0 to 1, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be a number from 0 to 1, got {value!r}") from None
    if not 0.0 <= out <= 1.0:  # also refuses NaN
        raise ValueError(f"{where} must be a number from 0 to 1, got {value!r}")
    return out


def validate_config(cfg: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    """The block as ``{"default": x, "HAZARD/METRIC/TRACK": y}``. Raises
    ValueError on a value outside 0 to 1 or a malformed key; called by
    ``pythia.config.load`` so a bad value stops the process at load."""
    block = ((cfg or {}).get("forecaster") or {}).get("min_member_weight")
    if block is None:
        return {"default": 0.0}
    if not isinstance(block, Mapping):
        raise ValueError("forecaster.min_member_weight must be a mapping with a 'default'")
    out: Dict[str, float] = {"default": 0.0}
    for key, val in block.items():
        name = str(key).strip()
        if name != "default":
            parts = name.upper().split("/")
            if len(parts) != 3 or parts[2] not in ("1", "2"):
                raise ValueError(f"forecaster.min_member_weight key {key!r} is not HAZARD/METRIC/TRACK")
            name = "/".join(parts)
        out[name] = _share(val, f"forecaster.min_member_weight[{key}]")
    return out


def env_share() -> Optional[float]:
    raw = os.getenv(ENV, "").strip()
    return _share(raw, ENV) if raw else None


def minimum_for(hazard: Any, metric: Any, track: Any) -> float:
    """The configured floor for one group (env, then its own entry, then default)."""
    env = env_share()
    if env is not None:
        return env
    from pythia.config import load

    shares = validate_config(load() or {})
    t = 1 if int(track or 1) < 2 else 2
    return shares.get(f"{str(hazard).upper()}/{str(metric).upper()}/{t}", shares["default"])


@dataclass(frozen=True)
class Applied:
    """What one live aggregate used, by horizon group."""

    fitted: Dict[str, float]
    used: Dict[str, float]
    #: None where the aggregate is not the published figure (no floor applies).
    minimum: Optional[float]
    binding: Dict[str, bool]

    @property
    def writes_twin(self) -> bool:
        """The ``*_earned`` twin is written for every published aggregate with
        a floor above zero, binding or not, so its pairs are not selected."""
        return bool(self.minimum)

    def payload(self) -> Dict[str, Any]:
        """The keys stored on the row: the weight used (``weights``), the
        fitted weight, the floor, and whether the floor was binding."""
        out: Dict[str, Any] = {"weights": dict(self.used)}
        if self.minimum is not None:
            out.update({"fitted_weights": dict(self.fitted), "min_member_weight": self.minimum,
                        "min_binding": dict(self.binding)})
        return out


def is_published(name: str, hazard: Any, metric: Any, track: Any, window: Optional[str]) -> bool:
    """Whether ``name`` is what the map publishes for a question of this group
    whose window opens in ``window`` (an override can carry a start month)."""
    from pythia.primary_aggregate import chain

    return chain(hazard, metric, 1 if int(track or 1) < 2 else 2, window=window)[0] == name


def apply(name: str, fitted: Mapping[str, float], *, hazard: Any, metric: Any, track: Any,
          window: Optional[str]) -> Applied:
    """``max(fitted, floor)`` per horizon group for a published aggregate; the
    fitted weights unchanged for any other."""
    fit = {str(g): float(w) for g, w in fitted.items()}
    if not is_published(name, hazard, metric, track, window):
        return Applied(fit, dict(fit), None, {})
    floor = minimum_for(hazard, metric, track)
    return Applied(fit, {g: max(w, floor) for g, w in fit.items()}, floor,
                   {g: w < floor for g, w in fit.items()})
