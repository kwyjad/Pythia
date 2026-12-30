# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The date gates of the triage changes (owner decision, 30 December 2026).

Each gate is a month (YYYY-MM): a run whose forecast window OPENS in that
month or later is on the new side, so nobody has to remember a switch. Read
from the environment first (``PYTHIA_TRIAGE_<NAME>``), then from
``triage.<name>`` in ``pythia/config.yaml``; absent, unreadable or "off" means
the change never starts. The February scan opens the March window.

* ``standing_crisis_from``         rules add questions (pythia/tools/standing_crisis.py)
* ``conflict_call_off_from``       the conflict triage call stops where the rule can stand in
* ``seasonal_anchors_shadow_from`` new flood and cyclone wording runs beside the old
* ``seasonal_anchors_live_from``   and replaces it, if the shadow answered well enough
"""

from __future__ import annotations

import os
from datetime import date
from typing import Any, Optional

GATES = ("standing_crisis_from", "conflict_call_off_from",
         "seasonal_anchors_shadow_from", "seasonal_anchors_live_from")


def _valid_ym(v: Any) -> Optional[str]:
    s = str(v or "").strip()[:7]
    ok = len(s) == 7 and s[4] == "-" and s[:4].isdigit() and s[5:].isdigit() and 1 <= int(s[5:]) <= 12
    return s if ok else None


def gate(name: str) -> Optional[str]:
    """The gate's month, or None when the change is off."""
    if name not in GATES:
        raise KeyError(name)
    env = os.getenv(f"PYTHIA_TRIAGE_{name.upper()}")
    if env is not None and env.strip():
        return _valid_ym(env)
    try:
        from pythia.config import load

        return _valid_ym(((load() or {}).get("triage") or {}).get(name))
    except Exception:  # noqa: BLE001 - no config means the old behaviour
        return None


def reached(name: str, window_start: Any) -> bool:
    """Whether a run whose window opens in ``window_start`` is past the gate."""
    g, w = gate(name), _valid_ym(window_start)
    return bool(g and w and w >= g)


def current_window(today: Optional[date] = None) -> str:
    """The month the window of a run made ``today`` opens in."""
    t = today or date.today()
    i = t.year * 12 + t.month  # zero-based month index of the NEXT month
    return f"{i // 12:04d}-{i % 12 + 1:02d}"
