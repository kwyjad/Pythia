# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""The escalation layer's flags (prompt 9). One reader for every consumer:
``PYTHIA_ESCALATION_<NAME>`` in the environment, else
``forecaster.escalation.<name>`` in ``pythia/config.yaml``, else ``off``.
Every flag defaults to off in code. A flag set in the workflows only would
miss the Interpreter, the calibration chain and the API, which carry no
workflow env; config carries the production value too and a test holds the
workflows and config in lockstep.

* ``questions``  (off | on) every country in the screen's top N for either
  event gets an ACE/FATALITIES question (Part D1). Acts only while the newest
  screen model passed its backtest.
* ``watch``      (off | on) the Interpreter's escalation watch list (Part D4).
  Acts only while the newest screen model passed its backtest.
* ``judge``      (off | shadow) the narrow question to two models for the
  screen's top 12 (Part C). ``shadow`` stores and scores the answers; there is
  no ``on``: promotion to a blend is a proposal for the owner.

``routing`` (Part D2) and ``tail`` (Part D3) are not built: the prompt stops
them while the screen does not beat the pool, and on 5 Dec 2026 it did not.
"""

from __future__ import annotations

import os
from typing import Any, Optional

FLAGS = ("questions", "watch", "judge")
VALUES = ("off", "shadow", "on")


def _config() -> dict:
    try:
        from pythia.config import load

        return ((load().get("forecaster") or {}).get("escalation") or {})
    except Exception:  # noqa: BLE001
        return {}


def flag(name: str) -> str:
    """``off`` | ``shadow`` | ``on``; anything unknown reads ``off``."""
    env = os.getenv(f"PYTHIA_ESCALATION_{name.upper()}")
    raw: Any = env if env not in (None, "") else _config().get(name)
    v = str(raw if raw is not None else "off").strip().lower()
    if v in ("1", "true", "yes"):
        v = "on"
    if v in ("0", "false", "no", ""):
        v = "off"
    return v if v in VALUES else "off"


def setting(name: str, default: int) -> int:
    env = os.getenv(f"PYTHIA_ESCALATION_{name.upper()}")
    try:
        return int(env) if env not in (None, "") else int(_config().get(name, default))
    except (TypeError, ValueError):
        return default


def active(name: str, con: Optional[Any] = None) -> bool:
    """Whether a use that rests on the screen may act: the flag is ``on`` and
    the newest screen model passed its backtest."""
    if flag(name) != "on":
        return False
    if con is None:
        return False
    from pythia.tools.escalation_screen import model_passes

    return model_passes(con)
