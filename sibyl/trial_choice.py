"""Which production trials a picked question gets: both, or the better one.

Since 14 October 2026 every picked question has had two trials, one shown the
pipeline's structured data (the pack, lane A) and one not (lane B), and the
published forecast has pooled them. The owner decided on 30 December 2026 to
end the weaker of the two once it can be judged, about 11 February 2027; it
costs about USD 10 a cycle.

The run decides by itself, from ``SIBYL_PAIR_DECIDE_FROM`` on:

* at least ``SIBYL_PAIR_DECIDE_MIN_QUESTIONS`` (20) paired questions with
  scores: the trial with the lower mean Brier is kept, the other ends. The
  comparison is ``sibyl.pack.pack_comparison``'s. An exact tie keeps the trial
  without the pack, the cheaper one;
* fewer: both run again, and the next run asks again.

The choice is written to the run's ``config_json`` (``TRIAL_CHOICE``) and the
next runs read it there, so it is made once: scores that arrive later cannot
swap the trials from month to month. ``SIBYL_PAIR_DECIDE_FROM=off`` runs both
for good. A control keeps its one trial, without the pack, either way.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Dict, Optional, Tuple

from sibyl import config as _cfg

logger = logging.getLogger(__name__)

BOTH = "both"
PACK = "pack"
NO_PACK = "no_pack"


@dataclass(frozen=True)
class TrialChoice:
    keep: str = BOTH
    #: off, before_date, not_yet, decided (by this run), standing (by an earlier one), unread
    status: str = "off"
    n_scored: Optional[int] = None
    brier_pack_minus_no_pack: Optional[float] = None
    lo: Optional[float] = None
    hi: Optional[float] = None
    decided_on: Optional[str] = None

    @property
    def lanes(self) -> Optional[Tuple[str, ...]]:
        """The production lanes of a picked question; None: SIBYL_K as set."""
        return {PACK: (_cfg.PACK_LANE,), NO_PACK: (_cfg.NO_PACK_LANE,)}.get(self.keep)

    @property
    def k(self) -> int:
        return len(self.lanes) if self.lanes else int(_cfg.K)

    def to_record(self) -> Dict[str, Any]:
        return asdict(self)


def _standing(con: Any) -> Optional[TrialChoice]:
    """The choice an earlier production run made."""
    rows = con.execute(
        "SELECT config_json FROM sibyl_runs WHERE config_json LIKE '%TRIAL_CHOICE%' "
        "AND NOT COALESCE(is_test, FALSE) ORDER BY as_of DESC, sibyl_run_id DESC").fetchall()
    for (raw,) in rows:
        rec = (json.loads(raw) or {}).get("TRIAL_CHOICE") or {}
        if rec.get("keep") in (PACK, NO_PACK):
            return TrialChoice(**{**rec, "status": "standing"})
    return None


def choose(con: Any, today: Optional[date] = None) -> TrialChoice:
    """Never raises: when the record or the scores cannot be read, both run."""
    today = today or date.today()
    since = (_cfg.PAIR_DECIDE_FROM or "").strip().lower()
    if since in ("", "off", "none") or _cfg.K != 2 or not _cfg.PACK_ENABLED or _cfg.BACKTEST_MODE:
        return TrialChoice()
    try:
        if today < date.fromisoformat(since):
            return TrialChoice(status="before_date")
        standing = _standing(con)
        if standing is not None:
            return standing
        from sibyl.pack import pack_comparison  # noqa: PLC0415

        paired = pack_comparison(con).get("paired") or {}
        n, out = int(paired.get("n_scored") or 0), paired.get("outcome") or {}
        if out.get("status") == "error":
            return TrialChoice(status="unread")
        if n < _cfg.PAIR_DECIDE_MIN_QUESTIONS or out.get("status") != "ok":
            return TrialChoice(status="not_yet", n_scored=n)
        diff = float(out["brier_pack_minus_no_pack"])  # lower Brier is better
        return TrialChoice(keep=PACK if diff < 0 else NO_PACK, status="decided", n_scored=n,
                           brier_pack_minus_no_pack=diff, lo=out.get("lo"), hi=out.get("hi"),
                           decided_on=today.isoformat())
    except Exception as exc:  # noqa: BLE001 - the choice must never stop a forecast
        logger.warning("sibyl.trial_choice: could not decide (%s); both trials run", exc)
        return TrialChoice(status="unread")
