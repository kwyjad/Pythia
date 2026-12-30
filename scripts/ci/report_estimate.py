# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Say what a report should cost before it is asked for.

Reads the ``RESULT=`` line of ``python -m interpreter.run --dry-run`` from a
log, and prints one sentence to the log and the job summary.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def sentence(text: str) -> str:
    result = {}
    for line in text.splitlines():
        if "RESULT=" in line:
            result = json.loads(line.split("RESULT=", 1)[1])
    if result.get("reason") == "exists":
        return "No report to write: one already stands for this run (force writes another). Estimated cost USD 0."
    if result.get("reason") != "dry_run":
        return f"The cost could not be estimated ({result.get('error') or result.get('reason') or 'no result'})."
    usd = result.get("estimated_usd")
    cost = f"about USD {usd:.2f}" if usd else "unknown (the model has no price)"
    return (f"Estimated cost of this {result.get('kind')} report: {cost}, for a prompt of about "
            f"{int(result.get('prompt_tokens') or 0):,} tokens. Counted apart from the monthly cycle.")


def main(argv: list[str]) -> int:
    said = sentence(Path(argv[0]).read_text(encoding="utf-8", errors="replace"))
    print(said)
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(said + "\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
