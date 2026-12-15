# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""A scored experiment changes only with a results note (prompt 10b Part E)."""

from scripts.ci.check_results_note import SKIP_LABEL, decide


def test_an_experiment_change_without_a_note_fails():
    msg = decide(["pythia/tools/escalation_signals.py", "README.md"])
    assert msg and "escalation_signals.py" in msg and SKIP_LABEL in msg


def test_a_note_or_the_skip_label_lets_it_through():
    assert decide(["docs/experiments_register.yml", "docs/escalation_signals.md"]) is None
    assert decide(["forecaster/lane_selection.py", "docs/conflict_batch5_results.md"]) is None
    assert decide(["pythia/tools/hindcast.py"], labels=[SKIP_LABEL]) is None


def test_other_changes_need_nothing():
    assert decide(["forecaster/cli.py", "web/src/app/page.tsx"]) is None
    assert decide([]) is None
