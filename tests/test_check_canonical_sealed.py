# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

from __future__ import annotations

from scripts.ci import check_canonical_sealed as ccs

REPO = "o/r"


def _api(artifacts, run_names, repo_id=7):
    def api(path):
        if path == f"repos/{REPO}":
            return {"id": repo_id}
        if "actions/artifacts?name=" in path:
            return {"artifacts": artifacts}
        run_id = path.split("/runs/")[1].split("/")[0]
        return {"artifacts": [{"name": n} for n in run_names.get(run_id, [])]}
    return api


def _art(run_id, created, branch="main", repo_id=7, expired=False):
    return {"name": "pythia-resolver-db", "created_at": created, "expired": expired,
            "workflow_run": {"id": run_id, "head_branch": branch, "head_repository_id": repo_id}}


def test_sealed_when_the_marker_sits_beside_the_newest_artifact():
    api = _api([_art(1, "2026-12-01"), _art(2, "2026-12-02")],
               {"2": ["pythia-resolver-db", "pythia-resolver-db-sealed"]})
    assert ccs.verdict(api, REPO)[0] == "sealed"


def test_plain_is_a_warning_and_never_fails(capsys, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    api = _api([_art(2, "2026-12-02")], {"2": ["pythia-resolver-db"]})
    assert ccs.main([], api=api) == 0
    assert "::warning title=Canonical DB not encrypted::" in capsys.readouterr().out


def test_a_fork_or_expired_artifact_is_never_the_newest():
    api = _api([_art(1, "2026-12-01"), _art(3, "2026-12-03", repo_id=99),
                _art(4, "2026-12-04", expired=True), _art(5, "2026-12-05", branch="x")],
               {"1": ["pythia-resolver-db", "pythia-resolver-db-sealed"]})
    assert ccs.verdict(api, REPO)[0] == "sealed"


def test_an_unreadable_api_is_unknown_not_a_failure(monkeypatch):
    def broken(path):
        raise RuntimeError("HTTP 502")
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    assert ccs.verdict(broken, REPO)[0] == "unknown"
    assert ccs.main([], api=broken) == 0
