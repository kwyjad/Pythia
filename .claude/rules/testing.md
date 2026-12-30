---
paths:
  - "**/tests/**"
  - "tests/**"
  - "pytest.ini"
  - "conftest.py"
  - ".github/workflows/*-ci.yml"
  - ".github/workflows/ci-lint.yml"
  - ".github/workflows/resolver-ci-fast.yml"
  - ".github/test_quarantine.txt"
  - "scripts/ci/check_test_wiring.py"
---

# Tests and pull-request checks

Governs test files, the CI suites that run them, and reading a check. The stories behind these rules are in `docs/failure_modes/`.

- A pytest step cannot pass with no tests collected or a usage error: no `|| true`/`|| echo` after the call, a pipe only under `pipefail`, no forgiveness of exit 5, and `continue-on-error` only with a later step reading that step's outcome (`test_a_pytest_step_cannot_pass_with_no_tests_or_a_usage_error`, ci-lint).
- A test that runs in no workflow drifts red unseen. `scripts/ci/check_test_wiring.py` fails any PR (ci-lint) that leaves a test file in no workflow's pytest command, unless `.github/test_quarantine.txt` names it with a review date and a reason (an overdue entry warns, it does not fail: a check the calendar turns red fails every unrelated PR).
- Path-filtered PR checks do not always start on a push (four of six head commits on 2026-09-07), and no rule fitted. The reliable way to get CI onto a branch's current head is `workflow_dispatch`, not another push, and never an empty commit or a close-and-reopen. The check-runs API also RE-ASSOCIATES a branch's older runs to a new PR, so **read `head_sha` on every check before believing a tick.**
- A file the bundle emits is only guarded if BOTH its test file and the module it tests are named in a workflow's `paths:` — `scripts/dump_pythia_debug_bundle.py` was in none, so the bundle could be changed with nothing running its tests.
- A lint that guards directory A must run when directory A changes — check the path filters of the workflow that owns the test, not just where the test file sits.
- When adding a test under `resolver/tests/` that imports another package, wire it into that package's workflow in the same PR — `test_ci_shell_sanity.py` will fail the PR otherwise. Since 2026-10-08 every `pythia/tests/` file is named in forecaster-ci.
- CI runs explicit test-file lists, so a new test file runs in NO workflow until it is named in one — and `scripts/ci/check_test_wiring.py` (ci-lint, every PR) now fails the PR that forgets.

## See also

- Everything else about workflows: `ci-workflows.md`.
