# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

import pathlib
import re

WF_DIR = pathlib.Path(".github/workflows")
# The composite actions carry as much shell as a workflow (the canonical-DB
# discovery loop is ~165 lines of bash) and were outside every rule here.
ACTIONS_DIR = pathlib.Path(".github/actions")


def _workflow_texts():
    for path in WF_DIR.glob("*.y*ml"):
        yield path, path.read_text(encoding="utf-8", errors="replace")
    for path in sorted(ACTIONS_DIR.glob("*/action.y*ml")):
        yield path, path.read_text(encoding="utf-8", errors="replace")


def test_no_yaml_list_under_upload_artifact_path():
    offenders = []
    for path, text in _workflow_texts():
        if "uses: actions/upload-artifact@v4" in text:
            if re.search(r"with:\s*[\s\S]*?path:\s*\n\s*-\s", text):
                offenders.append(str(path))
    assert not offenders, (
        "upload-artifact path must be a newline scalar, not a YAML list: " + ", ".join(offenders)
    )


def test_bracket_test_spacing():
    offenders = []
    for path, text in _workflow_texts():
        # A POSIX character class ([[:space:]]) in sed is not a bash test.
        if re.search(r"\[\[(?!:)[^\s].*[^\s]\]\]", text):
            offenders.append(str(path))
    assert not offenders, "Missing spaces in '[[ ... ]]' tests: " + ", ".join(offenders)


def test_no_echo_escape_sequences():
    offenders = []
    for path, text in _workflow_texts():
        if re.search(r"echo\s+-e\b", text) or re.search(r'echo\s+".*\\n', text):
            offenders.append(str(path))
    assert not offenders, "Use printf for escapes instead of echo: " + ", ".join(offenders)


def test_no_and_and_or_as_if_else():
    """Reject the shell `A && B || C` if/else idiom (C also runs when B fails).

    Comment lines are skipped: a `#` line is never executed, so prose that
    happens to describe the idiom (or a GitHub-expression gotcha) is a false
    positive — one such comment in pythia_pipeline_stage.yml failed this test
    on main until the skip was added.
    """

    offenders = []
    for path, text in _workflow_texts():
        for line in text.splitlines():
            if line.lstrip().startswith("#"):
                continue
            if "&&" in line and "||" in line and "${{" not in line:
                offenders.append(f"{path}: {line.strip()}")
                break
    assert not offenders, "A && B || C found; replace with if/else: " + ", ".join(offenders)


# --------------------------------------------------------------------------
# Cross-package test wiring
#
# A test guards the directory it IMPORTS from, not the directory it lives in.
# resolver-ci-fast.yml runs all of resolver/tests/ but triggers only on
# resolver/**, so a resolver/tests file importing forecaster/, horizon_scanner/
# or pythia/ is re-run by NOTHING when the code it guards changes. That gap let
# test_idmc_history_conflict_pa.py sit red on main for days after #816.
#
# Wiring by hand is what failed; this makes it self-enforcing. Kept to stdlib
# only (no yaml) because ci-lint.yml installs just pytest and runs this file
# with --noconftest.
# --------------------------------------------------------------------------

REPO_PACKAGES = {"forecaster", "horizon_scanner", "pythia", "sibyl"}

_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+([a-zA-Z_][a-zA-Z0-9_]*)", re.MULTILINE)


def _foreign_packages(text):
    """Top-level repo packages other than `resolver` that this file imports."""
    return {m for m in _IMPORT_RE.findall(text) if m in REPO_PACKAGES}


def test_cross_package_resolver_tests_are_wired_into_a_workflow():
    workflows = list(_workflow_texts())
    offenders = []

    for test_path in sorted(pathlib.Path("resolver/tests").glob("test_*.py")):
        text = test_path.read_text(encoding="utf-8", errors="replace")
        packages = _foreign_packages(text)
        if not packages:
            continue

        rel = test_path.as_posix()
        # paths: entries are quoted list items; pytest arguments are bare. A
        # workflow only counts when it does BOTH — a trigger without an
        # invocation runs nothing, an invocation without a trigger never fires.
        triggered = {p.name for p, t in workflows if f'- "{rel}"' in t}
        invoked = {
            p.name
            for p, t in workflows
            if re.search(r"(?<![\"'])" + re.escape(rel) + r"(?![\"'])", t)
        }
        if not (triggered & invoked):
            offenders.append(
                f"{rel} imports {sorted(packages)} but no workflow both triggers on it "
                f"and runs it (triggered by: {sorted(triggered) or 'none'}; "
                f"invoked by: {sorted(invoked) or 'none'}). "
                "Add it to the paths: block AND the pytest call of the workflow that "
                "owns the code it guards — horizon_scanner -> horizon-scanner-ci.yml, "
                "forecaster/pythia -> forecaster-ci.yml."
            )

    assert not offenders, "Cross-package resolver/tests not wired into CI:\n" + "\n".join(
        offenders
    )


# The operational debug bundle used to be dumped in two places (the staged
# pipeline's fc_collect_finalize and the legacy synchronous HS workflow) and
# was consolidated in the Sibyl job in Sept 2026 so a cycle produces one set
# of artifacts in one place. A second invoker quietly re-splits it.
_DEBUG_BUNDLE_INVOKER = pathlib.Path(".github/workflows/run_sibyl.yml")


# An INVOCATION, not a mention: forecaster-ci names the script in its
# paths: filter, which is a trigger, not a call.
_DEBUG_BUNDLE_INVOCATION = re.compile(
    r"python3?\s+(-m\s+scripts\.dump_pythia_debug_bundle|scripts/dump_pythia_debug_bundle\.py)\b"
)


def test_debug_bundle_is_dumped_from_exactly_one_workflow():
    invokers = []
    for path, text in _workflow_texts():
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if _DEBUG_BUNDLE_INVOCATION.search(stripped):
                invokers.append(pathlib.Path(path))
                break
    assert invokers == [_DEBUG_BUNDLE_INVOKER], (
        "scripts.dump_pythia_debug_bundle must be invoked from exactly one workflow "
        f"({_DEBUG_BUNDLE_INVOKER}); found: {sorted(str(p) for p in invokers)}"
    )


def test_the_gdacs_ingest_step_bounds_its_own_enrichment_pass():
    """A polite pace outruns a step budget, and the step must say so.

    The per-event GDACS pace is one request every two seconds, which is
    slow enough to matter: a reset run's 3,272 events would take 109
    minutes against a 60-minute step, and a killed step throws away every
    exposure the run had already fetched. The connector path takes its
    ceiling from the environment, so the workflow that owns the step
    budget is the thing that must set it.
    """

    body = pathlib.Path(".github/workflows/resolver_update.yml").read_text(
        encoding="utf-8"
    )
    marker = '- name: "Phase 2: Ingest GDACS'
    assert marker in body, "the GDACS ingest step was renamed; update this check"
    step = body.split(marker, 1)[1].split("- name:", 1)[0]
    assert "GDACS_ENRICH_MAX_SECONDS" in step, (
        "the GDACS ingest step must bound its enrichment pass — without a "
        "ceiling the pass outruns the step and the run loses the work"
    )
    budgets = [int(m) for m in re.findall(r"'(\d+)'", step)]
    assert budgets, "GDACS_ENRICH_MAX_SECONDS must be given a value"
    assert max(budgets) <= 55 * 60, (
        f"the budget must sit inside the reset step's 60 minutes, got "
        f"{max(budgets)}s"
    )
    # The step is 20 minutes off reset and 60 on it, so the two budgets are
    # not interchangeable: the larger one on a normal run would outlive the
    # step it is supposed to fit inside.
    assert min(budgets) <= 18 * 60, (
        f"the non-reset budget must sit inside the 20-minute step, got "
        f"{min(budgets)}s"
    )


def test_the_backcast_share_override_reaches_the_run_step():
    """A one-dispatch lever nobody can pull is not a lever.

    The input exists so a named backlog can be cleared without raising the
    rulebook's standing share, which governs every night after. It reaches
    the machine only as the env var ``load_budget`` reads, so both halves
    are asserted here — in the file ci-lint runs on every PR, because
    resolver-ci-fast has no ``.github/workflows/**`` trigger and a
    workflow-only edit would otherwise run nothing.
    """

    text = (WF_DIR / "haz_backcast.yml").read_text()
    assert "backcast_extraction_share:" in text, (
        "haz_backcast.yml needs the dispatch input"
    )
    assert re.search(
        r"PYTHIA_HAZ_BACKCAST_EXTRACTION_SHARE:\s*\$\{\{\s*inputs\.backcast_extraction_share",
        text,
    ), "the input must reach the run step as the env var load_budget reads"


# --------------------------------------------------------------------------
# Public-repo hardening (security PR 4, Oct 2026)
#
# Once the repository is public, anyone can open a pull request from a fork,
# name a branch `main`, and run workflows that upload artifacts. Three rules
# keep that from reaching the canonical DB, the release or a secret, and they
# are checked here because ci-lint runs this file on every PR.
# --------------------------------------------------------------------------

_RUN_KEY = re.compile(r"^(?P<indent>\s*)(?:-\s+)?run:\s*(?P<rest>.*)$")


def _run_blocks(text):
    """Yield (first line number, body) for every `run:` value in a YAML file.

    Stdlib only, like the rest of this file: a block scalar (`|`, `>`) runs
    until the first non-blank line indented no deeper than the key.
    """

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = _RUN_KEY.match(lines[i])
        if not m or lines[i].lstrip().startswith("#"):
            i += 1
            continue
        key_indent = len(m.group("indent"))
        rest = m.group("rest").strip()
        start = i + 1
        if rest and rest[0] not in "|>":
            yield start, rest
            i += 1
            continue
        body = []
        i += 1
        while i < len(lines):
            line = lines[i]
            if line.strip() and len(line) - len(line.lstrip()) <= key_indent:
                break
            body.append(line)
            i += 1
        yield start, "\n".join(body)


# Values an attacker cannot choose. Everything else that reaches shell goes
# through env: so the shell sees a variable, never pasted text.
_SAFE_EXPR = re.compile(
    r"^(?:github\.(?:run_id|run_number|run_attempt|repository|repository_owner|sha|"
    r"workspace|server_url|api_url|job|workflow|ref_name|action_path)|"
    r"runner\.[a-z_]+|env\.[A-Za-z_][A-Za-z0-9_]*|secrets\.[A-Za-z_][A-Za-z0-9_]*|"
    r"matrix\.[A-Za-z_][A-Za-z0-9_.]*)$"
)


def test_no_untrusted_expression_is_pasted_into_shell():
    offenders = []
    for path, text in _workflow_texts():
        for lineno, body in _run_blocks(text):
            for expr in re.findall(r"\$\{\{\s*(.*?)\s*\}\}", body):
                if not _SAFE_EXPR.match(expr):
                    offenders.append(f"{path}:{lineno}: ${{{{ {expr} }}}}")
    assert not offenders, (
        "Move these expressions into the step's env: and read them as \"${VAR}\" "
        "in the script; a value pasted into run: is shell source:\n" + "\n".join(offenders)
    )


def test_every_workflow_declares_its_permissions():
    missing = [
        str(path)
        for path, text in _workflow_texts()
        if path.parent == WF_DIR and not re.search(r"(?m)^permissions:", text)
    ]
    assert not missing, (
        "Every workflow needs a top-level permissions: block (contents: read at "
        "least), or it inherits the repository default token: " + ", ".join(missing)
    )


def test_workflow_run_consumers_refuse_runs_from_forks():
    offenders = []
    for path, text in _workflow_texts():
        if path.parent != WF_DIR or not re.search(r"(?m)^\s{2}workflow_run:", text):
            continue
        trigger = text.split("workflow_run:", 1)[1].split("\n  workflow_dispatch", 1)[0]
        if not re.search(r"branches:\s*\[?\s*main", trigger):
            offenders.append(f"{path}: workflow_run trigger has no branches: [main]")
        if "github.event.workflow_run.head_repository.full_name == github.repository" not in text:
            offenders.append(f"{path}: no job checks the triggering run's head repository")
        if "github.event.workflow_run.event != 'pull_request'" not in text:
            offenders.append(f"{path}: no job refuses a triggering pull_request run")
    assert not offenders, "\n".join(offenders)


def test_third_party_actions_are_pinned_to_a_commit():
    # First-party actions too: a moving tag (@v4) is code that changes under
    # every workflow without a commit here. Local actions (./) and docker
    # images are the only exceptions.
    offenders = []
    for path, text in _workflow_texts():
        for ref in re.findall(r"(?m)^\s*(?:-\s+)?uses:\s*([^\s#]+)", text):
            if ref.startswith(("./", "docker://")):
                continue
            if not re.search(r"@[0-9a-f]{40}$", ref):
                offenders.append(f"{path}: {ref}")
    assert not offenders, "Pin every action to a full commit SHA: " + ", ".join(offenders)


def _checkout_steps(text):
    """Yield (line number, step text) for every actions/checkout step."""

    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)(?:-\s+)?uses:\s*actions/checkout@", line)
        if not m or line.lstrip().startswith("#"):
            continue
        key_indent = line.index("uses")
        start = i
        # Walk back to the step's first line ("- " at key_indent - 2).
        while start > 0 and not lines[start].startswith(" " * (key_indent - 2) + "- "):
            start -= 1
        end = i + 1
        while end < len(lines):
            nxt = lines[end]
            if nxt.strip() and not nxt.lstrip().startswith("#"):
                indent = len(nxt) - len(nxt.lstrip())
                if indent < key_indent:
                    break
            end += 1
        yield i + 1, "\n".join(lines[start:end])


def test_every_checkout_leaves_no_credential_on_disk():
    # Every step after a checkout runs with the repository on disk; a token
    # left in .git/config is readable by every package those steps install.
    # A job that needs to push passes the token to git for one command.
    offenders = []
    for path, text in _workflow_texts():
        for lineno, step in _checkout_steps(text):
            if not re.search(r"(?m)^\s*persist-credentials:\s*false\s*$", step):
                offenders.append(f"{path}:{lineno}")
    assert not offenders, (
        "Set `persist-credentials: false` on every actions/checkout step: "
        + ", ".join(offenders)
    )


def test_run_discovery_never_accepts_a_pull_request_run():
    """Every place that picks a run for its artifact filters on event.

    A fork can name its branch `main`, so `--branch main` alone selects its
    runs. GitHub records those runs as event pull_request, which no producer
    of a trusted artifact ever is.
    """

    sources = [
        pathlib.Path(".github/actions/download-canonical-db/action.yml"),
        WF_DIR / "run_horizon_scanner.yml",
        WF_DIR / "publish_latest_data.yml",
        pathlib.Path("scripts/ci/poll_llm_batches.py"),
        pathlib.Path("scripts/ci/check_pipeline_active.py"),
    ]
    offenders = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r'(?m)^\s*gh run list[^\n]*|"run", "list"[^\n]*', text):
            window = text[m.start(): m.start() + 600]
            if "event" not in window:
                offenders.append(f"{path}: {m.group(0)[:80]}")
    assert not offenders, (
        "A `gh run list` that selects artifacts must also filter on event "
        "(TRUSTED_EVENTS): " + ", ".join(offenders)
    )


#: Every workflow in the post-ingest chain writes its own diagnostics
#: (scripts/ci/chain_diagnostics.py) and Publish gathers them into one zip.
#: On 11 October 2026 the chain was refused at upload and no artifact said so.
_CHAIN_DIAGNOSTIC_WRITERS = {
    "compute_resolutions.yml": "compute_resolutions",
    "compute_scores.yml": "compute_scores",
    "compute_calibration_pythia.yml": "compute_calibration",
    "ingest-structured-data.yml": "ingest_structured_data",
    "refresh-crisiswatch.yml": "refresh_crisiswatch",
    "publish_latest_data.yml": "publish_latest_data",
}


def test_every_chain_workflow_uploads_its_chain_diagnostics():
    for name, slug in _CHAIN_DIAGNOSTIC_WRITERS.items():
        text = (WF_DIR / name).read_text(encoding="utf-8")
        assert f"chain_diagnostics write --workflow {slug}" in text, name
        if slug != "publish_latest_data":
            marker = f"name: chain-diagnostics-{slug}-${{{{ github.run_id }}}}"
            assert marker in text, f"{name} must upload {marker}"
            block = text[text.index(marker) - 400:text.index(marker) + 200]
            assert "continue-on-error: true" in block and "retention-days: 14" in block, name
        # The writer runs whatever happened above it, and never fails the job.
        i = text.index("- name: Write chain diagnostics" if slug != "publish_latest_data"
                       else "- name: Write this run's chain diagnostics")
        head = text[i:i + 200]
        assert "if: always()" in head and "continue-on-error: true" in head, name


def test_publish_gathers_the_cycle_after_the_release_upload():
    text = (WF_DIR / "publish_latest_data.yml").read_text(encoding="utf-8")
    upload = text.index("Upload resolver.duckdb + manifest.json to release")
    gather = text.index("python -m scripts.ci.build_cycle_diagnostics")
    assert upload < gather
    assert "name: pythia-cycle-diagnostics" in text
    block = text[gather - 600:]
    assert block.count("continue-on-error: true") >= 2


def test_no_workflow_installs_an_unbounded_duckdb():
    """Every ``pip install ... duckdb`` names an upper bound (or a constraints file).

    DuckDB 2.0.0 reached PyPI on 2026-10-21. The publish workflow ran a bare
    ``pip install duckdb``, built the release copy as a fresh file in 2.0's
    storage format (version 999), and the API's DuckDB 1.x answered 500 on
    every route for five days. An unbounded install is how the next major
    version arrives on one runner and nowhere else.
    """
    bare = re.compile(r'pip3? install[^\n#]*?(?<![\w."-])duckdb(?![\w<>=~!."-])')
    bad = []
    for path, text in _workflow_texts():
        for n, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#") or "constraints" in line:
                continue
            if bare.search(line):
                bad.append(f"{path}:{n}: {line.strip()}")
    assert not bad, "unbounded duckdb install(s):\n" + "\n".join(bad)


# --------------------------------------------------------------------------
# The Drive archive (Nov 2026): a permanent copy of every chain in Drive.
# --------------------------------------------------------------------------


def _step(text, name):
    """The text of one step, from its `- name:` line to the next one."""
    i = text.index(f"- name: {name}")
    j = text.find("\n      - name:", i + 1)
    return text[i:] if j == -1 else text[i:j]


def test_publish_dispatches_the_drive_archive_and_cannot_fail_for_it():
    text = (WF_DIR / "publish_latest_data.yml").read_text(encoding="utf-8")
    step = _step(text, "Dispatch the Drive archive")
    assert "if: always()" in step and "continue-on-error: true" in step
    assert "gh workflow run archive_to_drive.yml" in step
    # The last step of the job: nothing after it can be skipped for it.
    assert text.rstrip().endswith(step.rstrip())
    assert "actions: write" in text, "dispatching a workflow needs actions: write"
    # Never by workflow_run: GitHub sends none for a bot-dispatched chain.
    archive = (WF_DIR / "archive_to_drive.yml").read_text(encoding="utf-8")
    assert not re.search(r"(?m)^\s{2}workflow_run:", archive)


def test_the_rclone_config_lives_in_one_step_and_is_always_removed():
    text = (WF_DIR / "archive_to_drive.yml").read_text(encoding="utf-8")
    # The secret is named only in the steps that write the config, at step scope.
    for m in re.finditer(r"secrets\.RCLONE_CONF_B64", text):
        head = text[:m.start()]
        step_name = head[head.rfind("- name:"):].splitlines()[0]
        assert step_name == "- name: Write rclone config", (
            "RCLONE_CONF_B64 may appear only in a 'Write rclone config' step's env")
    jobs = re.split(r"(?m)^  [a-z_]+:\n", text.split("\njobs:\n", 1)[1])[1:]
    assert jobs
    for job in jobs:
        if "Write rclone config" not in job:
            continue
        removal = _step(job, "Remove rclone config")
        assert "if: always()" in removal and 'rm -rf "${RUNNER_TEMP}/rclone"' in removal
        assert job.index("- name: Write rclone config") < job.index("- name: Remove rclone config")
    # Never at workflow or job scope.
    top = text.split("\njobs:\n", 1)[0]
    assert "secrets.RCLONE_CONF_B64" not in top


def test_the_archive_keeps_its_report_for_the_watchdog():
    text = (WF_DIR / "archive_to_drive.yml").read_text(encoding="utf-8")
    assert "chain_diagnostics write --workflow archive_to_drive" in text
    step = _step(text, "Upload chain diagnostics")
    assert "chain-diagnostics-archive_to_drive-${{ github.run_id }}" in step
    assert "retention-days: 90" in step, "the watchdog reads these back over 90 days"
    watchdog = (WF_DIR / "cron_watchdog.yml").read_text(encoding="utf-8")
    assert "scripts.ci.check_drive_archive" in watchdog


def test_the_analysis_reports_sync_reads_drive_with_its_own_remote():
    """The reports sync names its rclone secret in one step, removes the config
    always, never reads Drive through the archive's remote, and is green with
    the secret missing (a summary says so)."""
    text = (WF_DIR / "sync_analysis_reports.yml").read_text(encoding="utf-8")
    assert "RCLONE_CONF_B64" not in text.replace("RCLONE_REPORTS_CONF_B64", "")
    for m in re.finditer(r"secrets\.RCLONE_REPORTS_CONF_B64", text):
        head = text[:m.start()]
        assert head[head.rfind("- name:"):].splitlines()[0] == "- name: Write rclone config"
    removal = _step(text, "Remove rclone config")
    assert "if: always()" in removal and 'rm -rf "${RUNNER_TEMP}/rclone"' in removal
    write = _step(text, "Write rclone config")
    assert "configured=false" in write and "GITHUB_STEP_SUMMARY" in write and "exit 0" in write
    # The index goes up after the assets it names.
    upload = _step(text, "Upload changed assets, then the index")
    assert upload.index("--clobber\n            echo") < upload.index("reports_out/index.json")
    assert "gh release delete" not in text and "delete-asset" not in text
    assert "pythia-data-latest" not in text


def _steps(text):
    """Yield (first line number, step text) for every `- ` step in a jobs list.

    Stdlib only: a step starts at a line `<indent>- name:` or `<indent>- uses:`
    / `<indent>- run:` and runs to the next such line at the same indent, or to
    the first line indented less.
    """

    lines = text.splitlines()
    starts = []
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)- (name|uses|run|id|if|shell|env):", line)
        if m:
            starts.append((i, len(m.group(1))))
    for k, (i, indent) in enumerate(starts):
        body = [lines[i]]
        j = i + 1
        while j < len(lines):
            line = lines[j]
            if line.strip():
                ind = len(line) - len(line.lstrip())
                if ind < indent or (ind == indent and line.lstrip().startswith("- ")):
                    break
            body.append(line)
            j += 1
        yield i + 1, "\n".join(body)


_PYTEST_CALL = re.compile(r"(?<![\w/-])(?:python3? -m )?pytest(?:\s|$)")
_SWALLOW = re.compile(r"\|\|\s*(?:true|:|exit\s+0|echo\b)")


def test_a_pytest_step_cannot_pass_with_no_tests_or_a_usage_error():
    """Every step that runs pytest fails on exit 4 (usage error) and exit 5 (no
    tests collected).

    GitHub runs `run:` under `bash -e`, so a bare pytest call already does. What
    breaks it: a `|| true` (or `|| echo`) after the call, a pipe without
    `pipefail`, a check that forgives exit 5, or `continue-on-error` on the step
    with nothing later in the job reading the step's outcome. A misspelt test
    path is a usage error, and a step that forgives it runs nothing and goes green.
    """

    problems = []
    for path, text in _workflow_texts():
        for lineno, step in _steps(text):
            runs = [body for _s, body in _run_blocks(step)]
            if not runs:
                continue
            body = "\n".join(runs)
            calls = [ln for ln in body.splitlines()
                     if _PYTEST_CALL.search(ln) and not ln.lstrip().startswith("#")
                     and "pip install" not in ln and "pytest-of-" not in ln]
            if not calls:
                continue
            for ln in calls:
                if _SWALLOW.search(ln):
                    problems.append(f"{path}:{lineno}: pytest failure swallowed: {ln.strip()}")
                if "|" in ln.replace("||", "") and "pipefail" not in body:
                    problems.append(f"{path}:{lineno}: pytest piped without pipefail: {ln.strip()}")
            if re.search(r"(?:-eq|==)\s*['\"]?5\b", body):
                problems.append(f"{path}:{lineno}: exit 5 (no tests collected) is forgiven")
            if re.search(r"^\s*continue-on-error:\s*true", step, re.M):
                m = re.search(r"^\s*id:\s*([\w-]+)", step, re.M)
                ok = bool(m) and re.search(
                    rf"steps\.{re.escape(m.group(1))}\.(?:outcome|conclusion)", text)
                if not ok:
                    problems.append(
                        f"{path}:{lineno}: continue-on-error on a pytest step and no later step "
                        "reads its outcome")
    assert not problems, "\n".join(problems)


# --- The canonical DB is sealed before upload (Dec 2026) -------------------
#
# Any signed-in GitHub user can download an artifact of a public repository.
# Every canonical DB upload goes through .github/actions/upload-canonical-db,
# which seals it with CANONICAL_DB_KEY (scripts/ci/canonical_crypto.sh), and
# every download hands the key to whatever opens the file.

_UPLOAD_ACTION = ".github/actions/upload-canonical-db"
_CANONICAL_NAMES = ("pythia-resolver-db", "pythia-resolver-db-staged", "pythia-resolver-db-reset")


def _artifact_name(step):
    m = re.search(r"^\s*(?:name|artifact-name):\s*['\"]?([\w.-]+)", step.split("with:", 1)[-1], re.M)
    return m.group(1) if m else ""


def test_no_canonical_db_is_uploaded_except_through_the_sealing_action():
    bad = []
    for path, text in _workflow_texts():
        if _UPLOAD_ACTION in str(path):
            continue
        for line_no, step in _steps(text):
            if "actions/upload-artifact" not in step:
                continue
            name = _artifact_name(step)
            if name in _CANONICAL_NAMES or "resolver.duckdb" in step:
                bad.append(f"{path}:{line_no} uploads {name or 'resolver.duckdb'} unsealed")
    assert not bad, (
        "A canonical DB is uploaded without the sealing action; use "
        f"./{_UPLOAD_ACTION} (seals with CANONICAL_DB_KEY):\n" + "\n".join(bad)
    )


def test_every_canonical_upload_is_guarded_first():
    bad = []
    for path, text in _workflow_texts():
        steps = list(_steps(text))
        for k, (line_no, step) in enumerate(steps):
            if _UPLOAD_ACTION not in step or _artifact_name(step) != "pythia-resolver-db":
                continue
            prev = steps[k - 1][1] if k else ""
            if "guard-canonical-upload" not in prev:
                bad.append(f"{path}:{line_no}")
    assert not bad, (
        "A canonical upload is not immediately preceded by "
        "guard-canonical-upload:\n" + "\n".join(bad)
    )


def test_every_canonical_download_is_handed_the_key():
    bad = []
    for path, text in _workflow_texts():
        for line_no, step in _steps(text):
            if "download-canonical-db" in step and "uses:" in step:
                if "canonical-db-key: ${{ secrets.CANONICAL_DB_KEY }}" not in step:
                    bad.append(f"{path}:{line_no}")
    assert not bad, (
        "A canonical DB download cannot open a sealed artifact without "
        "`canonical-db-key: ${{ secrets.CANONICAL_DB_KEY }}`:\n" + "\n".join(bad)
    )


def test_the_canonical_key_never_reaches_a_command_line():
    allowed = re.compile(
        r"^\s*(#.*|CANONICAL_DB_KEY:\s*\$\{\{\s*(secrets\.CANONICAL_DB_KEY|inputs\.canonical-db-key)\s*\}\}"
        r"|canonical-db-key:\s*\$\{\{\s*secrets\.CANONICAL_DB_KEY\s*\}\})\s*$"
    )
    bad = []
    for path, text in _workflow_texts():
        for n, line in enumerate(text.splitlines(), 1):
            if re.search(r"--passphrase(?![-\w])|--passphrase-file", line):
                bad.append(f"{path}:{n}: {line.strip()}")
            if "CANONICAL_DB_KEY" in line and "${{" in line and not allowed.match(line):
                bad.append(f"{path}:{n}: {line.strip()}")
    script = pathlib.Path("scripts/ci/canonical_crypto.sh").read_text()
    for n, line in enumerate(script.splitlines(), 1):
        if re.search(r"--passphrase(?![-\w])|--passphrase-file|echo .*\$\{?CANONICAL_DB_KEY", line):
            bad.append(f"canonical_crypto.sh:{n}: {line.strip()}")
    assert not bad, (
        "The canonical DB key is passed to a tool only through a file "
        "descriptor (--passphrase-fd) from the step env:\n" + "\n".join(bad)
    )
