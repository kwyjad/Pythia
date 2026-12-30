# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""CLAUDE.md stays short, and what it points at exists.

CLAUDE.md loads into every session. It grew to 1.36 million characters
because each session added to it, so its text was moved to files that load
only when needed: ``.claude/rules/`` (by path), ``docs/system/`` and
``docs/failure_modes/``. This test holds the sizes, and the paths.

Stdlib and pytest only; run by ci-lint on every pull request.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
ROOT_FILE = "CLAUDE.md"
RULES_DIR = ".claude/rules"

MAX_ROOT_LINES = 200
MAX_ROOT_CHARS = 20_000
#: Files that load on demand are cut off at 40,000 characters.
MAX_RULES_CHARS = 30_000

WHERE = (
    "Put the text where it loads only when needed: a rule in "
    ".claude/rules/<subsystem>.md (one or two sentences), its story in "
    "docs/failure_modes/ with a line in INDEX.md, how something works in "
    "docs/system/. CLAUDE.md holds only what is true of every session."
)

_FENCE = re.compile(r"^```.*?^```[^\n]*$", re.S | re.M)
_CODE = re.compile(r"`([^`\n]+)`")
_IMPORT = re.compile(r"(?<![\w@./])@(?=[\w~./-]*[/.])[\w~./-]+")
_FILE_NAME = re.compile(r"^[\w.-]+\.(?:md|py|ya?ml|json|toml|txt|sh|ini|cfg|ts|tsx|mjs)$")


def _tracked() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout.decode("utf-8")
    return [p for p in out.split("\0") if p and (ROOT / p).exists()]


def _expand(pattern: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    return [
        full
        for part in m.group(1).split(",")
        for full in _expand(pattern[: m.start()] + part + pattern[m.end():])
    ]


def _glob_regex(pattern: str) -> "re.Pattern[str]":
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z")


def matches(pattern: str, files: list[str]) -> list[str]:
    regexes = [_glob_regex(p) for p in _expand(pattern)]
    return [f for f in files if any(r.match(f) for r in regexes)]


def frontmatter_paths(text: str) -> list[str]:
    """The ``paths:`` list of a rules file; empty when it has none."""
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if not m:
        return []
    block = re.search(r"^paths:[ \t]*\n((?:[ \t]+-[^\n]*(?:\n|\Z))+)", m.group(1) + "\n", re.M)
    if not block:
        return []
    return [
        line.strip()[1:].strip().strip("\"'")
        for line in block.group(1).splitlines() if line.strip()
    ]


def root_problems(text: str) -> list[str]:
    problems = []
    lines = len(text.splitlines())
    if lines > MAX_ROOT_LINES:
        problems.append(f"{ROOT_FILE} is {lines} lines; the limit is {MAX_ROOT_LINES}. {WHERE}")
    if len(text) > MAX_ROOT_CHARS:
        problems.append(
            f"{ROOT_FILE} is {len(text):,} characters; the limit is {MAX_ROOT_CHARS:,}. {WHERE}")
    prose = _CODE.sub("", _FENCE.sub("", text))
    for m in _IMPORT.finditer(prose):
        problems.append(
            f"{ROOT_FILE} imports {m.group(0)}: an imported file loads at the start of every "
            f"session, so it saves nothing. Put the path in backticks.")
    return problems


def missing_paths(text: str, files: list[str]) -> list[str]:
    """Backticked names in CLAUDE.md that look like a repo path and are not one (globs aside)."""
    tops = {f.split("/", 1)[0] for f in files if "/" in f}
    missing = []
    for token in _CODE.findall(_FENCE.sub("", text)):
        if re.search(r"[\s<>(){}$=:*]", token):
            continue
        is_path = "/" in token and token.split("/", 1)[0] in tops
        if not is_path and not _FILE_NAME.match(token):
            continue
        if "/" not in token and any(f.rsplit("/", 1)[-1] == token for f in files):
            continue
        pattern = token + "**" if token.endswith("/") else token
        if not matches(pattern, files) and not (ROOT / token).is_dir():
            missing.append(token)
    return missing


def rules_problems(rel: str, text: str, files: list[str]) -> list[str]:
    problems = []
    if len(text) > MAX_RULES_CHARS:
        problems.append(
            f"{rel} is {len(text):,} characters; the limit is {MAX_RULES_CHARS:,}. Split it by "
            f"subsystem, or move a rule's history to docs/failure_modes/.")
    paths = frontmatter_paths(text)
    if not paths:
        problems.append(
            f"{rel} has no `paths:` list, so it would load in every session. Name the files it governs.")
    for p in paths:
        if not matches(p, files):
            problems.append(f"{rel}: the pattern {p!r} matches no tracked file.")
    return problems


def test_claude_md_is_short_and_imports_nothing():
    problems = root_problems((ROOT / ROOT_FILE).read_text(encoding="utf-8"))
    assert not problems, "\n".join(problems)


def test_claude_md_names_only_files_that_exist():
    missing = missing_paths((ROOT / ROOT_FILE).read_text(encoding="utf-8"), _tracked())
    assert not missing, f"{ROOT_FILE} names files that do not exist: {missing}"


def test_every_rules_file_is_small_and_loads_by_path():
    files = _tracked()
    rules = [f for f in files if f.startswith(RULES_DIR + "/") and f.endswith(".md")]
    assert rules, f"no rules files under {RULES_DIR}"
    problems = [
        p for rel in rules
        for p in rules_problems(rel, (ROOT / rel).read_text(encoding="utf-8"), files)
    ]
    assert not problems, "\n".join(problems)


# The checks catch what they are for.

def test_a_long_root_file_is_refused_and_told_where_the_text_goes():
    for text in ("x\n" * (MAX_ROOT_LINES + 1), "x" * (MAX_ROOT_CHARS + 1)):
        (problem,) = root_problems(text)
        assert ".claude/rules/" in problem and "docs/failure_modes/" in problem


@pytest.mark.parametrize("text,bad", [
    ("See @docs/system/sibyl.md for more.", True),
    ("- @README.md", True),
    ("Write `@docs/x.md` in backticks.", False),
    ("Mail someone@example.org", False),
    ("```\n@docs/x.md\n```", False),
])
def test_an_import_is_refused(text, bad):
    assert bool(root_problems(text)) is bad


def test_a_missing_file_is_named():
    files = ["docs/a.md", "docs/sub/b.md", "x.py"]
    text = "`docs/a.md` `docs/gone.md` `docs/sub/` `docs/<x>.md` `docs/*.md` `gone.py` `b.md` `a/b`"
    assert missing_paths(text, files) == ["docs/gone.md", "gone.py"]


def test_a_rules_file_without_paths_or_with_a_dead_pattern_is_refused():
    files = ["sibyl/run.py"]
    good = '---\npaths:\n  - "sibyl/**"\n---\n\n# Sibyl\n'
    assert rules_problems("r.md", good, files) == []
    assert "no `paths:`" in rules_problems("r.md", "# Sibyl\n", files)[0]
    assert "matches no tracked file" in rules_problems(
        "r.md", good.replace("sibyl/**", "sybil/**"), files)[0]
    assert "limit" in rules_problems("r.md", good + "x" * MAX_RULES_CHARS, files)[0]


@pytest.mark.parametrize("pattern,path,hit", [
    ("sibyl/**", "sibyl/a/b.py", True),
    ("**/tests/**", "forecaster/tests/test_a.py", True),
    ("**/tests/**", "tests/test_a.py", True),
    ("forecaster/*.py", "forecaster/tests/a.py", False),
    ("web/{src,public}/**", "web/src/x.ts", True),
])
def test_globs(pattern, path, hit):
    assert bool(matches(pattern, [path])) is hit
