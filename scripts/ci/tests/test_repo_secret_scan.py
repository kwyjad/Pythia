# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""No tracked file carries a credential.

The repository is public, so a key committed by accident is published the
moment it is pushed. This walks every tracked file and applies the one list
of credential shapes (``pythia/secret_scrub.py``), the same list the release
builder and the error writers use, so the three cannot drift apart.

Runs under ci-lint with only pytest installed: the scrub module is loaded by
file path, and nothing here imports the pipeline.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[3]
MAX_BYTES = 2_000_000

# Fixtures that carry a credential SHAPE on purpose, each with its reason.
# A path here is exempt from the scan; keep the list short and reasoned.
ALLOWED: dict[str, str] = {
    "docs/failure_modes/api_and_dashboard_archive.md": "quotes the retired token-in-URL pattern by its variable name, no value",
    "resolver/ingestion/idmc/client.py": "a ?client_id={...} format string; the value is read from the environment",
    "forecaster/tests/test_debug_bundle_operational.py": "fake keys the bundle redaction test must remove",
    "forecaster/tests/test_gemini_key_header.py": "fake Gemini key proving it never reaches a URL",
    "horizon_scanner/tests/test_secret_scrub_hs.py": "fake key for the HS scrub test",
    "pythia/tests/test_secret_scrub.py": "one fake key per shape, the scrub's own test",
    "resolver/tests/test_diagnostics_recording.py": "fake query keys the HTTP recorder must redact",
    "resolver/tests/test_hazard_resolution_rulebook.py": "fake keys the rulebook validator must refuse",
    "scripts/ci/tests/test_build_release_db.py": "fake keys the release scrub must remove",
    "scripts/ci/tests/test_drive_archive.py": "fake key the archive credential scan must find",
}


def _scrub_module():
    path = ROOT / "pythia" / "secret_scrub.py"
    spec = importlib.util.spec_from_file_location("_secret_scrub_for_scan", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _tracked_files():
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    ).stdout
    for raw in out.split(b"\0"):
        if raw:
            yield raw.decode("utf-8", errors="replace")


def _text_of(path: pathlib.Path):
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None  # binary
    return data.decode("utf-8", errors="replace")


def scan(files=None):
    scrub = _scrub_module()
    pattern = re.compile(scrub.COMBINED_PATTERN)
    hits = []
    for rel in files if files is not None else _tracked_files():
        if rel in ALLOWED:
            continue
        text = _text_of(ROOT / rel)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            m = pattern.search(line)
            if m:
                # Name the place and the shape, never the value.
                hits.append(f"{rel}:{lineno}: matches a credential shape ({len(m.group(0))} chars)")
    return hits


def test_no_tracked_file_carries_a_credential():
    hits = scan()
    assert not hits, (
        "A tracked file matches a credential shape from pythia/secret_scrub.py. "
        "If it is a real key, rotate it now and remove it; if it is a test "
        "fixture, add the path to ALLOWED with a one-line reason:\n" + "\n".join(hits)
    )


def test_every_allowed_path_is_tracked_and_reasoned():
    tracked = set(_tracked_files())
    for path, reason in ALLOWED.items():
        assert path in tracked, f"{path} is allowed but no longer tracked; drop it"
        assert reason.strip(), f"{path} needs a reason"


def test_the_scan_finds_a_planted_key(tmp_path, monkeypatch):
    planted = ROOT / "scripts" / "ci" / "tests" / "_planted_key_for_scan.txt"
    fake = "sk-" + "A" * 30
    planted.write_text(f"OPENAI_API_KEY={fake}\n", encoding="utf-8")
    try:
        hits = scan([str(planted.relative_to(ROOT))])
    finally:
        planted.unlink()
    assert hits and fake not in hits[0]
