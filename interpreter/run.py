# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Interpreter runner: pack -> Opus 5.5 -> validated JSON -> markdown -> DB.

Usage:
    python -m interpreter.run \
        --db "$PYTHIA_DB_URL" \
        --kind combined \
        --pack ai_bundle/current_run_analysis__2026-08.zip \
        [--run-id fc_...] [--hs-run-id hs_...] [--scored-run-id 2026-08] \
        [--template-version v1] [--force] [--dry-run] [--out-dir ./out]

Kinds:
- ``scored``   — --pack is the scored bundle; writes the performance-side
  interpretation the combined report later folds in.
- ``current``  — --pack is the current-run bundle; Part A only.
- ``combined`` — --pack is the current-run bundle; Part B comes from the most
  recent stored ``scored`` interpretation (explicit "no scored run available
  yet" when none exists).

``--force`` produces a NEW version row for the same run instead of skipping.
``main()`` returns 0 in every outcome — a report bug must never fail the
pipeline; failures are stored with status ``failed_generation`` /
``failed_validation`` so they stay inspectable.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

from interpreter import config, packs, prompts, render, rescoring, sentence_fix, store, validate

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model call (module-level seam so tests monkeypatch interpreter.run._call_model)
# ---------------------------------------------------------------------------


def _resolve_model_ref(model_override: str | None = None) -> str:
    override = model_override or config.model_id_override()
    if override:
        return override if ":" in override else f"anthropic:{override}"
    from pythia.llm_profiles import get_role_model

    ref = get_role_model(config.ROLE)
    if not ref:
        raise RuntimeError(
            f"role {config.ROLE!r} does not resolve to a model; add it to "
            "pythia/config.yaml's roles block and pythia/llm_profiles._ROLE_FALLBACKS"
        )
    return ref


def _call_model(prompt: str, model_ref: str) -> tuple[str, dict, str]:
    """One synchronous interpreter call. Never raises.

    Goes through forecaster.providers.call_chat_ms — the repo's single
    provider path — with log_call=False (a rich llm_calls row is written by
    _log_llm_call instead; the generic row would double-count the spend).
    Thinking depth is requested via ModelSpec.thinking -> output_config.effort
    (emitted only for effort-capable models); temperature is never set at
    this call site (the opus-5-5 prefix guard would drop it anyway).
    """
    import asyncio

    from forecaster.providers import ModelSpec, call_chat_ms
    from pythia.llm_profiles import split_model_ref

    provider, model_id = split_model_ref(model_ref, default_provider="anthropic")
    spec = ModelSpec(
        name=model_id,
        provider=provider,
        model_id=model_id,
        purpose="interpreter",
        thinking=config.thinking_level(),
    )
    try:
        return asyncio.run(
            call_chat_ms(
                spec,
                prompt,
                prompt_key="interpreter.report",
                component="Interpreter",
                log_call=False,
                timeout_sec=config.call_timeout_sec(),
                # Thinking shares this budget — the SPD-class ceiling, not
                # the 16k general one.
                max_output_tokens=config.max_output_tokens(),
            )
        )
    except Exception as exc:  # noqa: BLE001 - network/runtime failures
        LOGGER.warning("[interpreter] model call failed: %s", exc)
        return "", {}, str(exc)


def _log_llm_call(
    *,
    model_ref: str,
    prompt: str,
    response: str,
    usage: dict[str, Any],
    error: str,
    run_id: str | None,
    hs_run_id: str | None,
    kind: str,
) -> None:
    """One rich llm_calls row per REAL interpreter call (phase='interpreter').

    Same contract as the PA machine's extraction logging: log_call=False at
    call_chat_ms, the rich row written here, telemetry failures never break
    the run. phase='interpreter' maps to the 'interpreter' bucket in
    resolver/query/costs.py::phase_group and the frontend PHASE_* maps.
    """
    try:
        import asyncio

        from forecaster.llm_logging import log_forecaster_llm_call
        from pythia.llm_profiles import split_model_ref

        provider, model_id = split_model_ref(model_ref, default_provider="anthropic")
        asyncio.run(
            log_forecaster_llm_call(
                run_id=run_id or "",
                question_id="",
                prompt_text=prompt,
                model_name=model_id,
                provider=provider,
                model_id=model_id,
                phase="interpreter",
                call_type=f"interpreter_{kind}",
                hs_run_id=hs_run_id,
                response_text=response,
                usage=usage or {},
                error_text=(error or None),
            )
        )
    except Exception as exc:  # noqa: BLE001 - telemetry must never break a run
        LOGGER.warning("[interpreter] llm_calls telemetry row not written: %s", exc)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_model_json(text: str) -> dict[str, Any] | None:
    """Tolerant JSON extraction: strip code fences, then try the whole
    string, then the first balanced top-level object."""
    if not text:
        return None
    cleaned = _FENCE.sub("", text).strip()
    for candidate in (cleaned,):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:  # noqa: BLE001
            pass
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(cleaned[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:  # noqa: BLE001
                    return None
    return None


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _open_db(db: str):
    from resolver.db import duckdb_io

    con = duckdb_io.get_db(db or duckdb_io.DEFAULT_DB_URL)
    try:
        from pythia.tools._db_utils import apply_compute_memory_guard

        apply_compute_memory_guard(con)
    except Exception:  # pragma: no cover - sparse envs degrade
        pass
    return duckdb_io, con


def _error_count(report) -> list[str]:
    """Every complaint in a validation report, flattened.

    Includes the proper-noun violations even though that check never fails:
    otherwise a correction pass that removed an invented storm name and
    changed nothing else would score as no improvement and be thrown away.
    """
    out = [
        err for check in report.checks.values() if not check.passed
        for err in (check.errors or [])
    ]
    nouns = report.checks.get("proper_nouns")
    if nouns is not None:
        out.extend(nouns.detail.get("violations") or [])
    return out


def _repair_entry_identity(
    content: dict[str, Any], identity: dict[str, dict[str, str]]
) -> int:
    """Overwrite each attention entry's iso3/hazard_code/metric from the pack.

    Returns the number of fields corrected, logged so a persistently sloppy
    model is visible rather than silently patched.
    """
    if not isinstance(content, dict) or not identity:
        return 0
    fixed = 0
    for entry in content.get("attention") or []:
        if not isinstance(entry, dict):
            continue
        for qid in entry.get("question_ids") or []:
            truth = identity.get(str(qid))
            if not truth:
                continue
            for name, value in truth.items():
                if str(entry.get(name) or "") != value:
                    LOGGER.info(
                        "[interpreter] %s: %s %r corrected to %r from the pack",
                        qid, name, entry.get(name), value,
                    )
                    entry[name] = value
                    fixed += 1
            break
    return fixed


def _repair_decision_points(
    content: dict[str, Any], derived: dict[str, dict[str, Any]]
) -> int:
    """Overwrite each entry's decision deadline with the derived one.

    The deadline is arithmetic: the month with most expected impact, less the
    hazard's configured lead time. A model asked for it will write a
    plausible month that no part of the system believes, and the reader has
    no way to check. So the model writes the ACTION and this writes the date.

    Where the pack has no peak horizon for a row there is nothing to derive,
    and the model's own value stands rather than being blanked.
    """
    if not isinstance(content, dict) or not derived:
        return 0
    fixed = 0
    for entry in content.get("attention") or []:
        if not isinstance(entry, dict):
            continue
        point = entry.get("decision_point")
        if not isinstance(point, dict):
            continue
        for qid in entry.get("question_ids") or []:
            block = derived.get(str(qid))
            if not block:
                continue
            for name in ("deadline_month", "basis"):
                want = block.get(name)
                if want and str(point.get(name) or "") != str(want):
                    LOGGER.info(
                        "[interpreter] %s: decision %s %r replaced by the "
                        "derived %r", qid, name, point.get(name), want,
                    )
                    point[name] = want
                    fixed += 1
            break
    return fixed


def _estimate_usd(con, kind: str, model_ref: str, prompt_tokens: int) -> float | None:
    """What this report should cost before it is asked for: the prompt at
    today's price, and as many tokens written as the last report of its kind.
    None when the model has no price."""
    try:
        from forecaster.providers import estimate_cost_usd

        row = con.execute(
            "SELECT output_tokens FROM interpretations WHERE kind = ? AND output_tokens > 0 "
            "ORDER BY created_at DESC LIMIT 1", [kind]).fetchone()
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": int(row[0]) if row else 15_000}
        return round(float(estimate_cost_usd(model_ref.split(":", 1)[-1], usage)), 2) or None
    except Exception as exc:  # noqa: BLE001 - an estimate never stops a report
        LOGGER.warning("[interpreter] no cost estimate: %s", type(exc).__name__)
        return None


def _scored_run_probe(con) -> dict[str, Any]:
    """Is there anything to score yet, and which run carries it?

    Part B used to resolve its run from the CLI argument and then fall back
    to the most recent stored ``scored`` interpretation, of which there has
    never been one. So the section could only ever report emptiness, and it
    would have gone on doing so on the day the first outcomes landed. This
    asks the tables that would actually carry them.
    """
    out = {"has_scored_run": False, "scored_run_id": None,
           "n_resolutions": 0, "n_scores": 0}
    for table, key in (("resolutions", "n_resolutions"), ("scores", "n_scores")):
        try:
            row = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            out[key] = int(row[0] or 0) if row else 0
        except Exception:  # noqa: BLE001 - a missing table means none of them
            out[key] = 0
    if out["n_scores"] and out["n_resolutions"]:
        out["has_scored_run"] = True
        try:
            row = con.execute(
                "SELECT MAX(run_id) FROM scores WHERE run_id IS NOT NULL "
                "AND run_id <> ''"
            ).fetchone()
            out["scored_run_id"] = str(row[0]) if row and row[0] else None
        except Exception:  # noqa: BLE001
            pass
    return out


def _maybe_inherit_test_mode(con, hs_run_id: str | None) -> None:
    """Derive test mode from the interpreted run (the Sibyl pattern).

    The workflow step that invokes this runner cannot carry the upstream
    ``test_mode`` input, so a test-mode cycle would otherwise store its
    interpretation (and its llm_calls telemetry) stamped as production data.
    An explicit PYTHIA_TEST_MODE always wins; the derivation only ever turns
    the flag ON, never off.
    """
    import os

    if os.getenv("PYTHIA_TEST_MODE") or not hs_run_id:
        return
    try:
        row = con.execute(
            "SELECT COALESCE(is_test, FALSE) FROM hs_runs WHERE hs_run_id = ?",
            [hs_run_id],
        ).fetchone()
    except Exception as exc:  # noqa: BLE001 - probe only, never fatal
        LOGGER.warning("[interpreter] hs_runs is_test probe failed: %s", exc)
        return
    if row and bool(row[0]):
        os.environ["PYTHIA_TEST_MODE"] = "1"
        LOGGER.info(
            "[interpreter] hs_run %s is a test run — stamping outputs is_test",
            hs_run_id,
        )


def run_interpreter(
    *,
    db: str,
    kind: str,
    pack_path: str,
    run_id: str | None = None,
    hs_run_id: str | None = None,
    scored_run_id: str | None = None,
    template_version: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    out_dir: str | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Run one interpretation. Returns a small result dict (for tests/logs)."""
    template_version = template_version or config.template_version()
    result: dict[str, Any] = {"kind": kind, "status": "skipped"}

    if not config.enabled():
        LOGGER.info("[interpreter] PYTHIA_INTERPRETER_ENABLED=0 — skipping")
        result["reason"] = "disabled"
        return result

    pack = packs.load_pack(pack_path)
    if kind in ("current", "combined") and pack.kind != "current":
        raise ValueError(f"kind {kind} needs a current-run bundle, got {pack.kind}")
    if kind == "scored" and pack.kind != "scored":
        raise ValueError(f"kind scored needs a scored bundle, got {pack.kind}")

    run_id = run_id or (str(pack.manifest.get("run_id")) if pack.manifest.get("run_id") else None)
    hs_run_id = hs_run_id or (
        str(pack.manifest.get("hs_run_id")) if pack.manifest.get("hs_run_id") else None
    )
    if kind == "scored" and not scored_run_id:
        # The scored bundle has no single run id; its monthly label is the
        # stable key a re-run of the same scoring round shares.
        scored_run_id = str(
            pack.manifest.get("generated_at", "")
        )[:7] or None

    duckdb_io, con = _open_db(db)
    try:
        store.ensure_table(con)
        _maybe_inherit_test_mode(con, hs_run_id)

        if not force:
            existing = store.existing_ok_version(
                con, kind, run_id, scored_run_id,
                # A scored report stands only for the scores it was written
                # from; a changed score set earns a new version.
                outcome_hash=(pack.outcome_hash or None) if kind == "scored" else None,
            )
            if existing is not None:
                LOGGER.info(
                    "[interpreter] %s interpretation v%d already exists for this "
                    "run — skipping (use --force for a new version)",
                    kind, existing,
                )
                result.update({"reason": "exists", "version": existing})
                if kind == "scored" and not dry_run:
                    rescoring.record(con, {"write": False, "reason": "the scores are the ones already reported on"},
                                     scored_run_id=scored_run_id)
                return result
            if kind == "scored":
                # One scored report a cycle; a second only when enough
                # outcomes moved to matter.
                from pythia.test_mode import is_test_mode

                choice = rescoring.decide(con, pack.outcomes, is_test=is_test_mode())
                LOGGER.info("[interpreter] scored report %s: %s",
                            "to be written" if choice["write"] else "skipped", choice["reason"])
                if not dry_run:
                    rescoring.record(con, choice, scored_run_id=scored_run_id)
                if not choice["write"]:
                    result.update({"reason": choice["reason"], "version": choice["version"]})
                    return result

        elif kind == "scored" and not dry_run:
            rescoring.record(con, {"write": True, "reason": "asked for by hand"}, scored_run_id=scored_run_id)

        # --- Figures + Part B material ------------------------------------
        per_question = packs.question_figures(pack) if pack.kind == "current" else {}
        global_figures: dict[str, Any] = (
            packs.performance_figures(pack) if pack.kind == "scored" else {}
        )
        if pack.kind == "current":
            # Scan-scope counts the report opens with. Without these in the
            # global map the run_summary placeholders would resolve to
            # "[figure unavailable]" and the opening paragraph would read as
            # a hole where the scale of the run should be.
            global_figures.update(packs.run_summary_figures(pack))
        scored_section: str | None = None
        revision_note: str | None = None
        scored_qids: set[str] = set()
        scored_probe = _scored_run_probe(con) if kind == "combined" else {}
        if kind == "combined":
            latest = store.latest_scored(con)
            if scored_probe.get("has_scored_run") and not (
                latest and latest.get("content")
            ):
                # Outcomes exist and no scored interpretation has been made of
                # them. Loud, because this is the state the section is meant
                # to come alive in, and silence here is what kept Part B empty.
                LOGGER.warning(
                    "[interpreter] %d scored rows exist (run %s) but no stored "
                    "'scored' interpretation to fold in — run "
                    "`python -m interpreter.run --kind scored` against the "
                    "scored bundle",
                    scored_probe.get("n_scores"), scored_probe.get("scored_run_id"),
                )
            if latest and latest.get("content"):
                scored_section = json.dumps(latest["content"], indent=1, default=str)
                revision_note = rescoring.revision_note(con, latest)
                scored_qids = validate.scored_question_ids(latest["content"])
                scored_run_id = scored_run_id or latest.get("scored_run_id")
                # The stored map is {"global": {...}, "per_question": {...}} —
                # merge both so the scored interpretation's placeholders
                # resolve here without reloading the scored pack.
                figs = latest.get("figures") or {}
                if isinstance(figs.get("global"), dict):
                    global_figures.update(figs["global"])
                if isinstance(figs.get("per_question"), dict):
                    for qid, fmap in figs["per_question"].items():
                        if isinstance(fmap, dict):
                            per_question.setdefault(qid, fmap)

        # --- Prompts -------------------------------------------------------
        system_prompt = prompts.build_system_prompt(template_version)

        def _tokens(text: str) -> int:
            return config.estimate_tokens(text, kind)

        # The limit is on the whole prompt, so what the template and the
        # folded-in scored section take is not the pack's to spend.
        overhead = _tokens(system_prompt) + _tokens(prompts.build_user_prompt(
            kind=kind, pack_text="", version=template_version,
            scored_section=scored_section,
        ))
        pack_text, pack_stats = packs.assemble_input_text(
            pack,
            budget_tokens=max(1, config.max_pack_tokens() - overhead),
            estimate_tokens=_tokens,
        )
        user_prompt = prompts.build_user_prompt(
            kind=kind, pack_text=pack_text,
            version=template_version, scored_section=scored_section,
        )
        full_prompt = system_prompt + "\n\n---\n\n" + user_prompt
        p_hash = prompts.prompt_hash(system_prompt, user_prompt)

        provenance = {
            "kind": kind,
            "run_id": run_id,
            "hs_run_id": hs_run_id,
            "scored_run_id": scored_run_id,
            "template_version": template_version,
            "prompt_hash": p_hash,
            "pack_hash": pack.pack_hash,
        }

        if dry_run:
            LOGGER.info(
                "[interpreter] dry run: prompt ~%d tokens (pack %d, records "
                "kept %d, truncated %d)",
                _tokens(full_prompt),
                pack_stats["input_tokens_estimate"],
                len(pack_stats["records_kept"]),
                len(pack_stats["records_truncated"]),
            )
            if out_dir:
                out = Path(out_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / f"prompt_{kind}.txt").write_text(full_prompt, encoding="utf-8")
            result.update({"reason": "dry_run", "prompt_tokens": _tokens(full_prompt),
                           "estimated_usd": _estimate_usd(
                               con, kind, _resolve_model_ref(model_override), _tokens(full_prompt))})
            return result

        # --- Model call ----------------------------------------------------
        model_ref = _resolve_model_ref(model_override)
        response_text, usage, error = _call_model(full_prompt, model_ref)
        _log_llm_call(
            model_ref=model_ref, prompt=full_prompt, response=response_text,
            usage=usage, error=error, run_id=run_id, hs_run_id=hs_run_id,
            kind=kind,
        )
        model_id = model_ref.split(":", 1)[-1]

        cost_usd = None
        try:
            from forecaster.providers import estimate_cost_usd

            cost_usd = estimate_cost_usd(model_id, usage or {})
        except Exception:  # noqa: BLE001
            pass
        input_tokens = int((usage or {}).get("prompt_tokens") or 0) or None
        output_tokens = int((usage or {}).get("completion_tokens") or 0) or None

        common_kwargs = dict(
            kind=kind, run_id=run_id, hs_run_id=hs_run_id,
            scored_run_id=scored_run_id, template_version=template_version,
            model_name=model_id, thinking_level=config.thinking_level(),
            prompt_hash=p_hash, pack_hash=pack.pack_hash,
            cost_usd=cost_usd, input_tokens=input_tokens,
            output_tokens=output_tokens,
            outcome_hash=(pack.outcome_hash or None) if kind == "scored" else None,
            outcomes=pack.outcomes if kind == "scored" else None,
        )

        content = parse_model_json(response_text) if not error else None
        if content is None:
            interpretation_id, version = store.save_interpretation(
                con, content=None, content_md=None, figures=None,
                status="failed_generation",
                validation={"error": error or "unparseable model output",
                            "response_chars": len(response_text or "")},
                **common_kwargs,
            )
            LOGGER.warning(
                "[interpreter] generation failed (%s) — stored %s v%d",
                error or "unparseable output", interpretation_id, version,
            )
            result.update({"status": "failed_generation", "version": version,
                           "interpretation_id": interpretation_id})
            return result

        # The pack owns each question's country, hazard and metric. Copying
        # them is a transcription step with no judgement in it, so a slip is
        # repaired here rather than published or made fatal: the August run
        # copied FATALITIES into hazard_code and the report printed "Mali,
        # fatalities: deaths". The judgement fields (category, hazard_family)
        # are NOT repaired — those the validator holds the model to.
        _repair_entry_identity(content, packs.pack_identity(pack))
        derived_decisions = packs.decision_blocks(pack)
        _repair_decision_points(content, derived_decisions)
        # The report prints whether a decision is overdue beside the action;
        # the model saying so too prints it twice.
        from interpreter.decisions import strip_overdue_from_content

        strip_overdue_from_content(content)

        evidence = packs.evidence_text(pack) if pack.kind == "current" else ""
        # The combined report's performance section speaks of earlier rounds'
        # countries, which only the folded-in scored report carries.
        if evidence and scored_section:
            evidence += "\n" + scored_section.lower()
        # A combined report with no outcomes behind it is not asked for a
        # performance block: the renderer prints the generated dormant state
        # instead, and prose we discard is prose the model learned to invent.
        require_performance = kind == "scored" or bool(scored_section)
        # A month in which the gate admitted nothing is a finding about the
        # month. Requiring an attention list there would fail the whole
        # report, which tells the reader less than the empty section does.
        categorised = packs.pack_categories(pack)
        require_attention = pack.kind != "current" or bool(categorised)
        if pack.kind == "current" and not categorised:
            LOGGER.warning(
                "[interpreter] the gate admitted no forecasts this run — the "
                "report will say so rather than listing entries. Check the "
                "thresholds with `python -m interpreter.gatecheck`."
            )

        # --- Validation (schema, referential, numeric, prose, style,
        # sections, proper nouns) ---
        def _validate(candidate: dict[str, Any]):
            return validate.validate_interpretation(
                candidate,
                kind=kind,
                valid_question_ids=packs.pack_question_ids(pack) | set(per_question),
                per_question=per_question,
                global_figures=global_figures,
                con=con,
                run_id=run_id,
                pack_categories=categorised,
                evidence_text=evidence,
                require_performance=require_performance,
                require_attention=require_attention,
                performance_question_ids=scored_qids,
            )

        report = _validate(content)

        # One correction pass. Most failures that survive the prompt are a
        # single slip in one field: a stray numeral, one banned construction.
        # Re-running the whole cycle by hand to fix one sentence costs a full
        # model call and leaves a banner on the dashboard in the meantime,
        # so the runner asks for the fix itself, quoting the exact complaints.
        # Capped at one attempt: a model that cannot satisfy the checks twice
        # is telling us something about the checks, and the report still
        # stores either way.
        # A name the model invented is a serious defect even though the
        # proper-noun check does not fail the report, so its violations are
        # quoted back in the correction pass alongside the hard failures. The
        # August report named a typhoon that appears nowhere in the pack.
        noun_violations = list(
            (report.checks.get("proper_nouns").detail.get("violations") or [])
            if report.checks.get("proper_nouns") else []
        )
        # Why the correction pass ran, which path it took and what it cost,
        # kept on the stored row: the interpreter stored only the FINAL
        # validation, so the first answer's faults were nowhere a bundle could
        # show (Oct 2026).
        correction: dict[str, Any] = {
            "attempted": False, "path": "none", "cost_usd": 0.0,
            "first_call_cost_usd": cost_usd,
        }
        if (not report.passed or noun_violations) and config.validation_retries() > 0:
            complaints = [
                f"- {name}: {err}"
                for name, check in report.checks.items()
                if not check.passed
                for err in (check.errors or [])
            ] + [f"- proper_nouns: {v}" for v in noun_violations]
            # Only names to mend: send those sentences, not the whole pack.
            by_sentence = report.passed
            LOGGER.warning(
                "[interpreter] validation found %d point(s); asking the model "
                "to correct %s", len(complaints),
                "those sentences" if by_sentence else "the report",
            )
            sentences = list(
                (report.checks["proper_nouns"].detail.get("sentences") or [])
                if by_sentence else []
            )[:sentence_fix.MAX_SENTENCES]
            if by_sentence:
                fix_prompt = sentence_fix.build_prompt(sentences, pack.records, scored_section)
                fix_kind = f"{kind}_sentence_fix"
            else:
                fix_prompt = (
                    full_prompt
                    + "\n\n## Your previous answer failed these checks\n\n"
                    + "\n".join(complaints[:60])
                    + "\n\nReturn the WHOLE report again as JSON, identical "
                    "except for the points above. Change nothing else: not the "
                    "entries covered, not their categories, not their order. "
                    "Fix only what is listed."
                )
                fix_kind = f"{kind}_retry"
            retry_text, retry_usage, retry_error = _call_model(fix_prompt, model_ref)
            _log_llm_call(
                model_ref=model_ref, prompt=fix_prompt, response=retry_text,
                usage=retry_usage, error=retry_error, run_id=run_id,
                hs_run_id=hs_run_id, kind=fix_kind,
            )
            correction.update({
                "attempted": True,
                "path": "sentences" if by_sentence else "full_report",
                "n_first_attempt_complaints": len(complaints),
                "first_attempt_complaints": complaints[:60],
                "failed_checks": sorted(
                    name for name, check in report.checks.items() if not check.passed
                ),
                "prompt_chars": len(fix_prompt),
                "first_prompt_chars": len(full_prompt),
                "kept": "first",
            })
            if retry_error:
                correction["retry_error"] = str(retry_error)[:300]
            # What the correction was billed is part of this report's cost,
            # whether or not its answer could be read.
            try:
                from forecaster.providers import estimate_cost_usd

                extra = estimate_cost_usd(model_id, retry_usage or {}) or 0.0
            except Exception:  # noqa: BLE001
                extra = 0.0
            correction["cost_usd"] = extra
            if extra:
                cost_usd = (cost_usd or 0.0) + extra
            input_tokens = (input_tokens or 0) + int(
                (retry_usage or {}).get("prompt_tokens") or 0
            ) or None
            output_tokens = (output_tokens or 0) + int(
                (retry_usage or {}).get("completion_tokens") or 0
            ) or None
            common_kwargs.update(
                cost_usd=cost_usd, input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            retry_content = parse_model_json(retry_text) if not retry_error else None
            if retry_content is not None and by_sentence:
                retry_content, n_replaced = sentence_fix.apply_corrections(
                    content, sentences, retry_content,
                )
                correction["n_sentences"] = len(sentences)
                correction["n_replaced"] = n_replaced
                if not n_replaced:
                    retry_content = None
            if retry_content is not None:
                _repair_entry_identity(retry_content, packs.pack_identity(pack))
                # The derived dates are the pack's here too: a full second
                # answer writes its own.
                _repair_decision_points(retry_content, derived_decisions)
                strip_overdue_from_content(retry_content)
                retry_report = _validate(retry_content)
                better = len(_error_count(retry_report)) < len(complaints)
                # Keep the better answer, never the worse one. A corrected
                # sentence may not fail a report that passed.
                if better and by_sentence:
                    better = retry_report.passed
                if better or (retry_report.passed and not by_sentence):
                    content, report = retry_content, retry_report
                    correction["kept"] = "retry"
            else:
                LOGGER.warning(
                    "[interpreter] correction pass produced nothing usable (%s); "
                    "keeping the first answer", retry_error or "unparseable",
                )

        status = "ok" if report.passed else "failed_validation"
        if revision_note and isinstance(content.get("performance"), dict):
            content["performance"]["revision_note"] = revision_note

        # --- Render (the report is still written on validation failure so it
        # can be inspected; the dashboard shows it behind a warning banner).
        resolver = render.FigureResolver(
            per_question, global_figures,
            spd_by_question=(
                packs.question_distributions(pack)
                if pack.kind == "current" else {}
            ),
        )
        # The report's account of ITSELF: the selection panel, the gate tag on
        # each entry and the appendix question table, all generated from the
        # gate's own counts. Stored beside the figures so the PDF and the
        # dashboard render the same account without recomputing it.
        extras = packs.report_extras(pack) if pack.kind == "current" else {}
        content_md = render.render_markdown(
            content, resolver, provenance=provenance, extras=extras,
        )
        figures = {
            "global": global_figures,
            "per_question": per_question,
            "extras": extras,
        }

        interpretation_id, version = store.save_interpretation(
            con, content=content, content_md=content_md, figures=figures,
            status=status,
            validation={**report.as_dict(),
                        "correction": correction,
                        "unresolved_figures": resolver.misses,
                        "strict": config.strict_validation(),
                        "pack_stats": pack_stats},
            **common_kwargs,
        )
        LOGGER.info(
            "[interpreter] stored %s v%d (status=%s, cost=%s, unresolved figs=%d)",
            interpretation_id, version, status, cost_usd, len(resolver.misses),
        )
        if status != "ok":
            for name, check in report.checks.items():
                for err in check.errors[:20]:
                    LOGGER.warning("[interpreter] %s check: %s", name, err)

        # Strict mode: a failed validation suppresses the publication
        # artifacts — the row is still stored (inspectable, never silent),
        # but nothing consumer-facing is written.
        suppressed = config.strict_validation() and status != "ok"
        if out_dir and not suppressed:
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / f"report_{kind}_v{version}.md").write_text(content_md, encoding="utf-8")
            (out / f"content_{kind}_v{version}.json").write_text(
                json.dumps(content, indent=1, default=str), encoding="utf-8"
            )
        elif suppressed:
            LOGGER.warning(
                "[interpreter] strict validation: publication artifacts "
                "suppressed for %s v%d", interpretation_id, version,
            )
        result.update({"status": status, "version": version,
                       "interpretation_id": interpretation_id,
                       "validation": report.as_dict(),
                       "published": not suppressed})
        return result
    finally:
        duckdb_io.close_db(con)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="DuckDB URL or path")
    parser.add_argument("--kind", choices=["current", "scored", "combined"],
                        default="combined")
    parser.add_argument("--pack", required=True,
                        help="Bundle zip/dir (current-run bundle for "
                             "current/combined, scored bundle for scored)")
    parser.add_argument("--run-id", default=None, help="Forecaster run id")
    parser.add_argument("--hs-run-id", default=None, help="HS run id")
    parser.add_argument("--scored-run-id", default=None,
                        help="Scored-round key (default: bundle month label)")
    parser.add_argument("--template-version", default=None)
    parser.add_argument("--force", action="store_true",
                        help="New version row even when one exists")
    parser.add_argument("--dry-run", action="store_true",
                        help="Assemble prompts, no model call, no store")
    parser.add_argument("--out-dir", default=None,
                        help="Also write report/content files here")
    parser.add_argument(
        "--model-override", default=None,
        help="Run this model instead of the configured interpreter role "
             "(e.g. anthropic:claude-sonnet-5). For the side-by-side "
             "harness: two models, one pack, two reports to read.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[interpreter] %(message)s")
    try:
        result = run_interpreter(
            db=args.db, kind=args.kind, pack_path=args.pack,
            run_id=args.run_id, hs_run_id=args.hs_run_id,
            scored_run_id=args.scored_run_id,
            template_version=args.template_version,
            force=args.force, dry_run=args.dry_run, out_dir=args.out_dir,
            model_override=args.model_override,
        )
        print(f"[interpreter] RESULT={json.dumps(result, default=str)}")
    except Exception as exc:  # noqa: BLE001 - never fail the pipeline
        LOGGER.error("[interpreter] failed: %s", exc)
        print(f"[interpreter] RESULT={json.dumps({'status': 'error', 'error': str(exc)})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
