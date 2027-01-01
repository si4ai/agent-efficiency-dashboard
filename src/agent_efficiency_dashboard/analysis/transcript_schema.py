"""transcript input schema diagnostics (#1687).

Names the transcript fields an analysis or shadow classifier needs, counts the
records that lack them, and points to the documented transcript input schema.
Three cases stay distinct:

- no input: no transcript records were read at all (not a schema error);
- missing or empty field: records were read but the field is absent or blank;
- measured zero: the field is present and its value is zero.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from agent_efficiency_dashboard.analysis.session_diagnostics import extract_token_split
from agent_efficiency_dashboard.analysis.shadow_candidate_inputs import (
    _event_kind,
    _failed,
    _result_text,
)
from agent_efficiency_dashboard.analysis.shadow_classifiers import (
    SHADOW_INSTALL_HINT,
    _is_user_record,
    _record_text,
)
from agent_efficiency_dashboard.collectors.transcripts import normalize_record

SCHEMA_DOC = "README.md#transcript-input-schema"

USAGE_FIELDS = (
    "usage",
    "usage.input_tokens",
    "usage.prompt_tokens",
    "uncached_input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)
TURN_TEXT_FIELDS = ("content", "text", "message.content", "txt", "msg")
ERROR_TEXT_FIELDS = ("result", "content", "output", "text", "err", "error", "stderr")
MIN_ERROR_CHARS = 8

_USAGE_KEYS = (
    "usage",
    "input_tokens",
    "prompt_tokens",
    "uncached_input_tokens",
    "input_tokens_uncached",
    "cache_creation_input_tokens",
    "cache_write_input_tokens",
    "cache_write_tokens",
    "cache_write",
    "cache_read_input_tokens",
    "cached_input_tokens",
    "cache_read_tokens",
    "cache_read",
)
_TURN_KEYS = ("content", "text", "txt", "msg")
_ERROR_KEYS = ("result", "content", "output", "text", "err", "error", "stderr")


def _holders(rec: dict[str, Any]) -> list[dict[str, Any]]:
    out = [rec]
    for key in ("message", "response"):
        inner = rec.get(key)
        if isinstance(inner, dict):
            out.append(inner)
    return out


def _usage_state(rec: dict[str, Any]) -> str | None:
    """present | measured_zero | empty | missing for one model turn; None if not a model turn."""
    split = extract_token_split(rec)
    if split is not None:
        return "measured_zero" if split.total == 0 else "present"
    holders = _holders(rec)
    if any(k in h for h in holders for k in _USAGE_KEYS):
        return "empty"
    inner = rec.get("message") if isinstance(rec.get("message"), dict) else {}
    role = str(rec.get("role") or inner.get("role") or "").lower()
    kind = str(rec.get("type") or "").lower()
    kinds = {str(rec.get(k) or "").lower() for k in ("k", "t", "type", "kind")}
    if kinds & {"use", "tu", "tool_use", "tool_call", "result", "tr", "tool_result", "function_call_output"}:
        return None
    if role in ("assistant", "model") or kind in ("assistant", "model"):
        return "missing"
    return None


def _turn_text_state(rec: dict[str, Any]) -> str:
    if _record_text(rec).strip():
        return "present"
    holders = _holders(rec)
    if any(k in h for h in holders for k in _TURN_KEYS):
        return "empty"
    return "missing"


def _error_text_state(ev: dict[str, Any]) -> str:
    if len(_result_text(ev).strip()) >= MIN_ERROR_CHARS:
        return "present"
    if any(k in ev for k in _ERROR_KEYS):
        return "empty"
    return "missing"


def _counter() -> dict[str, int]:
    return {"present": 0, "measured_zero": 0, "empty": 0, "missing": 0}


def diagnose_transcripts(sessions: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """schema diagnostics for the transcript records aed read."""
    records = [rec for recs in sessions for rec in recs if isinstance(rec, dict)]
    usage = _counter()
    turn = _counter()
    err = _counter()
    model_turns = 0
    for rec in records:
        state = _usage_state(rec)
        if state is not None:
            model_turns += 1
            usage[state] += 1
        if _is_user_record(rec):
            turn[_turn_text_state(rec)] += 1
        for ev in normalize_record(rec):
            if _event_kind(ev) == "result" and _failed(ev)[0]:
                err[_error_text_state(ev)] += 1

    if not records:
        status = "no_input"
        coverage = "no_input"
    else:
        with_usage = usage["present"] + usage["measured_zero"]
        if with_usage == 0:
            coverage = "none"
        elif usage["missing"] or usage["empty"]:
            coverage = "partial"
        else:
            coverage = "complete"
        gaps = (
            usage["missing"] + usage["empty"] + turn["missing"] + turn["empty"] + err["missing"] + err["empty"]
        )
        status = "missing_fields" if gaps else "ok"

    messages: list[str] = []
    if status == "no_input":
        messages.append(
            "no transcript input: no transcript records were read, so nothing was analyzed; "
            "this is no input, not a schema error"
        )
    else:
        if coverage == "none":
            n = usage["missing"] + usage["empty"]
            if model_turns == 0:
                n = len(records)
            messages.append(
                f"usage: missing or empty on {n} of {model_turns if model_turns else len(records)} "
                + ("model turns " if model_turns else "records (no model turn carries usage) ")
                + f"(missing {usage['missing']}, empty {usage['empty']}); expected {', '.join(USAGE_FIELDS)}; "
                f"cache idle rewrites and compaction cliffs are unavailable; see transcript input schema {SCHEMA_DOC}"
            )
        elif coverage == "partial":
            with_usage = usage["present"] + usage["measured_zero"]
            messages.append(
                f"usage: partial coverage, {with_usage} of {model_turns} model turns carry usage "
                f"(missing {usage['missing']}, empty {usage['empty']}); cache idle rewrites and compaction "
                f"cliffs cover only turns with usage; see transcript input schema {SCHEMA_DOC}"
            )
        turn_gap = turn["missing"] + turn["empty"]
        if turn_gap:
            messages.append(
                f"aed_turn_steering: turn text missing or empty on {turn_gap} user records "
                f"(missing {turn['missing']}, empty {turn['empty']}); expected one of {', '.join(TURN_TEXT_FIELDS)}; "
                f"see transcript input schema {SCHEMA_DOC}"
            )
        err_gap = err["missing"] + err["empty"]
        if err_gap:
            messages.append(
                f"aed_cli_error_quality: error text missing, empty, or shorter than {MIN_ERROR_CHARS} characters "
                f"on {err_gap} failed tool results (missing {err['missing']}, empty or short {err['empty']}); "
                f"expected one of {', '.join(ERROR_TEXT_FIELDS)}; see transcript input schema {SCHEMA_DOC}"
            )
    return {
        "status": status,
        "records": len(records),
        "usage_coverage": coverage,
        "model_turns": model_turns,
        "usage": usage,
        "turn_text": {k: turn[k] for k in ("present", "empty", "missing")},
        "error_text": {k: err[k] for k in ("present", "empty", "missing")},
        "schema": SCHEMA_DOC,
        "messages": messages,
    }


def shadow_extra_available() -> bool:
    """true when optional sentence-transformers (the [shadow] extra) can be imported."""
    try:
        return importlib.util.find_spec("sentence_transformers") is not None
    except (ImportError, ValueError):
        return False


def optional_features_status(config: Any, *, shadow_available: bool | None = None) -> str | None:
    """one consolidated line for missing optional features, or None when all are available."""
    parts: list[str] = []
    hints: list[str] = []
    available = shadow_extra_available() if shadow_available is None else shadow_available
    if not available:
        parts.append("[shadow] extra missing (dense shadow scoring skipped or scored on a fallback)")
        hints.append(SHADOW_INSTALL_HINT)
    reviewer = getattr(getattr(config, "priors", None), "semantic_reviewer", None)
    if getattr(reviewer, "type", "none") == "none":
        parts.append("[priors.semantic_reviewer] unconfigured (semantic review skipped)")
        hints.append("configure [priors.semantic_reviewer] in aed.toml to run semantic review")
    if not parts:
        return None
    return "optional features: " + "; ".join(parts) + "; " + "; ".join(hints)


def consolidate_shadow_hints(hints: list[str | None]) -> list[str]:
    """one stderr line per distinct shadow hint; per-classifier hints that differ only
    by classifier name are merged and list every classifier once."""
    groups: dict[tuple[str, str], list[str]] = {}
    order: list[tuple[str, str] | str] = []
    for hint in hints:
        if not hint:
            continue
        entry: tuple[str, str] | str
        if hint.startswith("shadow classifier ") and " scored 0 items" in hint:
            name, rest = hint[len("shadow classifier "):].split(" scored 0 items", 1)
            entry = ("zero", rest)
            groups.setdefault(entry, [])
            if name not in groups[entry]:
                groups[entry].append(name)
        elif ": " in hint and hint.split(": ", 1)[0].startswith("aed_"):
            name, rest = hint.split(": ", 1)
            entry = ("named", rest)
            groups.setdefault(entry, [])
            if name not in groups[entry]:
                groups[entry].append(name)
        else:
            entry = hint
        if entry not in order:
            order.append(entry)
    out: list[str] = []
    extra: list[tuple[str, str]] = []  # (classifier names, original hint text)
    for entry in order:
        if isinstance(entry, str):
            if SHADOW_INSTALL_HINT in entry and "encoder unavailable" in entry and entry.startswith("shadow classifier "):
                extra.append((entry[len("shadow classifier "):].split(":", 1)[0], entry))
            else:
                out.append(entry)
        elif entry[0] == "zero":
            out.append("shadow classifier " + ", ".join(f"{n} scored 0 items" for n in groups[entry]) + entry[1])
        elif SHADOW_INSTALL_HINT in entry[1]:
            extra.append((", ".join(groups[entry]), f"{', '.join(groups[entry])}: {entry[1]}"))
        else:
            out.append(f"{', '.join(groups[entry])}: {entry[1]}")
    if len(extra) == 1:
        out.insert(0, extra[0][1])
    elif extra:
        out.insert(
            0,
            "[shadow] extra missing for " + ", ".join(n for n, _ in extra) + "; "
            + " | ".join(text for _, text in extra),
        )
    return out
