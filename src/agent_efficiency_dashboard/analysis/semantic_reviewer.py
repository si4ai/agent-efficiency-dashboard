"""Pluggable semantic reviewer hook for priors review (Strategy/Adapter).

The deterministic pass in priors_review.py only runs exact mechanical checks.
Semantic judgments (conflicts, paraphrased duplicates, anti-rules, expired
premises, proxies, replacement-ladder classification) need an LLM or a trained
classifier. This module defines the SemanticReviewer interface and two
implementations:

- NullSemanticReviewer: the default; runs nothing.
- CommandSemanticReviewer: an adapter that runs a configured external command
  (for example a hybrid-classifier 'hc' wrapper or an LLM script). It writes a
  compact JSON payload (aed.semantic_review/1) to the command's stdin and reads
  a JSON list of findings in the aed finding schema from stdout. Invalid output
  raises SemanticReviewError with structured details.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

SEMANTIC_CHECKS: tuple[str, ...] = (
    "conflicts",
    "paraphrased_duplicates",
    "anti_rules",
    "expired_premises",
    "proxies",
    "ladder_classification",
)

INPUT_SCHEMA = "aed.semantic_review/1"
STDERR_LIMIT = 500


@dataclass(frozen=True)
class SemanticReviewInput:
    """Compact context handed to a semantic reviewer."""

    window: str
    checks: tuple[str, ...]
    statements: tuple[dict[str, Any], ...] = ()
    deterministic_findings: tuple[dict[str, Any], ...] = ()

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": INPUT_SCHEMA,
            "window": self.window,
            "checks": list(self.checks),
            "statements": list(self.statements),
            "deterministic_findings": list(self.deterministic_findings),
        }


class SemanticReviewError(Exception):
    """Semantic reviewer failed; carries structured, JSON-serializable details."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = {k: v for k, v in details.items() if v is not None}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.details}


class SemanticReviewer(ABC):
    """Strategy interface: turn prior statements into semantic findings."""

    provider: str = "none"

    @abstractmethod
    def review(self, context: SemanticReviewInput) -> list[dict[str, Any]]:
        """Return findings in the aed finding schema, or raise SemanticReviewError."""


class NullSemanticReviewer(SemanticReviewer):
    """Default reviewer used when no [priors.semantic_reviewer] is configured."""

    provider = "none"

    def review(self, context: SemanticReviewInput) -> list[dict[str, Any]]:
        return []


def _stable_semantic_id(check: str, path: str, line_start: Any, excerpt: str) -> str:
    seed = f"semantic|{check}|{path}|{line_start or 0}|{excerpt[:60]}"
    return f"pr-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:10]}"


def _location(path: str, line_start: int | None, line_end: int | None) -> str:
    if line_start is None:
        return path
    if line_end is not None and line_end != line_start:
        return f"{path}:{line_start}-{line_end}"
    return f"{path}:{line_start}"


def normalize_semantic_finding(item: Any, index: int, window: str) -> dict[str, Any]:
    """Validate one reviewer finding and fill optional aed finding-schema fields."""
    where = f"finding[{index}]"
    if not isinstance(item, dict):
        raise SemanticReviewError("invalid_finding", f"{where} must be a JSON object", index=index)
    check = item.get("check")
    if not isinstance(check, str) or not check.strip():
        raise SemanticReviewError("invalid_finding", f"{where} requires a non-empty string 'check'", index=index)
    excerpt = item.get("excerpt", "")
    action = item.get("action", "")
    for name, value in (("excerpt", excerpt), ("action", action), ("path", item.get("path", ""))):
        if not isinstance(value, str):
            raise SemanticReviewError("invalid_finding", f"{where}.{name} must be a string", index=index)
    if not excerpt and not action:
        raise SemanticReviewError("invalid_finding", f"{where} requires 'excerpt' or 'action'", index=index)
    for name in ("line_start", "line_end"):
        value = item.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise SemanticReviewError("invalid_finding", f"{where}.{name} must be a positive integer or null", index=index)
    tier = item.get("ladder_tier", 4)
    if isinstance(tier, bool) or not isinstance(tier, int) or not 1 <= tier <= 4:
        raise SemanticReviewError("invalid_finding", f"{where}.ladder_tier must be an integer 1-4", index=index)
    saved = item.get("estimated_bytes_saved", 0)
    if isinstance(saved, bool) or not isinstance(saved, (int, float)) or saved < 0:
        raise SemanticReviewError("invalid_finding", f"{where}.estimated_bytes_saved must be a number >= 0", index=index)
    evidence = item.get("evidence", {})
    if not isinstance(evidence, dict):
        raise SemanticReviewError("invalid_finding", f"{where}.evidence must be an object", index=index)
    status = item.get("status", "new")
    if status not in ("new", "persisting", "fixed"):
        raise SemanticReviewError("invalid_finding", f"{where}.status must be new, persisting or fixed", index=index)
    for name in ("low_n", "adds_prose"):
        if name in item and not isinstance(item[name], bool):
            raise SemanticReviewError("invalid_finding", f"{where}.{name} must be a boolean", index=index)

    path = item.get("path", "")
    line_start = item.get("line_start")
    line_end = item.get("line_end", line_start)
    evidence = {"window": window, "n": 1, **evidence}
    fid = item.get("id") or _stable_semantic_id(check, path, line_start, excerpt or action)
    return {
        "id": str(fid),
        "check": check.strip(),
        "agent": str(item.get("agent", "semantic")),
        "path": path,
        "line_start": line_start,
        "line_end": line_end,
        "location": str(item.get("location") or _location(path, line_start, line_end)),
        "excerpt": excerpt[:200],
        "evidence": evidence,
        "ladder_tier": tier,
        "action": action,
        "estimated_bytes_saved": int(saved),
        "low_n": bool(item.get("low_n", False)),
        "owner": str(item.get("owner", "unassigned")),
        "status": status,
        "adds_prose": bool(item.get("adds_prose", False)),
        "confidence": str(item.get("confidence", "candidate")),
        "source": "semantic",
    }


@dataclass
class CommandSemanticReviewer(SemanticReviewer):
    """Adapter: run an external command as the semantic reviewer."""

    command: tuple[str, ...]
    timeout_seconds: float = 60.0
    env: dict[str, str] = field(default_factory=dict)
    provider: str = "command"

    def review(self, context: SemanticReviewInput) -> list[dict[str, Any]]:
        payload = json.dumps(context.to_payload(), sort_keys=True)
        run_env = {**os.environ, **self.env}
        try:
            proc = subprocess.run(
                list(self.command),
                input=payload,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=run_env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SemanticReviewError(
                "timeout",
                f"semantic reviewer command timed out after {self.timeout_seconds:g}s",
                command=list(self.command),
            ) from exc
        except OSError as exc:
            raise SemanticReviewError(
                "spawn_failed",
                f"could not run semantic reviewer command: {exc}",
                command=list(self.command),
            ) from exc

        stderr = (proc.stderr or "").strip()[:STDERR_LIMIT]
        if proc.returncode != 0:
            raise SemanticReviewError(
                "nonzero_exit",
                f"semantic reviewer command exited {proc.returncode}",
                exit_code=proc.returncode,
                stderr=stderr or None,
                command=list(self.command),
            )
        try:
            data = json.loads(proc.stdout or "")
        except json.JSONDecodeError as exc:
            raise SemanticReviewError(
                "invalid_json",
                f"semantic reviewer stdout is not valid JSON: {exc}",
                stdout_excerpt=(proc.stdout or "")[:STDERR_LIMIT],
                stderr=stderr or None,
            ) from exc
        if not isinstance(data, list):
            raise SemanticReviewError(
                "invalid_shape",
                "semantic reviewer stdout must be a JSON list of findings",
                got_type=type(data).__name__,
            )
        return [normalize_semantic_finding(item, idx, context.window) for idx, item in enumerate(data)]


def build_semantic_reviewer(config: Any) -> SemanticReviewer:
    """Pick the reviewer strategy from [priors.semantic_reviewer] config."""
    if getattr(config, "type", "none") == "command":
        return CommandSemanticReviewer(
            command=tuple(config.command),
            timeout_seconds=float(config.timeout_seconds),
            env=dict(config.env),
        )
    return NullSemanticReviewer()
