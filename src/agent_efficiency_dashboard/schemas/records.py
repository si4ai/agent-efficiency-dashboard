"""canonical append-only JSONL record schemas for aed 0.2.0+.

every record type is a small frozen dataclass with explicit validation and
lossless JSONL round-trip helpers (to_dict / from_dict). schemas are vendor-
and tool-agnostic: no forge, harness, office, or classifier brand is coupled
to the record definitions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence, TypeAlias

from agent_efficiency_dashboard.clock import iso, parse_time

SCHEMA_VERSION = "0.2"

SPEND_SOURCES = ("measured", "gauge_delta", "estimated")
COMPACTION_SOURCES = ("measured", "estimated")
FAILURE_CLASSES = ("none", "code_test", "infra_flake", "cancelled", "unknown")


class SchemaValidationError(ValueError):
    """raised when a canonical record is missing required fields or has invalid values."""


def _req_str(data: dict[str, Any], key: str, *, allow_empty: bool = False) -> str:
    if key not in data or data[key] is None:
        raise SchemaValidationError(f"missing required field: {key}")
    val = str(data[key])
    if not allow_empty and not val.strip():
        raise SchemaValidationError(f"field must be non-empty: {key}")
    return val


def _opt_str(data: dict[str, Any], key: str, default: str = "") -> str:
    raw = data.get(key)
    return default if raw is None else str(raw)


def _req_ts(data: dict[str, Any], key: str) -> datetime:
    if key not in data or data[key] is None or not str(data[key]).strip():
        raise SchemaValidationError(f"missing required timestamp: {key}")
    try:
        return parse_time(str(data[key]))
    except Exception as exc:
        raise SchemaValidationError(f"invalid timestamp for {key}: {data[key]!r}") from exc


def _opt_ts(data: dict[str, Any], key: str) -> datetime | None:
    raw = data.get(key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        return parse_time(str(raw))
    except Exception as exc:
        raise SchemaValidationError(f"invalid timestamp for {key}: {raw!r}") from exc



def _req_bool(data: dict[str, Any], key: str) -> bool:
    if key not in data or data[key] is None:
        raise SchemaValidationError(f"missing required boolean field: {key}")
    raw = data[key]
    if not isinstance(raw, bool):
        raise SchemaValidationError(f"field must be a boolean: {key}")
    return raw


def _opt_bool(data: dict[str, Any], key: str, default: bool) -> bool:
    if key not in data:
        return default
    raw = data[key]
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise SchemaValidationError(f"field must be a boolean: {key}")
    return raw


def _req_float(data: dict[str, Any], key: str) -> float:
    if key not in data or data[key] is None or isinstance(data[key], bool):
        raise SchemaValidationError(f"missing numeric field: {key}")
    try:
        return float(data[key])
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"invalid float for {key}: {data[key]!r}") from exc


def _opt_float(data: dict[str, Any], key: str) -> float | None:
    raw = data.get(key)
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise SchemaValidationError(f"invalid float for {key}: {raw!r}")
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"invalid float for {key}: {raw!r}") from exc


def _opt_int(data: dict[str, Any], key: str) -> int | None:
    raw = data.get(key)
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise SchemaValidationError(f"invalid int for {key}: {raw!r}")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"invalid int for {key}: {raw!r}") from exc


def _req_int(data: dict[str, Any], key: str) -> int:
    val = _opt_int(data, key)
    if val is None:
        raise SchemaValidationError(f"missing integer field: {key}")
    return val


def _dims(data: dict[str, Any]) -> dict[str, str]:
    raw = data.get("dims")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SchemaValidationError("dims must be a mapping")
    return {str(k): str(v) for k, v in raw.items()}


@dataclass(frozen=True)
class SpendRecord:
    """canonical spend measurement (per-turn billing, gauge delta, or estimate)."""

    id: str
    ts: datetime
    project: str
    metric: str
    value: float
    unit: str = ""
    spend_source: str = "measured"
    dims: dict[str, str] = field(default_factory=dict)

    RECORD_KIND = "spend"

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise SchemaValidationError("spend.id must be non-empty")
        if not self.project.strip():
            raise SchemaValidationError("spend.project must be non-empty")
        if not self.metric.strip():
            raise SchemaValidationError("spend.metric must be non-empty")
        if self.spend_source not in SPEND_SOURCES:
            raise SchemaValidationError(
                f"spend.spend_source must be one of {SPEND_SOURCES}, got {self.spend_source!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "record_kind": self.RECORD_KIND,
            "id": self.id,
            "ts": iso(self.ts),
            "project": self.project,
            "metric": self.metric,
            "value": float(self.value),
            "unit": self.unit,
            "spend_source": self.spend_source,
        }
        if self.dims:
            out["dims"] = dict(self.dims)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpendRecord":
        return cls(
            id=_req_str(data, "id"),
            ts=_req_ts(data, "ts"),
            project=_req_str(data, "project"),
            metric=_req_str(data, "metric"),
            value=_req_float(data, "value"),
            unit=_opt_str(data, "unit"),
            spend_source=_opt_str(data, "spend_source", "measured"),
            dims=_dims(data),
        )


@dataclass(frozen=True)
class OutcomeRecord:
    """canonical verified outcome record with optional delivery stage timestamps."""

    id: str
    ts: datetime
    project: str
    kind: str
    verified: bool = True
    reopened_or_reverted: bool = False
    started_at: datetime | None = None
    pr_opened_at: datetime | None = None
    ci_active_s: float | None = None
    merged_at: datetime | None = None
    released_at: datetime | None = None
    verified_at: datetime | None = None
    ref: str = ""
    dims: dict[str, str] = field(default_factory=dict)

    RECORD_KIND = "outcome"

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise SchemaValidationError("outcome.id must be non-empty")
        if not self.project.strip():
            raise SchemaValidationError("outcome.project must be non-empty")
        if not self.kind.strip():
            raise SchemaValidationError("outcome.kind must be non-empty")
        if self.ci_active_s is not None and self.ci_active_s < 0:
            raise SchemaValidationError("outcome.ci_active_s must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "record_kind": self.RECORD_KIND,
            "id": self.id,
            "ts": iso(self.ts),
            "project": self.project,
            "kind": self.kind,
            "verified": bool(self.verified),
            "reopened_or_reverted": bool(self.reopened_or_reverted),
        }
        if self.started_at is not None:
            out["started_at"] = iso(self.started_at)
        if self.pr_opened_at is not None:
            out["pr_opened_at"] = iso(self.pr_opened_at)
        if self.ci_active_s is not None:
            out["ci_active_s"] = float(self.ci_active_s)
        if self.merged_at is not None:
            out["merged_at"] = iso(self.merged_at)
        if self.released_at is not None:
            out["released_at"] = iso(self.released_at)
        if self.verified_at is not None:
            out["verified_at"] = iso(self.verified_at)
        if self.ref:
            out["ref"] = self.ref
        if self.dims:
            out["dims"] = dict(self.dims)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OutcomeRecord":
        return cls(
            id=_req_str(data, "id"),
            ts=_req_ts(data, "ts"),
            project=_req_str(data, "project"),
            kind=_req_str(data, "kind"),
            verified=_req_bool(data, "verified"),
            reopened_or_reverted=_opt_bool(data, "reopened_or_reverted", False),
            started_at=_opt_ts(data, "started_at"),
            pr_opened_at=_opt_ts(data, "pr_opened_at"),
            ci_active_s=_opt_float(data, "ci_active_s"),
            merged_at=_opt_ts(data, "merged_at"),
            released_at=_opt_ts(data, "released_at"),
            verified_at=_opt_ts(data, "verified_at"),
            ref=_opt_str(data, "ref"),
            dims=_dims(data),
        )


@dataclass(frozen=True)
class CiRunRecord:
    """canonical CI workflow run record for duration, queue wait, reuse, and failure class."""

    id: str
    ts: datetime
    project: str
    workflow: str
    branch: str
    conclusion: str
    duration_s: float
    queue_wait_s: float = 0.0
    reused_or_skipped: bool = False
    failure_class: str = ""
    dims: dict[str, str] = field(default_factory=dict)

    RECORD_KIND = "ci_run"

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise SchemaValidationError("ci_run.id must be non-empty")
        if not self.project.strip():
            raise SchemaValidationError("ci_run.project must be non-empty")
        if not self.workflow.strip():
            raise SchemaValidationError("ci_run.workflow must be non-empty")
        if self.duration_s < 0:
            raise SchemaValidationError("ci_run.duration_s must be >= 0")
        if self.queue_wait_s < 0:
            raise SchemaValidationError("ci_run.queue_wait_s must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "record_kind": self.RECORD_KIND,
            "id": self.id,
            "ts": iso(self.ts),
            "project": self.project,
            "workflow": self.workflow,
            "branch": self.branch,
            "conclusion": self.conclusion,
            "duration_s": float(self.duration_s),
            "queue_wait_s": float(self.queue_wait_s),
            "reused_or_skipped": bool(self.reused_or_skipped),
            "failure_class": self.failure_class,
        }
        if self.dims:
            out["dims"] = dict(self.dims)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CiRunRecord":
        return cls(
            id=_req_str(data, "id"),
            ts=_req_ts(data, "ts"),
            project=_req_str(data, "project"),
            workflow=_req_str(data, "workflow"),
            branch=_opt_str(data, "branch"),
            conclusion=_req_str(data, "conclusion"),
            duration_s=_req_float(data, "duration_s"),
            queue_wait_s=_opt_float(data, "queue_wait_s") or 0.0,
            reused_or_skipped=_opt_bool(data, "reused_or_skipped", False),
            failure_class=_opt_str(data, "failure_class"),
            dims=_dims(data),
        )


@dataclass(frozen=True)
class TranscriptTurnRecord:
    """canonical normalized agent transcript turn with optional harness signals."""

    session_id: str
    agent: str
    ts: datetime
    parent_agent: str = ""
    tool: str = ""
    cmd_norm: str = ""
    result_chars: int = 0
    ok: bool = True
    err_sig: str = ""
    txt: str = ""
    err: str = ""
    context_window_tokens: int | None = None
    context_window_used: int | None = None
    static_context_bytes: int | None = None
    compaction_event: bool = False
    compaction_source: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None

    RECORD_KIND = "transcript_turn"

    def __post_init__(self) -> None:
        if not self.session_id.strip():
            raise SchemaValidationError("transcript_turn.session_id must be non-empty")
        if not self.agent.strip():
            raise SchemaValidationError("transcript_turn.agent must be non-empty")
        if self.result_chars < 0:
            raise SchemaValidationError("transcript_turn.result_chars must be >= 0")
        if self.compaction_source and self.compaction_source not in COMPACTION_SOURCES:
            raise SchemaValidationError(
                f"transcript_turn.compaction_source must be empty or one of "
                f"{COMPACTION_SOURCES}, got {self.compaction_source!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "record_kind": self.RECORD_KIND,
            "session_id": self.session_id,
            "agent": self.agent,
            "parent_agent": self.parent_agent,
            "ts": iso(self.ts),
            "tool": self.tool,
            "cmd_norm": self.cmd_norm,
            "result_chars": int(self.result_chars),
            "ok": bool(self.ok),
            "err_sig": self.err_sig,
            "txt": self.txt,
            "err": self.err,
        }
        if self.context_window_tokens is not None:
            out["context_window_tokens"] = int(self.context_window_tokens)
        if self.context_window_used is not None:
            out["context_window_used"] = int(self.context_window_used)
        if self.static_context_bytes is not None:
            out["static_context_bytes"] = int(self.static_context_bytes)
        if self.compaction_event:
            out["compaction_event"] = True
        if self.compaction_source:
            out["compaction_source"] = self.compaction_source
        if self.input_tokens is not None:
            out["input_tokens"] = int(self.input_tokens)
        if self.output_tokens is not None:
            out["output_tokens"] = int(self.output_tokens)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptTurnRecord":
        return cls(
            session_id=_req_str(data, "session_id"),
            agent=_req_str(data, "agent"),
            parent_agent=_opt_str(data, "parent_agent"),
            ts=_req_ts(data, "ts"),
            tool=_opt_str(data, "tool"),
            cmd_norm=_opt_str(data, "cmd_norm"),
            result_chars=_opt_int(data, "result_chars") or 0,
            ok=_opt_bool(data, "ok", True),
            err_sig=_opt_str(data, "err_sig"),
            txt=_opt_str(data, "txt"),
            err=_opt_str(data, "err"),
            context_window_tokens=_opt_int(data, "context_window_tokens"),
            context_window_used=_opt_int(data, "context_window_used"),
            static_context_bytes=_opt_int(data, "static_context_bytes"),
            compaction_event=_opt_bool(data, "compaction_event", False),
            compaction_source=_opt_str(data, "compaction_source"),
            input_tokens=_opt_int(data, "input_tokens"),
            output_tokens=_opt_int(data, "output_tokens"),
        )


@dataclass(frozen=True)
class CliEventRecord:
    """canonical out-of-band CLI telemetry event."""

    id: str
    ts: datetime
    agent: str
    cmd: str
    exit_code: int
    duration_ms: float
    raw_bytes: int = 0
    shown_bytes: int = 0
    host: str = ""
    tool_version: str = ""
    dims: dict[str, str] = field(default_factory=dict)

    RECORD_KIND = "cli_event"

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise SchemaValidationError("cli_event.id must be non-empty")
        if not self.agent.strip():
            raise SchemaValidationError("cli_event.agent must be non-empty")
        if not self.cmd.strip():
            raise SchemaValidationError("cli_event.cmd must be non-empty")
        if self.duration_ms < 0:
            raise SchemaValidationError("cli_event.duration_ms must be >= 0")
        if self.raw_bytes < 0 or self.shown_bytes < 0:
            raise SchemaValidationError("cli_event byte counts must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "record_kind": self.RECORD_KIND,
            "id": self.id,
            "ts": iso(self.ts),
            "agent": self.agent,
            "cmd": self.cmd,
            "exit_code": int(self.exit_code),
            "duration_ms": float(self.duration_ms),
            "raw_bytes": int(self.raw_bytes),
            "shown_bytes": int(self.shown_bytes),
            "host": self.host,
        }
        if self.tool_version:
            out["tool_version"] = self.tool_version
        if self.dims:
            out["dims"] = dict(self.dims)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CliEventRecord":
        return cls(
            id=_req_str(data, "id"),
            ts=_req_ts(data, "ts"),
            agent=_req_str(data, "agent"),
            cmd=_req_str(data, "cmd"),
            exit_code=_req_int(data, "exit_code"),
            duration_ms=_req_float(data, "duration_ms"),
            raw_bytes=_opt_int(data, "raw_bytes") or 0,
            shown_bytes=_opt_int(data, "shown_bytes") or 0,
            host=_opt_str(data, "host"),
            tool_version=_opt_str(data, "tool_version"),
            dims=_dims(data),
        )


CanonicalRecord: TypeAlias = (
    SpendRecord | OutcomeRecord | CiRunRecord | TranscriptTurnRecord | CliEventRecord
)

RECORD_TYPES: dict[str, type[CanonicalRecord]] = {
    "spend": SpendRecord,
    "outcome": OutcomeRecord,
    "ci_run": CiRunRecord,
    "transcript_turn": TranscriptTurnRecord,
    "cli_event": CliEventRecord,
}


def parse_record(kind: str, data: dict[str, Any]) -> CanonicalRecord:
    """parse and validate a dict into the named canonical record dataclass."""
    if not isinstance(data, dict):
        raise SchemaValidationError(f"record payload for {kind!r} must be a dict")
    cls = RECORD_TYPES.get(kind)
    if cls is None:
        raise SchemaValidationError(
            f"unknown record kind {kind!r}; expected one of {tuple(RECORD_TYPES)}"
        )
    return cls.from_dict(data)


def dump_jsonl(records: Sequence[CanonicalRecord]) -> str:
    """serialize canonical records to deterministic ASCII JSONL."""
    lines = [
        json.dumps(rec.to_dict(), sort_keys=True, ensure_ascii=True) for rec in records
    ]
    return ("\n".join(lines) + "\n") if lines else ""


def append_jsonl_records(path: Path, records: Sequence[CanonicalRecord]) -> int:
    """append canonical records to a JSONL file, creating parent directories if needed."""
    batch = list(records)
    if not batch:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in batch:
            fh.write(json.dumps(rec.to_dict(), sort_keys=True, ensure_ascii=True) + "\n")
    return len(batch)


def load_jsonl_records(path: Path, kind: str) -> list[CanonicalRecord]:
    """read and validate canonical records of one kind from a JSONL file."""
    path = Path(path)
    if not path.exists():
        return []
    out: list[CanonicalRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(
                    f"invalid JSON at {path}:{lineno}: {exc.msg}"
                ) from exc
            out.append(parse_record(kind, payload))
    return out
