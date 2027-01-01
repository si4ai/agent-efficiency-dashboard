"""transcriptAdapter and HarnessAdapter interfaces with agent-agnostic fallback."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

from agent_efficiency_dashboard.adapters.registry import AdapterRegistry
from agent_efficiency_dashboard.clock import parse_time
from agent_efficiency_dashboard.schemas.records import TranscriptTurnRecord

TRANSCRIPT_ENTRY_POINT_GROUP = "agent_efficiency_dashboard.transcript_adapters"
HARNESS_ENTRY_POINT_GROUP = "agent_efficiency_dashboard.harness_adapters"

DEFAULT_COMPACTION_DROP_RATIO = 0.5

_HEX_RE = re.compile(r"\b[0-9a-f]{7,40}\b", re.IGNORECASE)
_ABS_PATH_RE = re.compile(r"(?:/[\w.\-]+){2,}")
_NUM_RE = re.compile(r"\b\d{3,}\b")
_WS_RE = re.compile(r"\s+")
_SUMMARY_MARKER_RE = re.compile(
    r"\b(compacted|compaction|conversation summary|context summary|summarized earlier|truncated context)\b",
    re.IGNORECASE,
)
_READ_TOOL_NAMES = frozenset({"read", "read_file", "cat", "open_file", "view_file", "readfile"})


def normalize_command(raw_cmd: str) -> str:
    """deterministically normalize a command string for grouping and livelock checks."""
    text = str(raw_cmd or "").strip()
    if not text:
        return ""
    first_line = text.splitlines()[0].strip()
    norm = _HEX_RE.sub("<hex>", first_line)
    norm = _ABS_PATH_RE.sub("<path>", norm)
    norm = _NUM_RE.sub("<n>", norm)
    norm = _WS_RE.sub(" ", norm).strip()
    return norm[:120]


def normalize_error_signature(raw_err: str) -> str:
    """deterministically normalize an error string to a stable short signature."""
    text = str(raw_err or "").strip()
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    picked = lines[-1] if lines else text
    for ln in lines:
        low = ln.lower()
        if any(tok in low for tok in ("error:", "exception:", "failed", "exit code", "errno", "denied", "not found")):
            picked = ln
            break
    norm = _HEX_RE.sub("<hex>", picked)
    norm = _ABS_PATH_RE.sub("<path>", norm)
    norm = _NUM_RE.sub("<n>", norm)
    norm = _WS_RE.sub(" ", norm).strip()
    return norm[:120]


@dataclass(frozen=True)
class TranscriptBatch:
    """normalized turns and updated cursor returned by a TranscriptAdapter."""

    turns: list[TranscriptTurnRecord] = field(default_factory=list)
    cursor: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class HarnessSignal:
    """standard harness-behavior signals extracted from normalized transcript turns."""

    compaction_events: int = 0
    compaction_source: str = ""
    static_context_bytes: int | None = None
    context_window_tokens: int | None = None
    max_context_window_used: int | None = None
    idle_gaps: int = 0
    notes: tuple[str, ...] = ()


def rollup_turns_by_parent(
    turns: Sequence[TranscriptTurnRecord],
) -> dict[str, list[TranscriptTurnRecord]]:
    """group turns under parent_agent when set, otherwise under the turn's own agent."""
    grouped: dict[str, list[TranscriptTurnRecord]] = {}
    for turn in turns:
        owner = turn.parent_agent.strip() or turn.agent.strip()
        grouped.setdefault(owner, []).append(turn)
    return grouped


@runtime_checkable
class TranscriptAdapter(Protocol):
    """protocol for reading and normalizing agent transcripts into TranscriptTurnRecord."""

    name: str

    def read_turns(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> TranscriptBatch: ...


class BaseTranscriptAdapter(ABC):
    """abstract base class for TranscriptAdapter implementations."""

    name: str = "transcript"

    @abstractmethod
    def read_turns(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> TranscriptBatch: ...

    @staticmethod
    def rollup_by_parent(
        turns: Sequence[TranscriptTurnRecord],
    ) -> dict[str, list[TranscriptTurnRecord]]:
        return rollup_turns_by_parent(turns)


class NoOpTranscriptAdapter(BaseTranscriptAdapter):
    """deterministic no-op fallback when no transcript adapter is configured."""

    name = "noop"

    def read_turns(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> TranscriptBatch:
        return TranscriptBatch(turns=[], cursor=dict(cursor or {}))


def _opt_int_val(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _extract_cmd_raw(rec: dict[str, Any]) -> str:
    for key in ("cmd_norm", "command", "cmd"):
        if rec.get(key):
            return str(rec[key])
    inp = rec.get("input") or rec.get("args") or rec.get("arguments")
    if isinstance(inp, dict):
        for key in ("command", "cmd", "path", "target", "url", "query"):
            if inp.get(key):
                return str(inp[key])
    elif isinstance(inp, str) and inp.strip():
        return inp
    return ""


def _normalize_record_to_turn(
    rec: dict[str, Any],
    *,
    default_session: str,
    default_agent: str,
    idx: int,
) -> TranscriptTurnRecord:
    if rec.get("record_kind") == TranscriptTurnRecord.RECORD_KIND:
        base = TranscriptTurnRecord.from_dict(rec)
        if base.cmd_norm or base.err_sig:
            return base
        return TranscriptTurnRecord(
            session_id=base.session_id,
            agent=base.agent,
            parent_agent=base.parent_agent,
            ts=base.ts,
            tool=base.tool,
            cmd_norm=normalize_command(base.txt),
            result_chars=base.result_chars,
            ok=base.ok,
            err_sig=normalize_error_signature(base.err) if not base.ok else "",
            txt=base.txt,
            err=base.err,
            context_window_tokens=base.context_window_tokens,
            context_window_used=base.context_window_used,
            static_context_bytes=base.static_context_bytes,
            compaction_event=base.compaction_event,
            compaction_source=base.compaction_source,
            input_tokens=base.input_tokens,
            output_tokens=base.output_tokens,
        )

    raw_ts = rec.get("ts") or rec.get("timestamp") or rec.get("created_at")
    if raw_ts:
        ts = parse_time(str(raw_ts))
    else:
        ts = datetime(1970, 1, 1, tzinfo=timezone.utc)

    session_id = str(rec.get("session_id") or rec.get("session") or default_session).strip() or default_session
    agent = str(rec.get("agent") or rec.get("project") or rec.get("role") or default_agent).strip() or default_agent
    parent_agent = str(rec.get("parent_agent") or rec.get("parent") or "").strip()
    tool = str(rec.get("tool") or rec.get("tool_name") or rec.get("name") or "").strip()

    raw_txt = rec.get("txt") if rec.get("txt") is not None else (rec.get("text") or rec.get("content") or "")
    if not isinstance(raw_txt, str):
        raw_txt = json.dumps(raw_txt, ensure_ascii=True)

    raw_err = rec.get("err") if rec.get("err") is not None else (rec.get("error") or rec.get("stderr") or "")
    if not isinstance(raw_err, str):
        raw_err = json.dumps(raw_err, ensure_ascii=True)

    if "ok" in rec:
        ok = bool(rec["ok"])
    elif "is_error" in rec:
        ok = not bool(rec["is_error"])
    elif "failed" in rec:
        ok = not bool(rec["failed"])
    elif "exit_code" in rec and rec["exit_code"] is not None:
        ok = int(rec["exit_code"]) == 0
    else:
        ok = not bool(raw_err.strip())

    raw_cmd = _extract_cmd_raw(rec)
    cmd_norm = str(rec.get("cmd_norm") or "").strip() or normalize_command(raw_cmd)
    err_sig = str(rec.get("err_sig") or "").strip() or (
        normalize_error_signature(raw_err) if not ok else ""
    )

    rc = _opt_int_val(rec.get("result_chars"))
    if rc is None:
        out_val = rec.get("output") or rec.get("result")
        if isinstance(out_val, str):
            rc = len(out_val)
        elif out_val is not None:
            rc = len(json.dumps(out_val, ensure_ascii=True))
        else:
            rc = len(raw_txt) + len(raw_err)

    usage = rec.get("usage") if isinstance(rec.get("usage"), dict) else {}
    in_tok = _opt_int_val(rec.get("input_tokens"))
    if in_tok is None:
        in_tok = _opt_int_val(usage.get("input_tokens") or usage.get("prompt_tokens"))
    out_tok = _opt_int_val(rec.get("output_tokens"))
    if out_tok is None:
        out_tok = _opt_int_val(usage.get("output_tokens") or usage.get("completion_tokens"))

    compaction_event = bool(rec.get("compaction_event", False))
    if not compaction_event:
        kind_s = str(rec.get("type") or rec.get("kind") or rec.get("event") or "").lower()
        if "compact" in kind_s:
            compaction_event = True

    compaction_source = str(rec.get("compaction_source") or "").strip()
    if compaction_source not in ("", "measured", "estimated"):
        compaction_source = ""

    return TranscriptTurnRecord(
        session_id=session_id,
        agent=agent,
        parent_agent=parent_agent,
        ts=ts,
        tool=tool,
        cmd_norm=cmd_norm,
        result_chars=max(0, rc),
        ok=ok,
        err_sig=err_sig,
        txt=raw_txt,
        err=raw_err,
        context_window_tokens=_opt_int_val(rec.get("context_window_tokens")),
        context_window_used=_opt_int_val(rec.get("context_window_used")),
        static_context_bytes=_opt_int_val(rec.get("static_context_bytes")),
        compaction_event=compaction_event,
        compaction_source=compaction_source,
        input_tokens=in_tok,
        output_tokens=out_tok,
    )


class JsonlTranscriptAdapter(BaseTranscriptAdapter):
    """generic JSONL TranscriptAdapter normalizing heterogeneous harness exports."""

    name = "jsonl"

    def __init__(self, *, default_agent: str = "unknown") -> None:
        self.default_agent = default_agent

    def read_turns(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> TranscriptBatch:
        path = Path(source)
        files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        offsets: dict[str, int] = dict((cursor or {}).get("offsets", {}))
        turns: list[TranscriptTurnRecord] = []
        warnings: list[str] = []

        for fp in files:
            if not fp.exists():
                warnings.append(f"transcript source not found: {fp}")
                continue
            key = str(fp)
            start_line = int(offsets.get(key, 0))
            line_no = 0
            try:
                text = fp.read_text(encoding="utf-8")
            except OSError as exc:
                warnings.append(f"failed reading {fp}: {exc}")
                continue
            for line_no, raw_line in enumerate(text.splitlines(), start=1):
                if line_no <= start_line:
                    continue
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    warnings.append(f"{fp}:{line_no}: invalid json ({exc})")
                    continue
                if not isinstance(rec, dict):
                    warnings.append(f"{fp}:{line_no}: expected JSON object")
                    continue
                try:
                    turns.append(
                        _normalize_record_to_turn(
                            rec,
                            default_session=fp.stem,
                            default_agent=self.default_agent,
                            idx=line_no,
                        )
                    )
                except Exception as exc:
                    warnings.append(f"{fp}:{line_no}: skipped ({exc})")
            offsets[key] = max(start_line, line_no)

        return TranscriptBatch(turns=turns, cursor={"offsets": offsets}, warnings=warnings)


@runtime_checkable
class HarnessAdapter(Protocol):
    """protocol for optional harness-specific compaction and context-window signals."""

    name: str

    def extract_signals(
        self,
        turns: Sequence[TranscriptTurnRecord],
        *,
        context_window_tokens: int | None = None,
        idle_gap_seconds: float = 900.0,
    ) -> HarnessSignal: ...


class BaseHarnessAdapter(ABC):
    """abstract base class for HarnessAdapter implementations."""

    name: str = "harness"

    @abstractmethod
    def extract_signals(
        self,
        turns: Sequence[TranscriptTurnRecord],
        *,
        context_window_tokens: int | None = None,
        idle_gap_seconds: float = 900.0,
    ) -> HarnessSignal: ...


class DeterministicHarnessAdapter(BaseHarnessAdapter):
    """agent-agnostic deterministic fallback for compaction and context-window signals.

    uses measured signals when turns carry explicit compaction_event flags or
    context_window_used / input_tokens drops; otherwise estimates compaction
    from cumulative static_context_bytes + turn/tool-result text crossing
    context_window_tokens, enriched with summary markers and post-threshold
    file re-reads.
    """

    name = "deterministic"

    def __init__(self, *, drop_ratio: float = DEFAULT_COMPACTION_DROP_RATIO) -> None:
        if not (0.0 < drop_ratio < 1.0):
            raise ValueError("drop_ratio must be strictly between 0 and 1")
        self.drop_ratio = drop_ratio

    def extract_signals(
        self,
        turns: Sequence[TranscriptTurnRecord],
        *,
        context_window_tokens: int | None = None,
        idle_gap_seconds: float = 900.0,
    ) -> HarnessSignal:
        if not turns:
            return HarnessSignal(context_window_tokens=context_window_tokens)

        ordered = sorted(turns, key=lambda t: t.ts)
        idle_gaps = 0
        for prev, curr in zip(ordered, ordered[1:]):
            if (curr.ts - prev.ts).total_seconds() > idle_gap_seconds:
                idle_gaps += 1

        static_vals = [t.static_context_bytes for t in ordered if t.static_context_bytes is not None]
        static_bytes = max(static_vals) if static_vals else None

        window_vals = [t.context_window_tokens for t in ordered if t.context_window_tokens is not None]
        effective_window = context_window_tokens or (max(window_vals) if window_vals else None)

        used_values: list[int] = []
        measured_events = 0
        prev_used: int | None = None
        for turn in ordered:
            used = turn.context_window_used if turn.context_window_used is not None else turn.input_tokens
            if used is not None:
                used_values.append(used)
            if turn.compaction_event:
                measured_events += 1
            elif used is not None and prev_used is not None and prev_used > 0:
                if used <= prev_used * self.drop_ratio:
                    measured_events += 1
            if used is not None:
                prev_used = used

        max_used = max(used_values) if used_values else None
        if measured_events > 0:
            return HarnessSignal(
                compaction_events=measured_events,
                compaction_source="measured",
                static_context_bytes=static_bytes,
                context_window_tokens=effective_window,
                max_context_window_used=max_used,
                idle_gaps=idle_gaps,
            )

        if effective_window and effective_window > 0:
            approx_chars_per_token = 4
            threshold_chars = effective_window * approx_chars_per_token
            cumulative = static_bytes or 0
            estimated_events = 0
            summary_hits = 0
            reread_hits = 0
            seen_reads: set[str] = set()
            crossed_threshold = False

            for turn in ordered:
                cumulative += len(turn.txt) + len(turn.err) + turn.result_chars
                has_summary_marker = bool(_SUMMARY_MARKER_RE.search(turn.txt))
                if has_summary_marker:
                    summary_hits += 1

                is_read = turn.tool.strip().lower() in _READ_TOOL_NAMES and bool(turn.cmd_norm)
                if is_read and crossed_threshold and turn.cmd_norm in seen_reads:
                    reread_hits += 1
                if is_read:
                    seen_reads.add(turn.cmd_norm)

                if cumulative >= threshold_chars:
                    estimated_events += 1
                    crossed_threshold = True
                    cumulative = static_bytes or 0
                elif crossed_threshold and has_summary_marker:
                    estimated_events += 1
                    cumulative = static_bytes or 0

            notes: list[str] = []
            if summary_hits:
                notes.append(f"summary_markers:{summary_hits}")
            if reread_hits:
                notes.append(f"post_threshold_rereads:{reread_hits}")

            if estimated_events > 0:
                return HarnessSignal(
                    compaction_events=estimated_events,
                    compaction_source="estimated",
                    static_context_bytes=static_bytes,
                    context_window_tokens=effective_window,
                    max_context_window_used=max_used,
                    idle_gaps=idle_gaps,
                    notes=tuple(notes),
                )

        return HarnessSignal(
            compaction_events=0,
            compaction_source="measured" if used_values else "",
            static_context_bytes=static_bytes,
            context_window_tokens=effective_window,
            max_context_window_used=max_used,
            idle_gaps=idle_gaps,
        )


def build_transcript_registry() -> AdapterRegistry[TranscriptAdapter]:
    return AdapterRegistry(
        kind="transcript",
        entry_point_group=TRANSCRIPT_ENTRY_POINT_GROUP,
        builtins={
            "noop": NoOpTranscriptAdapter,
            "jsonl": JsonlTranscriptAdapter,
        },
    )


def build_harness_registry() -> AdapterRegistry[HarnessAdapter]:
    return AdapterRegistry(
        kind="harness",
        entry_point_group=HARNESS_ENTRY_POINT_GROUP,
        builtins={"deterministic": DeterministicHarnessAdapter},
    )
