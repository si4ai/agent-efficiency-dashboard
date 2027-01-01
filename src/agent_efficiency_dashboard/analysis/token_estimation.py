"""deterministic input/output token estimation fallback (#1714).

when raw transcript usage fields are absent, estimates input and output tokens
deterministically from observable artifacts:
- output tokens from assistant text and tool-call payloads (chars / chars_per_token)
- input tokens from user/tool-result text plus configured static context files
  (system prompts, personas, loaded skills), modeling cumulative context growth
  across turns and flagging estimated compaction/reset boundaries when cumulative
  context exceeds a configurable window threshold.

every estimate is explicitly tagged with spend_source = "estimated" so estimated
proxies are never confused with exact billing tokens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

DEFAULT_CHARS_PER_TOKEN = 4.0
DEFAULT_CONTEXT_WINDOW_TOKENS = 200_000
DEFAULT_COMPACTION_THRESHOLD_RATIO = 0.85
DEFAULT_POST_COMPACTION_RATIO = 0.15


@dataclass(frozen=True)
class TokenEstimateConfig:
    """configuration for deterministic token estimation."""

    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN
    context_window_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS
    compaction_threshold_ratio: float = DEFAULT_COMPACTION_THRESHOLD_RATIO
    post_compaction_ratio: float = DEFAULT_POST_COMPACTION_RATIO
    static_context_files: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if self.chars_per_token <= 0:
            raise ValueError("chars_per_token must be > 0")
        if self.context_window_tokens <= 0:
            raise ValueError("context_window_tokens must be > 0")
        if not (0.0 < self.compaction_threshold_ratio <= 1.0):
            raise ValueError("compaction_threshold_ratio must be in (0, 1]")


@dataclass(frozen=True)
class SessionTokenEstimate:
    """deterministic token estimate for one session transcript."""

    session_id: str
    project: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    turns: int
    static_context_tokens: int
    estimated_compactions: int
    spend_source: str = "estimated"
    compaction_source: str = "estimated"
    compaction_turn_indices: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "project": self.project,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "turns": self.turns,
            "static_context_tokens": self.static_context_tokens,
            "estimated_compactions": self.estimated_compactions,
            "spend_source": self.spend_source,
            "compaction_source": self.compaction_source,
            "compaction_turn_indices": list(self.compaction_turn_indices),
        }


def estimate_tokens_from_chars(char_count: int, *, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """deterministically convert a character count into estimated tokens."""
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be > 0")
    if char_count <= 0:
        return 0
    return max(1, int(math.ceil(float(char_count) / float(chars_per_token))))


def estimate_tokens(text: str, *, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """deterministically estimate tokens for a text string."""
    if not text:
        return 0
    return estimate_tokens_from_chars(len(text), chars_per_token=chars_per_token)


def resolve_static_context_bytes(paths: Sequence[str | Path]) -> int:
    """sum byte sizes of readable static context files (missing files skipped safely)."""
    total = 0
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if p in seen:
            continue
        seen.add(p)
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def _turn_io_chars(turn: Any) -> tuple[int, int]:
    """extract (input_chars, output_chars) from a dict, TraceEvent, or TranscriptTurnRecord."""
    if isinstance(turn, dict):
        role = str(turn.get("role", "")).lower()
        in_chars = 0
        out_chars = 0
        text = str(turn.get("text") or turn.get("txt") or turn.get("content") or "")
        user_text = str(turn.get("user_text") or "")
        assistant_text = str(turn.get("assistant_text") or "")
        tool_call_text = str(turn.get("tool_call") or turn.get("cmd") or turn.get("cmd_norm") or "")
        tool_result_text = str(turn.get("tool_result") or turn.get("err") or "")
        result_chars = int(turn.get("result_chars") or 0)

        if user_text:
            in_chars += len(user_text)
        if assistant_text:
            out_chars += len(assistant_text)
        if tool_call_text:
            out_chars += len(tool_call_text)
        if tool_result_text:
            in_chars += len(tool_result_text)
        if result_chars > 0:
            in_chars += result_chars
        if text and not user_text and not assistant_text:
            if role in ("assistant", "model", "agent"):
                out_chars += len(text)
            else:
                in_chars += len(text)
        return in_chars, out_chars

    # TranscriptTurnRecord or object with attributes
    in_chars = 0
    out_chars = 0
    txt = str(getattr(turn, "txt", "") or "")
    err = str(getattr(turn, "err", "") or "")
    cmd = str(getattr(turn, "cmd_norm", "") or getattr(turn, "cmd", "") or "")
    tool = str(getattr(turn, "tool", "") or "")
    result_chars = int(getattr(turn, "result_chars", 0) or 0)
    kind = str(getattr(turn, "kind", "") or "")
    role = str(getattr(turn, "role", "") or "").lower()

    if result_chars > 0:
        in_chars += result_chars
    if err:
        in_chars += len(err)
    if cmd:
        out_chars += len(cmd)
    elif tool:
        out_chars += len(tool)
    if txt:
        if role in ("user", "tool", "system") or kind == "user":
            in_chars += len(txt)
        else:
            out_chars += len(txt)
    return in_chars, out_chars


def estimate_session_tokens(
    turns: Sequence[Any],
    *,
    session_id: str = "session",
    project: str = "default",
    static_context_bytes: int | None = None,
    config: TokenEstimateConfig | None = None,
) -> SessionTokenEstimate:
    """estimate cumulative input/output tokens across ordered turns in one session.

    models growing prompt context on every turn:
      turn_input = static_context_tokens + running_history_tokens + turn_new_input_tokens
    when running context exceeds context_window_tokens * compaction_threshold_ratio,
    records an estimated compaction boundary and resets running_history_tokens.
    """
    cfg = config or TokenEstimateConfig()
    if static_context_bytes is None:
        static_bytes = resolve_static_context_bytes(cfg.static_context_files)
    else:
        static_bytes = max(0, int(static_context_bytes))
    static_tokens = estimate_tokens_from_chars(static_bytes, chars_per_token=cfg.chars_per_token)

    threshold = int(cfg.context_window_tokens * cfg.compaction_threshold_ratio)
    post_compact_history = int(cfg.context_window_tokens * cfg.post_compaction_ratio)

    total_input = 0
    total_output = 0
    running_history = 0
    compactions: list[int] = []

    for idx, turn in enumerate(turns):
        in_chars, out_chars = _turn_io_chars(turn)
        new_in = estimate_tokens_from_chars(in_chars, chars_per_token=cfg.chars_per_token)
        new_out = estimate_tokens_from_chars(out_chars, chars_per_token=cfg.chars_per_token)

        turn_prompt = static_tokens + running_history + new_in
        if turn_prompt > threshold and idx > 0:
            compactions.append(idx)
            running_history = min(running_history, post_compact_history)
            turn_prompt = static_tokens + running_history + new_in

        total_input += turn_prompt
        total_output += new_out
        running_history += new_in + new_out

    return SessionTokenEstimate(
        session_id=session_id,
        project=project,
        input_tokens=total_input,
        output_tokens=total_output,
        total_tokens=total_input + total_output,
        turns=len(turns),
        static_context_tokens=static_tokens,
        estimated_compactions=len(compactions),
        spend_source="estimated",
        compaction_source="estimated",
        compaction_turn_indices=tuple(compactions),
    )


def estimate_loaded_sessions(
    sessions: Sequence[Any],
    *,
    static_context_bytes_by_project: dict[str, int] | None = None,
    config: TokenEstimateConfig | None = None,
    since: datetime | None = None,
) -> list[SessionTokenEstimate]:
    """estimate tokens across a list of loaded session or trace objects."""
    cfg = config or TokenEstimateConfig()
    static_map = static_context_bytes_by_project or {}
    estimates: list[SessionTokenEstimate] = []
    for idx, sess in enumerate(sessions):
        if isinstance(sess, tuple) and len(sess) == 3:
            project, sid, raw_turns = str(sess[0] or "default"), str(sess[1] or f"session-{idx}"), sess[2]
        elif isinstance(sess, list):
            project = "default"
            sid = f"session-{idx}"
            raw_turns = sess
        else:
            project = str(getattr(sess, "project", "default") or "default")
            sid = str(getattr(sess, "session_id", getattr(sess, "id", f"session-{idx}")) or f"session-{idx}")
            raw_turns = getattr(sess, "records", None)
            if raw_turns is None:
                raw_turns = getattr(sess, "events", None)
            if raw_turns is None:
                raw_turns = getattr(sess, "turns", None)
            if raw_turns is None:
                raw_turns = getattr(sess, "messages", ())
        filtered = []
        for ev in raw_turns:
            ev_ts = getattr(ev, "ts", None)
            if since is not None and ev_ts is not None and ev_ts < since:
                continue
            filtered.append(ev)
        if not filtered:
            continue
        static_bytes = static_map.get(project)
        estimates.append(
            estimate_session_tokens(
                filtered,
                session_id=sid,
                project=project,
                static_context_bytes=static_bytes,
                config=cfg,
            )
        )
    return estimates
