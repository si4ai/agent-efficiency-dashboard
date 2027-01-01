"""transcriptAdapter and HarnessAdapter interfaces with agent-agnostic fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

from agent_efficiency_dashboard.adapters.registry import AdapterRegistry
from agent_efficiency_dashboard.schemas.records import TranscriptTurnRecord

TRANSCRIPT_ENTRY_POINT_GROUP = "agent_efficiency_dashboard.transcript_adapters"
HARNESS_ENTRY_POINT_GROUP = "agent_efficiency_dashboard.harness_adapters"

DEFAULT_COMPACTION_DROP_RATIO = 0.5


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
    events when cumulative turn text crosses context_window_tokens.
    """

    name = "deterministic"

    def __init__(self, *, drop_ratio: float = DEFAULT_COMPACTION_DROP_RATIO) -> None:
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
            if (curr.ts - prev.ts).total_seconds() >= idle_gap_seconds:
                idle_gaps += 1

        static_samples = [
            t.static_context_bytes for t in ordered if t.static_context_bytes is not None
        ]
        static_bytes = max(static_samples) if static_samples else None

        window_samples = [
            t.context_window_tokens for t in ordered if t.context_window_tokens is not None
        ]
        effective_window = (
            context_window_tokens
            if context_window_tokens is not None
            else (max(window_samples) if window_samples else None)
        )

        used_series = [
            t.context_window_used
            if t.context_window_used is not None
            else t.input_tokens
            for t in ordered
        ]
        used_values = [u for u in used_series if u is not None]
        max_used = max(used_values) if used_values else None

        explicit_compactions = sum(1 for t in ordered if t.compaction_event)
        drop_compactions = 0
        prev_used: int | None = None
        for used in used_series:
            if used is None:
                continue
            if prev_used is not None and prev_used > 0 and used <= int(prev_used * self.drop_ratio):
                drop_compactions += 1
            prev_used = used

        if explicit_compactions > 0 or drop_compactions > 0:
            return HarnessSignal(
                compaction_events=max(explicit_compactions, drop_compactions),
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
            for turn in ordered:
                cumulative += len(turn.txt) + len(turn.err) + turn.result_chars
                if cumulative >= threshold_chars:
                    estimated_events += 1
                    cumulative = static_bytes or 0
            if estimated_events > 0:
                return HarnessSignal(
                    compaction_events=estimated_events,
                    compaction_source="estimated",
                    static_context_bytes=static_bytes,
                    context_window_tokens=effective_window,
                    max_context_window_used=max_used,
                    idle_gaps=idle_gaps,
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
        builtins={"noop": NoOpTranscriptAdapter},
    )


def build_harness_registry() -> AdapterRegistry[HarnessAdapter]:
    return AdapterRegistry(
        kind="harness",
        entry_point_group=HARNESS_ENTRY_POINT_GROUP,
        builtins={"deterministic": DeterministicHarnessAdapter},
    )
