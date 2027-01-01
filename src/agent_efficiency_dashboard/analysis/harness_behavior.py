"""harness behavior analysis: measured/estimated compaction and static-context tax (#1720)."""

from __future__ import annotations

from typing import Any, Sequence

from agent_efficiency_dashboard.adapters.transcript import (
    DeterministicHarnessAdapter,
    HarnessAdapter,
)
from agent_efficiency_dashboard.schemas.records import TranscriptTurnRecord


def analyze_harness_behavior(
    turns: Sequence[TranscriptTurnRecord],
    *,
    harness_adapter: HarnessAdapter | None = None,
    context_window_tokens: int | None = None,
    static_context_bytes: int | None = None,
    idle_gap_seconds: float = 300.0,
) -> dict[str, Any]:
    """compute compaction signals (measured vs estimated) and static-context tax share."""
    adapter = harness_adapter or DeterministicHarnessAdapter()
    by_session: dict[str, list[TranscriptTurnRecord]] = {}
    for turn in turns:
        by_session.setdefault(turn.session_id, []).append(turn)

    per_session: list[dict[str, Any]] = []
    total_compactions = 0
    total_idle_gaps = 0
    measured_sessions = 0
    estimated_sessions = 0
    total_dynamic_bytes = 0
    total_turns = len(turns)
    observed_static: list[int] = []
    max_window_used: int | None = None

    for session_id in sorted(by_session):
        sturns = sorted(by_session[session_id], key=lambda t: t.ts)
        sig = adapter.extract_signals(
            sturns,
            context_window_tokens=context_window_tokens,
            idle_gap_seconds=idle_gap_seconds,
        )
        session_static = sig.static_context_bytes if sig.static_context_bytes is not None else static_context_bytes
        if session_static is not None:
            observed_static.append(session_static)

        dyn_bytes = sum(t.result_chars + len(t.txt) + len(t.err) for t in sturns)
        total_dynamic_bytes += dyn_bytes
        mean_dyn = (dyn_bytes / len(sturns)) if sturns else 0.0
        est_turn_bytes = (session_static or 0) + mean_dyn
        static_share = (
            round(session_static / est_turn_bytes, 4)
            if (session_static is not None and est_turn_bytes > 0)
            else None
        )

        total_compactions += sig.compaction_events
        total_idle_gaps += sig.idle_gaps
        if sig.compaction_source == "measured":
            measured_sessions += 1
        elif sig.compaction_source == "estimated":
            estimated_sessions += 1
        if sig.max_context_window_used is not None:
            max_window_used = (
                sig.max_context_window_used
                if max_window_used is None
                else max(max_window_used, sig.max_context_window_used)
            )

        per_session.append({
            "session_id": session_id,
            "turns": len(sturns),
            "compaction_events": sig.compaction_events,
            "compaction_source": sig.compaction_source or "none",
            "static_context_bytes": session_static,
            "mean_dynamic_bytes_per_turn": round(mean_dyn, 2),
            "estimated_per_turn_input_bytes": round(est_turn_bytes, 2),
            "static_context_share": static_share,
            "context_window_tokens": sig.context_window_tokens,
            "max_context_window_used": sig.max_context_window_used,
            "idle_gaps": sig.idle_gaps,
            "notes": list(sig.notes),
        })

    effective_static = (
        max(observed_static) if observed_static else static_context_bytes
    )
    overall_mean_dyn = (total_dynamic_bytes / total_turns) if total_turns else 0.0
    overall_est_turn = (effective_static or 0) + overall_mean_dyn
    overall_static_share = (
        round(effective_static / overall_est_turn, 4)
        if (effective_static is not None and overall_est_turn > 0)
        else None
    )

    if measured_sessions > 0 and estimated_sessions == 0:
        overall_source = "measured"
    elif estimated_sessions > 0 and measured_sessions == 0:
        overall_source = "estimated"
    elif measured_sessions > 0 and estimated_sessions > 0:
        overall_source = "mixed"
    else:
        overall_source = "none"

    return {
        "adapter": adapter.name,
        "sessions_analyzed": len(per_session),
        "compaction_events": total_compactions,
        "compaction_source": overall_source,
        "measured_sessions": measured_sessions,
        "estimated_sessions": estimated_sessions,
        "context_window_tokens": context_window_tokens,
        "max_context_window_used": max_window_used,
        "idle_gaps": total_idle_gaps,
        "static_context_tax": {
            "static_context_bytes": effective_static,
            "total_dynamic_bytes": total_dynamic_bytes,
            "mean_dynamic_bytes_per_turn": round(overall_mean_dyn, 2),
            "estimated_per_turn_input_bytes": round(overall_est_turn, 2),
            "static_context_share": overall_static_share,
        },
        "per_session": per_session,
    }
