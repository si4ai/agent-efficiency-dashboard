"""normalized transcript diagnostics: parent_agent rollup, true livelocks, oversized outputs, polling, and 3-way classifier (#1717)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from agent_efficiency_dashboard.adapters.classifier import (
    ClassificationItem,
    ClassifierAdapter,
    classify_with_fallback,
)
from agent_efficiency_dashboard.adapters.transcript import (
    normalize_command,
    normalize_error_signature,
    rollup_turns_by_parent,
)
from agent_efficiency_dashboard.clock import iso
from agent_efficiency_dashboard.schemas.records import TranscriptTurnRecord

DEFAULT_OVERSIZED_CHARS = 4000
DEFAULT_POLL_PATTERNS = (
    r"\b(status|poll|watch|wait|sleep|await|check|pending|progress|runs|jobs)\b",
)
_EDIT_TOOLS = frozenset({
    "edit",
    "edit_file",
    "write",
    "write_file",
    "str_replace",
    "strreplace",
    "apply_patch",
    "patch",
    "notebook_edit",
    "create_file",
})


def _is_edit_tool(tool: str) -> bool:
    return tool.strip().lower() in _EDIT_TOOLS


def _turn_cmd(turn: TranscriptTurnRecord) -> str:
    return turn.cmd_norm.strip() or normalize_command(turn.txt)


def _turn_err_sig(turn: TranscriptTurnRecord) -> str:
    if turn.err_sig.strip():
        return turn.err_sig.strip()
    return normalize_error_signature(turn.err) if not turn.ok else ""


def detect_true_livelocks(
    turns: Sequence[TranscriptTurnRecord],
    *,
    livelock_repeats: int = 3,
) -> list[dict[str, Any]]:
    """detect true retry livelocks without flagging normal edit-test cycles.

    a true retry livelock is >= livelock_repeats consecutive failures matching the
    same (tool, cmd_norm) OR the same non-empty (tool, err_sig), with no
    intervening edit/write tool call breaking the loop.
    """
    repeats = max(2, int(livelock_repeats))
    by_session: dict[str, list[TranscriptTurnRecord]] = {}
    for turn in turns:
        by_session.setdefault(turn.session_id, []).append(turn)

    livelocks: list[dict[str, Any]] = []
    for session_id in sorted(by_session):
        ordered = sorted(by_session[session_id], key=lambda t: t.ts)
        run: list[tuple[int, TranscriptTurnRecord, str, str]] = []

        def flush() -> None:
            if len(run) < repeats:
                return
            first_idx, first_turn, first_cmd, first_err = run[0]
            owner = first_turn.parent_agent.strip() or first_turn.agent.strip()
            livelocks.append({
                "kind": "true_retry_livelock",
                "session_id": session_id,
                "agent": first_turn.agent,
                "parent_agent": owner,
                "turn": first_idx,
                "ts": iso(first_turn.ts),
                "tool": first_turn.tool,
                "cmd_norm": first_cmd,
                "err_sig": first_err,
                "repeats": len(run),
            })

        for idx, turn in enumerate(ordered, start=1):
            if not turn.tool:
                continue
            if _is_edit_tool(turn.tool):
                # An intervening edit breaks a retry livelock (normal edit-test cycle).
                flush()
                run = []
                continue
            if turn.ok:
                if run and turn.tool == run[-1][1].tool:
                    flush()
                    run = []
                continue
            cmd = _turn_cmd(turn)
            esig = _turn_err_sig(turn)
            if not run:
                run = [(idx, turn, cmd, esig)]
                continue
            _, prev_turn, prev_cmd, prev_err = run[-1]
            same_tool = turn.tool == prev_turn.tool
            same_cmd = bool(cmd and prev_cmd and cmd == prev_cmd)
            same_err = bool(esig and prev_err and esig == prev_err)
            if same_tool and (same_cmd or same_err):
                run.append((idx, turn, cmd, esig))
            else:
                flush()
                run = [(idx, turn, cmd, esig)]
        flush()

    return livelocks


def _extract_poll_target(turn: TranscriptTurnRecord) -> str:
    cmd = _turn_cmd(turn)
    if cmd:
        return cmd[:80]
    if turn.txt:
        return turn.txt.splitlines()[0].strip()[:80]
    return "(unspecified)"


def analyze_transcript_turns(
    turns: Sequence[TranscriptTurnRecord],
    *,
    rollup_parent: bool = True,
    livelock_repeats: int = 3,
    oversized_threshold_chars: int = DEFAULT_OVERSIZED_CHARS,
    poll_patterns: Sequence[str] | None = None,
    classifier: ClassifierAdapter | None = None,
    classifier_mode: str = "shadow",
    candidate_log_path: str | Path | None = None,
    top_n: int = 10,
) -> dict[str, Any]:
    """compute normalized transcript diagnostics across TranscriptTurnRecord rows."""
    ordered = sorted(turns, key=lambda t: (t.session_id, t.ts))
    threshold = max(1, int(oversized_threshold_chars))
    compiled_polls = [
        re.compile(pat, re.IGNORECASE)
        for pat in (poll_patterns if poll_patterns is not None else DEFAULT_POLL_PATTERNS)
        if pat
    ]

    # 1. Owner / parent_agent rollup
    grouped = (
        rollup_turns_by_parent(ordered)
        if rollup_parent
        else {t.agent: [] for t in ordered}
    )
    if not rollup_parent:
        for t in ordered:
            grouped.setdefault(t.agent, []).append(t)

    by_owner: dict[str, dict[str, Any]] = {}
    for owner in sorted(grouped):
        oturns = grouped[owner]
        subagents = sorted({t.agent for t in oturns if t.agent != owner})
        by_owner[owner] = {
            "turns": len(oturns),
            "sessions": len({t.session_id for t in oturns}),
            "failed_turns": sum(1 for t in oturns if not t.ok),
            "result_chars": sum(t.result_chars for t in oturns),
            "subagents": subagents,
        }

    # 2. Failure-signature grouping by (tool, cmd_norm, err_sig)
    sig_counts: dict[tuple[str, str, str], dict[str, Any]] = {}
    failed_turns: list[TranscriptTurnRecord] = []
    for t in ordered:
        if t.ok:
            continue
        failed_turns.append(t)
        key = (t.tool or "unknown", _turn_cmd(t), _turn_err_sig(t))
        entry = sig_counts.get(key)
        if entry is None:
            sig_counts[key] = {
                "tool": key[0],
                "cmd_norm": key[1],
                "err_sig": key[2],
                "count": 1,
                "sessions": {t.session_id},
            }
        else:
            entry["count"] += 1
            entry["sessions"].add(t.session_id)

    top_failure_signatures = [
        {
            "tool": e["tool"],
            "cmd_norm": e["cmd_norm"],
            "err_sig": e["err_sig"],
            "count": e["count"],
            "sessions": len(e["sessions"]),
        }
        for e in sorted(
            sig_counts.values(),
            key=lambda x: (-x["count"], x["tool"], x["cmd_norm"], x["err_sig"]),
        )[:top_n]
    ]

    # 3. True retry livelocks (distinct from edit-test cycles)
    true_livelocks = detect_true_livelocks(ordered, livelock_repeats=livelock_repeats)

    # 4. Oversized-output breakdown (>= threshold chars)
    total_chars = sum(t.result_chars for t in ordered)
    oversized_chars = 0
    oversized_count = 0
    driver_map: dict[tuple[str, str], dict[str, Any]] = {}
    for t in ordered:
        if t.result_chars < threshold:
            continue
        oversized_count += 1
        oversized_chars += t.result_chars
        dkey = (t.tool or "unknown", _turn_cmd(t))
        drv = driver_map.get(dkey)
        if drv is None:
            driver_map[dkey] = {
                "tool": dkey[0],
                "cmd_norm": dkey[1],
                "count": 1,
                "total_chars": t.result_chars,
                "max_chars": t.result_chars,
            }
        else:
            drv["count"] += 1
            drv["total_chars"] += t.result_chars
            if t.result_chars > drv["max_chars"]:
                drv["max_chars"] = t.result_chars

    top_oversized_drivers = [
        {
            **d,
            "share": round(d["total_chars"] / total_chars, 4) if total_chars > 0 else 0.0,
        }
        for d in sorted(
            driver_map.values(),
            key=lambda x: (-x["total_chars"], -x["count"], x["tool"], x["cmd_norm"]),
        )[:top_n]
    ]

    # 5. Polling breakdown by tool and target
    tool_turns = [t for t in ordered if t.tool]
    poll_map: dict[tuple[str, str], int] = {}
    total_polls = 0
    for t in tool_turns:
        probe = f"{t.tool} {_turn_cmd(t)}"
        if any(rx.search(probe) for rx in compiled_polls):
            total_polls += 1
            pkey = (t.tool, _extract_poll_target(t))
            poll_map[pkey] = poll_map.get(pkey, 0) + 1

    poll_by_tool_target = [
        {
            "tool": tool,
            "target": target,
            "count": count,
            "share": round(count / total_polls, 4) if total_polls > 0 else 0.0,
        }
        for (tool, target), count in sorted(
            poll_map.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        )[:top_n]
    ]

    # 6. Optional 3-way ClassifierAdapter for unresolved/ambiguous failures
    livelock_sessions = {(lv["session_id"], lv["tool"], lv["cmd_norm"]) for lv in true_livelocks}
    ambiguous_items: list[ClassificationItem] = []
    for idx, t in enumerate(failed_turns):
        cmd = _turn_cmd(t)
        if (t.session_id, t.tool, cmd) in livelock_sessions:
            continue
        ambiguous_items.append(
            ClassificationItem(
                item_id=f"{t.session_id}:{idx}:{t.tool}",
                domain="transcript_diagnostics",
                text=f"tool={t.tool} cmd={cmd} err={_turn_err_sig(t)} txt={t.txt[:200]}",
                features={"tool": t.tool, "cmd_norm": cmd, "result_chars": t.result_chars},
                status_quo_label="normal_debugging",
            )
        )

    triage_counts = {"accept": 0, "reject": 0, "grey": 0}
    grey_items: list[dict[str, Any]] = []
    triage_status = "off"
    if classifier_mode != "off" and ambiguous_items:
        results = classify_with_fallback(
            classifier,
            ambiguous_items,
            candidate_log_path=candidate_log_path,
        )
        triage_status = "configured" if classifier is not None else "fallback"
        for item, res in zip(ambiguous_items, results):
            triage_counts[res.verdict] = triage_counts.get(res.verdict, 0) + 1
            if res.verdict == "grey":
                grey_items.append({
                    "item_id": item.item_id,
                    "label": res.label,
                    "confidence": res.confidence,
                    "source": res.source,
                })
    elif classifier_mode != "off":
        triage_status = "configured" if classifier is not None else "fallback"

    return {
        "total_turns": len(ordered),
        "failed_turns": len(failed_turns),
        "rollup_parent": rollup_parent,
        "by_owner": by_owner,
        "top_failure_signatures": top_failure_signatures,
        "true_livelocks": true_livelocks,
        "true_livelock_count": len(true_livelocks),
        "oversized_outputs": {
            "threshold_chars": threshold,
            "total_result_chars": total_chars,
            "oversized_result_chars": oversized_chars,
            "oversized_count": oversized_count,
            "oversized_share": round(oversized_chars / total_chars, 4) if total_chars > 0 else 0.0,
            "top_drivers": top_oversized_drivers,
        },
        "poll_breakdown": {
            "total_tool_calls": len(tool_turns),
            "total_poll_calls": total_polls,
            "poll_share": round(total_polls / len(tool_turns), 4) if tool_turns else 0.0,
            "by_tool_target": poll_by_tool_target,
        },
        "classifier_triage": {
            "mode": classifier_mode,
            "status": triage_status,
            "evaluated": len(ambiguous_items) if classifier_mode != "off" else 0,
            "counts": triage_counts,
            "grey_items": grey_items[:top_n],
        },
    }
