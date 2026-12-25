"""Tests for TranscriptCollector across flat, compact, and nested transcript shapes."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from agent_efficiency_dashboard.collectors.transcripts import TranscriptCollector, normalize_record
from agent_efficiency_dashboard.config import CollectorConfig


NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def _collect(tmp_path: Path, payload: object, name: str = "tx.json"):
    p = tmp_path / name
    if name.endswith(".jsonl"):
        p.write_text("\n".join(json.dumps(row) for row in payload) + "\n", encoding="utf-8")
    else:
        p.write_text(json.dumps(payload), encoding="utf-8")
    cfg = CollectorConfig(name="tx", type="transcripts", project="desk-a", path=str(p))
    res = TranscriptCollector(cfg).collect({}, NOW)
    counts: Counter = Counter()
    for pt in res.points:
        counts[pt.metric] += pt.value
    return res, counts


def test_compact_recs_shape_extracts_tool_skill_and_failure_metrics(tmp_path: Path) -> None:
    payload = [
        {"p": 1, "k": "text", "n": "", "role": "user", "len": 40, "trig": "routine"},
        {"p": 2, "k": "use", "n": "skill", "role": "assistant", "len": 30, "skill": "desk-helper"},
        {"p": 3, "k": "result", "n": "skill", "role": "tool", "len": 900, "exit": [], "flags": []},
        {"p": 4, "k": "use", "n": "shell_tool", "role": "assistant", "len": 50, "cmd": json.dumps({"command": "desk-helper run"})},
        {"p": 5, "k": "result", "n": "shell_tool", "role": "tool", "len": 120, "exit": [1], "flags": ["shell_nonzero", "traceback"]},
        {"p": 6, "k": "use", "n": "shell_tool", "role": "assistant", "len": 20, "cmd": json.dumps({"command": "sleep 5"})},
        {"p": 7, "k": "result", "n": "shell_tool", "role": "tool", "len": 10, "exit": [0], "flags": ["truncated"]},
        {"p": 8, "k": "use", "n": "shell_tool", "role": "assistant", "len": 20, "cmd": json.dumps({"command": "sleep 5"})},
        {"p": 9, "k": "result", "n": "shell_tool", "role": "tool", "len": 10, "exit": [], "flags": []},
        {"p": 10, "k": "text", "n": "", "role": "assistant", "len": 12},
    ]
    res, counts = _collect(tmp_path, payload)
    assert res.warnings == []
    assert counts["tool_calls"] == 4
    assert counts["result_chars"] == 1040
    assert counts["failed_results"] == 1
    assert counts["tracebacks"] == 1
    assert counts["truncated_results"] == 1
    assert counts["poll_calls"] == 2
    assert counts["repeat_calls"] == 1
    assert counts["skill_loads"] == 1
    assert counts["skill_result_chars"] == 900
    assert counts["wakes"] == 1
    assert counts["skill_loaded_not_used"] == 0
    skills = {pt.dims.get("skill") for pt in res.points if pt.metric == "skill_loads"}
    assert skills == {"desk-helper"}


def test_compact_run_map_keeps_nothing_to_do_wakes(tmp_path: Path) -> None:
    payload = {
        "run-1": {
            "at": "2026-12-25T10:00:00Z",
            "excerpt": "routine wake reported=nothing_to_do",
            "recs": [
                {"p": 1, "k": "text", "n": "", "role": "user", "len": 10},
                {"p": 2, "k": "use", "n": "shell_tool", "role": "assistant", "len": 5, "cmd": "{\"command\":\"ls\"}"},
                {"p": 3, "k": "result", "n": "shell_tool", "role": "tool", "len": 7, "exit": [], "flags": []},
            ],
        },
        "run-2": {
            "at": "2026-12-25T11:00:00Z",
            "excerpt": "reported=done",
            "recs": [{"p": 1, "k": "use", "n": "read_tool", "role": "assistant", "len": 5}],
        },
    }
    _, counts = _collect(tmp_path, payload)
    assert counts["wakes_nothing_to_do"] == 1
    assert counts["tool_calls"] == 2
    assert counts["result_chars"] == 7


def test_nested_chat_blocks_tool_use_and_tool_result(tmp_path: Path) -> None:
    rows = [
        {"type": "user", "timestamp": "2026-12-25T10:00:00Z", "message": {"role": "user", "content": "start"}},
        {
            "type": "assistant",
            "timestamp": "2026-12-25T10:00:01Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "a", "name": "skill", "input": {"skill": "review-kit"}}],
            },
        },
        {
            "type": "user",
            "timestamp": "2026-12-25T10:00:02Z",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": "skill body"}]}],
            },
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "b", "name": "bash_tool", "input": {"command": "make"}}],
            },
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "b",
                        "is_error": True,
                        "content": "traceback (most recent call last):\n  boom",
                    }
                ],
            },
        },
    ]
    res, counts = _collect(tmp_path, rows, name="nested.jsonl")
    assert counts["tool_calls"] == 2
    assert counts["skill_loads"] == 1
    assert counts["result_chars"] == len("skill body") + len("traceback (most recent call last):\n  boom")
    assert counts["skill_result_chars"] == len("skill body")
    assert counts["failed_results"] == 1
    assert counts["wakes"] == 1
    loads = [pt for pt in res.points if pt.metric == "skill_loads"]
    assert loads[0].dims["skill"] == "review-kit"
    assert loads[0].ts == datetime(2026, 12, 25, 10, 0, 1, tzinfo=timezone.utc)


def test_openai_style_tool_calls_and_tool_role_results(tmp_path: Path) -> None:
    payload = {
        "messages": [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "shell", "arguments": "{\"command\": \"false\"}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "exit status 1", "exit_code": 1},
        ]
    }
    _, counts = _collect(tmp_path, payload)
    assert counts["tool_calls"] == 1
    assert counts["failed_results"] == 1
    assert counts["result_chars"] == len("exit status 1")
    assert counts["wakes"] == 1


def test_flat_event_shape_still_supported(tmp_path: Path) -> None:
    payload = {
        "sess": {
            "at": "2026-12-25T10:00:00Z",
            "recs": [
                {"t": "user"},
                {"t": "tu", "n": "shell_tool", "cmd": "ls"},
                {"t": "tr", "ch": 50, "err": True, "content": "bad"},
            ],
        }
    }
    _, counts = _collect(tmp_path, payload)
    assert counts["tool_calls"] == 1
    assert counts["result_chars"] == 50
    assert counts["failed_results"] == 1
    assert counts["wakes"] == 1


def test_normalize_record_is_vendor_neutral() -> None:
    assert [e["t"] for e in normalize_record({"k": "use", "role": "assistant", "n": "shell_tool"})] == ["tu"]
    assert [e["t"] for e in normalize_record({"k": "result", "role": "tool", "n": "shell_tool"})] == ["tr"]
    assert [e["t"] for e in normalize_record({"k": "text", "role": "user"})] == ["user"]
    assert normalize_record({"k": "text", "role": "assistant"})[0].get("t") is None
    blocks = normalize_record(
        {"role": "assistant", "content": [{"type": "text", "text": "x"}, {"type": "tool_use", "name": "read_tool"}]}
    )
    assert [e["t"] for e in blocks] == ["tu"]
