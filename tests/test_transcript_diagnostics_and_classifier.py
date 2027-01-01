"""tests for #1717: TranscriptAdapter normalization, parent_agent rollup, true livelocks, oversized outputs, polling, and 3-way ClassifierAdapter."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_efficiency_dashboard.adapters.classifier import (
    BaseClassifierAdapter,
    ClassificationItem,
    ClassificationResult,
    build_classifier_from_spec,
)
from agent_efficiency_dashboard.adapters.transcript import (
    JsonlTranscriptAdapter,
    TranscriptAdapter,
    build_transcript_registry,
)
from agent_efficiency_dashboard.analysis.transcript_diagnostics import (
    analyze_transcript_turns,
    detect_true_livelocks,
)
from agent_efficiency_dashboard.schemas.records import TranscriptTurnRecord


class _MockThreeWay(BaseClassifierAdapter):
    name = "mock_3way"

    def classify(self, item: ClassificationItem) -> ClassificationResult:
        if "timeout" in item.text:
            return ClassificationResult(verdict="accept", label="semantic_thrash", confidence=0.92, source=self.name)
        if "ambig" in item.text:
            return ClassificationResult(verdict="grey", label="uncertain", confidence=0.50, source=self.name)
        return ClassificationResult(verdict="reject", label="normal_debugging", confidence=0.88, source=self.name)


def _ts(minute: int) -> datetime:
    return datetime(2026, 6, 2, 10, minute, tzinfo=timezone.utc)


def test_jsonl_transcript_adapter_normalization_cursor_and_parent_rollup(tmp_path: Path) -> None:
    p = tmp_path / "sess1.jsonl"
    rows = [
        {
            "session_id": "s-main",
            "agent": "lead",
            "ts": "2026-06-02T10:00:00Z",
            "tool": "shell",
            "command": "pytest /tmp/run_12345/test_a.py",
            "ok": True,
            "result_chars": 250,
        },
        {
            "session_id": "s-sub",
            "agent": "helper-1",
            "parent_agent": "lead",
            "ts": "2026-06-02T10:01:00Z",
            "tool": "shell",
            "command": "pytest /tmp/run_99999/test_a.py",
            "exit_code": 1,
            "stderr": "AssertionError: expected 1 got 2 at /tmp/run_99999/a.py",
            "result_chars": 600,
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    reg = build_transcript_registry()
    adapter = reg.create("jsonl")
    assert isinstance(adapter, TranscriptAdapter)
    assert isinstance(adapter, JsonlTranscriptAdapter)

    batch1 = adapter.read_turns(p)
    assert len(batch1.turns) == 2
    assert batch1.turns[0].cmd_norm == batch1.turns[1].cmd_norm
    assert batch1.turns[1].ok is False
    assert "AssertionError" in batch1.turns[1].err_sig

    # Cursor prevents re-reading already-processed lines
    batch2 = adapter.read_turns(p, cursor=batch1.cursor)
    assert len(batch2.turns) == 0

    diag = analyze_transcript_turns(batch1.turns, rollup_parent=True)
    assert list(diag["by_owner"].keys()) == ["lead"]
    assert diag["by_owner"]["lead"]["turns"] == 2
    assert diag["by_owner"]["lead"]["subagents"] == ["helper-1"]


def test_true_retry_livelock_vs_normal_edit_test_cycle() -> None:
    # Normal edit-test cycle: test fails -> edit -> test fails -> edit -> test fails
    edit_test_turns = [
        TranscriptTurnRecord("s-edit", "dev", _ts(0), tool="shell", cmd_norm="pytest", ok=False, err_sig="AssertionError: a"),
        TranscriptTurnRecord("s-edit", "dev", _ts(1), tool="edit_file", cmd_norm="src/a.py", ok=True),
        TranscriptTurnRecord("s-edit", "dev", _ts(2), tool="shell", cmd_norm="pytest", ok=False, err_sig="AssertionError: b"),
        TranscriptTurnRecord("s-edit", "dev", _ts(3), tool="edit_file", cmd_norm="src/a.py", ok=True),
        TranscriptTurnRecord("s-edit", "dev", _ts(4), tool="shell", cmd_norm="pytest", ok=False, err_sig="AssertionError: c"),
    ]
    assert detect_true_livelocks(edit_test_turns, livelock_repeats=3) == []

    # Unrelated failing commands on the same tool: NOT a true retry livelock
    unrelated_turns = [
        TranscriptTurnRecord("s-unrel", "dev", _ts(0), tool="shell", cmd_norm="git status", ok=False, err_sig="not a git repo"),
        TranscriptTurnRecord("s-unrel", "dev", _ts(1), tool="shell", cmd_norm="pytest", ok=False, err_sig="AssertionError"),
        TranscriptTurnRecord("s-unrel", "dev", _ts(2), tool="shell", cmd_norm="ruff check", ok=False, err_sig="F401 unused"),
    ]
    assert detect_true_livelocks(unrelated_turns, livelock_repeats=3) == []

    # True retry livelock: same (tool, cmd_norm) repeating 3 times consecutively with no edit
    livelock_turns = [
        TranscriptTurnRecord("s-lock", "dev", _ts(0), tool="shell", cmd_norm="curl api/v1", ok=False, err_sig="timeout"),
        TranscriptTurnRecord("s-lock", "dev", _ts(1), tool="shell", cmd_norm="curl api/v1", ok=False, err_sig="timeout"),
        TranscriptTurnRecord("s-lock", "dev", _ts(2), tool="shell", cmd_norm="curl api/v1", ok=False, err_sig="timeout"),
    ]
    locks = detect_true_livelocks(livelock_turns, livelock_repeats=3)
    assert len(locks) == 1
    assert locks[0]["cmd_norm"] == "curl api/v1"
    assert locks[0]["repeats"] == 3


def test_oversized_outputs_polling_and_3way_classifier_with_candidate_log(tmp_path: Path) -> None:
    turns = [
        TranscriptTurnRecord("s1", "dev", _ts(0), tool="shell", cmd_norm="cat big.log", result_chars=8000, ok=True),
        TranscriptTurnRecord("s1", "dev", _ts(1), tool="shell", cmd_norm="gh run status", result_chars=1000, ok=True),
        TranscriptTurnRecord("s1", "dev", _ts(2), tool="shell", cmd_norm="gh run status", result_chars=1000, ok=True),
        TranscriptTurnRecord("s1", "dev", _ts(3), tool="shell", cmd_norm="deploy", result_chars=500, ok=False, err_sig="timeout", txt="timeout waiting"),
        TranscriptTurnRecord("s1", "dev", _ts(4), tool="shell", cmd_norm="build", result_chars=500, ok=False, err_sig="ambig", txt="ambig warning"),
    ]
    cand_log = tmp_path / "transcript_candidates.jsonl"

    # Configured 3-way classifier
    diag = analyze_transcript_turns(
        turns,
        oversized_threshold_chars=4000,
        classifier=_MockThreeWay(),
        classifier_mode="shadow",
        candidate_log_path=cand_log,
    )
    ov = diag["oversized_outputs"]
    assert ov["oversized_count"] == 1
    assert ov["oversized_result_chars"] == 8000
    assert ov["oversized_share"] == round(8000 / 11000, 4)
    assert ov["top_drivers"][0]["cmd_norm"] == "cat big.log"

    pb = diag["poll_breakdown"]
    assert pb["total_poll_calls"] == 2
    assert pb["by_tool_target"][0]["target"] == "gh run status"
    assert pb["by_tool_target"][0]["count"] == 2

    ct = diag["classifier_triage"]
    assert ct["status"] == "configured"
    assert ct["counts"]["accept"] == 1
    assert ct["counts"]["grey"] == 1
    assert len(ct["grey_items"]) == 1
    assert cand_log.exists()
    logged_rows = [json.loads(ln) for ln in cand_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(logged_rows) == 2

    # Unconfigured fallback degrades cleanly with zero errors
    assert build_classifier_from_spec({"type": "deterministic"}) is None
    fb_diag = analyze_transcript_turns(turns, classifier=None, classifier_mode="shadow")
    assert fb_diag["classifier_triage"]["status"] == "fallback"
    assert fb_diag["classifier_triage"]["counts"]["grey"] == 2
