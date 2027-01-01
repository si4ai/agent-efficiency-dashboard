"""contract tests for layer 2 adapter interfaces, fallbacks, and registries."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_efficiency_dashboard.adapters import (
    AdapterRegistrationError,
    AdapterRegistry,
    BaseClassifierAdapter,
    CandidateLogger,
    ClassificationItem,
    ClassificationResult,
    ClassifierAdapter,
    DedupeLedger,
    DeterministicFallbackClassifier,
    DeterministicHarnessAdapter,
    ForgeAdapter,
    HarnessAdapter,
    IngestAdapter,
    JsonlIngestAdapter,
    NoOpForgeAdapter,
    NoOpIngestAdapter,
    NoOpTranscriptAdapter,
    TranscriptAdapter,
    build_classifier_registry,
    build_forge_registry,
    build_harness_registry,
    build_ingest_registry,
    build_transcript_registry,
    classify_with_fallback,
    rollup_turns_by_parent,
)
from agent_efficiency_dashboard.schemas import OutcomeRecord, TranscriptTurnRecord, append_jsonl_records

T0 = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_adapter_registry_register_create_and_missing() -> None:
    reg: AdapterRegistry[object] = AdapterRegistry(kind="demo")
    reg.register("alpha", lambda x=1: {"v": x})
    assert "alpha" in reg
    assert reg.names() == ("alpha",)
    assert reg.create("alpha", x=7) == {"v": 7}

    with pytest.raises(AdapterRegistrationError, match="unknown demo adapter"):
        reg.create("missing")


def test_forge_adapter_protocol_and_noop_fallback() -> None:
    reg = build_forge_registry()
    forge = reg.create("noop")
    assert isinstance(forge, ForgeAdapter)
    assert isinstance(forge, NoOpForgeAdapter)

    cursor = {"page": 2}
    assert forge.fetch_pull_requests("demo", cursor=cursor).records == []
    assert forge.fetch_releases("demo", cursor=cursor).cursor == cursor
    assert forge.fetch_issues("demo").records == []
    assert forge.fetch_ci_runs("demo").records == []


def test_transcript_adapter_noop_and_parent_agent_rollup() -> None:
    reg = build_transcript_registry()
    adapter = reg.create("noop")
    assert isinstance(adapter, TranscriptAdapter)
    assert isinstance(adapter, NoOpTranscriptAdapter)
    assert adapter.read_turns("/nonexistent").turns == []

    turns = [
        TranscriptTurnRecord(session_id="s1", agent="lead", ts=T0),
        TranscriptTurnRecord(session_id="s1", agent="helper-1", parent_agent="lead", ts=T0 + timedelta(seconds=5)),
        TranscriptTurnRecord(session_id="s2", agent="solo", ts=T0 + timedelta(seconds=10)),
    ]
    rolled = rollup_turns_by_parent(turns)
    assert set(rolled) == {"lead", "solo"}
    assert len(rolled["lead"]) == 2
    assert len(rolled["solo"]) == 1


def test_harness_adapter_measured_and_estimated_compaction() -> None:
    reg = build_harness_registry()
    harness = reg.create("deterministic")
    assert isinstance(harness, HarnessAdapter)
    assert isinstance(harness, DeterministicHarnessAdapter)

    # Empty fallback
    empty = harness.extract_signals([])
    assert empty.compaction_events == 0
    assert empty.compaction_source == ""

    # Measured drop in context_window_used plus idle gap (>15 min)
    measured_turns = [
        TranscriptTurnRecord(
            session_id="s1",
            agent="worker",
            ts=T0,
            context_window_tokens=100000,
            context_window_used=80000,
            static_context_bytes=4096,
        ),
        TranscriptTurnRecord(
            session_id="s1",
            agent="worker",
            ts=T0 + timedelta(minutes=20),
            context_window_tokens=100000,
            context_window_used=20000,
            static_context_bytes=4096,
        ),
    ]
    sig = harness.extract_signals(measured_turns)
    assert sig.compaction_events == 1
    assert sig.compaction_source == "measured"
    assert sig.static_context_bytes == 4096
    assert sig.idle_gaps == 1

    # Estimated compaction when raw token usage is absent
    est_turns = [
        TranscriptTurnRecord(session_id="s2", agent="worker", ts=T0, result_chars=3000),
        TranscriptTurnRecord(session_id="s2", agent="worker", ts=T0 + timedelta(seconds=10), result_chars=3000),
    ]
    est_sig = harness.extract_signals(est_turns, context_window_tokens=1000)
    assert est_sig.compaction_events == 1
    assert est_sig.compaction_source == "estimated"


def test_ingest_adapter_cursor_and_dedupe_ledger(tmp_path: Path) -> None:
    reg = build_ingest_registry()
    noop = reg.create("noop")
    assert isinstance(noop, IngestAdapter)
    assert isinstance(noop, NoOpIngestAdapter)
    assert noop.ingest(tmp_path / "missing.jsonl").records == []

    # Bounded DedupeLedger eviction
    ledger = DedupeLedger(max_seen_ids=2)
    assert ledger.mark("a") is True
    assert ledger.mark("a") is False
    assert ledger.mark("b") is True
    assert ledger.mark("c") is True
    assert ledger.contains("a") is False
    assert ledger.contains("b") is True
    assert ledger.contains("c") is True

    # JsonlIngestAdapter incremental read + dedupe + malformed line tolerance
    path = tmp_path / "outcomes.jsonl"
    r1 = OutcomeRecord(id="o-1", ts=T0, project="demo", kind="release")
    r2 = OutcomeRecord(id="o-2", ts=T0 + timedelta(minutes=1), project="demo", kind="release")
    append_jsonl_records(path, [r1, r2])

    ingester = JsonlIngestAdapter(record_kind="outcome")
    res1 = ingester.ingest(path)
    assert res1.records == [r1, r2]
    assert res1.skipped_duplicates == 0
    assert res1.parse_errors == 0

    # Append a duplicate of r2, one invalid line, and a new r3
    r3 = OutcomeRecord(id="o-3", ts=T0 + timedelta(minutes=2), project="demo", kind="release")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(r2.to_dict()) + "\n")
        fh.write("{not valid json\n")
        fh.write(json.dumps(r3.to_dict()) + "\n")

    res2 = ingester.ingest(path, cursor=res1.cursor)
    assert res2.records == [r3]
    assert res2.skipped_duplicates == 1
    assert res2.parse_errors == 1


class _StubClassifier(BaseClassifierAdapter):
    name = "stub"

    def classify(self, item: ClassificationItem) -> ClassificationResult:
        if "timeout" in item.text:
            return ClassificationResult(verdict="accept", label="infra_flake", confidence=0.95, source=self.name)
        return ClassificationResult(verdict="grey", label="unknown", confidence=0.4, source=self.name)


class _BrokenClassifier(BaseClassifierAdapter):
    name = "broken"

    def classify(self, item: ClassificationItem) -> ClassificationResult:
        raise RuntimeError("backend down")


def test_classifier_adapter_3way_contract_fallback_and_anonymized_logging(tmp_path: Path) -> None:
    reg = build_classifier_registry()
    fb = reg.create("deterministic_fallback")
    assert isinstance(fb, ClassifierAdapter)
    assert isinstance(fb, DeterministicFallbackClassifier)

    with pytest.raises(ValueError, match="verdict"):
        ClassificationResult(verdict="maybe", label="x", confidence=0.5)
    with pytest.raises(ValueError, match="confidence"):
        ClassificationResult(verdict="accept", label="x", confidence=1.5)

    items = [
        ClassificationItem(
            item_id="secret-id-42",
            domain="ci_failure",
            text="runner timeout after 600s",
            status_quo_label="code_test",
        ),
        ClassificationItem(
            item_id="secret-id-43",
            domain="ci_failure",
            text="ambiguous log line",
            status_quo_label="unknown",
        ),
    ]

    log_path = tmp_path / "candidates.jsonl"
    results = classify_with_fallback(_StubClassifier(), items, candidate_log_path=log_path)
    assert [r.verdict for r in results] == ["accept", "grey"]
    assert results[0].label == "infra_flake"

    # Verify candidate log is anonymized (no raw item_id or text persisted)
    raw_log = log_path.read_text(encoding="utf-8")
    assert "secret-id-42" not in raw_log
    assert "runner timeout" not in raw_log
    rows = [json.loads(line) for line in raw_log.splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["verdict"] == "accept"
    assert len(rows[0]["item_hash"]) == 16
    assert len(rows[0]["text_hash"]) == 16

    # Unconfigured (None) and broken adapter both fail open to deterministic fallback
    none_res = classify_with_fallback(None, items)
    assert all(r.verdict == "grey" and r.source == "deterministic_fallback" for r in none_res)
    assert none_res[0].label == "code_test"

    broken_res = classify_with_fallback(_BrokenClassifier(), items)
    assert all(r.verdict == "grey" and r.source == "deterministic_fallback" for r in broken_res)
