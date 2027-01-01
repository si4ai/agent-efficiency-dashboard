"""contract tests for layer 1 canonical JSONL record schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent_efficiency_dashboard.schemas import (
    RECORD_TYPES,
    CiRunRecord,
    CliEventRecord,
    OutcomeRecord,
    SchemaValidationError,
    SpendRecord,
    TranscriptTurnRecord,
    append_jsonl_records,
    dump_jsonl,
    load_jsonl_records,
    parse_record,
)

T0 = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
T1 = datetime(2027, 1, 1, 12, 30, 0, tzinfo=timezone.utc)
T2 = datetime(2027, 1, 1, 13, 0, 0, tzinfo=timezone.utc)


def test_record_types_registry_covers_all_five_canonical_schemas() -> None:
    assert set(RECORD_TYPES) == {
        "spend",
        "outcome",
        "ci_run",
        "transcript_turn",
        "cli_event",
    }


def test_spend_record_round_trip_and_validation() -> None:
    rec = SpendRecord(
        id="sp-1",
        ts=T0,
        project="demo",
        metric="tokens",
        value=1234.5,
        unit="tokens",
        spend_source="gauge_delta",
        dims={"agent": "worker"},
    )
    parsed = parse_record("spend", rec.to_dict())
    assert parsed == rec
    assert rec.to_dict()["record_kind"] == "spend"

    with pytest.raises(SchemaValidationError, match="spend_source"):
        SpendRecord(
            id="sp-bad",
            ts=T0,
            project="demo",
            metric="tokens",
            value=10.0,
            spend_source="bogus",
        )

    with pytest.raises(SchemaValidationError, match="missing required field: id"):
        SpendRecord.from_dict({"ts": "2027-01-01T12:00:00Z", "project": "p", "metric": "m", "value": 1})


def test_outcome_record_round_trip_with_stage_timestamps() -> None:
    rec = OutcomeRecord(
        id="out-1",
        ts=T2,
        project="demo",
        kind="release",
        verified=True,
        reopened_or_reverted=False,
        started_at=T0,
        pr_opened_at=T1,
        ci_active_s=45.5,
        merged_at=T2,
        released_at=T2,
        verified_at=T2,
        ref="v1.0.0",
    )
    parsed = parse_record("outcome", rec.to_dict())
    assert parsed == rec

    with pytest.raises(SchemaValidationError, match="ci_active_s"):
        OutcomeRecord(id="out-bad", ts=T0, project="demo", kind="release", ci_active_s=-1.0)


def test_ci_run_record_round_trip_and_validation() -> None:
    rec = CiRunRecord(
        id="ci-100",
        ts=T0,
        project="demo",
        workflow="ci",
        branch="main",
        conclusion="failure",
        duration_s=120.5,
        queue_wait_s=12.0,
        reused_or_skipped=False,
        failure_class="infra_flake",
    )
    parsed = parse_record("ci_run", rec.to_dict())
    assert parsed == rec

    with pytest.raises(SchemaValidationError, match="duration_s"):
        CiRunRecord(
            id="ci-bad",
            ts=T0,
            project="demo",
            workflow="ci",
            branch="main",
            conclusion="success",
            duration_s=-5.0,
        )


def test_transcript_turn_record_round_trip_with_harness_fields() -> None:
    rec = TranscriptTurnRecord(
        session_id="sess-1",
        agent="sub-worker",
        parent_agent="lead-agent",
        ts=T0,
        tool="shell",
        cmd_norm="pytest -q",
        result_chars=512,
        ok=True,
        context_window_tokens=128000,
        context_window_used=42000,
        static_context_bytes=8192,
        compaction_event=True,
        compaction_source="measured",
        input_tokens=42000,
        output_tokens=300,
    )
    parsed = parse_record("transcript_turn", rec.to_dict())
    assert parsed == rec

    with pytest.raises(SchemaValidationError, match="compaction_source"):
        TranscriptTurnRecord(
            session_id="sess-1",
            agent="worker",
            ts=T0,
            compaction_source="guessed",
        )


def test_cli_event_record_round_trip_and_jsonl_io(tmp_path: Path) -> None:
    rec = CliEventRecord(
        id="cli-1",
        ts=T0,
        agent="worker",
        cmd="tool status --json",
        exit_code=0,
        duration_ms=42.5,
        raw_bytes=4096,
        shown_bytes=1024,
        host="box-01",
    )
    text = dump_jsonl([rec])
    assert text.endswith("\n")

    out_path = tmp_path / "telemetry" / "cli_events.jsonl"
    written = append_jsonl_records(out_path, [rec])
    assert written == 1
    loaded = load_jsonl_records(out_path, "cli_event")
    assert loaded == [rec]

    with pytest.raises(SchemaValidationError, match="unknown record kind"):
        parse_record("nonexistent", {})
