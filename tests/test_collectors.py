"""Tests for built-in collectors: jsonl, csv, command (with token_command), transcripts, command_logs."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent_efficiency_dashboard.collectors.command import CommandCollector
from agent_efficiency_dashboard.collectors.command_logs import CommandLogsCollector
from agent_efficiency_dashboard.collectors.csv import CsvCollector
from agent_efficiency_dashboard.collectors.jsonl import JsonlCollector
from agent_efficiency_dashboard.collectors.registry import CollectorRegistry
from agent_efficiency_dashboard.collectors.transcripts import TranscriptCollector, normalize_error_string
from agent_efficiency_dashboard.config import CollectorConfig, MetricSpec


NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def test_registry_has_all_builtins() -> None:
    reg = CollectorRegistry(load_plugins=False)
    assert {"jsonl", "csv", "command", "transcripts", "command_logs"} <= reg.types()


def test_jsonl_collector_incremental(tmp_path: Path) -> None:
    p = tmp_path / "events.jsonl"
    p.write_text(json.dumps({"id": "1", "ts": "2026-12-25T10:00:00Z", "dur": 12.5}) + "\n", encoding="utf-8")
    cfg = CollectorConfig(
        name="j1",
        type="jsonl",
        project="demo",
        path=str(p),
        id_field="id",
        timestamp_field="ts",
        metrics=(MetricSpec(name="dur_s", field="dur", unit="s"),),
    )
    col = JsonlCollector(cfg)
    r1 = col.collect({}, NOW)
    assert len(r1.points) == 1
    assert r1.points[0].value == 12.5
    r2 = col.collect(r1.cursor, NOW)
    assert len(r2.points) == 0


def test_csv_collector_incremental(tmp_path: Path) -> None:
    p = tmp_path / "rows.csv"
    p.write_text("ts,val\n2026-12-25T10:00:00Z,7\n", encoding="utf-8")
    cfg = CollectorConfig(
        name="c1",
        type="csv",
        project="demo",
        path=str(p),
        timestamp_field="ts",
        metrics=(MetricSpec(name="count", field="val"),),
    )
    col = CsvCollector(cfg)
    r1 = col.collect({}, NOW)
    assert len(r1.points) == 1 and r1.points[0].value == 7.0
    r2 = col.collect(r1.cursor, NOW)
    assert len(r2.points) == 0


def test_command_collector_token_command(tmp_path: Path) -> None:
    cfg = CollectorConfig(
        name="cmd1",
        type="command",
        project="demo",
        command=(
            sys.executable,
            "-c",
            "import json, os; print(json.dumps([{'id':'1','ok': 1 if os.environ.get('GH_TOKEN')=='fresh-tok' else 0}]))",
        ),
        token_command=(sys.executable, "-c", "print('fresh-tok')"),
        token_env="GH_TOKEN",
        id_field="id",
        metrics=(MetricSpec(name="auth_ok", field="ok"),),
    )
    r = CommandCollector(cfg).collect({}, NOW)
    assert len(r.points) == 1
    assert r.points[0].value == 1.0


def test_transcript_collector_loaded_not_used_and_error_sig(tmp_path: Path) -> None:
    tx = {
        "sess-1": {
            "at": "2026-12-25T10:00:00Z",
            "excerpt": "reported=nothing_to_do",
            "recs": [
                {"t": "user", "ts": "2026-12-25T10:00:00Z"},
                {"t": "tu", "n": "Skill", "cmd": json.dumps({"name": "my-unused-tool"})},
                {"t": "tr", "ch": 1200},
                {"t": "tu", "n": "Shell", "cmd": "sleep 5"},
                {"t": "tr", "ch": 80, "err": True, "content": "Error at /tmp/foo/bar.py line 42 sha 1234abcd"},
                {"t": "tu", "n": "Shell", "cmd": "sleep 5"},
                {"t": "tr", "ch": 80, "tb": True},
            ],
        }
    }
    p = tmp_path / "tx.json"
    p.write_text(json.dumps(tx), encoding="utf-8")
    cfg = CollectorConfig(name="tx1", type="transcripts", project="worker-a", path=str(p))
    col = TranscriptCollector(cfg)
    res = col.collect({}, NOW)
    by_metric: dict[str, list] = {}
    for pt in res.points:
        by_metric.setdefault(pt.metric, []).append(pt)

    assert len(by_metric["wakes"]) == 1
    assert len(by_metric["wakes_nothing_to_do"]) == 1
    assert len(by_metric["skill_loads"]) == 1
    assert len(by_metric["skill_loaded_not_used"]) == 1
    assert len(by_metric["poll_calls"]) == 2
    assert len(by_metric["repeat_calls"]) == 1
    assert len(by_metric["failed_results"]) == 1
    assert "error_signature" in by_metric["failed_results"][0].dims
    assert "<path>" in by_metric["failed_results"][0].dims["error_signature"]

    # Idempotent re-run produces 0 points
    res2 = col.collect(res.cursor, NOW)
    assert res2.points == []


def test_normalize_error_string_strips_volatile_tokens() -> None:
    a = normalize_error_string("Failed at /var/tmp/a.py line 12 commit deadbeef123")
    b = normalize_error_string("Failed at /opt/work/b.py line 99 commit cafe0123456")
    assert a == b


def test_command_logs_collector_files_json_and_sqlite(tmp_path: Path) -> None:
    log = tmp_path / "run1.log"
    log.write_text("x" * 20000, encoding="utf-8")
    runs_json = tmp_path / "runs.json"
    runs_json.write_text(
        json.dumps([{"id": "r1", "status": "failed", "bytes_out": 20000, "ts": "2026-12-25T11:00:00Z"}]),
        encoding="utf-8",
    )
    db = tmp_path / "hops.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE hops (exit_code INT, ts TEXT)")
    con.execute("INSERT INTO hops VALUES (0, '2026-12-25T11:00:00Z'), (1, '2026-12-25T11:05:00Z')")
    con.commit()
    con.close()

    cfg = CollectorConfig(
        name="logs1",
        type="command_logs",
        project="worker-a",
        path=str(tmp_path / "*.*"),
        sqlite_path=str(db),
        over_bytes_threshold=16384,
    )
    col = CommandLogsCollector(cfg)
    # Only scan log + json, ignore sqlite file via narrower glob
    cfg2 = CollectorConfig(
        name="logs1",
        type="command_logs",
        project="worker-a",
        path=str(tmp_path / "*.log"),
        sqlite_path=str(db),
        over_bytes_threshold=16384,
    )
    res = CommandLogsCollector(cfg2).collect({}, NOW)
    metrics = [p.metric for p in res.points]
    assert "command_over_threshold" in metrics
    assert "command_failed" in metrics
    res2 = CommandLogsCollector(cfg2).collect(res.cursor, NOW)
    assert res2.points == []



@pytest.mark.parametrize("kind", ["jsonl", "csv"])
@pytest.mark.parametrize("separator", [b"\n", b"\r\n"])
def test_metric_collectors_read_valid_final_records_and_hold_truncated_ones(
    tmp_path: Path, kind: str, separator: bytes
) -> None:
    path = tmp_path / "metrics"
    cfg = CollectorConfig(
        name="metrics",
        type=kind,
        project="demo",
        path=str(path),
        timestamp_field="ts",
        metrics=(MetricSpec(name="count", field="val"),),
    )
    if kind == "jsonl":
        collector = JsonlCollector(cfg)
        header = b""
        first_line = b'{"ts":"2026-12-25T10:00:00Z","val":1}'
        second_line = b'{"ts":"2026-12-25T10:00:00Z","val":2}'
        cut = -1
    else:
        collector = CsvCollector(cfg)
        header = b"ts,val\n"
        first_line = b"2026-12-25T10:00:00Z,1"
        second_line = b'2026-12-25T10:00:00Z,"2"'
        cut = -1

    path.write_bytes(header + first_line)
    first = collector.collect({}, NOW)
    assert [p.value for p in first.points] == [1]
    assert first.cursor["offset"] == path.stat().st_size
    assert collector.collect(first.cursor, NOW).points == []

    with path.open("ab") as fh:
        fh.write(separator + second_line[:cut])
    partial = collector.collect(first.cursor, NOW)
    assert partial.points == []
    assert partial.warnings == []

    with path.open("ab") as fh:
        fh.write(second_line[cut:])
    completed = collector.collect(partial.cursor, NOW)
    assert [p.value for p in completed.points] == [2]
    assert completed.cursor["offset"] == path.stat().st_size
    assert completed.cursor["line"] == 2
    assert collector.collect(completed.cursor, NOW).points == []
