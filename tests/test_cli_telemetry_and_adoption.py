"""unit and integration tests for #1718: CLI telemetry JSONL, adoption rollups, and marker diffs."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_efficiency_dashboard.analysis.cli_telemetry import (
    AED_TELEMETRY_ENV,
    AdoptionGroup,
    compute_cli_telemetry_diff,
    compute_cli_telemetry_rollup,
    load_cli_events,
    render_cli_telemetry_markdown,
)
from agent_efficiency_dashboard.cli.main import main
from agent_efficiency_dashboard.domain.models import ExperimentMarker, MetricPoint

T0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)


def _write_events(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_multihost_glob_dedupe_adoption_compression_and_failures(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    _write_events(
        logs / "host-a.jsonl",
        [
            {"id": "e1", "ts": "2027-01-01T10:00:00Z", "agent": "worker-1", "cmd": "helper pr status", "exit_code": 0, "duration_ms": 50, "raw_bytes": 1000, "shown_bytes": 200, "host": "host-a"},
            {"id": "e2", "ts": "2027-01-01T10:05:00Z", "agent": "worker-1", "cmd": "raw-cli pr view --json", "exit_code": 1, "duration_ms": 120, "raw_bytes": 2000, "shown_bytes": 2000, "host": "host-a"},
            # duplicate of e1 across files
            {"id": "e1", "ts": "2027-01-01T10:00:00Z", "agent": "worker-1", "cmd": "helper pr status", "exit_code": 0, "duration_ms": 50, "raw_bytes": 1000, "shown_bytes": 200, "host": "host-a"},
        ],
    )
    _write_events(
        logs / "host-b.jsonl",
        [
            {"ts": "2027-01-01T10:10:00Z", "agent": "worker-2", "cmd": "helper ci wait", "exit_code": 0, "raw_bytes": 500, "shown_bytes": 100, "host": "host-b", "tool_version": "1.2.3"},
            {"ts": "2027-01-01T10:15:00Z", "agent": "worker-2", "cmd": "raw-cli pr view --json", "exit_code": 1, "raw_bytes": 500, "shown_bytes": 500, "host": "host-b"},
        ],
    )

    events, dupes, warns = load_cli_events([str(logs / "*.jsonl")], include_env=False)
    assert len(events) == 4
    assert dupes == 1
    assert warns == []

    groups = [
        AdoptionGroup(name="pr-helpers", preferred=(r"^helper\b",), raw=(r"^raw-cli\b",)),
    ]
    rollup = compute_cli_telemetry_rollup(events, groups, skipped_duplicates=dupes)
    ov = rollup["overall"]
    assert ov["total_events"] == 4
    assert ov["adoption_preferred"] == 2
    assert ov["adoption_raw"] == 2
    assert ov["adoption_rate"] == pytest.approx(0.5)
    # shown = 200+2000+100+500 = 2800, raw = 1000+2000+500+500 = 4000 -> 0.7
    assert ov["compression_ratio"] == pytest.approx(0.7)
    assert ov["bytes_saved"] == 1200
    assert ov["failure_rate"] == pytest.approx(0.5)
    assert ov["top_failures"][0] == {"command_family": "raw-cli pr", "exit_code": 1, "count": 2}
    assert set(rollup["hosts"]) == {"host-a", "host-b"}

    md = render_cli_telemetry_markdown(rollup)
    assert "# cli telemetry rollup" in md
    assert "pr-helpers" in md
    assert "raw-cli pr" in md


def test_cli_telemetry_env_var_brief_and_marker_diff(tmp_path: Path, monkeypatch, capsys) -> None:
    tel_file = tmp_path / "cli_events.jsonl"
    _write_events(
        tel_file,
        [
            # before marker (hour 10)
            {"id": "b1", "ts": "2027-01-01T10:00:00Z", "agent": "demo", "cmd": "raw-cmd status", "exit_code": 1, "raw_bytes": 1000, "shown_bytes": 1000},
            {"id": "b2", "ts": "2027-01-01T10:10:00Z", "agent": "demo", "cmd": "raw-cmd status", "exit_code": 0, "raw_bytes": 1000, "shown_bytes": 1000},
            # after marker (hour 12)
            {"id": "a1", "ts": "2027-01-01T12:10:00Z", "agent": "demo", "cmd": "helper status", "exit_code": 0, "raw_bytes": 1000, "shown_bytes": 200},
            {"id": "a2", "ts": "2027-01-01T12:20:00Z", "agent": "demo", "cmd": "helper status", "exit_code": 0, "raw_bytes": 1000, "shown_bytes": 200},
        ],
    )
    monkeypatch.setenv(AED_TELEMETRY_ENV, str(tel_file))

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    marker = ExperimentMarker(id="m1", ts=datetime(2027, 1, 1, 11, 0, tzinfo=timezone.utc), project="demo", label="adopt-helper")
    (data_dir / "markers.jsonl").write_text(json.dumps(marker.to_dict()) + "\n", encoding="utf-8")
    (data_dir / "history.jsonl").write_text(
        json.dumps(MetricPoint(ts=datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc), project="demo", metric="tokens", value=100.0, source="t", key="k1").to_dict()) + "\n"
        + json.dumps(MetricPoint(ts=datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc), project="demo", metric="tokens", value=50.0, source="t", key="k2").to_dict()) + "\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "aed.toml"
    cfg_path.write_text(
        f'[telemetry]\npaths = ["{tel_file}"]\n\n'
        '[[adoption]]\nname = "helpers"\npreferred = ["^helper "]\nraw = ["^raw-cmd "]\n',
        encoding="utf-8",
    )

    # aed telemetry CLI (JSON)
    assert main(["telemetry", "--config", str(cfg_path), "--data-dir", str(data_dir), "--json"]) == 0
    tel_out = json.loads(capsys.readouterr().out)
    assert tel_out["env_var"] == "AED_TELEMETRY_PATH"
    assert tel_out["overall"]["total_events"] == 4

    # aed diff --marker includes cli_telemetry_diff in JSON and Markdown
    assert main(["diff", "--config", str(cfg_path), "--data-dir", str(data_dir), "--marker", "m1", "--window", "4h", "--json"]) == 0
    diff_out = json.loads(capsys.readouterr().out)
    td = diff_out["cli_telemetry_diff"]
    assert td["before"]["adoption_rate"] == pytest.approx(0.0)
    assert td["after"]["adoption_rate"] == pytest.approx(1.0)
    assert td["deltas"]["adoption_rate"] == pytest.approx(1.0)
    assert td["deltas"]["compression_ratio"] == pytest.approx(-0.8)
    assert td["deltas"]["failure_rate"] == pytest.approx(-0.5)

    assert main(["diff", "--config", str(cfg_path), "--data-dir", str(data_dir), "--marker", "m1", "--window", "4h"]) == 0
    diff_md = capsys.readouterr().out
    assert "## cli telemetry (diagnostic)" in diff_md

    # aed brief includes cli_telemetry
    assert main(["brief", "--config", str(cfg_path), "--data-dir", str(data_dir)]) == 0
    brief_md = capsys.readouterr().out
    assert "## cli telemetry" in brief_md
