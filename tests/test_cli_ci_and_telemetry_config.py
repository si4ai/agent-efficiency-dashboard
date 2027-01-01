"""CLI integration tests for configured CI ingest and environment-only telemetry."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from agent_efficiency_dashboard.adapters import github_forge
from agent_efficiency_dashboard.cli.main import main
from agent_efficiency_dashboard.domain.models import ExperimentMarker


def _common(tmp_path: Path, text: str = "") -> list[str]:
    cfg = tmp_path / "aed.toml"
    cfg.write_text(text, encoding="utf-8")
    return ["--config", str(cfg), "--data-dir", str(tmp_path / "data"), "--json"]


def _run(args: list[str], common: list[str], capsys) -> dict[str, Any]:
    assert main(args + common) == 0
    return json.loads(capsys.readouterr().out)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _ci_config(tmp_path: Path, mode: str = "active", behavior: str = "ok") -> str:
    script = tmp_path / "classifier.py"
    calls = tmp_path / "calls.jsonl"
    response = {
        "fail": "sys.exit(3)",
        "invalid": "print('not json')",
    }.get(
        behavior,
        """print(json.dumps({'decision': 'accept', 'label': 'infra_flake', 'confidence': 0.9}))""",
    )
    script.write_text(
        "\n".join([
            "import json, sys",
            "data = json.loads(sys.stdin.read())",
            f"with open({str(calls)!r}, 'a', encoding='utf-8') as fh:",
            "    fh.write(json.dumps(data) + '\\n')",
            response,
            "",
        ]),
        encoding="utf-8",
    )
    if behavior == "unsupported":
        classifier = 'type = "missing-classifier"\n'
    elif behavior == "missing-plugin":
        classifier = 'type = "plugin"\nplugin = "missing-plugin"\n'
    elif behavior == "incomplete":
        classifier = 'type = "command"\n'
    else:
        command = [sys.executable, str(script)]
        if behavior == "missing-command":
            command = [str(tmp_path / "no-such-classifier")]
        classifier = f'type = "command"\ncommand = {json.dumps(command)}\n'
    return (
        '[ci]\nreused_patterns = ["^reused-build"]\nreused_conclusions = ["cancelled"]\n\n'
        f'[classifier]\n{classifier}mode = "{mode}"\n'
        f'candidate_log = {json.dumps(str(tmp_path / "candidates.jsonl"))}\n'
    )


@pytest.fixture
def github_runs(monkeypatch):
    runs = []
    specs = [
        (1, "reused-build", "success", "finished"),
        (2, "build", "failure", "unexpected stop"),
        (3, "build", "failure", "SyntaxError detected"),
        (4, "build", "cancelled", "finished"),
    ]
    for idx, (rid, name, conclusion, detail) in enumerate(specs):
        ts = f"2027-01-01T10:0{idx}:00Z"
        runs.append({
            "id": rid,
            "name": name,
            "head_branch": "main",
            "conclusion": conclusion,
            "conclusion_detail": detail,
            "created_at": ts,
            "run_started_at": ts,
            "updated_at": ts,
        })

    def fetch(endpoint, params=None):
        assert endpoint == "repos/example/project/actions/runs"
        return {"workflow_runs": runs}

    monkeypatch.setattr(github_forge, "_default_github_fetcher", fetch)
    monkeypatch.delenv("AED_TELEMETRY_PATH", raising=False)


@pytest.mark.parametrize(
    "configured,mode,behavior",
    [
        (False, "active", "ok"),
        (True, "active", "ok"),
        (False, "shadow", "ok"),
        (True, "shadow", "ok"),
        (False, "off", "ok"),
        (False, "active", "fail"),
        (True, "shadow", "invalid"),
        (False, "active", "missing-command"),
        (False, "active", "unsupported"),
        (False, "shadow", "missing-plugin"),
        (True, "active", "incomplete"),
    ],
)
def test_cli_ci_ingest_uses_configured_classifier_and_reuse(
    tmp_path: Path, capsys, github_runs, configured: bool, mode: str, behavior: str
) -> None:
    text = _ci_config(tmp_path, mode, behavior)
    if configured:
        text += (
            '\n[[ingest]]\nname = "ci"\ntype = "github"\nrecord_kind = "ci_run"\n'
            'project = "demo"\nrepo = "example/project"\n'
        )
    common = _common(tmp_path, text)
    args = ["ingest"] if configured else [
        "ingest", "--type", "github", "--kind", "ci_run",
        "--repo", "example/project", "--project", "demo",
    ]
    out = _run(args, common, capsys)
    assert out["records_added"] == 4
    assert out["parse_errors"] == 0

    recs = {r["id"].rsplit(":", 1)[-1]: r for r in _jsonl(tmp_path / "data" / "ci_runs.jsonl")}
    assert [recs[k]["reused_or_skipped"] for k in ("1", "2", "3", "4")] == [True, False, False, True]
    assert recs["1"]["failure_class"] == "none"
    assert recs["3"]["failure_class"] == "code_failure"
    assert "classifier_verdict" not in recs["1"].get("dims", {})
    assert "classifier_verdict" not in recs["3"].get("dims", {})

    unresolved = recs["2"]
    calls = _jsonl(tmp_path / "calls.jsonl")
    logged = _jsonl(tmp_path / "candidates.jsonl")
    if mode == "off":
        assert unresolved["failure_class"] == "unknown"
        assert "classifier_verdict" not in unresolved.get("dims", {})
        assert calls == []
        assert logged == []
    elif behavior == "ok":
        assert unresolved["failure_class"] == ("infra_flake" if mode == "active" else "unknown")
        assert unresolved["dims"]["classifier_verdict"] == "accept"
        assert unresolved["dims"]["classifier_label"] == "infra_flake"
        assert [c["item_id"] for c in calls] == ["gh:run:example/project:2"]
        assert len(logged) == 1
        assert logged[0]["domain"] == "ci_failure_class"
        assert logged[0]["label"] == "infra_flake"
    else:
        assert unresolved["failure_class"] == "unknown"
        if behavior in ("unsupported", "missing-plugin", "incomplete"):
            assert any("classifier" in w for w in out["per_source"][0]["warnings"])
        else:
            assert unresolved["dims"]["classifier_verdict"] == "grey"

    _run(["brief"], common, capsys)
    _run(["render"], common, capsys)


@pytest.mark.parametrize("kind", ["jsonl", "jsonl_map"])
def test_cli_file_ci_ingest_uses_configured_classifier_and_reuse(
    tmp_path: Path, capsys, monkeypatch, kind: str
) -> None:
    monkeypatch.delenv("AED_TELEMETRY_PATH", raising=False)
    common = _common(tmp_path, _ci_config(tmp_path, "active"))
    rows = [
        {
            "id": rid,
            "ts": "2027-01-01T10:00:00Z",
            "project": "demo",
            "workflow": workflow,
            "branch": "main",
            "conclusion": "failure",
            "duration_s": 10,
            "failure_class": failure_class,
        }
        for rid, workflow, failure_class in [
            ("a", "reused-build", ""),
            ("b", "build", "unknown"),
            ("c", "build", "rate_limit"),
        ]
    ]
    path = tmp_path / "input.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = _run(
        ["ingest", "--type", kind, "--kind", "ci_run", "--path", str(path), "--project", "demo"],
        common,
        capsys,
    )
    assert out["records_added"] == 3
    recs = {r["id"]: r for r in _jsonl(tmp_path / "data" / "ci_runs.jsonl")}
    assert recs["a"]["reused_or_skipped"] is True
    assert recs["a"]["failure_class"] == "infra_flake"
    assert recs["b"]["reused_or_skipped"] is False
    assert recs["b"]["failure_class"] == "infra_flake"
    assert recs["c"]["failure_class"] == "rate_limit"


def test_cli_reports_read_environment_only_telemetry(tmp_path: Path, monkeypatch, capsys) -> None:
    common = _common(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    marker = ExperimentMarker(
        id="m1",
        ts=datetime(2027, 1, 1, 11, 0, tzinfo=timezone.utc),
        project="demo",
        label="telemetry",
    )
    (data_dir / "markers.jsonl").write_text(json.dumps(marker.to_dict()) + "\n", encoding="utf-8")

    tel_file = tmp_path / "external-events.jsonl"
    rows = [
        {"id": "e1", "ts": "2027-01-01T10:00:00Z", "agent": "demo", "cmd": "helper status", "exit_code": 0},
        {"id": "e2", "ts": "2027-01-01T12:00:00Z", "agent": "demo", "cmd": "helper status", "exit_code": 1},
    ]
    rows.append(dict(rows[0]))
    tel_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    commands = [
        ["brief"],
        ["render"],
        ["diff", "--marker", "m1", "--window", "4h"],
    ]

    monkeypatch.setenv("AED_TELEMETRY_PATH", str(tel_file))
    brief = _run(commands[0], common, capsys)
    render = _run(commands[1], common, capsys)
    diff = _run(commands[2], common, capsys)
    telemetry = _run(["telemetry"], common, capsys)
    for report in (brief, render):
        assert report["cli_telemetry"]["overall"]["total_events"] == 2
        assert report["cli_telemetry"]["overall"]["failure_events"] == 1
        assert report["cli_telemetry"]["skipped_duplicates"] == 1
        assert report["cli_telemetry"] == {k: v for k, v in telemetry.items() if k != "view"}
    assert diff["cli_telemetry_diff"]["before"]["total_events"] == 1
    assert diff["cli_telemetry_diff"]["after"]["total_events"] == 1

    for env in (None, "", str(tmp_path / "missing.jsonl")):
        if env is None:
            monkeypatch.delenv("AED_TELEMETRY_PATH", raising=False)
        else:
            monkeypatch.setenv("AED_TELEMETRY_PATH", env)
        for args in commands:
            out = _run(args, common, capsys)
            assert not out.get("cli_telemetry")
            assert not out.get("cli_telemetry_diff")
