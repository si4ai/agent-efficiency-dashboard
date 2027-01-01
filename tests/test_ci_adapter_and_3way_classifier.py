"""tests for #1716: forge CI adapter extensions, brief/diff CI surfacing, and 3-way classifier hook."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent_efficiency_dashboard.adapters.classifier import (
    BaseClassifierAdapter,
    ClassificationItem,
    ClassificationResult,
    CommandClassifierAdapter,
    HttpClassifierAdapter,
)
from agent_efficiency_dashboard.adapters.forge import ForgeAdapter
from agent_efficiency_dashboard.adapters.github_forge import (
    GitHubForgeAdapter,
    classify_ci_failure_deterministic,
    classify_ci_run,
)
from agent_efficiency_dashboard.analysis.ci_metrics import (
    compute_ci_diff,
    load_ci_runs,
    summarize_ci_runs,
)
from agent_efficiency_dashboard.cli.main import main
from agent_efficiency_dashboard.clock import iso
from agent_efficiency_dashboard.schemas.records import CiRunRecord


class _StubClassifier(BaseClassifierAdapter):
    name = "stub_3way"

    def __init__(self, decision: str, label: str, confidence: float = 0.91) -> None:
        self._decision = decision
        self._label = label
        self._confidence = confidence

    def classify(self, item: ClassificationItem) -> ClassificationResult:
        return ClassificationResult(
            verdict=self._decision,
            label=self._label,
            confidence=self._confidence,
            source=self.name,
        )


def test_github_forge_ci_adapter_metrics_reuse_and_deterministic_classes() -> None:
    runs_payload = {
        "workflow_runs": [
            {
                "id": 101,
                "name": "ci",
                "head_branch": "main",
                "conclusion": "success",
                "created_at": "2026-06-01T10:00:00Z",
                "run_started_at": "2026-06-01T10:00:15Z",
                "updated_at": "2026-06-01T10:02:15Z",
            },
            {
                "id": 102,
                "name": "ci",
                "head_branch": "feat/cache",
                "conclusion": "success",
                "display_title": "reused green merge_group",
                "created_at": "2026-06-01T10:05:00Z",
                "run_started_at": "2026-06-01T10:05:05Z",
                "updated_at": "2026-06-01T10:05:25Z",
            },
            {
                "id": 103,
                "name": "ci",
                "head_branch": "feat/a",
                "conclusion": "failure",
                "failure_excerpt": "HTTP 429 secondary rate limit exceeded",
                "created_at": "2026-06-01T10:10:00Z",
                "run_started_at": "2026-06-01T10:10:10Z",
                "updated_at": "2026-06-01T10:11:10Z",
            },
            {
                "id": 104,
                "name": "ci",
                "head_branch": "feat/b",
                "conclusion": "failure",
                "failure_excerpt": "AssertionError in pytest tests/test_core.py",
                "created_at": "2026-06-01T10:15:00Z",
                "run_started_at": "2026-06-01T10:15:20Z",
                "updated_at": "2026-06-01T10:17:20Z",
            },
            {
                "id": 105,
                "name": "ci",
                "head_branch": "feat/c",
                "conclusion": "timed_out",
                "created_at": "2026-06-01T10:20:00Z",
                "run_started_at": "2026-06-01T10:20:30Z",
                "updated_at": "2026-06-01T10:25:30Z",
            },
            {
                "id": 106,
                "name": "ci",
                "head_branch": "feat/d",
                "conclusion": "cancelled",
                "created_at": "2026-06-01T10:26:00Z",
                "run_started_at": "2026-06-01T10:26:05Z",
                "updated_at": "2026-06-01T10:26:15Z",
            },
        ]
    }
    adapter = GitHubForgeAdapter(
        "acme/app",
        fetcher=lambda ep, params: runs_payload,
        reused_patterns=(r"reused\s+green",),
    )
    assert isinstance(adapter, ForgeAdapter)

    batch = adapter.fetch_ci_runs("app")
    assert len(batch.records) == 6
    by_id = {r.id.split(":")[-1]: r for r in batch.records}

    assert by_id["101"].duration_s == 120.0
    assert by_id["101"].queue_wait_s == 15.0
    assert by_id["101"].reused_or_skipped is False
    assert by_id["101"].failure_class == "none"

    assert by_id["102"].reused_or_skipped is True
    assert by_id["103"].failure_class == "rate_limit"
    assert by_id["104"].failure_class == "code_failure"
    assert by_id["105"].failure_class == "infra_flake"
    assert by_id["106"].failure_class == "cancelled"
    assert "ci_watermark" in batch.cursor


def test_ci_3way_classifier_hook_accept_grey_and_fallback(tmp_path: Path) -> None:
    base = CiRunRecord(
        id="run-ambig-1",
        ts=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        project="app",
        workflow="ci",
        branch="main",
        conclusion="failure",
        duration_s=95.0,
        queue_wait_s=10.0,
        failure_class="unknown",
    )

    # Unconfigured fallback stays unknown cleanly
    unconf = classify_ci_run(base, log_text="opaque worker failure", classifier=None)
    assert unconf.failure_class == "unknown"
    assert "needs_triage" not in unconf.dims

    # Active mode accept adopts label and logs anonymized candidate
    cand_log = tmp_path / "ci_candidates.jsonl"
    accepted = classify_ci_run(
        base,
        log_text="opaque worker failure",
        classifier=_StubClassifier("accept", "infra_flake", 0.96),
        classifier_mode="active",
        candidate_log_path=cand_log,
    )
    assert accepted.failure_class == "infra_flake"
    assert accepted.dims["classifier_verdict"] == "accept"
    assert cand_log.exists()
    row = json.loads(cand_log.read_text(encoding="utf-8").strip())
    assert row["decision"] == "accept"
    assert row["label"] == "infra_flake"
    assert "opaque worker failure" not in json.dumps(row)

    # Grey flags needs_triage without guessing failure_class
    grey = classify_ci_run(
        base,
        log_text="ambiguous log tail",
        classifier=_StubClassifier("grey", "unknown", 0.45),
        classifier_mode="active",
    )
    assert grey.failure_class == "unknown"
    assert grey.dims["needs_triage"] == "true"

    # Shadow mode never mutates deterministic failure_class
    shadow = classify_ci_run(
        base,
        log_text="opaque worker failure",
        classifier=_StubClassifier("accept", "infra_flake", 0.96),
        classifier_mode="shadow",
    )
    assert shadow.failure_class == "unknown"
    assert shadow.dims["classifier_verdict"] == "accept"


def test_command_and_http_classifier_adapters(tmp_path: Path) -> None:
    script = tmp_path / "mock_cls.py"
    script.write_text(
        "import json, sys\n"
        "data = json.loads(sys.stdin.read())\n"
        "if 'items' in data:\n"
        "    out = [{'decision': 'grey', 'label': 'unknown', 'confidence': 0.4} for _ in data['items']]\n"
        "    print(json.dumps({'results': out}))\n"
        "else:\n"
        "    print(json.dumps({'decision': 'accept', 'label': 'code_failure', 'confidence': 0.93}))\n",
        encoding="utf-8",
    )
    cmd_adapter = CommandClassifierAdapter([sys.executable, str(script)])
    item = ClassificationItem(item_id="x1", domain="ci_failure_class", text="broken test")
    res = cmd_adapter.classify(item)
    assert res.decision == "accept"
    assert res.label == "code_failure"

    batch_res = cmd_adapter.classify_batch([item, item])
    assert len(batch_res) == 2
    assert all(r.verdict == "grey" for r in batch_res)

    http_adapter = HttpClassifierAdapter(
        "https://classifier.example/v1/classify",
        transport=lambda url, payload, hdrs, timeout: {
            "decision": "reject",
            "label": "normal",
            "confidence": 0.88,
        },
    )
    hres = http_adapter.classify(item)
    assert hres.verdict == "reject"
    assert hres.confidence == 0.88


def test_brief_and_diff_surface_ci_duration_reuse_and_failure_deltas(
    tmp_path: Path, capsys: Any
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    split = datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc)

    ci_rows = [
        # before split: slower, no reuse, 1 infra_flake
        CiRunRecord("r1", split - timedelta(hours=4), "app", "ci", "main", "success", 240.0, 30.0, False, "none"),
        CiRunRecord("r2", split - timedelta(hours=2), "app", "ci", "main", "failure", 300.0, 40.0, False, "infra_flake"),
        # after split: faster, 50% reused, 0 failures
        CiRunRecord("r3", split + timedelta(hours=1), "app", "ci", "main", "success", 90.0, 10.0, False, "none"),
        CiRunRecord("r4", split + timedelta(hours=2), "app", "ci", "main", "skipped", 15.0, 2.0, True, "none"),
    ]
    (data / "ci_runs.jsonl").write_text(
        "\n".join(json.dumps(r.to_dict()) for r in ci_rows) + "\n",
        encoding="utf-8",
    )

    loaded, warns = load_ci_runs([data / "ci_runs.jsonl"])
    assert not warns and len(loaded) == 4
    summ = summarize_ci_runs(loaded)
    assert summ["overall"]["total_runs"] == 4
    assert summ["overall"]["reused_or_skipped_rate"] == 0.25
    assert summ["overall"]["failure_counts_by_class"]["infra_flake"] == 1

    ci_diff = compute_ci_diff(loaded, split_ts=split, window=timedelta(hours=12))
    assert ci_diff["deltas"]["median_duration_s"] < 0
    assert ci_diff["deltas"]["reused_or_skipped_rate"] == 0.5

    # CLI brief (JSON + Markdown)
    assert main(["brief", "--data-dir", str(data), "--format", "json"]) == 0
    brief_json = json.loads(capsys.readouterr().out)
    assert brief_json["ci_metrics"]["overall"]["total_runs"] == 4

    assert main(["brief", "--data-dir", str(data)]) == 0
    brief_md = capsys.readouterr().out
    assert "## ci runs" in brief_md
    assert "reused/skipped: 25.0%" in brief_md

    # CLI diff --marker (JSON + Markdown)
    assert main([
        "mark", "--data-dir", str(data),
        "--label", "ci-opt", "--at", iso(split),
    ]) == 0
    capsys.readouterr()

    assert main(["diff", "--data-dir", str(data), "--marker", "ci-opt", "--window", "12h", "--format", "json"]) == 0
    diff_json = json.loads(capsys.readouterr().out)
    assert diff_json["ci_diff"]["deltas"]["reused_or_skipped_rate"] == 0.5

    assert main(["diff", "--data-dir", str(data), "--marker", "ci-opt", "--window", "12h"]) == 0
    diff_md = capsys.readouterr().out
    assert "## ci runs diff" in diff_md
    assert "reused_or_skipped_rate" in diff_md
    assert classify_ci_failure_deterministic("failure", "pytest failed") == "code_failure"
