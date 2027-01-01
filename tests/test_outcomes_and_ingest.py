"""unit and integration tests for #1715: verified outcomes, ingest adapters, and 3-leg cycle time."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_efficiency_dashboard.adapters.declarative_ingest import (
    CommandIngestAdapter,
    CsvIngestAdapter,
    JsonlFieldMapIngestAdapter,
    RegexLogIngestAdapter,
)
from agent_efficiency_dashboard.adapters.forge import ForgeAdapter, build_forge_registry
from agent_efficiency_dashboard.adapters.github_forge import GitHubForgeAdapter
from agent_efficiency_dashboard.adapters.ingest import build_ingest_registry
from agent_efficiency_dashboard.analysis.cost_per_outcome import compute_cost_per_outcome
from agent_efficiency_dashboard.analysis.outcomes import (
    compute_cycle_time_legs,
    filter_verified_outcomes,
)
from agent_efficiency_dashboard.cli.main import main
from agent_efficiency_dashboard.config import Config
from agent_efficiency_dashboard.domain.models import MetricPoint
from agent_efficiency_dashboard.schemas.records import OutcomeRecord, append_jsonl_records

T0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)


def test_outcome_filtering_reverted_and_proxy_exclusion() -> None:
    recs = [
        OutcomeRecord(id="o1", ts=T0, project="p", kind="shipped_release", verified=True, reopened_or_reverted=False),
        OutcomeRecord(id="o2", ts=T0, project="p", kind="shipped_release", verified=True, reopened_or_reverted=True),
        OutcomeRecord(id="o3", ts=T0, project="p", kind="resolved_issue", verified=False, reopened_or_reverted=False),
        OutcomeRecord(id="o4", ts=T0, project="p", kind="merged_prs", verified=True, reopened_or_reverted=False),
    ]
    default_verified = filter_verified_outcomes(recs)
    assert [r.id for r in default_verified] == ["o1"]

    with_prs = filter_verified_outcomes(recs, include_merged_prs=True)
    assert [r.id for r in with_prs] == ["o1", "o4"]


def test_cycle_time_3_legs_and_unmeasured_handling() -> None:
    r1 = OutcomeRecord(
        id="o1",
        ts=T0 + timedelta(minutes=60),
        project="p",
        kind="shipped_release",
        verified=True,
        started_at=T0,
        pr_opened_at=T0 + timedelta(minutes=20),   # active_build = 1200s
        ci_active_s=300.0,                         # ci_active = 300s
        merged_at=T0 + timedelta(minutes=50),      # span 1800s - 300s = 1500s handoff
    )
    r2 = OutcomeRecord(
        id="o2",
        ts=T0 + timedelta(minutes=120),
        project="p",
        kind="shipped_release",
        verified=True,
        started_at=T0,
        pr_opened_at=T0 + timedelta(minutes=40),   # active_build = 2400s
        ci_active_s=600.0,                         # ci_active = 600s
        merged_at=T0 + timedelta(minutes=100),     # span 3600s - 600s = 3000s handoff
    )
    ct = compute_cycle_time_legs([r1, r2])
    assert ct["legs"]["active_build"]["status"] == "measured"
    assert ct["legs"]["active_build"]["median_s"] == pytest.approx(1800.0)
    assert ct["legs"]["ci_active"]["median_s"] == pytest.approx(450.0)
    assert ct["legs"]["handoff_review_wait"]["median_s"] == pytest.approx(2250.0)

    # Record without stage timestamps reports explicit unmeasured legs
    r_bare = OutcomeRecord(id="o3", ts=T0, project="p", kind="resolved_issue", verified=True)
    ct_bare = compute_cycle_time_legs([r_bare])
    for leg in ("active_build", "ci_active", "handoff_review_wait"):
        assert ct_bare["legs"][leg]["status"] == "unmeasured"
        assert ct_bare["legs"][leg]["median_s"] is None


def test_declarative_regex_csv_jsonl_map_and_command_ingest_adapters(tmp_path: Path) -> None:
    reg = build_ingest_registry()
    for name in ("regex", "csv", "jsonl_map", "command"):
        assert name in reg.names()

    # Regex log
    log_file = tmp_path / "app.log"
    log_file.write_text(
        "2027-01-01T10:00:00Z id=out-1 kind=shipped_release verified=true\n"
        "noise line ignored\n"
        "2027-01-01T11:00:00Z id=out-2 kind=resolved_issue verified=true\n",
        encoding="utf-8",
    )
    regex_ad = RegexLogIngestAdapter(
        pattern=r"(?P<ts>\S+) id=(?P<id>\S+) kind=(?P<kind>\S+) verified=(?P<verified>\S+)",
        record_kind="outcome",
        defaults={"project": "demo"},
    )
    r1 = regex_ad.ingest(log_file)
    assert len(r1.records) == 2
    assert r1.skipped_duplicates == 0
    # Re-run with cursor is idempotent
    r2 = regex_ad.ingest(log_file, cursor=r1.cursor)
    assert len(r2.records) == 0
    assert r2.skipped_duplicates == 2

    # CSV
    csv_file = tmp_path / "outcomes.csv"
    csv_file.write_text(
        "when,item_id,category,ok\n"
        "2027-01-01T12:00:00Z,c-1,completed_card,true\n",
        encoding="utf-8",
    )
    csv_ad = CsvIngestAdapter(
        record_kind="outcome",
        field_map={"ts": "when", "id": "item_id", "kind": "category", "verified": "ok"},
        defaults={"project": "demo"},
    )
    cr = csv_ad.ingest(csv_file)
    assert len(cr.records) == 1
    assert cr.records[0].id == "c-1"

    # JSONL dotted field_map
    jl_file = tmp_path / "raw.jsonl"
    jl_file.write_text(
        json.dumps({"meta": {"id": "j-1", "proj": "demo"}, "at": "2027-01-01T13:00:00Z", "type": "shipped_release"}) + "\n",
        encoding="utf-8",
    )
    jl_ad = JsonlFieldMapIngestAdapter(
        record_kind="outcome",
        field_map={"id": "meta.id", "project": "meta.proj", "ts": "at", "kind": "type"},
        defaults={"verified": True},
    )
    jr = jl_ad.ingest(jl_file)
    assert len(jr.records) == 1
    assert jr.records[0].id == "j-1"

    # Command adapter
    script = tmp_path / "emit.py"
    script.write_text(
        'import json; print(json.dumps({"id":"cmd-1","ts":"2027-01-01T14:00:00Z","project":"demo","kind":"shipped_release","verified":True}))\n',
        encoding="utf-8",
    )
    cmd_ad = CommandIngestAdapter(record_kind="outcome")
    cmd_res = cmd_ad.ingest(f"{sys.executable} {script}")
    assert len(cmd_res.records) == 1
    assert cmd_res.records[0].id == "cmd-1"


def test_github_forge_adapter_behind_generic_interface() -> None:
    assert "github" in build_forge_registry().names()

    def fake_fetch(endpoint: str, params: dict | None = None):
        if endpoint.endswith("/pulls"):
            return [
                {
                    "number": 12,
                    "created_at": "2027-01-01T10:00:00Z",
                    "merged_at": "2027-01-01T11:00:00Z",
                    "html_url": "https://example.com/pr/12",
                }
            ]
        if endpoint.endswith("/releases"):
            return [
                {
                    "tag_name": "v1.0.0",
                    "draft": False,
                    "prerelease": False,
                    "created_at": "2027-01-01T11:00:00Z",
                    "published_at": "2027-01-01T11:05:00Z",
                }
            ]
        if endpoint.endswith("/issues"):
            return [
                {
                    "number": 7,
                    "created_at": "2027-01-01T09:00:00Z",
                    "closed_at": "2027-01-01T11:10:00Z",
                    "state_reason": "completed",
                    "html_url": "https://example.com/issues/7",
                }
            ]
        if endpoint.endswith("/actions/runs"):
            return {
                "workflow_runs": [
                    {
                        "id": 99,
                        "name": "ci",
                        "head_branch": "main",
                        "conclusion": "success",
                        "created_at": "2027-01-01T10:00:00Z",
                        "run_started_at": "2027-01-01T10:00:10Z",
                        "updated_at": "2027-01-01T10:02:10Z",
                    }
                ]
            }
        return []

    adapter = GitHubForgeAdapter(repo="acme/widget", fetcher=fake_fetch)
    assert isinstance(adapter, ForgeAdapter)

    prs = adapter.fetch_pull_requests("acme/widget")
    assert len(prs.records) == 1
    assert prs.records[0].kind == "merged_prs"
    # Second call with cursor returns 0 new records
    assert len(adapter.fetch_pull_requests("acme/widget", cursor=prs.cursor).records) == 0

    rels = adapter.fetch_releases("acme/widget")
    assert len(rels.records) == 1 and rels.records[0].kind == "shipped_release"

    issues = adapter.fetch_issues("acme/widget")
    assert len(issues.records) == 1 and issues.records[0].kind == "resolved_issue"

    runs = adapter.fetch_ci_runs("acme/widget")
    assert len(runs.records) == 1 and runs.records[0].duration_s == pytest.approx(120.0)
    assert runs.records[0].queue_wait_s == pytest.approx(10.0)


def test_cli_ingest_end_to_end_and_cost_cycle_time(tmp_path: Path, capsys) -> None:
    data_dir = tmp_path / "data"
    csv_file = tmp_path / "outcomes.csv"
    csv_file.write_text(
        "id,ts,kind,verified,started_at,pr_opened_at,ci_active_s,merged_at\n"
        "o1,2027-01-01T11:00:00Z,shipped_release,true,2027-01-01T10:00:00Z,2027-01-01T10:20:00Z,120,2027-01-01T10:50:00Z\n",
        encoding="utf-8",
    )
    assert main(["ingest", "--data-dir", str(data_dir), "--type", "csv", "--kind", "outcome", "--path", str(csv_file), "--project", "demo", "--json"]) == 0
    res1 = json.loads(capsys.readouterr().out)
    assert res1["records_added"] == 1

    # Idempotent re-run adds 0
    assert main(["ingest", "--data-dir", str(data_dir), "--type", "csv", "--kind", "outcome", "--path", str(csv_file), "--project", "demo", "--json"]) == 0
    res2 = json.loads(capsys.readouterr().out)
    assert res2["records_added"] == 0
    assert res2["skipped_duplicates"] == 1

    # Cost report picks up outcomes.jsonl + 3-leg cycle time
    history = [MetricPoint(ts=T0, project="demo", metric="tokens", value=500.0, source="t", key="k1", unit="tokens")]
    rep = compute_cost_per_outcome(Config(data_dir=data_dir, config_path=None), history)
    assert rep["totals"]["per_outcome"]["verified_outcomes"]["outcomes"] == 1.0
    assert rep["totals"]["per_outcome"]["verified_outcomes"]["cost_per_outcome"] == 500.0
    assert rep["cycle_time"]["legs"]["active_build"]["median_s"] == pytest.approx(1200.0)
    assert rep["cycle_time"]["legs"]["ci_active"]["median_s"] == pytest.approx(120.0)
