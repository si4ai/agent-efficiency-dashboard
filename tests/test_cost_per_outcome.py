"""cost per verified outcome (#1657): joins, N/A cases, deterministic md and json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from agent_efficiency_dashboard.analysis.cost_per_outcome import compute_cost_per_outcome
from agent_efficiency_dashboard.cli.main import main
from agent_efficiency_dashboard.config import Config
from agent_efficiency_dashboard.domain.models import MetricPoint
from agent_efficiency_dashboard.renderers.cost_report import render_cost_markdown

T0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


def _pt(key: str, project: str, metric: str, value: float, unit: str = "", day: int = 20) -> MetricPoint:
    return MetricPoint(
        ts=datetime(2026, 12, day, 12, 0, tzinfo=timezone.utc),
        project=project,
        metric=metric,
        value=value,
        source="test",
        key=key,
        unit=unit,
    )


def _cfg(tmp_path: Path) -> Config:
    return Config(data_dir=tmp_path, config_path=None)


def _write_history(data: Path, points: list[MetricPoint]) -> None:
    data.mkdir(parents=True, exist_ok=True)
    with (data / "history.jsonl").open("w", encoding="utf-8") as fh:
        for p in points:
            fh.write(json.dumps(p.to_dict(), sort_keys=True) + "\n")


def test_cost_per_each_outcome_kind_and_combined(tmp_path: Path) -> None:
    history = [
        _pt("s1", "builder", "tokens", 600.0, "tokens"),
        _pt("s2", "builder", "tokens", 400.0, "tokens"),
        _pt("c1", "builder", "completed_cards", 2.0),
        _pt("p1", "builder", "merged_prs", 4.0),
        _pt("r1", "builder", "passed_remeasures", 1.0),
    ]
    rep = compute_cost_per_outcome(_cfg(tmp_path), history)
    assert rep["spend"]["source"] == "history"
    assert rep["spend"]["total"] == 1000.0
    rows = rep["totals"]["per_outcome"]
    assert rows["completed_cards"] == {"outcomes": 2.0, "cost_per_outcome": 500.0, "status": "ok"}
    assert rows["merged_prs"] == {"outcomes": 4.0, "cost_per_outcome": 250.0, "status": "ok"}
    assert rows["passed_remeasures"] == {"outcomes": 1.0, "cost_per_outcome": 1000.0, "status": "ok"}
    # merged_prs is excluded from verified_outcomes by default (#1715)
    assert rows["verified_outcomes"] == {"outcomes": 3.0, "cost_per_outcome": round(1000 / 3, 4), "status": "ok"}
    opt_in = compute_cost_per_outcome(_cfg(tmp_path), history, include_merged_prs=True)
    assert opt_in["totals"]["per_outcome"]["verified_outcomes"] == {
        "outcomes": 7.0,
        "cost_per_outcome": round(1000 / 7, 4),
        "status": "ok",
    }


def test_missing_spend_reports_none_not_zero(tmp_path: Path) -> None:
    rep = compute_cost_per_outcome(_cfg(tmp_path), [_pt("p1", "builder", "merged_prs", 3.0)])
    assert rep["spend"]["source"] == "none"
    assert rep["spend"]["total"] is None
    row = rep["totals"]["per_outcome"]["merged_prs"]
    assert row["outcomes"] == 3.0
    assert row["cost_per_outcome"] is None
    assert row["status"] == "missing_spend"
    cards = rep["totals"]["per_outcome"]["completed_cards"]
    assert cards["outcomes"] is None
    assert cards["status"] == "missing_spend_and_outcomes"


def test_zero_outcomes_and_missing_outcomes(tmp_path: Path) -> None:
    history = [
        _pt("s1", "builder", "tokens", 50.0, "tokens"),
        _pt("c1", "builder", "completed_cards", 0.0),
    ]
    rep = compute_cost_per_outcome(_cfg(tmp_path), history)
    rows = rep["totals"]["per_outcome"]
    assert rows["completed_cards"]["status"] == "zero_outcomes"
    assert rows["completed_cards"]["cost_per_outcome"] is None
    assert rows["merged_prs"]["status"] == "missing_outcomes"
    assert rows["merged_prs"]["outcomes"] is None
    # combined sees the recorded zero-count card kind, so it is zero, not missing
    assert rows["verified_outcomes"]["status"] == "zero_outcomes"


def test_empty_history_does_not_crash(tmp_path: Path) -> None:
    rep = compute_cost_per_outcome(_cfg(tmp_path), [])
    assert rep["projects"] == []
    for row in rep["totals"]["per_outcome"].values():
        assert row["cost_per_outcome"] is None
        assert row["status"] == "missing_spend_and_outcomes"
    md = render_cost_markdown(rep)
    assert "N/A" in md
    assert "no spend or outcome records in scope" in md


def test_projects_joined_by_project_and_filters(tmp_path: Path) -> None:
    history = [
        _pt("s1", "builder", "tokens", 300.0, "tokens"),
        _pt("s2", "auditor", "tokens", 100.0, "tokens", day=10),
        _pt("p1", "builder", "merged_prs", 3.0),
        _pt("p2", "auditor", "merged_prs", 2.0, day=10),
    ]
    rep = compute_cost_per_outcome(_cfg(tmp_path), history)
    by = {p["project"]: p for p in rep["projects"]}
    assert [p["project"] for p in rep["projects"]] == ["auditor", "builder"]
    assert by["builder"]["per_outcome"]["merged_prs"]["cost_per_outcome"] == 100.0
    assert by["auditor"]["per_outcome"]["merged_prs"]["cost_per_outcome"] == 50.0
    assert rep["totals"]["per_outcome"]["merged_prs"]["cost_per_outcome"] == 80.0

    only = compute_cost_per_outcome(_cfg(tmp_path), history, project="builder")
    assert [p["project"] for p in only["projects"]] == ["builder"]
    assert only["totals"]["spend"] == 300.0

    since = compute_cost_per_outcome(
        _cfg(tmp_path), history, since=datetime(2026, 12, 15, tzinfo=timezone.utc)
    )
    assert [p["project"] for p in since["projects"]] == ["builder"]
    assert since["since"] == "2026-12-15T00:00:00Z"


def test_duplicate_keys_use_latest_write(tmp_path: Path) -> None:
    history = [
        _pt("p1", "builder", "merged_prs", 1.0),
        _pt("p1", "builder", "merged_prs", 1.0),
        _pt("s1", "builder", "tokens", 10.0, "tokens"),
    ]
    rep = compute_cost_per_outcome(_cfg(tmp_path), history)
    assert rep["totals"]["per_outcome"]["merged_prs"]["outcomes"] == 1.0


def test_custom_metric_names(tmp_path: Path) -> None:
    history = [
        _pt("s1", "builder", "gpu_seconds", 20.0),
        _pt("c1", "builder", "done_cards", 4.0),
    ]
    rep = compute_cost_per_outcome(
        _cfg(tmp_path), history, spend_metrics=["gpu_seconds"], card_metrics=["done_cards"]
    )
    assert rep["totals"]["per_outcome"]["completed_cards"]["cost_per_outcome"] == 5.0


def test_transcript_usage_is_spend_fallback(tmp_path: Path) -> None:
    tx = tmp_path / "tx.json"
    tx.write_text(
        json.dumps(
            [
                {"ts": "2026-12-20T12:00:00Z", "usage": {"input_tokens": 100, "cache_read_input_tokens": 1000}},
                {"ts": "2026-12-20T12:01:00Z", "usage": {"input_tokens": 50, "cache_creation_input_tokens": 40}},
            ]
        ),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "aed.toml"
    cfg_path.write_text(
        "[[collectors]]\n"
        'name = "tx"\n'
        'type = "transcripts"\n'
        'project = "builder"\n'
        f'path = "{tx}"\n',
        encoding="utf-8",
    )
    from agent_efficiency_dashboard.config import load_config

    cfg = load_config(cfg_path, tmp_path)
    history = [_pt("p1", "builder", "merged_prs", 2.0)]
    rep = compute_cost_per_outcome(cfg, history)
    # 100*1.0 + 1000*0.1 + 50*1.0 + 40*1.25 = 300
    assert rep["spend"]["source"] == "transcripts"
    assert rep["spend"]["total"] == 300.0
    assert rep["totals"]["per_outcome"]["merged_prs"]["cost_per_outcome"] == 150.0

    off = compute_cost_per_outcome(cfg, history, transcripts=False)
    assert off["spend"]["source"] == "none"
    assert off["totals"]["per_outcome"]["merged_prs"]["cost_per_outcome"] is None


def test_cli_markdown_default_and_json_deterministic(tmp_path: Path, capsys) -> None:
    data = tmp_path / "data"
    _write_history(
        data,
        [
            _pt("s1", "builder", "tokens", 90.0, "tokens"),
            _pt("p1", "builder", "merged_prs", 3.0),
        ],
    )
    base = ["cost", "--data-dir", str(data)]
    assert main(base) == 0
    md = capsys.readouterr().out
    assert md.startswith("# cost per verified outcome")
    assert "| merged PRs | 3 | 30 | ok |" in md
    assert "| completed cards | N/A | N/A | missing_outcomes |" in md
    assert main(base + ["--md"]) == 0
    assert capsys.readouterr().out == md
    assert main(base + ["--format", "md"]) == 0
    assert capsys.readouterr().out == md

    assert main(base + ["--json"]) == 0
    js = capsys.readouterr().out
    assert main(base + ["--format", "json"]) == 0
    assert capsys.readouterr().out == js
    payload = json.loads(js)
    assert payload["view"] == "cost"
    assert payload["totals"]["per_outcome"]["merged_prs"]["cost_per_outcome"] == 30.0
    assert payload["totals"]["per_outcome"]["completed_cards"]["cost_per_outcome"] is None
    assert js == json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def test_cli_bad_since_is_structured_error(tmp_path: Path, capsys) -> None:
    code = main(["cost", "--data-dir", str(tmp_path / "data"), "--since", "yesterday"])
    assert code == 2
    err = json.loads(capsys.readouterr().err)
    assert "error" in err


def test_cli_conflicting_format_flags(tmp_path: Path, capsys) -> None:
    code = main(["cost", "--data-dir", str(tmp_path / "data"), "--md", "--json"])
    assert code == 2
    err = json.loads(capsys.readouterr().err)
    assert "conflicting" in err["error"]


def test_project_without_own_spend_is_missing_not_zero(tmp_path: Path) -> None:
    history = [
        _pt("s1", "builder", "tokens", 300.0, "tokens"),
        _pt("p1", "builder", "merged_prs", 3.0),
        _pt("p2", "gardener", "merged_prs", 1.0),
    ]
    rep = compute_cost_per_outcome(_cfg(tmp_path), history)
    by = {p["project"]: p for p in rep["projects"]}
    assert by["gardener"]["spend"] is None
    row = by["gardener"]["per_outcome"]["merged_prs"]
    assert row["cost_per_outcome"] is None
    assert row["status"] == "missing_spend"
    assert rep["totals"]["per_outcome"]["merged_prs"]["cost_per_outcome"] == 75.0
