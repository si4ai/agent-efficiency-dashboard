"""unit and integration tests for #1714: cumulative_gauge spend and deterministic token estimation."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_efficiency_dashboard.analysis.aggregation import (
    aggregate_cumulative_gauge,
    aggregate_cumulative_gauge_with_meta,
    aggregate_spend_records,
)
from agent_efficiency_dashboard.analysis.cost_per_outcome import compute_cost_per_outcome
from agent_efficiency_dashboard.analysis.diff import BeforeAfterDiffAnalyzer
from agent_efficiency_dashboard.analysis.token_estimation import (
    TokenEstimateConfig,
    estimate_session_tokens,
    estimate_tokens,
)
from agent_efficiency_dashboard.cli.main import main
from agent_efficiency_dashboard.config import Config, load_config
from agent_efficiency_dashboard.domain.models import ExperimentMarker, MetricPoint
from agent_efficiency_dashboard.renderers.cost_report import render_cost_markdown
from agent_efficiency_dashboard.renderers.markdown import AgentMarkdownRenderer
from agent_efficiency_dashboard.schemas.records import SpendRecord

T0 = datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc)


def _pt(key: str, proj: str, metric: str, val: float, hours: int, dims: dict[str, str] | None = None) -> MetricPoint:
    return MetricPoint(
        ts=T0 + timedelta(hours=hours),
        project=proj,
        metric=metric,
        value=val,
        source="test",
        key=key,
        unit="pct",
        dims=dims or {},
    )


def test_cumulative_gauge_delta_and_reset_boundaries() -> None:
    pts = [
        (T0, 10.0),
        (T0 + timedelta(hours=1), 35.0),
        (T0 + timedelta(hours=2), 50.0),
        # quota reset drop (curr < prev)
        (T0 + timedelta(hours=3), 12.0),
        (T0 + timedelta(hours=4), 30.0),
    ]
    delta, resets = aggregate_cumulative_gauge(pts)
    assert delta == pytest.approx(70.0)  # (35-10) + (50-35) + 12 + (30-12) = 25+15+12+18 = 70
    assert resets == 1

    # Explicit period_id boundary change triggers reset even when curr >= prev
    recs = [
        SpendRecord(id="s1", ts=T0, project="p", metric="quota", value=20.0, dims={"period_id": "w1"}),
        SpendRecord(id="s2", ts=T0 + timedelta(hours=1), project="p", metric="quota", value=30.0, dims={"period_id": "w1"}),
        SpendRecord(id="s3", ts=T0 + timedelta(hours=2), project="p", metric="quota", value=35.0, dims={"period_id": "w2"}),
    ]
    agg = aggregate_spend_records(recs, mode="cumulative_gauge")
    assert agg.total == pytest.approx(45.0)  # (30-20) + 35
    assert agg.resets == 1
    assert agg.spend_source == "gauge_delta"


def test_cost_and_diff_respect_cumulative_gauge_config_and_label_spend_source(tmp_path: Path) -> None:
    cfg_path = tmp_path / "aed.toml"
    cfg_path.write_text(
        '[metrics.usage_spend]\n'
        'direction = "lower_is_better"\n'
        'unit = "pct"\n'
        'aggregation = "cumulative_gauge"\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_path, tmp_path / "data")
    assert cfg.metric_def("usage_spend").aggregation == "cumulative_gauge"

    history = [
        _pt("g1", "proj", "usage_spend", 10.0, 0),
        _pt("g2", "proj", "usage_spend", 40.0, 2),
        _pt("g3", "proj", "usage_spend", 5.0, 4),   # reset!
        _pt("g4", "proj", "usage_spend", 25.0, 6),
        _pt("c1", "proj", "completed_cards", 5.0, 6),
    ]
    rep = compute_cost_per_outcome(cfg, history)
    assert rep["spend"]["spend_source"] == "gauge_delta"
    assert rep["spend"]["aggregation"] == "cumulative_gauge"
    assert rep["spend"]["resets"] == 1
    # delta = (40-10) + 5 + (25-5) = 55.0 (NOT 10+40+5+25=80!)
    assert rep["spend"]["total"] == pytest.approx(55.0)
    assert rep["totals"]["per_outcome"]["completed_cards"]["cost_per_outcome"] == pytest.approx(11.0)
    md = render_cost_markdown(rep)
    assert "gauge_delta" in md
    assert "cumulative_gauge" in md

    # Marker diff around hour 3
    marker = ExperimentMarker(id="m1", ts=T0 + timedelta(hours=3), project="proj", label="opt")
    diff_res = BeforeAfterDiffAnalyzer(cfg).analyze(
        history,
        [marker],
        split_ts=marker.ts,
        window=timedelta(hours=10),
        window_label="10h",
        marker=marker,
        include_telemetry=False,
    )
    row = next(r for r in diff_res.rows if r.metric == "usage_spend")
    assert row.aggregation == "cumulative_gauge"
    assert row.spend_source == "gauge_delta"
    assert row.before_mean == pytest.approx(30.0)  # 40 - 10
    assert row.after_mean == pytest.approx(20.0)   # 25 - 5
    diff_md = AgentMarkdownRenderer().render("diff", diff_res.to_dict())
    assert "gauge_delta" in diff_md


def test_deterministic_token_estimation_with_static_context_and_compaction(tmp_path: Path) -> None:
    prompt_file = tmp_path / "system.md"
    prompt_file.write_text("a" * 400, encoding="utf-8")  # 100 static tokens at 4 chars/tok
    assert estimate_tokens("abcd" * 5) == 5

    turns = [
        {"role": "user", "text": "x" * 200},       # 50 in
        {"role": "assistant", "text": "y" * 160},  # 40 out
        {"role": "user", "text": "z" * 400},       # 100 in
        {"role": "assistant", "text": "w" * 200},  # 50 out
    ]
    est = estimate_session_tokens(
        turns,
        session_id="s1",
        project="demo",
        config=TokenEstimateConfig(
            chars_per_token=4.0,
            context_window_tokens=300,
            compaction_threshold_ratio=0.80,
            static_context_files=(prompt_file,),
        ),
    )
    assert est.spend_source == "estimated"
    assert est.static_context_tokens == 100
    assert est.output_tokens == 90
    assert est.input_tokens > 400  # cumulative growth across 4 turns
    assert est.estimated_compactions >= 1
    assert est.compaction_source == "estimated"


def test_cost_cli_falls_back_to_estimated_tokens_when_transcripts_lack_usage(tmp_path: Path, capsys) -> None:
    tx_dir = tmp_path / "tx"
    tx_dir.mkdir()
    (tx_dir / "sess1.jsonl").write_text(
        json.dumps({"ts": "2027-01-01T01:00:00Z", "role": "user", "content": "hello " * 40}) + "\n"
        + json.dumps({"ts": "2027-01-01T01:01:00Z", "role": "assistant", "content": "reply " * 30}) + "\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "history.jsonl").write_text(
        json.dumps(_pt("c1", "demo", "completed_cards", 2.0, 2).to_dict()) + "\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "aed.toml"
    cfg_path.write_text(
        f'[[collectors]]\nname = "tx"\ntype = "transcripts"\nproject = "demo"\npath = "{tx_dir}/*.jsonl"\n',
        encoding="utf-8",
    )
    assert main(["cost", "--config", str(cfg_path), "--data-dir", str(data_dir), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["spend"]["spend_source"] == "estimated"
    assert payload["spend"]["total"] > 0
    assert payload["spend"]["estimated_input_tokens"] > 0
    assert payload["spend"]["estimated_output_tokens"] > 0
    assert payload["totals"]["per_outcome"]["completed_cards"]["status"] == "ok"

    # --no-estimate disables fallback
    assert main(["cost", "--config", str(cfg_path), "--data-dir", str(data_dir), "--no-estimate", "--json"]) == 0
    payload_off = json.loads(capsys.readouterr().out)
    assert payload_off["spend"]["spend_source"] == "none"
    assert payload_off["spend"]["total"] is None
