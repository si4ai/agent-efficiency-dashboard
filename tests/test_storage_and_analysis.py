"""Tests for JsonlMetricStore, RefreshService, drags, diffs, regressions, and entities."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_efficiency_dashboard.analysis.diff import BeforeAfterDiffAnalyzer
from agent_efficiency_dashboard.analysis.drags import TopDragsAnalyzer
from agent_efficiency_dashboard.analysis.entities import NOT_WIRED, EntityReportBuilder
from agent_efficiency_dashboard.collectors.registry import CollectorRegistry
from agent_efficiency_dashboard.config import (
    CollectorConfig,
    Config,
    EntityDef,
    MetricDef,
    MetricSpec,
    OutcomeDef,
    OverallDef,
)
from agent_efficiency_dashboard.domain.models import ExperimentMarker, MetricPoint
from agent_efficiency_dashboard.pipeline import RefreshService
from agent_efficiency_dashboard.storage.jsonl_store import JsonlMetricStore


def test_refresh_idempotent_and_deduplicated(tmp_path: Path) -> None:
    src = tmp_path / "data.jsonl"
    src.write_text(
        json.dumps({"id": "a", "ts": "2026-12-25T10:00:00Z", "calls": 5}) + "\n"
        + json.dumps({"id": "b", "ts": "2026-12-25T11:00:00Z", "calls": 8}) + "\n",
        encoding="utf-8",
    )
    cfg = Config(
        data_dir=tmp_path / "store",
        config_path=None,
        collectors=(
            CollectorConfig(
                name="j",
                type="jsonl",
                project="alpha",
                path=str(src),
                id_field="id",
                timestamp_field="ts",
                metrics=(MetricSpec(name="tool_calls", field="calls", unit="calls"),),
            ),
        ),
    )
    store = JsonlMetricStore(cfg.data_dir)
    svc = RefreshService(cfg, store, CollectorRegistry(load_plugins=False))
    o1 = svc.refresh()
    assert o1.points_added == 2
    o2 = svc.refresh()
    assert o2.points_added == 0
    assert len(store.read_history()) == 2


def test_diff_drags_and_entities(tmp_path: Path) -> None:
    base = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    points = [
        MetricPoint(ts=base - timedelta(hours=4), project="alpha", metric="tool_calls", value=100.0, source="s", key="k1", unit="calls"),
        MetricPoint(ts=base - timedelta(hours=3), project="alpha", metric="tool_calls", value=100.0, source="s", key="k2", unit="calls"),
        MetricPoint(ts=base - timedelta(hours=2), project="alpha", metric="tool_calls", value=100.0, source="s", key="k3", unit="calls"),
        MetricPoint(ts=base + timedelta(hours=1), project="alpha", metric="tool_calls", value=50.0, source="s", key="k4", unit="calls"),
        MetricPoint(ts=base + timedelta(hours=2), project="alpha", metric="tool_calls", value=50.0, source="s", key="k5", unit="calls"),
        MetricPoint(ts=base + timedelta(hours=3), project="alpha", metric="tool_calls", value=50.0, source="s", key="k6", unit="calls"),
    ]
    marker = ExperimentMarker(id="m1", ts=base, project="alpha", label="trim skill", kind="skill")
    cfg = Config(
        data_dir=tmp_path,
        config_path=None,
        metrics={"tool_calls": MetricDef(name="tool_calls", direction="lower_is_better", unit="calls")},
        overall=(
            OverallDef(id="tc", label="tool calls", metric="tool_calls", stat="sum"),
            OverallDef(id="unwired", label="unwired metric", metric=None, stat="sum"),
        ),
        entities=(
            EntityDef(
                id="alpha",
                label="worker alpha",
                kind="agent",
                project="alpha",
                outcomes=(
                    OutcomeDef(id="calls", label="calls", metric="tool_calls", stat="sum"),
                    OutcomeDef(id="missing", label="missing", metric="no_such_metric", stat="sum"),
                ),
            ),
        ),
    )

    diff = BeforeAfterDiffAnalyzer(cfg).analyze(
        points, [marker], split_ts=base, window=timedelta(hours=12), window_label="12h", marker=marker
    )
    assert len(diff.rows) == 1
    assert diff.rows[0].verdict == "improved"
    assert diff.rows[0].delta_pct == -50.0

    drags = TopDragsAnalyzer(cfg).analyze(points, [marker])
    assert len(drags) == 1
    assert drags[0].total == 450.0

    ent = EntityReportBuilder(cfg).build(points)
    assert ent["overall"][0]["status"] == "measured"
    assert ent["overall"][0]["value"] == 450.0
    assert ent["overall"][1]["status"] == NOT_WIRED
    assert ent["entities"][0]["outcomes"][1]["status"] == NOT_WIRED
