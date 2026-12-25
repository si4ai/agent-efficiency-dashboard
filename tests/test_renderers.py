"""Tests for Markdown, JSON, Mermaid, and DashboardPayload renderers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from agent_efficiency_dashboard.config import Config
from agent_efficiency_dashboard.domain.models import MetricPoint
from agent_efficiency_dashboard.renderers.dashboard_payload import DashboardPayloadRenderer
from agent_efficiency_dashboard.renderers.json_view import JsonViewRenderer
from agent_efficiency_dashboard.renderers.markdown import AgentMarkdownRenderer
from agent_efficiency_dashboard.renderers.mermaid_report import MermaidReportRenderer

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def test_mermaid_report_contains_charts_and_tables(tmp_path: Path) -> None:
    cfg = Config(data_dir=tmp_path, config_path=None)
    pts = [
        MetricPoint(ts=NOW, project="alpha", metric="failed_results", value=4.0, source="tx", key="k1", unit="results"),
        MetricPoint(ts=NOW, project="alpha", metric="poll_calls", value=6.0, source="tx", key="k2", unit="calls"),
    ]
    payload = DashboardPayloadRenderer(cfg).build(pts, [], now=NOW)
    md = MermaidReportRenderer().render("render", payload)
    assert "pie showData" in md
    assert "xychart-beta" in md
    assert "flowchart LR" in md
    assert "| project | metric |" in md

    js = JsonViewRenderer().render("render", payload)
    parsed = json.loads(js)
    assert parsed["schema_version"] == 2

    brief_md = AgentMarkdownRenderer().render("brief", payload["summary"])
    assert "# agent efficiency brief" in brief_md
