"""DashboardPayloadRenderer: builds the latest.json payload for interactive pages and UI."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from agent_efficiency_dashboard.analysis.diff import BeforeAfterDiffAnalyzer
from agent_efficiency_dashboard.analysis.entities import EntityReportBuilder
from agent_efficiency_dashboard.analysis.priors_review import PriorsReviewAnalyzer
from agent_efficiency_dashboard.clock import now_utc, parse_duration
from agent_efficiency_dashboard.config import Config
from agent_efficiency_dashboard.domain.models import ExperimentMarker, MetricPoint
from agent_efficiency_dashboard.analysis.session_diagnostics import analyze_sessions
from agent_efficiency_dashboard.pipeline import build_summary, current_points


class DashboardPayloadRenderer:
    name = "dashboard_payload"

    def __init__(self, config: Config) -> None:
        self.config = config

    def build(
        self,
        history: list[MetricPoint],
        markers: list[ExperimentMarker],
        *,
        state_last_refresh: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        ts_now = now or now_utc()
        summary = build_summary(
            self.config,
            history,
            markers,
            state_last_refresh=state_last_refresh,
            now=ts_now,
        )
        points = current_points(history)
        window = parse_duration(self.config.diff_window)
        diff_analyzer = BeforeAfterDiffAnalyzer(self.config)
        diffs = []
        for marker in markers[-10:]:
            proj = None if marker.project == "all" else marker.project
            dres = diff_analyzer.analyze(
                points,
                markers,
                split_ts=marker.ts,
                window=window,
                window_label=self.config.diff_window,
                marker=marker,
                project=proj,
            )
            diffs.append(dres.to_dict())

        entities = EntityReportBuilder(self.config).build(history)
        priors = PriorsReviewAnalyzer(self.config).analyze(history, now=ts_now)
        return {
            "schema_version": 2,
            "summary": summary,
            "entities": entities,
            "priors_review": priors,
            "diffs": diffs,
            "sessions": analyze_sessions(self.config),
        }
