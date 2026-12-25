"""RegressionDetector: detect regressed metrics in the recent window."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from agent_efficiency_dashboard.analysis.base import Analyzer
from agent_efficiency_dashboard.analysis.diff import BeforeAfterDiffAnalyzer
from agent_efficiency_dashboard.domain.models import ExperimentMarker, MetricDiff, MetricPoint


class RegressionDetector(Analyzer):
    def analyze(
        self,
        points: list[MetricPoint],
        markers: list[ExperimentMarker],
        *,
        now: datetime,
        window: timedelta,
        project: str | None = None,
    ) -> list[MetricDiff]:
        split_ts = now - window
        diff = BeforeAfterDiffAnalyzer(self.config).analyze(
            points,
            markers,
            split_ts=split_ts,
            window=window,
            window_label="recent",
            project=project,
        )
        return [row for row in diff.rows if row.verdict == "regressed"]
