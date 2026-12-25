"""BeforeAfterDiffAnalyzer: compare measurements before and after a split time."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from agent_efficiency_dashboard.analysis.base import Analyzer, median, r
from agent_efficiency_dashboard.domain.models import (
    DiffResult,
    ExperimentMarker,
    MetricDiff,
    MetricPoint,
)


class BeforeAfterDiffAnalyzer(Analyzer):
    def analyze(
        self,
        points: list[MetricPoint],
        markers: list[ExperimentMarker],
        *,
        split_ts: datetime,
        window: timedelta,
        window_label: str,
        marker: ExperimentMarker | None = None,
        project: str | None = None,
    ) -> DiffResult:
        lo = split_ts - window
        hi = split_ts + window
        grouped: dict[tuple[str, str], dict[str, list[float]]] = {}
        units: dict[tuple[str, str], str] = {}

        for p in points:
            if project and p.project != project:
                continue
            if p.ts < lo or p.ts > hi:
                continue
            key = (p.project, p.metric)
            bucket = grouped.setdefault(key, {"before": [], "after": []})
            if p.ts < split_ts:
                bucket["before"].append(p.value)
            else:
                bucket["after"].append(p.value)
            if p.unit:
                units[key] = p.unit

        rows: list[MetricDiff] = []
        for (proj, met), g in sorted(grouped.items()):
            bvals = g["before"]
            avals = g["after"]
            mdef = self.config.metric_def(met)
            bmean = sum(bvals) / len(bvals) if bvals else None
            amean = sum(avals) / len(avals) if avals else None
            delta = (amean - bmean) if (bmean is not None and amean is not None) else None
            dpct = (
                ((amean - bmean) / abs(bmean) * 100.0)
                if (bmean is not None and amean is not None and bmean != 0)
                else None
            )
            verdict = self._verdict(len(bvals), len(avals), dpct, mdef.direction, met)
            rows.append(
                MetricDiff(
                    project=proj,
                    metric=met,
                    unit=units.get((proj, met), mdef.unit),
                    direction=mdef.direction,
                    n_before=len(bvals),
                    n_after=len(avals),
                    before_mean=r(bmean),
                    after_mean=r(amean),
                    before_median=r(median(bvals)) if bvals else None,
                    after_median=r(median(avals)) if avals else None,
                    delta=r(delta),
                    delta_pct=r(dpct, 1),
                    verdict=verdict,
                )
            )
        return DiffResult(
            split_ts=split_ts,
            window=window_label,
            marker=marker,
            project_filter=project,
            rows=tuple(rows),
        )

    def _verdict(
        self,
        nb: int,
        na: int,
        dpct: float | None,
        direction: str,
        metric: str,
    ) -> str:
        if nb < self.config.min_samples or na < self.config.min_samples:
            return "insufficient_samples"
        if dpct is None:
            return "undefined_baseline"
        threshold = self.config.threshold_for(metric)
        if abs(dpct) < threshold:
            return "unchanged"
        improved = dpct < 0 if direction == "lower_is_better" else dpct > 0
        return "improved" if improved else "regressed"
