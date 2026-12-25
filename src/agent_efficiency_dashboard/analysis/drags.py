"""TopDragsAnalyzer: rank lower_is_better metrics by total impact."""

from __future__ import annotations

from typing import Any

from agent_efficiency_dashboard.analysis.base import Analyzer, percentile, r
from agent_efficiency_dashboard.domain.models import DragItem, ExperimentMarker, MetricPoint


class TopDragsAnalyzer(Analyzer):
    def analyze(
        self,
        points: list[MetricPoint],
        markers: list[ExperimentMarker],
        *,
        project: str | None = None,
        metric: str | None = None,
        limit: int | None = None,
    ) -> list[DragItem]:
        grouped: dict[tuple[str, str], list[MetricPoint]] = {}
        for p in points:
            if project and p.project != project:
                continue
            if metric and p.metric != metric:
                continue
            mdef = self.config.metric_def(p.metric)
            if not mdef.drag or mdef.direction != "lower_is_better":
                continue
            grouped.setdefault((p.project, p.metric), []).append(p)

        items: list[DragItem] = []
        for (proj, met), ps in grouped.items():
            vals = [p.value for p in ps]
            total = sum(vals)
            if total <= 0:
                continue
            dim_totals: dict[str, float] = {}
            for p in ps:
                for dk, dv in p.dims.items():
                    label = f"{dk}={dv}"
                    dim_totals[label] = dim_totals.get(label, 0.0) + p.value
            top_dims = tuple(
                (k, float(r(v) or 0.0))
                for k, v in sorted(dim_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            )
            mdef = self.config.metric_def(met)
            items.append(
                DragItem(
                    project=proj,
                    metric=met,
                    unit=ps[-1].unit or mdef.unit,
                    n=len(vals),
                    total=float(r(total) or 0.0),
                    mean=float(r(total / len(vals)) or 0.0),
                    p95=float(r(percentile(vals, 95)) or 0.0),
                    max_val=float(r(max(vals)) or 0.0),
                    top_dims=top_dims,
                )
            )
        items.sort(key=lambda item: (-item.total, item.project, item.metric))
        cap = self.config.drag_limit if limit is None else limit
        return items[:cap] if cap > 0 else items
