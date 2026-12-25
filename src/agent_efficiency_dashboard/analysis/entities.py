"""Entity outcomes and overall agent efficiency, kept as two separate views.

Overall measures are cross-cutting across agent entities.
Each entity (agent, pipeline, tool) reports its own outcomes.
A measure with no configured metric or no points in the window is reported
as "not yet wired" instead of a number.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from agent_efficiency_dashboard.analysis.base import median, r
from agent_efficiency_dashboard.clock import iso
from agent_efficiency_dashboard.config import Config
from agent_efficiency_dashboard.domain.models import MetricPoint
from agent_efficiency_dashboard.pipeline import current_points

NOT_WIRED = "not yet wired"


def _aggregate(values: list[float], stat: str) -> float:
    if not values:
        return 0.0
    if stat == "sum":
        return sum(values)
    if stat == "mean":
        return sum(values) / len(values)
    if stat == "median":
        return median(values)
    if stat == "count":
        return float(len(values))
    if stat == "latest":
        return values[-1]
    return sum(values)


class EntityReportBuilder:
    def __init__(self, config: Config) -> None:
        self.config = config

    def build(
        self,
        history: list[MetricPoint],
        *,
        entity_filter: str | None = None,
        since: datetime | None = None,
    ) -> dict[str, Any]:
        points = current_points(history)
        if since is not None:
            points = [p for p in points if p.ts >= since]

        by_metric: dict[str, list[MetricPoint]] = {}
        by_proj_metric: dict[tuple[str, str], list[MetricPoint]] = {}
        for p in points:
            by_metric.setdefault(p.metric, []).append(p)
            by_proj_metric.setdefault((p.project, p.metric), []).append(p)

        overall_rows = []
        for odef in self.config.overall:
            ps = by_metric.get(odef.metric, []) if odef.metric else []
            if not odef.metric or not ps:
                overall_rows.append(
                    {
                        "id": odef.id,
                        "label": odef.label,
                        "metric": odef.metric,
                        "stat": odef.stat,
                        "direction": odef.direction,
                        "unit": odef.unit,
                        "status": NOT_WIRED,
                        "value": None,
                        "n": 0,
                        "note": odef.note,
                    }
                )
            else:
                vals = [p.value for p in ps]
                overall_rows.append(
                    {
                        "id": odef.id,
                        "label": odef.label,
                        "metric": odef.metric,
                        "stat": odef.stat,
                        "direction": odef.direction,
                        "unit": odef.unit or ps[-1].unit,
                        "status": "measured",
                        "value": r(_aggregate(vals, odef.stat)),
                        "n": len(vals),
                        "note": odef.note,
                    }
                )

        entities_out = []
        for ent in self.config.entities:
            if entity_filter and entity_filter.lower() not in (ent.id.lower(), ent.label.lower()):
                continue
            outcomes_out = []
            for odef in ent.outcomes:
                proj = odef.project or ent.project
                ps = (
                    by_proj_metric.get((proj, odef.metric), [])
                    if (proj and odef.metric)
                    else (by_metric.get(odef.metric, []) if odef.metric else [])
                )
                if not odef.metric or not ps:
                    outcomes_out.append(
                        {
                            "id": odef.id,
                            "label": odef.label,
                            "metric": odef.metric,
                            "stat": odef.stat,
                            "direction": odef.direction,
                            "unit": odef.unit,
                            "status": NOT_WIRED,
                            "value": None,
                            "n": 0,
                            "note": odef.note,
                        }
                    )
                else:
                    vals = [p.value for p in ps]
                    outcomes_out.append(
                        {
                            "id": odef.id,
                            "label": odef.label,
                            "metric": odef.metric,
                            "stat": odef.stat,
                            "direction": odef.direction,
                            "unit": odef.unit or ps[-1].unit,
                            "status": "measured",
                            "value": r(_aggregate(vals, odef.stat)),
                            "n": len(vals),
                            "note": odef.note,
                        }
                    )
            entities_out.append(
                {
                    "id": ent.id,
                    "label": ent.label,
                    "kind": ent.kind,
                    "project": ent.project,
                    "note": ent.note,
                    "outcomes": outcomes_out,
                }
            )

        return {
            "since": iso(since) if since else None,
            "entity_filter": entity_filter,
            "overall": overall_rows,
            "entities": entities_out,
        }
