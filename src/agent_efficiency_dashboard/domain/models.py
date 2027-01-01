"""Domain models: normalized points, markers, run state, diagnostics and diff results."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from agent_efficiency_dashboard.clock import iso, parse_time

DIRECTIONS = ("lower_is_better", "higher_is_better")
MARKER_KINDS = ("skill", "prompt", "tool", "config", "release", "code", "other")


@dataclass(frozen=True)
class MetricPoint:
    """One normalized measurement from one collector."""

    ts: datetime
    project: str
    metric: str
    value: float
    source: str
    key: str
    unit: str = ""
    dims: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": iso(self.ts),
            "project": self.project,
            "metric": self.metric,
            "value": self.value,
            "unit": self.unit,
            "source": self.source,
            "key": self.key,
            "dims": dict(self.dims),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetricPoint":
        return cls(
            ts=parse_time(data["ts"]),
            project=str(data["project"]),
            metric=str(data["metric"]),
            value=float(data["value"]),
            source=str(data.get("source", "")),
            key=str(data["key"]),
            unit=str(data.get("unit", "")),
            dims={str(k): str(v) for k, v in dict(data.get("dims", {})).items()},
        )


@dataclass(frozen=True)
class ExperimentMarker:
    """A recorded skill, prompt, tool, config or release change to attribute deltas to."""

    id: str
    ts: datetime
    project: str
    label: str
    kind: str = "other"
    hypothesis: str = ""
    ref: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ts": iso(self.ts),
            "project": self.project,
            "label": self.label,
            "kind": self.kind,
            "hypothesis": self.hypothesis,
            "ref": self.ref,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentMarker":
        return cls(
            id=str(data["id"]),
            ts=parse_time(data["ts"]),
            project=str(data.get("project", "all")),
            label=str(data["label"]),
            kind=str(data.get("kind", "other")),
            hypothesis=str(data.get("hypothesis", "")),
            ref=str(data.get("ref", "")),
        )


@dataclass
class RunState:
    """Durable refresh state: per-collector cursors plus the last refresh summary."""

    cursors: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_refresh: str | None = None
    last_refresh_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursors": self.cursors,
            "last_refresh": self.last_refresh,
            "last_refresh_summary": self.last_refresh_summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunState":
        return cls(
            cursors=dict(data.get("cursors", {})),
            last_refresh=data.get("last_refresh"),
            last_refresh_summary=dict(data.get("last_refresh_summary", {})),
        )


@dataclass(frozen=True)
class Diagnostic:
    """A self-correcting message: what went wrong and the exact next command."""

    level: str
    message: str
    next_command: str = ""
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"level": self.level, "message": self.message}
        if self.source:
            out["source"] = self.source
        if self.next_command:
            out["next"] = self.next_command
        return out


@dataclass(frozen=True)
class MetricDiff:
    """Before/after statistics for one (project, metric) around a split time."""

    project: str
    metric: str
    unit: str
    direction: str
    n_before: int
    n_after: int
    before_mean: float | None
    after_mean: float | None
    before_median: float | None
    after_median: float | None
    delta: float | None
    delta_pct: float | None
    verdict: str
    aggregation: str = "event_sum"
    spend_source: str = "measured"
    before_resets: int = 0
    after_resets: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "project": self.project,
            "metric": self.metric,
            "unit": self.unit,
            "direction": self.direction,
            "n_before": self.n_before,
            "n_after": self.n_after,
            "before_mean": self.before_mean,
            "after_mean": self.after_mean,
            "before_median": self.before_median,
            "after_median": self.after_median,
            "delta": self.delta,
            "delta_pct": self.delta_pct,
            "verdict": self.verdict,
            "aggregation": self.aggregation,
            "spend_source": self.spend_source,
        }
        if self.aggregation == "cumulative_gauge" or self.before_resets or self.after_resets:
            out["before_resets"] = self.before_resets
            out["after_resets"] = self.after_resets
        return out


@dataclass(frozen=True)
class DiffResult:
    """Complete before/after comparison around a marker or timestamp."""

    split_ts: datetime
    window: str
    marker: ExperimentMarker | None
    project_filter: str | None
    rows: tuple[MetricDiff, ...]
    cli_telemetry_diff: dict[str, Any] | None = None
    ci_diff: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "split_ts": iso(self.split_ts),
            "window": self.window,
            "marker": self.marker.to_dict() if self.marker else None,
            "project_filter": self.project_filter,
            "rows": [row.to_dict() for row in self.rows],
        }
        if self.cli_telemetry_diff is not None:
            out["cli_telemetry_diff"] = self.cli_telemetry_diff
        if self.ci_diff is not None:
            out["ci_diff"] = self.ci_diff
        return out


@dataclass(frozen=True)
class DragItem:
    """One ranked drag item by total impact."""

    project: str
    metric: str
    unit: str
    n: int
    total: float
    mean: float
    p95: float
    max_val: float
    top_dims: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "metric": self.metric,
            "unit": self.unit,
            "n": self.n,
            "total": self.total,
            "mean": self.mean,
            "p95": self.p95,
            "max": self.max_val,
            "top_dims": [{"dim": k, "total": v} for k, v in self.top_dims],
        }
