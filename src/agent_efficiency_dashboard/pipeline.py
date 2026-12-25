"""RefreshService and shared summary builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from agent_efficiency_dashboard.analysis.base import median, percentile, r
from agent_efficiency_dashboard.analysis.drags import TopDragsAnalyzer
from agent_efficiency_dashboard.analysis.regressions import RegressionDetector
from agent_efficiency_dashboard.clock import iso, now_utc, parse_duration
from agent_efficiency_dashboard.collectors.base import CollectorError
from agent_efficiency_dashboard.collectors.registry import CollectorRegistry
from agent_efficiency_dashboard.config import Config
from agent_efficiency_dashboard.domain.models import Diagnostic, ExperimentMarker, MetricPoint
from agent_efficiency_dashboard.storage.base import MetricStore


def describe_command(cmd: tuple[str, ...] | None) -> str:
    return " ".join(cmd) if cmd else ""


def current_points(history: list[MetricPoint]) -> list[MetricPoint]:
    """Deduplicate history by point key, keeping the latest write per key."""
    latest: dict[str, MetricPoint] = {}
    for p in history:
        latest[p.key] = p
    return sorted(latest.values(), key=lambda p: (p.ts, p.project, p.metric, p.key))


@dataclass
class RefreshOutcome:
    refreshed_at: datetime
    collectors_run: int = 0
    collectors_failed: int = 0
    points_added: int = 0
    records_scanned: int = 0
    per_collector: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "refreshed_at": iso(self.refreshed_at),
            "collectors_run": self.collectors_run,
            "collectors_failed": self.collectors_failed,
            "points_added": self.points_added,
            "records_scanned": self.records_scanned,
            "per_collector": self.per_collector,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


class RefreshService:
    """Runs configured collectors incrementally and appends only unseen point keys."""

    def __init__(
        self,
        config: Config,
        store: MetricStore,
        registry: CollectorRegistry,
    ) -> None:
        self.config = config
        self.store = store
        self.registry = registry

    def refresh(
        self,
        collector_name: str | None = None,
        now: datetime | None = None,
    ) -> RefreshOutcome:
        ts = now or now_utc()
        state = self.store.load_state()
        existing_keys = {p.key for p in self.store.read_history()}
        outcome = RefreshOutcome(refreshed_at=ts)

        targets = list(self.config.collectors)
        if collector_name:
            targets = [c for c in targets if c.name == collector_name]
            if not targets:
                names = ", ".join(c.name for c in self.config.collectors) or "(none)"
                raise CollectorError(
                    f"unknown collector '{collector_name}'; configured collectors: {names}"
                )

        new_points: list[MetricPoint] = []
        for col_cfg in targets:
            outcome.collectors_run += 1
            adapter = self.registry.create(col_cfg)
            cur = dict(state.cursors.get(col_cfg.name, {}))
            try:
                res = adapter.collect(cur, ts)
            except CollectorError as exc:
                outcome.collectors_failed += 1
                outcome.per_collector.append(
                    {"name": col_cfg.name, "status": "error", "error": str(exc)}
                )
                outcome.diagnostics.append(
                    Diagnostic(
                        level="error",
                        source=col_cfg.name,
                        message=str(exc),
                        next_command=f"aed refresh --collector {col_cfg.name}",
                    )
                )
                continue

            added = 0
            for p in res.points:
                if p.key in existing_keys:
                    continue
                existing_keys.add(p.key)
                new_points.append(p)
                added += 1
            state.cursors[col_cfg.name] = res.cursor
            outcome.points_added += added
            outcome.records_scanned += res.records_scanned
            outcome.per_collector.append(
                {
                    "name": col_cfg.name,
                    "status": "ok",
                    "records_scanned": res.records_scanned,
                    "points_added": added,
                    "warnings": list(res.warnings),
                }
            )
            for w in res.warnings:
                outcome.diagnostics.append(Diagnostic(level="warning", source=col_cfg.name, message=w))

        self.store.append_history(new_points)
        state.last_refresh = iso(ts)
        state.last_refresh_summary = outcome.to_dict()
        self.store.save_state(state)
        return outcome


def build_summary(
    config: Config,
    history: list[MetricPoint],
    markers: list[ExperimentMarker],
    *,
    state_last_refresh: str | None = None,
    project: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    ts_now = now or now_utc()
    points = current_points(history)
    if project:
        points = [p for p in points if p.project == project]
    window = parse_duration(config.diff_window)
    groups: dict[tuple[str, str], list[MetricPoint]] = {}
    for p in points:
        groups.setdefault((p.project, p.metric), []).append(p)
    metrics = []
    for (proj, met), ps in sorted(groups.items()):
        vals = [p.value for p in ps]
        mdef = config.metric_def(met)
        metrics.append(
            {
                "project": proj,
                "metric": met,
                "unit": ps[-1].unit or mdef.unit,
                "direction": mdef.direction,
                "n": len(vals),
                "sum": r(sum(vals)),
                "mean": r(sum(vals) / len(vals)),
                "median": r(median(vals)),
                "p95": r(percentile(vals, 95)),
                "latest": ps[-1].value,
                "latest_ts": iso(ps[-1].ts),
                "first_ts": iso(ps[0].ts),
            }
        )
    regressions = RegressionDetector(config).analyze(points, markers, now=ts_now, window=window)
    drags = TopDragsAnalyzer(config).analyze(points, markers, limit=0)
    sources = []
    for c in config.collectors:
        src = c.path if c.path else describe_command(c.command)
        sources.append({"name": c.name, "type": c.type, "project": c.project, "source": src})
    projects = sorted({p.project for p in points} | set(config.projects()))
    return {
        "generated_at": iso(ts_now),
        "last_refresh": state_last_refresh,
        "project_filter": project,
        "window": config.diff_window,
        "projects": projects,
        "sources": sources,
        "totals": {
            "points": len(points),
            "history_rows": len(history),
            "markers": len(markers),
            "metrics": len({p.metric for p in points}),
            "projects": len({p.project for p in points}),
        },
        "metrics": metrics,
        "regressions": [x.to_dict() for x in regressions],
        "drags": [d.to_dict() for d in drags],
        "markers": [m.to_dict() for m in markers],
    }
