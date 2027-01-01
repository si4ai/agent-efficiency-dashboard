"""BeforeAfterDiffAnalyzer: compare measurements before and after a split time."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from agent_efficiency_dashboard.analysis.aggregation import (
    AGGREGATION_MODES,
    aggregate_cumulative_gauge_with_meta,
)
from agent_efficiency_dashboard.analysis.base import Analyzer, median, r
from agent_efficiency_dashboard.analysis.ci_metrics import (
    compute_ci_diff,
    load_ci_runs,
)
from agent_efficiency_dashboard.analysis.cli_telemetry import (
    AdoptionGroup,
    compute_cli_telemetry_diff,
    load_cli_events,
)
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
        aggregation: str | None = None,
        include_telemetry: bool = True,
    ) -> DiffResult:
        if aggregation is not None and aggregation not in AGGREGATION_MODES:
            raise ValueError(f"aggregation must be one of {AGGREGATION_MODES}, got {aggregation!r}")

        lo = split_ts - window
        hi = split_ts + window
        grouped: dict[tuple[str, str], dict[str, list[MetricPoint]]] = {}
        units: dict[tuple[str, str], str] = {}

        for p in points:
            if project and p.project != project:
                continue
            if p.ts < lo or p.ts > hi:
                continue
            key = (p.project, p.metric)
            bucket = grouped.setdefault(key, {"before": [], "after": []})
            if p.ts < split_ts:
                bucket["before"].append(p)
            else:
                bucket["after"].append(p)
            if p.unit:
                units[key] = p.unit

        rows: list[MetricDiff] = []
        for (proj, met), g in sorted(grouped.items()):
            bpts = g["before"]
            apts = g["after"]
            mdef = self.config.metric_def(met)
            mode = aggregation or mdef.aggregation

            if mode == "cumulative_gauge":
                b_delta, b_resets = aggregate_cumulative_gauge_with_meta(
                    [(pt.ts, pt.value, pt.dims.get("period_id") or pt.dims.get("reset_at")) for pt in bpts]
                )
                a_delta, a_resets = aggregate_cumulative_gauge_with_meta(
                    [(pt.ts, pt.value, pt.dims.get("period_id") or pt.dims.get("reset_at")) for pt in apts]
                )
                bstat: float | None = b_delta if len(bpts) >= 2 else None
                astat: float | None = a_delta if len(apts) >= 2 else None
                bmed = bstat
                amed = astat
                spend_source = "gauge_delta"
            else:
                bvals = [pt.value for pt in bpts]
                avals = [pt.value for pt in apts]
                bstat = sum(bvals) / len(bvals) if bvals else None
                astat = sum(avals) / len(avals) if avals else None
                bmed = median(bvals) if bvals else None
                amed = median(avals) if avals else None
                b_resets = 0
                a_resets = 0
                spend_source = "measured"

            delta = (astat - bstat) if (bstat is not None and astat is not None) else None
            dpct = (
                ((astat - bstat) / abs(bstat) * 100.0)
                if (bstat is not None and astat is not None and bstat != 0)
                else None
            )
            min_n = 2 if mode == "cumulative_gauge" else self.config.min_samples
            verdict = self._verdict(len(bpts), len(apts), dpct, mdef.direction, met, min_samples=min_n)
            rows.append(
                MetricDiff(
                    project=proj,
                    metric=met,
                    unit=units.get((proj, met), mdef.unit),
                    direction=mdef.direction,
                    n_before=len(bpts),
                    n_after=len(apts),
                    before_mean=r(bstat),
                    after_mean=r(astat),
                    before_median=r(bmed) if bmed is not None else None,
                    after_median=r(amed) if amed is not None else None,
                    delta=r(delta),
                    delta_pct=r(dpct, 1),
                    verdict=verdict,
                    aggregation=mode,
                    spend_source=spend_source,
                    before_resets=b_resets,
                    after_resets=a_resets,
                )
            )

        telemetry_diff: dict[str, Any] | None = None
        if include_telemetry:
            t_paths = list(self.config.telemetry.paths)
            default_cli_file = self.config.data_dir / "cli_events.jsonl"
            if default_cli_file.exists():
                t_paths.append(str(default_cli_file))
            events, _, _ = load_cli_events(t_paths, agent=project, include_env=bool(t_paths))
            if events:
                groups = [
                    AdoptionGroup(name=g.name, preferred=g.preferred, raw=g.raw, agent=g.agent)
                    for g in self.config.adoption
                ]
                telemetry_diff = compute_cli_telemetry_diff(
                    events,
                    groups,
                    split_ts=split_ts,
                    window=window,
                    top_failures=self.config.telemetry.top_failures,
                )

        ci_diff: dict[str, Any] | None = None
        ci_paths = list(self.config.ci.paths)
        default_ci_file = self.config.data_dir / "ci_runs.jsonl"
        if default_ci_file.exists():
            ci_paths.append(str(default_ci_file))
        if ci_paths:
            ci_runs, _ = load_ci_runs(ci_paths, project=project)
            if ci_runs:
                ci_diff = compute_ci_diff(ci_runs, split_ts=split_ts, window=window)

        return DiffResult(
            split_ts=split_ts,
            window=window_label,
            marker=marker,
            project_filter=project,
            rows=tuple(rows),
            cli_telemetry_diff=telemetry_diff,
            ci_diff=ci_diff,
        )

    def _verdict(
        self,
        nb: int,
        na: int,
        dpct: float | None,
        direction: str,
        metric: str,
        *,
        min_samples: int | None = None,
    ) -> str:
        req = self.config.min_samples if min_samples is None else min_samples
        if nb < req or na < req:
            return "insufficient_samples"
        if dpct is None:
            return "undefined_baseline"
        threshold = self.config.threshold_for(metric)
        if abs(dpct) < threshold:
            return "unchanged"
        improved = dpct < 0 if direction == "lower_is_better" else dpct > 0
        return "improved" if improved else "regressed"
