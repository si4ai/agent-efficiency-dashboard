"""layer 3 unified aggregation and diff engine.

single shared implementation for:
- event_sum vs cumulative_gauge (with periodic reset handling)
- measured / gauge_delta / estimated spend source tagging
- cost-per-outcome and before/after marker diff calculations
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

from agent_efficiency_dashboard.domain.models import MetricPoint
from agent_efficiency_dashboard.schemas.records import SPEND_SOURCES, SpendRecord

AGGREGATION_MODES = ("event_sum", "cumulative_gauge")


@dataclass(frozen=True)
class AggregatedSeries:
    """result of aggregating a time-ordered metric or spend series."""

    total: float
    count: int
    mode: str
    spend_source: str
    resets: int = 0
    first_ts: datetime | None = None
    last_ts: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": float(self.total),
            "count": int(self.count),
            "mode": self.mode,
            "spend_source": self.spend_source,
            "resets": int(self.resets),
            "first_ts": self.first_ts.isoformat() if self.first_ts else None,
            "last_ts": self.last_ts.isoformat() if self.last_ts else None,
        }


def _validate_mode(mode: str) -> str:
    if mode not in AGGREGATION_MODES:
        raise ValueError(
            f"aggregation mode must be one of {AGGREGATION_MODES}, got {mode!r}"
        )
    return mode


def _validate_spend_source(spend_source: str) -> str:
    if spend_source not in SPEND_SOURCES:
        raise ValueError(
            f"spend_source must be one of {SPEND_SOURCES}, got {spend_source!r}"
        )
    return spend_source


def aggregate_event_sum(values: Sequence[float]) -> float:
    """sum additive per-event measurements."""
    return float(sum(float(v) for v in values))


def aggregate_cumulative_gauge(
    points: Sequence[tuple[datetime, float]],
) -> tuple[float, int]:
    """compute net consumption across cumulative gauge snapshots with reset handling.

    snapshots are sorted by timestamp. for consecutive snapshots (prev, curr):
    - if curr >= prev: adds (curr - prev).
    - if curr < prev: treats the drop as a periodic quota reset from 0, adds curr
      (clamped at >= 0), and increments the reset counter.

    returns (delta_total, reset_count). with 0 or 1 snapshots, delta_total is 0.0.
    """
    if len(points) < 2:
        return 0.0, 0
    ordered = sorted(points, key=lambda pair: pair[0])
    total = 0.0
    resets = 0
    prev = float(ordered[0][1])
    for _, raw_curr in ordered[1:]:
        curr = float(raw_curr)
        if curr >= prev:
            total += curr - prev
        else:
            resets += 1
            total += max(0.0, curr)
        prev = curr
    return float(total), resets


def aggregate_cumulative_gauge_with_meta(
    points: Sequence[tuple[datetime, float, str | None]],
) -> tuple[float, int]:
    """compute net consumption across cumulative gauge snapshots with explicit reset metadata.

    each tuple is (ts, value, period_or_reset_key). treats either curr < prev OR
    a non-empty period_or_reset_key change as a quota reset boundary.
    """
    if len(points) < 2:
        return 0.0, 0
    ordered = sorted(points, key=lambda item: item[0])
    total = 0.0
    resets = 0
    prev_val = float(ordered[0][1])
    prev_key = ordered[0][2] or ""
    for _, raw_curr, raw_key in ordered[1:]:
        curr = float(raw_curr)
        curr_key = raw_key or ""
        period_changed = bool(prev_key and curr_key and curr_key != prev_key)
        if period_changed or curr < prev_val:
            resets += 1
            total += max(0.0, curr)
        else:
            total += curr - prev_val
        prev_val = curr
        if curr_key:
            prev_key = curr_key
    return float(total), resets


def aggregate_spend_records(
    records: Sequence[SpendRecord],
    *,
    mode: str = "event_sum",
    spend_source: str | None = None,
) -> AggregatedSeries:
    """aggregate SpendRecord rows using event_sum or cumulative_gauge."""
    _validate_mode(mode)
    if spend_source is not None:
        _validate_spend_source(spend_source)

    if not records:
        default_src = spend_source or ("gauge_delta" if mode == "cumulative_gauge" else "measured")
        return AggregatedSeries(
            total=0.0,
            count=0,
            mode=mode,
            spend_source=default_src,
            resets=0,
            first_ts=None,
            last_ts=None,
        )

    ordered = sorted(records, key=lambda r: r.ts)
    if mode == "cumulative_gauge":
        total, resets = aggregate_cumulative_gauge_with_meta(
            [(r.ts, r.value, r.dims.get('period_id') or r.dims.get('reset_at')) for r in ordered]
        )
        resolved_source = spend_source or "gauge_delta"
    else:
        total = aggregate_event_sum([r.value for r in ordered])
        resets = 0
        if spend_source is not None:
            resolved_source = spend_source
        else:
            unique_sources = {r.spend_source for r in ordered}
            if len(unique_sources) == 1:
                resolved_source = next(iter(unique_sources))
            elif "estimated" in unique_sources:
                resolved_source = "estimated"
            elif "gauge_delta" in unique_sources:
                resolved_source = "gauge_delta"
            else:
                resolved_source = "measured"

    return AggregatedSeries(
        total=total,
        count=len(ordered),
        mode=mode,
        spend_source=resolved_source,
        resets=resets,
        first_ts=ordered[0].ts,
        last_ts=ordered[-1].ts,
    )


def aggregate_metric_points(
    points: Sequence[MetricPoint],
    *,
    mode: str = "event_sum",
    spend_source: str | None = None,
) -> AggregatedSeries:
    """aggregate existing MetricPoint rows through the unified engine."""
    _validate_mode(mode)
    if spend_source is not None:
        _validate_spend_source(spend_source)

    if not points:
        default_src = spend_source or ("gauge_delta" if mode == "cumulative_gauge" else "measured")
        return AggregatedSeries(
            total=0.0,
            count=0,
            mode=mode,
            spend_source=default_src,
            resets=0,
            first_ts=None,
            last_ts=None,
        )

    ordered = sorted(points, key=lambda p: p.ts)
    if mode == "cumulative_gauge":
        total, resets = aggregate_cumulative_gauge([(p.ts, p.value) for p in ordered])
        resolved_source = spend_source or "gauge_delta"
    else:
        total = aggregate_event_sum([p.value for p in ordered])
        resets = 0
        resolved_source = spend_source or "measured"

    return AggregatedSeries(
        total=total,
        count=len(ordered),
        mode=mode,
        spend_source=resolved_source,
        resets=resets,
        first_ts=ordered[0].ts,
        last_ts=ordered[-1].ts,
    )


def compute_cost_per_outcome(
    spend_total: float | None,
    outcome_count: int,
) -> tuple[float | None, str]:
    """compute spend / verified_outcomes with explicit status reporting."""
    if spend_total is None:
        return None, "missing_spend"
    if outcome_count <= 0:
        return None, "zero_outcomes"
    return float(spend_total) / float(outcome_count), "ok"


def compute_before_after_delta(
    before_points: Sequence[tuple[datetime, float]],
    after_points: Sequence[tuple[datetime, float]],
    *,
    mode: str = "event_sum",
) -> dict[str, Any]:
    """shared before/after delta helper for marker-based diffs."""
    _validate_mode(mode)
    if mode == "cumulative_gauge":
        before_val, before_resets = aggregate_cumulative_gauge(before_points)
        after_val, after_resets = aggregate_cumulative_gauge(after_points)
        b_has = len(before_points) >= 2
        a_has = len(after_points) >= 2
    else:
        before_val = aggregate_event_sum([v for _, v in before_points])
        after_val = aggregate_event_sum([v for _, v in after_points])
        before_resets = 0
        after_resets = 0
        b_has = len(before_points) > 0
        a_has = len(after_points) > 0

    b_out: float | None = before_val if b_has else None
    a_out: float | None = after_val if a_has else None
    delta: float | None = (
        (a_out - b_out) if (b_out is not None and a_out is not None) else None
    )
    delta_pct: float | None = (
        ((a_out - b_out) / abs(b_out) * 100.0)
        if (b_out is not None and a_out is not None and b_out != 0)
        else None
    )
    return {
        "mode": mode,
        "before": b_out,
        "after": a_out,
        "delta": delta,
        "delta_pct": delta_pct,
        "before_count": len(before_points),
        "after_count": len(after_points),
        "before_resets": before_resets,
        "after_resets": after_resets,
    }
