"""contract tests for layer 3 unified aggregation and diff engine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agent_efficiency_dashboard.analysis.aggregation import (
    aggregate_cumulative_gauge,
    aggregate_event_sum,
    aggregate_metric_points,
    aggregate_spend_records,
    compute_before_after_delta,
    compute_cost_per_outcome,
)
from agent_efficiency_dashboard.domain.models import MetricPoint
from agent_efficiency_dashboard.schemas import SpendRecord

T0 = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_event_sum_and_cumulative_gauge_with_resets() -> None:
    assert aggregate_event_sum([10.0, 20.5, 4.5]) == pytest.approx(35.0)
    assert aggregate_cumulative_gauge([]) == (0.0, 0)
    assert aggregate_cumulative_gauge([(T0, 50.0)]) == (0.0, 0)

    # Monotonic snapshots: (25-10) + (40-25) = 30
    pts = [
        (T0 + timedelta(hours=2), 40.0),
        (T0, 10.0),
        (T0 + timedelta(hours=1), 25.0),
    ]
    assert aggregate_cumulative_gauge(pts) == (pytest.approx(30.0), 0)

    # Reset drop (95 -> 10): (95-80) + 10 + (30-10) = 45, 1 reset
    reset_pts = [
        (T0, 80.0),
        (T0 + timedelta(hours=1), 95.0),
        (T0 + timedelta(hours=2), 10.0),
        (T0 + timedelta(hours=3), 30.0),
    ]
    delta, resets = aggregate_cumulative_gauge(reset_pts)
    assert delta == pytest.approx(45.0)
    assert resets == 1


def test_aggregate_spend_records_source_tagging() -> None:
    records = [
        SpendRecord(id="s1", ts=T0, project="p", metric="quota_pct", value=20.0, spend_source="measured"),
        SpendRecord(id="s2", ts=T0 + timedelta(hours=1), project="p", metric="quota_pct", value=55.0, spend_source="measured"),
    ]
    summed = aggregate_spend_records(records, mode="event_sum")
    assert summed.total == pytest.approx(75.0)
    assert summed.spend_source == "measured"
    assert summed.resets == 0

    gauged = aggregate_spend_records(records, mode="cumulative_gauge")
    assert gauged.total == pytest.approx(35.0)
    assert gauged.spend_source == "gauge_delta"
    assert gauged.resets == 0

    est = [
        SpendRecord(id="e1", ts=T0, project="p", metric="tokens", value=100.0, spend_source="estimated"),
    ]
    assert aggregate_spend_records(est).spend_source == "estimated"

    with pytest.raises(ValueError, match="aggregation mode"):
        aggregate_spend_records(records, mode="invalid")


def test_aggregate_metric_points_and_cost_per_outcome() -> None:
    pts = [
        MetricPoint(ts=T0, project="p", metric="quota", value=10.0, source="c", key="k1"),
        MetricPoint(ts=T0 + timedelta(hours=1), project="p", metric="quota", value=30.0, source="c", key="k2"),
    ]
    res = aggregate_metric_points(pts, mode="cumulative_gauge")
    assert res.total == pytest.approx(20.0)
    assert res.spend_source == "gauge_delta"

    assert compute_cost_per_outcome(100.0, 4) == (pytest.approx(25.0), "ok")
    assert compute_cost_per_outcome(None, 4) == (None, "missing_spend")
    assert compute_cost_per_outcome(100.0, 0) == (None, "zero_outcomes")


def test_compute_before_after_delta_both_modes() -> None:
    before = [(T0, 10.0), (T0 + timedelta(hours=1), 30.0)]
    after = [(T0 + timedelta(hours=2), 5.0), (T0 + timedelta(hours=3), 15.0)]

    ev = compute_before_after_delta(before, after, mode="event_sum")
    assert ev["before"] == pytest.approx(40.0)
    assert ev["after"] == pytest.approx(20.0)
    assert ev["delta"] == pytest.approx(-20.0)
    assert ev["delta_pct"] == pytest.approx(-50.0)

    gg = compute_before_after_delta(before, after, mode="cumulative_gauge")
    assert gg["before"] == pytest.approx(20.0)
    assert gg["after"] == pytest.approx(10.0)
    assert gg["delta"] == pytest.approx(-10.0)
    assert gg["delta_pct"] == pytest.approx(-50.0)
