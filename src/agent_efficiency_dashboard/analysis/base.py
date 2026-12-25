"""Analyzer interface and deterministic statistics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from agent_efficiency_dashboard.config import Config
from agent_efficiency_dashboard.domain.models import ExperimentMarker, MetricPoint


def r(value: float | None, digits: int = 2) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    rank = (pct / 100.0) * (len(s) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(s) - 1)
    frac = rank - lo
    return float(s[lo] + (s[hi] - s[lo]) * frac)


class Analyzer(ABC):
    """Strategy interface for metric analyzers."""

    def __init__(self, config: Config) -> None:
        self.config = config

    @abstractmethod
    def analyze(
        self,
        points: list[MetricPoint],
        markers: list[ExperimentMarker],
        **kwargs: Any,
    ) -> Any: ...
