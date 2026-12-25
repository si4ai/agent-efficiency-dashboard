"""MetricStore repository interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from agent_efficiency_dashboard.domain.models import ExperimentMarker, MetricPoint, RunState


class MetricStore(ABC):
    """Durable local state: cursors, append-only history, markers and latest payload."""

    @abstractmethod
    def exists(self) -> bool: ...

    @abstractmethod
    def load_state(self) -> RunState: ...

    @abstractmethod
    def save_state(self, state: RunState) -> None: ...

    @abstractmethod
    def read_history(self) -> list[MetricPoint]: ...

    @abstractmethod
    def append_history(self, points: list[MetricPoint]) -> None: ...

    @abstractmethod
    def read_markers(self) -> list[ExperimentMarker]: ...

    @abstractmethod
    def append_marker(self, marker: ExperimentMarker) -> None: ...

    @abstractmethod
    def write_latest(self, payload: dict[str, Any]) -> str: ...

    @abstractmethod
    def read_latest(self) -> dict[str, Any] | None: ...
