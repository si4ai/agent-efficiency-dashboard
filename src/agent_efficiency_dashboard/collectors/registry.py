"""Collector registry: built-ins plus agent_efficiency_dashboard.collectors entry_points."""

from __future__ import annotations

from importlib import metadata

from agent_efficiency_dashboard.collectors.base import CollectorAdapter
from agent_efficiency_dashboard.collectors.command import CommandCollector
from agent_efficiency_dashboard.collectors.command_logs import CommandLogsCollector
from agent_efficiency_dashboard.collectors.csv import CsvCollector
from agent_efficiency_dashboard.collectors.jsonl import JsonlCollector
from agent_efficiency_dashboard.collectors.transcripts import TranscriptCollector
from agent_efficiency_dashboard.config import CollectorConfig

ENTRY_POINT_GROUP = "agent_efficiency_dashboard.collectors"


class CollectorRegistry:
    def __init__(self, load_plugins: bool = True) -> None:
        self._types: dict[str, type[CollectorAdapter]] = {
            JsonlCollector.type_name: JsonlCollector,
            CsvCollector.type_name: CsvCollector,
            CommandCollector.type_name: CommandCollector,
            TranscriptCollector.type_name: TranscriptCollector,
            CommandLogsCollector.type_name: CommandLogsCollector,
        }
        self.plugin_errors: dict[str, str] = {}
        if load_plugins:
            self._load_plugins()

    def _load_plugins(self) -> None:
        try:
            eps = metadata.entry_points(group=ENTRY_POINT_GROUP)
        except Exception:  # pragma: no cover - importlib failure
            return
        for ep in eps:
            if ep.name in self._types and ep.value.startswith("agent_efficiency_dashboard."):
                continue
            try:
                cls = ep.load()
            except Exception as exc:  # pragma: no cover - broken plugin
                self.plugin_errors[ep.name] = str(exc)
                continue
            if isinstance(cls, type) and issubclass(cls, CollectorAdapter):
                self._types[ep.name] = cls

    def register(self, name: str, cls: type[CollectorAdapter]) -> None:
        self._types[name] = cls

    def types(self) -> set[str]:
        return set(self._types)

    def create(self, cfg: CollectorConfig) -> CollectorAdapter:
        return self._types[cfg.type](cfg)
