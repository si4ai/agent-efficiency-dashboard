"""JSONL and JSON file implementation of MetricStore.

Layout under the data dir:
  state.json     cursors and last refresh summary
  history.jsonl  append-only normalized MetricPoints
  markers.jsonl  append-only ExperimentMarkers
  latest.json    rendered dashboard payload
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from agent_efficiency_dashboard.domain.models import ExperimentMarker, MetricPoint, RunState
from agent_efficiency_dashboard.storage.base import MetricStore


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")


class JsonlMetricStore(MetricStore):
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.state_path = self.data_dir / "state.json"
        self.history_path = self.data_dir / "history.jsonl"
        self.markers_path = self.data_dir / "markers.jsonl"
        self.latest_path = self.data_dir / "latest.json"

    def exists(self) -> bool:
        return self.state_path.exists() or self.history_path.exists()

    def ensure_dir(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_state(self) -> RunState:
        if not self.state_path.exists():
            return RunState()
        with self.state_path.open("r", encoding="utf-8") as fh:
            return RunState.from_dict(json.load(fh))

    def save_state(self, state: RunState) -> None:
        _atomic_write(self.state_path, json.dumps(state.to_dict(), indent=2, sort_keys=True) + "\n")

    def read_history(self) -> list[MetricPoint]:
        return [MetricPoint.from_dict(r) for r in _read_jsonl(self.history_path)]

    def append_history(self, points: list[MetricPoint]) -> None:
        _append_jsonl(self.history_path, [p.to_dict() for p in points])

    def read_markers(self) -> list[ExperimentMarker]:
        return [ExperimentMarker.from_dict(r) for r in _read_jsonl(self.markers_path)]

    def append_marker(self, marker: ExperimentMarker) -> None:
        _append_jsonl(self.markers_path, [marker.to_dict()])

    def write_latest(self, payload: dict[str, Any]) -> str:
        _atomic_write(self.latest_path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
        return str(self.latest_path)

    def read_latest(self) -> dict[str, Any] | None:
        if not self.latest_path.exists():
            return None
        with self.latest_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
