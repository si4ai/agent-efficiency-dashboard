"""CollectorAdapter interface and declarative record-to-MetricPoint mapping."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from agent_efficiency_dashboard.clock import TimeParseError, iso, parse_time
from agent_efficiency_dashboard.config import CollectorConfig, MetricSpec
from agent_efficiency_dashboard.domain.models import MetricPoint


class CollectorError(Exception):
    """Raised when a collector cannot read or parse its source."""


@dataclass
class CollectResult:
    points: list[MetricPoint] = field(default_factory=list)
    cursor: dict[str, Any] = field(default_factory=dict)
    records_scanned: int = 0
    records_skipped: int = 0
    warnings: list[str] = field(default_factory=list)


def get_field(record: Any, path: str) -> Any:
    cur = record
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return cur


def _eval_metric_spec(spec: MetricSpec, record: dict[str, Any]) -> float | None:
    if spec.duration_from and spec.duration_to:
        start_raw = get_field(record, spec.duration_from)
        end_raw = get_field(record, spec.duration_to)
        if start_raw is None or end_raw is None:
            return None
        try:
            delta = (parse_time(end_raw) - parse_time(start_raw)).total_seconds()
        except TimeParseError:
            return None
        return max(0.0, delta) * spec.scale

    if spec.field is None:
        return 1.0 * spec.scale

    val = get_field(record, spec.field)
    if val is None:
        return None
    if spec.equals is not None:
        return 1.0 if val == spec.equals else 0.0
    if spec.not_equals is not None:
        return 1.0 if val != spec.not_equals else 0.0
    if spec.gt is not None:
        try:
            return 1.0 if float(val) > spec.gt else 0.0
        except (TypeError, ValueError):
            return None
    if isinstance(val, bool):
        return (1.0 if val else 0.0) * spec.scale
    try:
        return float(val) * spec.scale
    except (TypeError, ValueError):
        return None


class RecordMapper:
    """Maps raw dict records to MetricPoints using a CollectorConfig."""

    def __init__(self, cfg: CollectorConfig) -> None:
        self.cfg = cfg

    def _project_for(self, record: dict[str, Any]) -> str:
        if self.cfg.project_field:
            raw = get_field(record, self.cfg.project_field)
            if raw is not None and str(raw).strip():
                key = str(raw).strip()
                return self.cfg.project_map.get(key, key)
        return self.cfg.project

    def _timestamp_for(self, record: dict[str, Any], refresh_ts: datetime) -> datetime:
        if self.cfg.observed_at or not self.cfg.timestamp_field:
            return refresh_ts
        raw = get_field(record, self.cfg.timestamp_field)
        if raw is None or raw == "":
            return refresh_ts
        return parse_time(raw)

    def _dims_for(self, record: dict[str, Any]) -> dict[str, str]:
        dims: dict[str, str] = {}
        for d in self.cfg.dims:
            val = get_field(record, d)
            if val is not None and str(val) != "":
                dims[d] = str(val)
        return dims

    def map_records(
        self,
        records: list[tuple[str, dict[str, Any]]],
        refresh_ts: datetime,
        result: CollectResult,
    ) -> None:
        filtered: list[tuple[str, dict[str, Any]]] = []
        for fallback_id, rec in records:
            if not isinstance(rec, dict):
                result.records_skipped += 1
                continue
            if any(not rule.matches(rec, get_field) for rule in self.cfg.where):
                result.records_skipped += 1
                continue
            filtered.append((fallback_id, rec))

        if self.cfg.aggregate is not None:
            agg = self.cfg.aggregate
            buckets: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}
            for _, rec in filtered:
                proj = self._project_for(rec)
                dims = tuple(
                    (g, str(get_field(rec, g) or ""))
                    for g in agg.group_by
                )
                buckets[(proj, dims)] = buckets.get((proj, dims), 0) + 1
            for (proj, dims), count in sorted(buckets.items()):
                dim_dict = dict(dims)
                key_seed = f"{self.cfg.name}:{proj}:{agg.metric}:{iso(refresh_ts)}:{dims}"
                key = hashlib.sha256(key_seed.encode("utf-8")).hexdigest()[:16]
                result.points.append(
                    MetricPoint(
                        ts=refresh_ts,
                        project=proj,
                        metric=agg.metric,
                        value=float(count),
                        source=self.cfg.name,
                        key=key,
                        unit=agg.unit,
                        dims=dim_dict,
                    )
                )
            return

        for fallback_id, rec in filtered:
            proj = self._project_for(rec)
            try:
                ts = self._timestamp_for(rec, refresh_ts)
            except TimeParseError as exc:
                result.warnings.append(f"skipped record {fallback_id}: {exc}")
                result.records_skipped += 1
                continue
            dims = self._dims_for(rec)
            rec_id = (
                str(get_field(rec, self.cfg.id_field))
                if self.cfg.id_field and get_field(rec, self.cfg.id_field) is not None
                else fallback_id
            )
            for spec in self.cfg.metrics:
                val = _eval_metric_spec(spec, rec)
                if val is None:
                    continue
                key = f"{self.cfg.name}:{rec_id}:{spec.name}"
                result.points.append(
                    MetricPoint(
                        ts=ts,
                        project=proj,
                        metric=spec.name,
                        value=val,
                        source=self.cfg.name,
                        key=key,
                        unit=spec.unit,
                        dims=dims,
                    )
                )


def read_collector_chunk(fh: Any, offset: int) -> tuple[int, bytes]:
    """read from offset, skipping a line terminator appended after a consumed final record."""
    previous = b"\n"
    if offset > 0:
        fh.seek(offset - 1)
        previous = fh.read(1)
    fh.seek(offset)
    chunk = fh.read()
    skipped = 0
    if offset > 0 and previous != b"\n":
        if chunk.startswith(b"\r\n"):
            skipped = 2
        elif chunk.startswith(b"\n"):
            skipped = 1
        elif chunk.startswith(b"\r"):
            if chunk == b"\r":
                # wait to see whether the writer also appends a newline.
                return offset, b""
            skipped = 1
    return offset + skipped, chunk[skipped:]


class CollectorAdapter(ABC):
    """Base adapter for all metric collectors."""

    type_name: str = ""

    def __init__(self, cfg: CollectorConfig) -> None:
        self.cfg = cfg
        self.mapper = RecordMapper(cfg)

    def apply_value_cursor(
        self,
        records: list[tuple[str, dict[str, Any]]],
        cursor: dict[str, Any],
        result: CollectResult,
    ) -> list[tuple[str, dict[str, Any]]]:
        field_name = self.cfg.cursor_field or self.cfg.timestamp_field
        if not field_name:
            return records
        last_val = cursor.get("last_value")
        kept: list[tuple[str, dict[str, Any]]] = []
        max_val = last_val
        for fid, rec in records:
            if not isinstance(rec, dict):
                continue
            val = get_field(rec, field_name)
            if val is None:
                kept.append((fid, rec))
                continue
            sval = str(val)
            if last_val is not None and sval <= str(last_val):
                result.records_skipped += 1
                continue
            kept.append((fid, rec))
            if max_val is None or sval > str(max_val):
                max_val = sval
        if max_val is not None:
            cursor["last_value"] = max_val
        return kept

    @abstractmethod
    def collect(self, cursor: dict[str, Any], refresh_ts: datetime) -> CollectResult: ...
