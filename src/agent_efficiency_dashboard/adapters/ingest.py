"""ingestAdapter interface and shared cursor/dedupe layer."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Generic, Protocol, Sequence, TypeVar, runtime_checkable

from agent_efficiency_dashboard.adapters.registry import AdapterRegistry
from agent_efficiency_dashboard.schemas.records import (
    CanonicalRecord,
    SchemaValidationError,
    parse_record,
)

INGEST_ENTRY_POINT_GROUP = "agent_efficiency_dashboard.ingest_adapters"
DEFAULT_MAX_SEEN_IDS = 10000

T = TypeVar("T")


@dataclass(frozen=True)
class IngestResult(Generic[T]):
    """normalized records, next cursor, and diagnostic counters from an ingest pass."""

    records: list[T] = field(default_factory=list)
    cursor: dict[str, Any] = field(default_factory=dict)
    skipped_duplicates: int = 0
    parse_errors: int = 0
    warnings: list[str] = field(default_factory=list)


class DedupeLedger:
    """shared bounded cursor + ID deduplication ledger across all IngestAdapters."""

    def __init__(
        self,
        cursor: dict[str, Any] | None = None,
        *,
        max_seen_ids: int = DEFAULT_MAX_SEEN_IDS,
    ) -> None:
        self.max_seen_ids = max(1, int(max_seen_ids))
        raw = dict(cursor or {})
        seen_list = [str(x) for x in raw.get("seen_ids", [])]
        self._order: list[str] = seen_list[-self.max_seen_ids :]
        self._seen: set[str] = set(self._order)
        self.offset: int = int(raw.get("offset", 0))
        self.watermark: str = str(raw.get("watermark", ""))

    def contains(self, record_id: str) -> bool:
        return record_id in self._seen

    def mark(self, record_id: str) -> bool:
        """record an ID. returns True if newly added, False if duplicate."""
        if record_id in self._seen:
            return False
        self._order.append(record_id)
        self._seen.add(record_id)
        if len(self._order) > self.max_seen_ids:
            evicted = self._order.pop(0)
            self._seen.discard(evicted)
        return True

    def filter_new(
        self,
        records: Sequence[T],
        id_fn: Callable[[T], str],
    ) -> tuple[list[T], int]:
        """filter records against seen IDs, preserving order and returning (new, skipped)."""
        kept: list[T] = []
        skipped = 0
        for rec in records:
            rid = id_fn(rec)
            if self.mark(rid):
                kept.append(rec)
            else:
                skipped += 1
        return kept, skipped

    def to_cursor(self) -> dict[str, Any]:
        return {
            "offset": self.offset,
            "watermark": self.watermark,
            "seen_ids": list(self._order),
        }


def default_record_id(record: CanonicalRecord) -> str:
    """stable identifier for deduplicating canonical records."""
    rec_id = getattr(record, "id", "")
    if rec_id:
        return f"{record.RECORD_KIND}:{rec_id}"
    session_id = getattr(record, "session_id", "")
    agent = getattr(record, "agent", "")
    ts = getattr(record, "ts", "")
    tool = getattr(record, "tool", "")
    return f"{record.RECORD_KIND}:{session_id}:{agent}:{ts}:{tool}"


@runtime_checkable
class IngestAdapter(Protocol):
    """protocol for declarative file (regex/CSV/JSONL) and command ingesters."""

    name: str
    record_kind: str

    def ingest(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> IngestResult[CanonicalRecord]: ...


class BaseIngestAdapter(ABC):
    """abstract base class for IngestAdapter implementations."""

    name: str = "ingest"
    record_kind: str = "outcome"

    @abstractmethod
    def ingest(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> IngestResult[CanonicalRecord]: ...


class NoOpIngestAdapter(BaseIngestAdapter):
    """deterministic no-op fallback when no ingest adapter is configured."""

    name = "noop"
    record_kind = "outcome"

    def ingest(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> IngestResult[CanonicalRecord]:
        return IngestResult(records=[], cursor=dict(cursor or {}))


class JsonlIngestAdapter(BaseIngestAdapter):
    """incremental canonical JSONL ingester backed by DedupeLedger."""

    name = "jsonl"

    def __init__(self, record_kind: str = "outcome", *, max_seen_ids: int = DEFAULT_MAX_SEEN_IDS) -> None:
        self.record_kind = record_kind
        self.max_seen_ids = max_seen_ids

    def ingest(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> IngestResult[CanonicalRecord]:
        path = Path(source)
        ledger = DedupeLedger(cursor, max_seen_ids=self.max_seen_ids)
        if not path.exists():
            return IngestResult(
                records=[],
                cursor=ledger.to_cursor(),
                warnings=[f"source file not found: {path}"],
            )

        size = path.stat().st_size
        start_offset = ledger.offset if 0 <= ledger.offset <= size else 0
        parsed: list[CanonicalRecord] = []
        parse_errors = 0
        warnings: list[str] = []

        with path.open("rb") as fh:
            fh.seek(start_offset)
            raw_bytes = fh.read()
            next_offset = fh.tell()

        for lineno, line in enumerate(raw_bytes.decode("utf-8", errors="replace").splitlines(), start=1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
                rec = parse_record(self.record_kind, payload)
                parsed.append(rec)
            except (json.JSONDecodeError, SchemaValidationError) as exc:
                parse_errors += 1
                warnings.append(f"line {lineno}: {exc}")

        ledger.offset = next_offset
        new_records, skipped = ledger.filter_new(parsed, default_record_id)
        return IngestResult(
            records=new_records,
            cursor=ledger.to_cursor(),
            skipped_duplicates=skipped,
            parse_errors=parse_errors,
            warnings=warnings,
        )


def build_ingest_registry() -> AdapterRegistry[IngestAdapter]:
    from agent_efficiency_dashboard.adapters.declarative_ingest import (
        CommandIngestAdapter,
        CsvIngestAdapter,
        JsonlFieldMapIngestAdapter,
        RegexLogIngestAdapter,
    )

    return AdapterRegistry(
        kind="ingest",
        entry_point_group=INGEST_ENTRY_POINT_GROUP,
        builtins={
            "noop": NoOpIngestAdapter,
            "jsonl": JsonlIngestAdapter,
            "regex": RegexLogIngestAdapter,
            "csv": CsvIngestAdapter,
            "jsonl_map": JsonlFieldMapIngestAdapter,
            "command": CommandIngestAdapter,
        },
    )
