"""ingestAdapter interface and shared cursor/dedupe layer."""

from __future__ import annotations

import hashlib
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




def complete_line_bytes(chunk: bytes) -> bytes:
    """return the prefix of chunk that ends at the last newline."""
    if not chunk or chunk.endswith(b"\n"):
        return chunk
    end = chunk.rfind(b"\n")
    return chunk[: end + 1] if end >= 0 else b""


def is_complete_json(text: str) -> bool:
    """return True when text is a syntactically complete JSON value."""
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def complete_record_bytes(chunk: bytes, is_complete: Callable[[str], bool]) -> bytes:
    """exclude an unterminated final line only when that record is incomplete."""
    prefix = complete_line_bytes(chunk)
    if len(prefix) == len(chunk):
        return chunk
    tail = chunk[len(prefix) :].decode("utf-8", errors="replace")
    return chunk if is_complete(tail) else prefix


def csv_quotes_complete(text: str, delimiter: str = ",") -> bool:
    """return True when every quoted CSV field is closed and properly terminated."""
    state = "start"
    i = 0
    while i < len(text):
        ch = text[i]
        if state == "quoted":
            if ch == '"':
                if i + 1 < len(text) and text[i + 1] == '"':
                    i += 1
                else:
                    state = "closed"
        elif ch == delimiter:
            state = "start"
        elif ch in ("\r", "\n"):
            state = "start"
        elif state == "start" and ch == '"':
            state = "quoted"
        elif state == "closed":
            return False
        else:
            state = "plain"
        i += 1
    return state != "quoted"


def read_complete_text(path: Path, is_complete: Callable[[str], bool]) -> str:
    """read a text source, including a complete final record without a newline."""
    return complete_record_bytes(path.read_bytes(), is_complete).decode("utf-8", errors="replace")


def prefix_digest(path: Path, upto: int) -> str:
    """sha256 of the first upto bytes, used as a cursor content fingerprint."""
    digest = hashlib.sha256()
    remaining = max(0, int(upto))
    with path.open("rb") as fh:
        while remaining:
            chunk = fh.read(min(65536, remaining))
            if not chunk:
                break
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def file_cursor_start(path: Path, cursor: dict[str, Any] | None, offset: int, size: int, st_ino: int, st_dev: int) -> int:
    """return the byte offset to resume from, or 0 when the file was replaced."""
    if offset < 0 or offset > size:
        return 0
    cur = cursor or {}
    if "file_ino" in cur and int(cur["file_ino"]) != int(st_ino):
        return 0
    if "file_dev" in cur and int(cur["file_dev"]) != int(st_dev):
        return 0
    if "prefix_sha256" in cur and str(cur["prefix_sha256"]) != prefix_digest(path, offset):
        return 0
    return offset


def attach_file_identity(cursor: dict[str, Any], *, st_ino: int, st_dev: int, path: Path, offset: int) -> dict[str, Any]:
    out = dict(cursor)
    out["file_ino"] = int(st_ino)
    out["file_dev"] = int(st_dev)
    out["prefix_sha256"] = prefix_digest(path, offset)
    return out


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
                cursor=dict(cursor or {}),
                warnings=[f"source file not found: {path}"],
            )

        st = path.stat()
        start_offset = file_cursor_start(path, cursor, ledger.offset, st.st_size, st.st_ino, st.st_dev)
        parsed: list[CanonicalRecord] = []
        parse_errors = 0
        warnings: list[str] = []

        with path.open("rb") as fh:
            fh.seek(start_offset)
            raw_bytes = complete_record_bytes(fh.read(), is_complete_json)
        next_offset = start_offset + len(raw_bytes)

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
            cursor=attach_file_identity(
                ledger.to_cursor(),
                st_ino=st.st_ino,
                st_dev=st.st_dev,
                path=path,
                offset=next_offset,
            ),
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
