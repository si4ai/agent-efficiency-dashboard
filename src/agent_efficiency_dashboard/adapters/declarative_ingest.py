"""declarative file (regex, CSV/TSV, JSONL field-map) and command IngestAdapters (#1715).

converts plain log files, CSV/TSV exports, arbitrary JSONL logs, or user
command stdout into canonical aed JSONL records deterministically with shared
DedupeLedger cursoring.
"""

from __future__ import annotations

import csv
import io
import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Sequence

from agent_efficiency_dashboard.adapters.ingest import (
    BaseIngestAdapter,
    DedupeLedger,
    IngestResult,
    complete_line_bytes,
    csv_quotes_complete,
    is_complete_json,
    read_complete_text,
    default_record_id,
)
from agent_efficiency_dashboard.schemas.records import (
    CanonicalRecord,
    SchemaValidationError,
    parse_record,
)


def _lookup_dotted(obj: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = obj
    for part in dotted_key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _coerce_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "y")


_BOOLEAN_FIELDS = {
    "outcome": ("verified", "reopened_or_reverted"),
    "ci_run": ("reused_or_skipped",),
    "transcript_turn": ("ok", "compaction_event"),
}


def _parse_json_bool(field_name: str, val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        text = val.strip().lower()
        if text in ("true", "false"):
            return text == "true"
    raise SchemaValidationError(f"field must be a boolean: {field_name}")


def _apply_mapping(
    raw_row: dict[str, Any],
    *,
    field_map: dict[str, str],
    defaults: dict[str, Any],
    record_kind: str,
    json_values: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = dict(defaults)
    if field_map:
        for target_field, source_key in field_map.items():
            val = _lookup_dotted(raw_row, source_key)
            if val is not None and val != "":
                out[target_field] = val
    else:
        for k, v in raw_row.items():
            if v is not None and v != "":
                out[str(k)] = v

    if json_values:
        for field_name in _BOOLEAN_FIELDS.get(record_kind, ()):
            if field_name in out:
                out[field_name] = _parse_json_bool(field_name, out[field_name])
    elif record_kind == "outcome":
        if "verified" in out:
            out["verified"] = _coerce_bool(out["verified"])
        if "reopened_or_reverted" in out:
            out["reopened_or_reverted"] = _coerce_bool(out["reopened_or_reverted"])
    elif record_kind == "cli_event":
        if not str(out.get("id") or "").strip():
            digest = hashlib.sha256(
                json.dumps(out, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()[:16]
            out["id"] = f"cli-{digest}"
        if not str(out.get("agent") or "").strip():
            out["agent"] = str(out.get("project") or "default")
        if out.get("duration_ms") is None or out.get("duration_ms") == "":
            out["duration_ms"] = 0.0
    elif record_kind == "spend" and not str(out.get("id") or "").strip():
        digest = hashlib.sha256(
            json.dumps(out, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        out["id"] = f"sp-{digest}"
    return out


class RegexLogIngestAdapter(BaseIngestAdapter):
    """parse plain-text log lines matching a named-group regex into canonical records."""

    name = "regex"

    def __init__(
        self,
        *,
        pattern: str,
        record_kind: str = "outcome",
        field_map: dict[str, str] | None = None,
        defaults: dict[str, Any] | None = None,
    ) -> None:
        self.pattern = re.compile(pattern)
        self.record_kind = record_kind
        self.field_map = dict(field_map or {})
        self.defaults = dict(defaults or {})

    def ingest(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> IngestResult[CanonicalRecord]:
        path = Path(source)
        ledger = DedupeLedger(cursor)
        if not path.exists():
            return IngestResult(
                records=[],
                cursor=ledger.to_cursor(),
                warnings=[f"source file not found: {path}"],
            )
        parsed: list[CanonicalRecord] = []
        parse_errors = 0
        warnings: list[str] = []
        text = read_complete_text(path, lambda tail: self.pattern.search(tail.rstrip("\r\n")) is not None)
        for lineno, raw_line in enumerate(text.splitlines(keepends=True), start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            m = self.pattern.search(line)
            if not m:
                continue
            row = _apply_mapping(
                m.groupdict(),
                field_map=self.field_map,
                defaults=self.defaults,
                record_kind=self.record_kind,
            )
            try:
                parsed.append(parse_record(self.record_kind, row))
            except SchemaValidationError as exc:
                parse_errors += 1
                warnings.append(f"{path}:{lineno}: {exc}")
        new_recs, skipped = ledger.filter_new(parsed, default_record_id)
        return IngestResult(
            records=new_recs,
            cursor=ledger.to_cursor(),
            skipped_duplicates=skipped,
            parse_errors=parse_errors,
            warnings=warnings,
        )


class CsvIngestAdapter(BaseIngestAdapter):
    """parse CSV or TSV files with declarative column mapping into canonical records."""

    name = "csv"

    def _read_source(self, path: Path) -> str:
        raw = path.read_bytes()
        prefix = complete_line_bytes(raw)
        full = raw.decode("utf-8", errors="replace")
        if len(prefix) == len(raw):
            return full

        # track logical CSV rows, including quoted fields that span newlines.
        parts = full.split("\n")
        physical = [part + "\n" for part in parts[:-1]]
        physical.append(parts[-1])
        reader = csv.reader(physical, delimiter=self.delimiter)
        header = next(reader, None)
        start = reader.line_num
        if header is None or start >= len(physical):
            return prefix.decode("utf-8", errors="replace")
        for _row in reader:
            if reader.line_num >= len(physical):
                break
            start = reader.line_num
        tail = "".join(physical[start:])
        final_rows = (
            list(csv.reader(io.StringIO(tail), delimiter=self.delimiter))
            if csv_quotes_complete(tail, self.delimiter)
            else []
        )
        if (
            len(final_rows) == 1
            and final_rows[0]
            and len(final_rows[0]) == len(header)
        ):
            return full
        return "".join(physical[:start])

    def __init__(
        self,
        *,
        record_kind: str = "outcome",
        delimiter: str = ",",
        field_map: dict[str, str] | None = None,
        defaults: dict[str, Any] | None = None,
    ) -> None:
        self.record_kind = record_kind
        self.delimiter = delimiter
        self.field_map = dict(field_map or {})
        self.defaults = dict(defaults or {})

    def ingest(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> IngestResult[CanonicalRecord]:
        path = Path(source)
        ledger = DedupeLedger(cursor)
        if not path.exists():
            return IngestResult(
                records=[],
                cursor=ledger.to_cursor(),
                warnings=[f"source file not found: {path}"],
            )
        parsed: list[CanonicalRecord] = []
        parse_errors = 0
        warnings: list[str] = []
        reader = csv.DictReader(io.StringIO(self._read_source(path)), delimiter=self.delimiter)
        for lineno, raw_row in enumerate(reader, start=2):
            row = _apply_mapping(
                raw_row,
                field_map=self.field_map,
                defaults=self.defaults,
                record_kind=self.record_kind,
            )
            try:
                parsed.append(parse_record(self.record_kind, row))
            except SchemaValidationError as exc:
                parse_errors += 1
                warnings.append(f"{path}:{lineno}: {exc}")
        new_recs, skipped = ledger.filter_new(parsed, default_record_id)
        return IngestResult(
            records=new_recs,
            cursor=ledger.to_cursor(),
            skipped_duplicates=skipped,
            parse_errors=parse_errors,
            warnings=warnings,
        )


class JsonlFieldMapIngestAdapter(BaseIngestAdapter):
    """parse JSONL files with declarative dotted field_map rules into canonical records."""

    name = "jsonl_map"

    def __init__(
        self,
        *,
        record_kind: str = "outcome",
        field_map: dict[str, str] | None = None,
        defaults: dict[str, Any] | None = None,
    ) -> None:
        self.record_kind = record_kind
        self.field_map = dict(field_map or {})
        self.defaults = dict(defaults or {})

    def ingest(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> IngestResult[CanonicalRecord]:
        path = Path(source)
        ledger = DedupeLedger(cursor)
        if not path.exists():
            return IngestResult(
                records=[],
                cursor=ledger.to_cursor(),
                warnings=[f"source file not found: {path}"],
            )
        parsed: list[CanonicalRecord] = []
        parse_errors = 0
        warnings: list[str] = []
        for lineno, raw_line in enumerate(read_complete_text(path, is_complete_json).splitlines(keepends=True), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise SchemaValidationError("line is not a JSON object")
                row = _apply_mapping(
                    payload,
                    field_map=self.field_map,
                    defaults=self.defaults,
                    record_kind=self.record_kind,
                    json_values=True,
                )
                parsed.append(parse_record(self.record_kind, row))
            except (json.JSONDecodeError, SchemaValidationError) as exc:
                parse_errors += 1
                warnings.append(f"{path}:{lineno}: {exc}")
        new_recs, skipped = ledger.filter_new(parsed, default_record_id)
        return IngestResult(
            records=new_recs,
            cursor=ledger.to_cursor(),
            skipped_duplicates=skipped,
            parse_errors=parse_errors,
            warnings=warnings,
        )


class CommandIngestAdapter(BaseIngestAdapter):
    """run a user command emitting JSONL lines on stdout and ingest into canonical records."""

    name = "command"

    def __init__(
        self,
        *,
        record_kind: str = "outcome",
        field_map: dict[str, str] | None = None,
        defaults: dict[str, Any] | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.record_kind = record_kind
        self.field_map = dict(field_map or {})
        self.defaults = dict(defaults or {})
        self.timeout_s = float(timeout_s)

    def ingest(
        self,
        source: str | Path,
        *,
        cursor: dict[str, Any] | None = None,
    ) -> IngestResult[CanonicalRecord]:
        ledger = DedupeLedger(cursor)
        cmd = shlex.split(str(source)) if isinstance(source, str) else [str(source)]
        if not cmd:
            return IngestResult(records=[], cursor=ledger.to_cursor(), warnings=["empty command"])
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=self.timeout_s,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return IngestResult(
                records=[],
                cursor=ledger.to_cursor(),
                warnings=[f"command failed: {exc}"],
            )
        if proc.returncode != 0:
            return IngestResult(
                records=[],
                cursor=ledger.to_cursor(),
                warnings=[f"command exited {proc.returncode}: {proc.stderr.strip()}"],
            )
        parsed: list[CanonicalRecord] = []
        parse_errors = 0
        warnings: list[str] = []
        for lineno, raw_line in enumerate(proc.stdout.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise SchemaValidationError("line is not a JSON object")
                row = _apply_mapping(
                    payload,
                    field_map=self.field_map,
                    defaults=self.defaults,
                    record_kind=self.record_kind,
                    json_values=True,
                )
                parsed.append(parse_record(self.record_kind, row))
            except (json.JSONDecodeError, SchemaValidationError) as exc:
                parse_errors += 1
                warnings.append(f"stdout:{lineno}: {exc}")
        new_recs, skipped = ledger.filter_new(parsed, default_record_id)
        return IngestResult(
            records=new_recs,
            cursor=ledger.to_cursor(),
            skipped_duplicates=skipped,
            parse_errors=parse_errors,
            warnings=warnings,
        )
