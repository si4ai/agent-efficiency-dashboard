"""declarative file (regex, CSV/TSV, JSONL field-map) and command IngestAdapters (#1715).

converts plain log files, CSV/TSV exports, arbitrary JSONL logs, or user
command stdout into canonical aed JSONL records deterministically with shared
DedupeLedger cursoring.
"""

from __future__ import annotations

import csv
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


def _apply_mapping(
    raw_row: dict[str, Any],
    *,
    field_map: dict[str, str],
    defaults: dict[str, Any],
    record_kind: str,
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

    if record_kind == "outcome":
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
        with path.open("r", encoding="utf-8") as fh:
            for lineno, raw_line in enumerate(fh, start=1):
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
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=self.delimiter)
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
        with path.open("r", encoding="utf-8") as fh:
            for lineno, raw_line in enumerate(fh, start=1):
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
