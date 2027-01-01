"""JsonlCollector: incremental line-offset reader for JSONL files."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_efficiency_dashboard.collectors.base import CollectResult, CollectorAdapter, CollectorError, read_collector_chunk


class JsonlCollector(CollectorAdapter):
    type_name = "jsonl"

    def collect(self, cursor: dict[str, Any], refresh_ts: datetime) -> CollectResult:
        result = CollectResult()
        path = Path(str(self.cfg.path)).expanduser()
        if not path.exists():
            raise CollectorError(
                f"file not found: {path}; fix path for collector '{self.cfg.name}' in the config"
            )
        st = path.stat()
        cur = dict(cursor)
        offset = int(cur.get("offset", 0))
        line_no = int(cur.get("line", 0))
        if (cur.get("inode") is not None and cur.get("inode") != st.st_ino) or st.st_size < offset:
            offset, line_no = 0, 0
        with path.open("rb") as fh:
            offset, chunk = read_collector_chunk(fh, offset)
        end = chunk.rfind(b"\n")
        complete = chunk[: end + 1] if end >= 0 else b""
        tail = chunk[len(complete) :]
        if tail:
            try:
                final_obj = json.loads(tail.decode("utf-8", errors="replace"))
            except ValueError:
                final_obj = None
            if isinstance(final_obj, dict):
                complete = chunk
        text = complete.decode("utf-8", errors="replace")
        records: list[tuple[str, dict[str, Any]]] = []
        for raw_line in text.splitlines():
            line_no += 1
            stripped = raw_line.strip()
            if not stripped:
                continue
            result.records_scanned += 1
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                result.warnings.append(f"{path}:{line_no}: invalid JSON ({exc.msg})")
                result.records_skipped += 1
                continue
            if isinstance(obj, dict):
                records.append((str(line_no), obj))
            else:
                result.records_skipped += 1
        self.mapper.map_records(records, refresh_ts, result)
        result.cursor = {
            "offset": offset + len(complete),
            "inode": st.st_ino,
            "size": st.st_size,
            "line": line_no,
        }
        return result
