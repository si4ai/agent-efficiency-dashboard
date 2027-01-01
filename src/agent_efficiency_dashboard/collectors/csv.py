"""CsvCollector: incremental line-offset reader for CSV files."""

from __future__ import annotations

import csv as csvmod
import io
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_efficiency_dashboard.collectors.base import CollectResult, CollectorAdapter, CollectorError, read_collector_chunk


class CsvCollector(CollectorAdapter):
    type_name = "csv"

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
        header: list[str] | None = cur.get("header")
        if (cur.get("inode") is not None and cur.get("inode") != st.st_ino) or st.st_size < offset:
            offset, header = 0, None
        with path.open("rb") as fh:
            offset, chunk = read_collector_chunk(fh, offset)
        end = chunk.rfind(b"\n")
        complete = chunk[: end + 1] if end >= 0 else b""
        text = complete.decode("utf-8", errors="replace")
        rows = list(csvmod.reader(io.StringIO(text)))
        tail = chunk[len(complete) :]
        if tail:
            known_header = header
            if known_header is None and rows:
                known_header = [h.strip() for h in rows[0]]
            if known_header is not None:
                from agent_efficiency_dashboard.adapters.ingest import csv_quotes_complete

                full = chunk.decode("utf-8", errors="replace")
                # parse the whole chunk so quoted multiline rows stay together.
                all_rows = list(csvmod.reader(io.StringIO(full))) if csv_quotes_complete(full) else []
                if all_rows and all_rows[-1] and len(all_rows[-1]) == len(known_header):
                    complete = chunk
                    rows = all_rows
        if header is None and rows:
            header = [h.strip() for h in rows[0]]
            rows = rows[1:]
        records: list[tuple[str, dict[str, Any]]] = []
        line_no = int(cur.get("line", 0))
        for row in rows:
            line_no += 1
            if not row or header is None:
                continue
            result.records_scanned += 1
            records.append((str(line_no), dict(zip(header, row))))
        self.mapper.map_records(records, refresh_ts, result)
        result.cursor = {
            "offset": offset + len(complete),
            "inode": st.st_ino,
            "size": st.st_size,
            "header": header,
            "line": line_no,
        }
        return result
