"""CommandLogsCollector: built-in collector for local command output logs and run records.

Supports:
- Log files matched by a glob (measuring bytes_out, runs, and over-threshold oversized logs),
- JSON run history files (with status, bytes_out, duration_s, created_at),
- Optional SQLite run history tables (exit_code / bytes_out) via sqlite_path.
"""

from __future__ import annotations

import glob as globmod
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_efficiency_dashboard.clock import TimeParseError, parse_time
from agent_efficiency_dashboard.collectors.base import CollectResult, CollectorAdapter, CollectorError
from agent_efficiency_dashboard.domain.models import MetricPoint


class CommandLogsCollector(CollectorAdapter):
    type_name = "command_logs"

    def _expand_paths(self) -> list[Path]:
        if not self.cfg.path:
            return []
        expanded = str(Path(self.cfg.path).expanduser())
        if any(ch in expanded for ch in "*?["):
            return [Path(p) for p in sorted(globmod.glob(expanded)) if Path(p).is_file()]
        p = Path(expanded)
        if p.is_dir():
            return sorted(x for x in p.iterdir() if x.is_file())
        if not p.exists():
            raise CollectorError(
                f"command log path not found: {p}; fix path for collector '{self.cfg.name}'"
            )
        return [p]

    def collect(self, cursor: dict[str, Any], refresh_ts: datetime) -> CollectResult:
        result = CollectResult()
        seen_files: dict[str, str] = dict(cursor.get("files", {}))
        threshold = self.cfg.over_bytes_threshold

        for path in self._expand_paths():
            st = path.stat()
            sig = f"{st.st_ino}:{st.st_size}:{int(st.st_mtime)}"
            pkey = str(path)
            if seen_files.get(pkey) == sig:
                continue
            if path.suffix == ".json":
                self._collect_json_runs(path, threshold, refresh_ts, result)
            else:
                result.records_scanned += 1
                ts = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
                nbytes = float(st.st_size)
                base_key = f"{self.cfg.name}:file:{path.name}:{st.st_ino}"
                dims = {"file": path.name}
                result.points.append(
                    MetricPoint(
                        ts=ts,
                        project=self.cfg.project,
                        metric="command_runs",
                        value=1.0,
                        source=self.cfg.name,
                        key=f"{base_key}:runs",
                        unit="runs",
                        dims=dims,
                    )
                )
                result.points.append(
                    MetricPoint(
                        ts=ts,
                        project=self.cfg.project,
                        metric="command_bytes_out",
                        value=nbytes,
                        source=self.cfg.name,
                        key=f"{base_key}:bytes",
                        unit="bytes",
                        dims=dims,
                    )
                )
                if nbytes > threshold:
                    result.points.append(
                        MetricPoint(
                            ts=ts,
                            project=self.cfg.project,
                            metric="command_over_threshold",
                            value=1.0,
                            source=self.cfg.name,
                            key=f"{base_key}:over",
                            unit="runs",
                            dims=dims,
                        )
                    )
            seen_files[pkey] = sig

        last_sqlite_id = int(cursor.get("sqlite_last_id", 0))
        if self.cfg.sqlite_path:
            last_sqlite_id = self._collect_sqlite(
                Path(self.cfg.sqlite_path).expanduser(), last_sqlite_id, refresh_ts, result
            )

        result.cursor = {"files": seen_files, "sqlite_last_id": last_sqlite_id}
        return result

    def _collect_json_runs(
        self,
        path: Path,
        threshold: int,
        refresh_ts: datetime,
        result: CollectResult,
    ) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError) as exc:
            result.warnings.append(f"failed to parse {path}: {exc}")
            return
        rows = raw.get("runs", raw) if isinstance(raw, dict) else raw
        if not isinstance(rows, list):
            return
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            result.records_scanned += 1
            rid = str(row.get("id") or f"{path.name}:{idx}")
            ts_raw = row.get("updated_at") or row.get("created_at") or row.get("ts")
            try:
                ts = parse_time(ts_raw) if ts_raw is not None else refresh_ts
            except TimeParseError:
                ts = refresh_ts
            status = str(row.get("status") or "")
            dims = {"status": status} if status else {}
            base_key = f"{self.cfg.name}:run:{rid}"
            result.points.append(
                MetricPoint(
                    ts=ts,
                    project=self.cfg.project,
                    metric="command_runs",
                    value=1.0,
                    source=self.cfg.name,
                    key=f"{base_key}:runs",
                    unit="runs",
                    dims=dims,
                )
            )
            if status in ("failed", "error", "killed") or row.get("exit_code") not in (None, 0):
                result.points.append(
                    MetricPoint(
                        ts=ts,
                        project=self.cfg.project,
                        metric="command_failed",
                        value=1.0,
                        source=self.cfg.name,
                        key=f"{base_key}:failed",
                        unit="runs",
                        dims=dims,
                    )
                )
            if row.get("bytes_out") is not None:
                nbytes = float(row["bytes_out"])
                result.points.append(
                    MetricPoint(
                        ts=ts,
                        project=self.cfg.project,
                        metric="command_bytes_out",
                        value=nbytes,
                        source=self.cfg.name,
                        key=f"{base_key}:bytes",
                        unit="bytes",
                        dims=dims,
                    )
                )
                if nbytes > threshold:
                    result.points.append(
                        MetricPoint(
                            ts=ts,
                            project=self.cfg.project,
                            metric="command_over_threshold",
                            value=1.0,
                            source=self.cfg.name,
                            key=f"{base_key}:over",
                            unit="runs",
                            dims=dims,
                        )
                    )

    def _collect_sqlite(
        self,
        db_path: Path,
        last_id: int,
        refresh_ts: datetime,
        result: CollectResult,
    ) -> int:
        if not db_path.exists():
            result.warnings.append(f"sqlite_path not found: {db_path}")
            return last_id
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cur = con.cursor()
            tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            if not tables:
                return last_id
            table = tables[0]
            cols = [r[1] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()]
            if "exit_code" not in cols:
                return last_id
            select_cols = ["rowid", "exit_code"]
            if "ts" in cols:
                select_cols.append("ts")
            rows = cur.execute(
                f"SELECT {', '.join(select_cols)} FROM {table} WHERE rowid > ? ORDER BY rowid ASC",
                (last_id,),
            ).fetchall()
            max_id = last_id
            for row in rows:
                rowid = int(row[0])
                exit_code = row[1]
                ts_val = row[2] if len(row) > 2 else None
                max_id = max(max_id, rowid)
                result.records_scanned += 1
                try:
                    ts = parse_time(ts_val) if ts_val is not None else refresh_ts
                except TimeParseError:
                    ts = refresh_ts
                base_key = f"{self.cfg.name}:sqlite:{rowid}"
                result.points.append(
                    MetricPoint(
                        ts=ts,
                        project=self.cfg.project,
                        metric="command_runs",
                        value=1.0,
                        source=self.cfg.name,
                        key=f"{base_key}:runs",
                        unit="runs",
                    )
                )
                if exit_code not in (None, 0):
                    result.points.append(
                        MetricPoint(
                            ts=ts,
                            project=self.cfg.project,
                            metric="command_failed",
                            value=1.0,
                            source=self.cfg.name,
                            key=f"{base_key}:failed",
                            unit="runs",
                        )
                    )
            return max_id
        finally:
            con.close()
