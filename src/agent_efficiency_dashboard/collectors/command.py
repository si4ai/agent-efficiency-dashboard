"""CommandCollector: runs a configured command that prints JSON or JSONL.

Supports optional env overrides and a token_command (e.g. a token helper script)
so authenticated commands such as gh api always run with a fresh token.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from typing import Any

from agent_efficiency_dashboard.collectors.base import (
    CollectResult,
    CollectorAdapter,
    CollectorError,
    get_field,
)


def parse_output(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        return []
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        rows = []
        for n, line in enumerate(stripped.splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise CollectorError(
                    f"output is neither JSON nor JSONL (line {n}: {exc.msg}); "
                    "make the command print JSON, e.g. add --json"
                ) from exc
        return rows


class CommandCollector(CollectorAdapter):
    type_name = "command"

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self.cfg.env)
        if self.cfg.token_command:
            try:
                tok_proc = subprocess.run(
                    list(self.cfg.token_command),
                    capture_output=True,
                    text=True,
                    timeout=min(15.0, self.cfg.timeout_s),
                    check=False,
                    env=env,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                raise CollectorError(f"token_command failed: {exc}") from exc
            if tok_proc.returncode != 0:
                tail = (tok_proc.stderr or tok_proc.stdout).strip().splitlines()[-2:]
                raise CollectorError(
                    f"token_command exited {tok_proc.returncode}: {' | '.join(tail)[:300]}"
                )
            token = tok_proc.stdout.strip()
            if not token:
                raise CollectorError("token_command produced an empty token")
            env[self.cfg.token_env] = token
        elif (
            self.cfg.command
            and self.cfg.command[0] == "gh"
            and not env.get("GH_TOKEN")
            and env.get("GITHUB_TOKEN")
        ):
            env["GH_TOKEN"] = env["GITHUB_TOKEN"]
        return env

    def run(self) -> str:
        assert self.cfg.command is not None
        env = self._build_env()
        try:
            proc = subprocess.run(
                list(self.cfg.command),
                capture_output=True,
                text=True,
                timeout=self.cfg.timeout_s,
                check=False,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise CollectorError(
                f"command timed out after {self.cfg.timeout_s:g}s; raise timeout_s for this collector"
            ) from exc
        except OSError as exc:
            raise CollectorError(f"command could not start: {exc}") from exc
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            hint = ""
            joined = " | ".join(tail)[:400]
            if "401" in joined or "authentication" in joined.lower():
                hint = "; set token_command or export GH_TOKEN before running aed refresh"
            raise CollectorError(f"command exited {proc.returncode}: {joined}{hint}")
        return proc.stdout

    def collect(self, cursor: dict[str, Any], refresh_ts: datetime) -> CollectResult:
        result = CollectResult()
        data = parse_output(self.run())
        if self.cfg.records:
            data = get_field(data, self.cfg.records)
            if data is None:
                raise CollectorError(
                    f"records path '{self.cfg.records}' not found in command output; "
                    "set records to the key holding the array"
                )
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            raise CollectorError("command output is not an array of records")
        records = [(str(i), r) for i, r in enumerate(data)]
        result.records_scanned = len(records)
        new_cursor = dict(cursor)
        if self.cfg.aggregate is None:
            records = self.apply_value_cursor(records, new_cursor, result)
        self.mapper.map_records(records, refresh_ts, result)
        new_cursor["last_records"] = len(data)
        result.cursor = new_cursor
        return result
