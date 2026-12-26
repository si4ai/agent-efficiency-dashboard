"""TranscriptCollector: built-in collector for agent transcript JSON and JSONL files.

Reads one file or a glob pattern of transcript exports and emits normalized
efficiency metrics (tool_calls, result_chars, failed_results, tracebacks,
truncated_results, poll_calls, repeat_calls, skill_loads, skill_result_chars,
wakes, wakes_nothing_to_do) with file-signature cursors for idempotent refresh.
"""

from __future__ import annotations

import glob as globmod
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_efficiency_dashboard.clock import TimeParseError, parse_time
from agent_efficiency_dashboard.collectors.base import CollectResult, CollectorAdapter, CollectorError
from agent_efficiency_dashboard.domain.models import MetricPoint

DEFAULT_POLL_PATTERN = r"CheckSubagent|AwaitShell|\bsleep\s+\d|gh pr checks|--watch\b"
_HEX_RE = re.compile(r"\b[0-9a-f]{7,40}\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+\b")
_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")


def normalize_error_string(text: str) -> str:
    """Normalize paths, hashes, and numbers so cross-session errors group cleanly."""
    cleaned = " ".join(str(text or "").strip().splitlines()[:2])
    cleaned = _PATH_RE.sub("<path>", cleaned)
    cleaned = _HEX_RE.sub("<hex>", cleaned)
    cleaned = _NUM_RE.sub("<n>", cleaned)
    return " ".join(cleaned.split()).lower()[:140]


def _tool_name(event: dict[str, Any]) -> str:
    cmd = event.get("cmd")
    if isinstance(cmd, str) and cmd.startswith("{"):
        try:
            parsed = json.loads(cmd)
            if isinstance(parsed, dict) and parsed.get("toolName"):
                return str(parsed["toolName"])
        except json.JSONDecodeError:
            pass
    return str(event.get("tool") or event.get("n") or event.get("name") or "")


def _skill_name(event: dict[str, Any]) -> str:
    for key in ("skill", "skill_name"):
        if event.get(key):
            return str(event[key])
    cmd = event.get("cmd")
    if isinstance(cmd, str) and cmd:
        try:
            parsed = json.loads(cmd)
            if isinstance(parsed, dict):
                for key in ("name", "skill", "query"):
                    if parsed.get(key):
                        return str(parsed[key])
        except json.JSONDecodeError:
            pass
    args = event.get("input") or event.get("args")
    if isinstance(args, dict):
        for key in ("name", "skill"):
            if args.get(key):
                return str(args[key])
    return ""



def _content_chars(value: Any) -> int:
    """Character count of a tool result payload (string, or list of text blocks)."""
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    if isinstance(value, list):
        total = 0
        for item in value:
            if isinstance(item, dict):
                total += _content_chars(item.get("text") if "text" in item else item.get("content"))
            else:
                total += len(str(item))
        return total
    if isinstance(value, dict):
        if "text" in value or "content" in value:
            return _content_chars(value.get("text") if "text" in value else value.get("content"))
        return len(json.dumps(value, sort_keys=True))
    return len(str(value))


def _content_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_content_text(item) for item in value)
    if isinstance(value, dict):
        if "text" in value:
            return _content_text(value.get("text"))
        if "content" in value:
            return _content_text(value.get("content"))
        return json.dumps(value, sort_keys=True)
    return str(value)


def _flags(ev: dict[str, Any]) -> set[str]:
    raw = ev.get("flags")
    if isinstance(raw, list):
        return {str(f).lower() for f in raw}
    if isinstance(raw, str):
        return {raw.lower()}
    return set()


def _exit_codes(ev: dict[str, Any]) -> list[int]:
    codes: list[int] = []
    for key in ("exit_code", "exit", "returncode", "status_code"):
        raw = ev.get(key)
        values = raw if isinstance(raw, list) else [raw]
        for v in values:
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, (int, float)):
                codes.append(int(v))
            elif isinstance(v, str) and v.strip().lstrip("-").isdigit():
                codes.append(int(v.strip()))
    return codes


_USE_KINDS = {"tu", "tool_use", "call", "tool_call", "function_call", "use"}
_RESULT_KINDS = {"tr", "tool_result", "result", "function_call_output", "tool_result_block"}
_USER_KINDS = {"user", "wake", "human"}


def _stamp(rec: dict[str, Any], inner: dict[str, Any] | None = None) -> Any:
    for src in (rec, inner or {}):
        for key in ("ts", "timestamp", "created_at", "time"):
            if src.get(key) is not None:
                return src[key]
    return None


def _normalize_block(block: dict[str, Any], ts: Any) -> dict[str, Any] | None:
    btype = str(block.get("type") or "").lower()
    ev = dict(block)
    if ts is not None and ev.get("ts") is None:
        ev["ts"] = ts
    if btype in _USE_KINDS or (btype == "function" and isinstance(block.get("function"), dict)):
        ev["t"] = "tu"
        if not ev.get("n") and isinstance(block.get("function"), dict):
            ev["n"] = block["function"].get("name")
            ev.setdefault("cmd", block["function"].get("arguments"))
        return ev
    if btype in _RESULT_KINDS:
        ev["t"] = "tr"
        return ev
    return None


def normalize_record(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten one transcript record into canonical events with t in {user, tu, tr}.

    Handles flat events (t/type), compact export records (k = use|result|text with
    role), nested chat messages (message.content or content lists holding
    tool_use / tool_result blocks), and assistant tool_calls arrays.
    """
    inner = rec.get("message") if isinstance(rec.get("message"), dict) else None
    role = str(rec.get("role") or (inner or {}).get("role") or "").lower()
    rtype = str(rec.get("type") or "").lower()
    ts = _stamp(rec, inner)

    content: Any = None
    if inner is not None and isinstance(inner.get("content"), list):
        content = inner["content"]
    elif isinstance(rec.get("content"), list):
        content = rec["content"]
    if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") for b in content):
        out: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, dict):
                norm = _normalize_block(block, ts)
                if norm is not None:
                    out.append(norm)
        if out:
            return out
        if role in ("user", "human") or rtype in ("user", "human"):
            ev = dict(rec)
            ev["t"] = "user"
            if ts is not None:
                ev["ts"] = ts
            return [ev]
        return [rec]

    tool_calls = rec.get("tool_calls") or (inner or {}).get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        out = []
        for tc in tool_calls:
            if isinstance(tc, dict):
                norm = _normalize_block({**tc, "type": tc.get("type") or "tool_call"}, ts)
                if norm is not None:
                    out.append(norm)
        return out or [rec]

    if role == "tool" or rtype == "tool":
        ev = dict(rec)
        ev["t"] = "tr"
        if ts is not None:
            ev["ts"] = ts
        if inner is not None and "content" not in ev:
            ev["content"] = inner.get("content")
        return [ev]

    k = str(rec.get("k") or "").lower()
    if k:
        ev = dict(rec)
        if ts is not None:
            ev["ts"] = ts
        if k == "use":
            ev["t"] = "tu"
            return [ev]
        if k == "result":
            ev["t"] = "tr"
            return [ev]
        if k == "text" and role in ("user", "human"):
            ev["t"] = "user"
            return [ev]
        return [ev]

    if rtype in _USE_KINDS or rtype in _RESULT_KINDS or rtype in _USER_KINDS or rec.get("t"):
        if ts is not None and rec.get("ts") is None:
            ev = dict(rec)
            ev["ts"] = ts
            return [ev]
        return [rec]

    if role in ("user", "human"):
        ev = dict(rec)
        ev["t"] = "user"
        if ts is not None:
            ev["ts"] = ts
        return [ev]
    return [rec]


def normalize_records(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in recs:
        if isinstance(rec, dict):
            out.extend(normalize_record(rec))
    return out


def _load_transcript_file(path: Path) -> list[tuple[str, list[dict[str, Any]], datetime | None, str]]:
    default_sid = path.stem or "main"
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        recs = []
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                recs.append(obj)
        return [(default_sid, recs, None, "")]

    if isinstance(raw, list):
        return [(default_sid, [r for r in raw if isinstance(r, dict)], None, "")]
    if isinstance(raw, dict):
        for container in ("recs", "messages", "events", "records"):
            if isinstance(raw.get(container), list):
                run_at = parse_time(raw["at"]) if raw.get("at") else None
                return [(str(raw.get("id", default_sid)), raw[container], run_at, str(raw.get("excerpt", "")))]
        if "recs" in raw and isinstance(raw["recs"], list):
            run_at = parse_time(raw["at"]) if raw.get("at") else None
            return [(str(raw.get("id", default_sid)), raw["recs"], run_at, str(raw.get("excerpt", "")))]
        sessions = []
        for sid, val in raw.items():
            if isinstance(val, list):
                sessions.append((str(sid), [r for r in val if isinstance(r, dict)], None, ""))
                continue
            if isinstance(val, dict):
                for container in ("recs", "messages", "events", "records"):
                    if isinstance(val.get(container), list):
                        run_at = parse_time(val["at"]) if val.get("at") else None
                        sessions.append((str(sid), val[container], run_at, str(val.get("excerpt", ""))))
                        break
        return sessions
    return []


class TranscriptCollector(CollectorAdapter):
    type_name = "transcripts"

    def _expand_paths(self) -> list[Path]:
        raw = str(self.cfg.path or "")
        expanded = str(Path(raw).expanduser())
        if any(ch in expanded for ch in "*?["):
            return [Path(p) for p in sorted(globmod.glob(expanded)) if Path(p).is_file()]
        p = Path(expanded)
        if p.is_dir():
            return sorted(x for x in p.iterdir() if x.is_file() and x.suffix in (".json", ".jsonl"))
        if not p.exists():
            raise CollectorError(
                f"transcript path not found: {p}; fix path for collector '{self.cfg.name}'"
            )
        return [p]

    def _project_for_file(self, path: Path) -> str:
        stem = path.stem
        if stem in self.cfg.project_map:
            return self.cfg.project_map[stem]
        return self.cfg.project

    def collect(self, cursor: dict[str, Any], refresh_ts: datetime) -> CollectResult:
        result = CollectResult()
        paths = self._expand_paths()
        seen_files: dict[str, str] = dict(cursor.get("files", {}))
        poll_re = re.compile(self.cfg.poll_pattern or DEFAULT_POLL_PATTERN)

        for path in paths:
            st = path.stat()
            sig = f"{st.st_ino}:{st.st_size}:{int(st.st_mtime)}"
            pkey = str(path)
            if seen_files.get(pkey) == sig:
                continue
            try:
                sessions = _load_transcript_file(path)
            except (OSError, json.JSONDecodeError, TimeParseError) as exc:
                result.warnings.append(f"failed to parse {path}: {exc}")
                continue
            project = self._project_for_file(path)
            for sid, recs, run_at, excerpt in sessions:
                self._extract_session(
                    path=path,
                    sid=sid,
                    recs=recs,
                    run_at=run_at,
                    excerpt=excerpt,
                    project=project,
                    poll_re=poll_re,
                    refresh_ts=refresh_ts,
                    result=result,
                )
            seen_files[pkey] = sig

        result.cursor = {"files": seen_files}
        return result

    def _extract_session(
        self,
        path: Path,
        sid: str,
        recs: list[dict[str, Any]],
        run_at: datetime | None,
        excerpt: str,
        project: str,
        poll_re: re.Pattern[str],
        refresh_ts: datetime,
        result: CollectResult,
    ) -> None:
        recs = normalize_records(recs)
        stamps: list[datetime | None] = [None] * len(recs)
        last: datetime | None = None
        for i, ev in enumerate(recs):
            if "ts" in ev and ev["ts"] is not None:
                try:
                    last = parse_time(ev["ts"])
                except TimeParseError:
                    pass
            stamps[i] = last
        nxt: datetime | None = None
        for i in range(len(recs) - 1, -1, -1):
            if stamps[i] is None:
                stamps[i] = nxt
            else:
                nxt = stamps[i]

        fallback_ts = run_at or refresh_ts
        if excerpt and "reported=nothing_to_do" in excerpt:
            result.points.append(
                MetricPoint(
                    ts=fallback_ts,
                    project=project,
                    metric="wakes_nothing_to_do",
                    value=1.0,
                    source=self.cfg.name,
                    key=f"{self.cfg.name}:{path.name}:{sid}:wake_ntd",
                    unit="wakes",
                    dims={"session": sid},
                )
            )

        prev_cmd: str | None = None
        pending_skill: str | None = None
        active_skills: list[dict[str, Any]] = []
        tool_call_seq = 0

        for idx, ev in enumerate(recs):
            result.records_scanned += 1
            ts = stamps[idx] or fallback_ts
            kind = str(ev.get("t") or ev.get("type") or "")
            base_key = f"{self.cfg.name}:{path.name}:{sid}:{idx}"

            if kind in ("user", "wake"):
                result.points.append(
                    MetricPoint(
                        ts=ts,
                        project=project,
                        metric="wakes",
                        value=1.0,
                        source=self.cfg.name,
                        key=f"{base_key}:wakes",
                        unit="wakes",
                        dims={"session": sid},
                    )
                )
                prev_cmd = None
                continue

            if kind in ("tu", "tool_use", "call"):
                tool_call_seq += 1
                tname = _tool_name(ev)
                cmd_text = str(ev.get("cmd") or ev.get("command") or "")
                dims = {"session": sid, "tool": tname}
                haystack = f"{tname} {cmd_text}".lower()
                for entry in active_skills:
                    if entry["used"]:
                        continue
                    if tool_call_seq - entry["seq"] <= 10:
                        tokens = [tok for tok in re.split(r"[^a-z0-9]+", entry["skill"].lower()) if len(tok) >= 3]
                        if any(tok in haystack for tok in tokens):
                            entry["used"] = True
                result.points.append(
                    MetricPoint(
                        ts=ts,
                        project=project,
                        metric="tool_calls",
                        value=1.0,
                        source=self.cfg.name,
                        key=f"{base_key}:tool_calls",
                        unit="calls",
                        dims=dims,
                    )
                )
                if poll_re.search(tname) or poll_re.search(cmd_text):
                    result.points.append(
                        MetricPoint(
                            ts=ts,
                            project=project,
                            metric="poll_calls",
                            value=1.0,
                            source=self.cfg.name,
                            key=f"{base_key}:poll_calls",
                            unit="calls",
                            dims=dims,
                        )
                    )
                sig = f"{tname}:{cmd_text}"
                if prev_cmd is not None and sig == prev_cmd and cmd_text:
                    result.points.append(
                        MetricPoint(
                            ts=ts,
                            project=project,
                            metric="repeat_calls",
                            value=1.0,
                            source=self.cfg.name,
                            key=f"{base_key}:repeat_calls",
                            unit="calls",
                            dims=dims,
                        )
                    )
                prev_cmd = sig
                if tname.lower() == "skill":
                    sname = _skill_name(ev) or "unknown"
                    pending_skill = sname
                    active_skills.append(
                        {"skill": sname, "seq": tool_call_seq, "used": False, "ts": ts, "base_key": base_key}
                    )
                    result.points.append(
                        MetricPoint(
                            ts=ts,
                            project=project,
                            metric="skill_loads",
                            value=1.0,
                            source=self.cfg.name,
                            key=f"{base_key}:skill_loads",
                            unit="loads",
                            dims={"session": sid, "skill": sname},
                        )
                    )
                continue

            if kind in ("tr", "tool_result", "result"):
                if ev.get("ch") is not None or ev.get("chars") is not None:
                    chars = float(ev.get("ch") or ev.get("chars") or 0)
                elif ev.get("len") is not None and isinstance(ev.get("len"), (int, float)):
                    chars = float(ev["len"])
                else:
                    chars = float(_content_chars(ev.get("content") if "content" in ev else ev.get("output")))
                if chars > 0:
                    result.points.append(
                        MetricPoint(
                            ts=ts,
                            project=project,
                            metric="result_chars",
                            value=chars,
                            source=self.cfg.name,
                            key=f"{base_key}:result_chars",
                            unit="chars",
                            dims={"session": sid},
                        )
                    )
                    if pending_skill is not None:
                        result.points.append(
                            MetricPoint(
                                ts=ts,
                                project=project,
                                metric="skill_result_chars",
                                value=chars,
                                source=self.cfg.name,
                                key=f"{base_key}:skill_result_chars",
                                unit="chars",
                                dims={"session": sid, "skill": pending_skill},
                            )
                        )
                        pending_skill = None
                flags = _flags(ev)
                failed = bool(
                    ev.get("err")
                    or ev.get("shell_nonzero")
                    or ev.get("failed")
                    or ev.get("is_error")
                    or ev.get("success") is False
                    or flags & {"shell_nonzero", "error", "failed", "is_error"}
                )
                if not failed and any(code != 0 for code in _exit_codes(ev)):
                    failed = True
                if failed:
                    raw_err = str(
                        ev.get("error")
                        or ev.get("err_msg")
                        or _content_text(ev.get("content") if "content" in ev else ev.get("output"))
                        or ""
                    )
                    err_sig = normalize_error_string(raw_err)
                    fdims = {"session": sid}
                    if err_sig:
                        fdims["error_signature"] = err_sig
                    result.points.append(
                        MetricPoint(
                            ts=ts,
                            project=project,
                            metric="failed_results",
                            value=1.0,
                            source=self.cfg.name,
                            key=f"{base_key}:failed_results",
                            unit="results",
                            dims=fdims,
                        )
                    )
                if ev.get("tb") or ev.get("traceback") or "traceback" in flags:
                    result.points.append(
                        MetricPoint(
                            ts=ts,
                            project=project,
                            metric="tracebacks",
                            value=1.0,
                            source=self.cfg.name,
                            key=f"{base_key}:tracebacks",
                            unit="results",
                            dims={"session": sid},
                        )
                    )
                if ev.get("trunc") or ev.get("truncated") or "truncated" in flags:
                    result.points.append(
                        MetricPoint(
                            ts=ts,
                            project=project,
                            metric="truncated_results",
                            value=1.0,
                            source=self.cfg.name,
                            key=f"{base_key}:truncated_results",
                            unit="results",
                            dims={"session": sid},
                        )
                    )

        for entry in active_skills:
            if not entry["used"]:
                result.points.append(
                    MetricPoint(
                        ts=entry["ts"],
                        project=project,
                        metric="skill_loaded_not_used",
                        value=1.0,
                        source=self.cfg.name,
                        key=f"{entry['base_key']}:skill_loaded_not_used",
                        unit="loads",
                        dims={"session": sid, "skill": entry["skill"]},
                    )
                )
