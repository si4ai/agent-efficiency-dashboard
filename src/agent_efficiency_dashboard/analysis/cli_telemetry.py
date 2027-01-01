"""out-of-band CLI telemetry JSONL loader, adoption rollups, and marker diffs (#1718).

reads append-only cli_event JSONL logs across one or more host paths (supporting
globs and the standard AED_TELEMETRY_PATH environment variable), deduplicates
events via DedupeLedger, and computes config-driven [[adoption]] rollups,
shown_bytes / raw_bytes compression ratios, top (command_family, exit_code)
failure summaries, and before/after marker deltas.
"""

from __future__ import annotations

import glob as glob_mod
import hashlib
import json
import os
import re
import shlex
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

from agent_efficiency_dashboard.adapters.ingest import DedupeLedger
from agent_efficiency_dashboard.clock import iso, parse_time
from agent_efficiency_dashboard.schemas.records import CliEventRecord, SchemaValidationError

AED_TELEMETRY_ENV = "AED_TELEMETRY_PATH"


@dataclass(frozen=True)
class AdoptionGroup:
    """config-driven [[adoption]] group pairing preferred helper patterns against raw patterns."""

    name: str
    preferred: tuple[str, ...] = ()
    raw: tuple[str, ...] = ()
    agent: str = ""

    def classify(self, cmd: str) -> str | None:
        """return 'preferred', 'raw', or None for a command string."""
        for pat in self.preferred:
            if _matches(pat, cmd):
                return "preferred"
        for pat in self.raw:
            if _matches(pat, cmd):
                return "raw"
        return None


def _matches(pattern: str, text: str) -> bool:
    if not pattern:
        return False
    try:
        return re.search(pattern, text) is not None
    except re.error:
        return pattern in text


def command_family(cmd: str) -> str:
    """normalize a raw command line into a compact 1-2 token command family."""
    stripped = cmd.strip()
    if not stripped:
        return "unknown"
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        tokens = stripped.split()
    if not tokens:
        return "unknown"
    head = Path(tokens[0]).name
    if len(tokens) >= 2 and not tokens[1].startswith("-"):
        return f"{head} {tokens[1]}"
    return head


def _synthetic_event_id(data: dict[str, Any]) -> str:
    parts = [
        str(data.get("ts", "")),
        str(data.get("agent") or data.get("project") or ""),
        str(data.get("host", "")),
        str(data.get("cmd", "")),
        str(data.get("exit_code", "")),
        str(data.get("duration_ms", "")),
    ]
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"cli-{digest}"


def parse_cli_event_payload(data: dict[str, Any]) -> CliEventRecord:
    """parse a canonical or native-emitter cli_event dict into CliEventRecord."""
    if not isinstance(data, dict):
        raise SchemaValidationError("cli_event payload must be a dict")
    normalized = dict(data)
    if not str(normalized.get("id") or "").strip():
        normalized["id"] = _synthetic_event_id(normalized)
    if not str(normalized.get("agent") or "").strip():
        normalized["agent"] = str(normalized.get("project") or "default").strip() or "default"
    if normalized.get("duration_ms") is None or normalized.get("duration_ms") == "":
        normalized["duration_ms"] = 0.0
    return CliEventRecord.from_dict(normalized)


def expand_telemetry_paths(
    paths: Sequence[str | Path],
    *,
    include_env: bool = True,
) -> list[Path]:
    """expand glob patterns and optional AED_TELEMETRY_PATH into sorted unique files."""
    raw_specs: list[str] = [str(p) for p in paths if str(p).strip()]
    if include_env:
        env_val = os.environ.get(AED_TELEMETRY_ENV, "").strip()
        if env_val:
            for item in env_val.split(os.pathsep):
                if item.strip():
                    raw_specs.append(item.strip())

    resolved: list[Path] = []
    seen: set[Path] = set()
    for spec in raw_specs:
        expanded = os.path.expanduser(spec)
        matches = sorted(glob_mod.glob(expanded, recursive=True))
        if not matches and Path(expanded).is_file():
            matches = [expanded]
        for m in matches:
            p = Path(m)
            if p.is_file() and p not in seen:
                seen.add(p)
                resolved.append(p)
    return resolved


def load_cli_events(
    paths: Sequence[str | Path],
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    agent: str | None = None,
    include_env: bool = True,
) -> tuple[list[CliEventRecord], int, list[str]]:
    """load and deduplicate cli_event JSONL records across one or more host paths."""
    files = expand_telemetry_paths(paths, include_env=include_env)
    ledger = DedupeLedger()
    events: list[CliEventRecord] = []
    skipped_dupes = 0
    warnings: list[str] = []

    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            warnings.append(f"failed to read {path}: {exc}")
            continue
        for lineno, raw in enumerate(text.splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                rec = parse_cli_event_payload(payload)
            except (json.JSONDecodeError, SchemaValidationError, ValueError) as exc:
                warnings.append(f"{path}:{lineno}: {exc}")
                continue
            if since is not None and rec.ts < since:
                continue
            if until is not None and rec.ts > until:
                continue
            if agent and rec.agent != agent:
                continue
            if not ledger.mark(rec.id):
                skipped_dupes += 1
                continue
            events.append(rec)

    events.sort(key=lambda e: (e.ts, e.id))
    return events, skipped_dupes, warnings


def _summarize_bucket(
    events: Sequence[CliEventRecord],
    groups: Sequence[AdoptionGroup],
    *,
    top_failures: int = 10,
) -> dict[str, Any]:
    total = len(events)
    failures = [e for e in events if e.exit_code != 0]
    failure_rate = round(len(failures) / total, 4) if total > 0 else None

    raw_bytes = sum(e.raw_bytes for e in events)
    shown_bytes = sum(e.shown_bytes for e in events)
    compression_ratio = round(shown_bytes / raw_bytes, 4) if raw_bytes > 0 else None
    bytes_saved = max(0, raw_bytes - shown_bytes) if raw_bytes > 0 else 0

    group_stats: dict[str, dict[str, Any]] = {}
    overall_pref = 0
    overall_raw = 0
    for grp in groups:
        pref = 0
        raw_cnt = 0
        for ev in events:
            if grp.agent and ev.agent != grp.agent:
                continue
            label = grp.classify(ev.cmd)
            if label == "preferred":
                pref += 1
            elif label == "raw":
                raw_cnt += 1
        denom = pref + raw_cnt
        overall_pref += pref
        overall_raw += raw_cnt
        group_stats[grp.name] = {
            "preferred": pref,
            "raw": raw_cnt,
            "adoption_rate": round(pref / denom, 4) if denom > 0 else None,
        }

    overall_denom = overall_pref + overall_raw
    overall_adoption = round(overall_pref / overall_denom, 4) if overall_denom > 0 else None

    fail_counts: dict[tuple[str, int], int] = {}
    for ev in failures:
        fkey = (command_family(ev.cmd), int(ev.exit_code))
        fail_counts[fkey] = fail_counts.get(fkey, 0) + 1
    ranked_fails = sorted(fail_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    top_fail_rows = [
        {"command_family": fam, "exit_code": code, "count": cnt}
        for (fam, code), cnt in ranked_fails[:top_failures]
    ]

    return {
        "total_events": total,
        "failure_events": len(failures),
        "failure_rate": failure_rate,
        "raw_bytes": raw_bytes,
        "shown_bytes": shown_bytes,
        "bytes_saved": bytes_saved,
        "compression_ratio": compression_ratio,
        "adoption_rate": overall_adoption,
        "adoption_preferred": overall_pref,
        "adoption_raw": overall_raw,
        "adoption_groups": group_stats,
        "top_failures": top_fail_rows,
    }


def compute_cli_telemetry_rollup(
    events: Sequence[CliEventRecord],
    adoption_groups: Sequence[AdoptionGroup] = (),
    *,
    top_failures: int = 10,
    skipped_duplicates: int = 0,
    warnings: Sequence[str] = (),
) -> dict[str, Any]:
    """compute overall and per-agent CLI telemetry rollups."""
    by_agent_events: dict[str, list[CliEventRecord]] = {}
    hosts: set[str] = set()
    for ev in events:
        by_agent_events.setdefault(ev.agent, []).append(ev)
        if ev.host:
            hosts.add(ev.host)

    per_agent = {
        agent_name: _summarize_bucket(ev_list, adoption_groups, top_failures=top_failures)
        for agent_name, ev_list in sorted(by_agent_events.items())
    }
    overall = _summarize_bucket(events, adoption_groups, top_failures=top_failures)

    return {
        "env_var": AED_TELEMETRY_ENV,
        "hosts": sorted(hosts),
        "skipped_duplicates": skipped_duplicates,
        "overall": overall,
        "by_agent": per_agent,
        "warnings": list(warnings),
    }


def _delta(before: float | None, after: float | None) -> float | None:
    if before is None or after is None:
        return None
    return round(after - before, 4)


def compute_cli_telemetry_diff(
    events: Sequence[CliEventRecord],
    adoption_groups: Sequence[AdoptionGroup] = (),
    *,
    split_ts: datetime,
    window: timedelta,
    top_failures: int = 5,
) -> dict[str, Any]:
    """compute before/after diagnostic deltas around a marker split timestamp."""
    lo = split_ts - window
    hi = split_ts + window
    before_events = [e for e in events if lo <= e.ts < split_ts]
    after_events = [e for e in events if split_ts <= e.ts <= hi]

    before_summary = _summarize_bucket(before_events, adoption_groups, top_failures=top_failures)
    after_summary = _summarize_bucket(after_events, adoption_groups, top_failures=top_failures)

    group_deltas: dict[str, dict[str, Any]] = {}
    for grp in adoption_groups:
        b_rate = before_summary["adoption_groups"].get(grp.name, {}).get("adoption_rate")
        a_rate = after_summary["adoption_groups"].get(grp.name, {}).get("adoption_rate")
        group_deltas[grp.name] = {
            "before": b_rate,
            "after": a_rate,
            "delta": _delta(b_rate, a_rate),
        }

    return {
        "split_ts": iso(split_ts),
        "before": before_summary,
        "after": after_summary,
        "deltas": {
            "adoption_rate": _delta(before_summary["adoption_rate"], after_summary["adoption_rate"]),
            "compression_ratio": _delta(
                before_summary["compression_ratio"], after_summary["compression_ratio"]
            ),
            "failure_rate": _delta(before_summary["failure_rate"], after_summary["failure_rate"]),
            "adoption_groups": group_deltas,
        },
    }


def _pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def render_cli_telemetry_markdown(data: dict[str, Any]) -> str:
    """render compact token-efficient Markdown for CLI telemetry rollups."""
    ov = data["overall"]
    lines = [
        "# cli telemetry rollup",
        "",
        f"- events: {ov['total_events']} (failures: {ov['failure_events']}, rate: {_pct(ov['failure_rate'])})",
        f"- adoption rate: {_pct(ov['adoption_rate'])} (preferred: {ov['adoption_preferred']}, raw: {ov['adoption_raw']})",
        f"- compression (shown/raw): {_pct(ov['compression_ratio'])} ({ov['shown_bytes']} / {ov['raw_bytes']} bytes, saved: {ov['bytes_saved']})",
    ]
    if data.get("hosts"):
        lines.append(f"- hosts: {', '.join(data['hosts'])}")
    if data.get("skipped_duplicates"):
        lines.append(f"- deduplicated: {data['skipped_duplicates']}")

    if ov.get("adoption_groups"):
        lines.extend(["", "## adoption groups", "", "| group | preferred | raw | adoption rate |", "|---|---:|---:|---:|"])
        for name, stats in sorted(ov["adoption_groups"].items()):
            lines.append(
                f"| {name} | {stats['preferred']} | {stats['raw']} | {_pct(stats['adoption_rate'])} |"
            )

    if data.get("by_agent"):
        lines.extend(["", "## by agent", "", "| agent | events | adoption | compression | failure rate |", "|---|---:|---:|---:|---:|"])
        for agent_name, stats in sorted(data["by_agent"].items()):
            lines.append(
                f"| {agent_name} | {stats['total_events']} | {_pct(stats['adoption_rate'])} | "
                f"{_pct(stats['compression_ratio'])} | {_pct(stats['failure_rate'])} |"
            )

    if ov.get("top_failures"):
        lines.extend(["", "## top failures", "", "| command family | exit code | count |", "|---|---:|---:|"])
        for row in ov["top_failures"]:
            lines.append(f"| {row['command_family']} | {row['exit_code']} | {row['count']} |")

    if data.get("warnings"):
        lines.extend(["", "## warnings", ""])
        for w in data["warnings"]:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"
