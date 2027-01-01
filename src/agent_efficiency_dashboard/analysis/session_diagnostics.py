"""session diagnostics: prompt-cache idle rewrites, compaction cliffs, and tool-error livelocks.

Reads transcript files from configured transcripts collectors (or explicit paths)
and builds an ordered event timeline per session. Three deterministic detectors
run over that timeline:

- cache_idle_rewrite (#1655): a model turn that follows an idle gap longer than
  idle_minutes and pays for a cold cache rewrite (cache_write tokens with a low
  cache-hit ratio). Input tokens are split into uncached, cache_write and
  cache_read, and weighted by relative cost.
- compaction_cliff (#1656): a compaction or summary event after which the next
  model turn loses cache hits or spikes in input tokens.
- tool_error_livelock (#1656): the same tool failing on consecutive results at
  least livelock_repeats times in a row.

Precision vs recall: these are discovery diagnostics, so the defaults are
recall-biased. A false positive costs one short review line; a false negative
hides silent token burn. Thresholds are configurable in [sessions] or by CLI
flags. When a transcript records no usage fields, token splits are reported as
unavailable instead of estimated, and idle gaps are counted but never flagged as
cache rewrites.
"""

from __future__ import annotations

import glob as globmod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_efficiency_dashboard.clock import TimeParseError, iso, parse_time
from agent_efficiency_dashboard.collectors.transcripts import (
    _exit_codes,
    _flags,
    _load_transcript_file,
    _tool_name,
    normalize_error_string,
    normalize_record,
)
from agent_efficiency_dashboard.config import Config, SessionConfig

_USE_KINDS = {"tu", "tool_use", "call", "tool_call", "function_call", "use"}
_RESULT_KINDS = {"tr", "tool_result", "result", "function_call_output", "tool_result_block"}
_COMPACTION_KINDS = {
    "compaction",
    "compact",
    "summary",
    "context_compaction",
    "conversation_summary",
    "compaction_summary",
}
_FAIL_FLAGS = {"shell_nonzero", "traceback", "error", "failed", "tool_error"}

_UNCACHED_KEYS = ("uncached_input_tokens", "input_tokens_uncached")
_WRITE_KEYS = (
    "cache_creation_input_tokens",
    "cache_write_input_tokens",
    "cache_write_tokens",
    "cache_write",
)
_READ_KEYS = ("cache_read_input_tokens", "cached_input_tokens", "cache_read_tokens", "cache_read")


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _first_num(data: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key in data:
            val = _num(data[key])
            if val is not None:
                return val
    return None


@dataclass(frozen=True)
class TokenSplit:
    """input tokens of one model turn split by cache billing class."""

    uncached: float
    cache_write: float
    cache_read: float

    @property
    def total(self) -> float:
        return self.uncached + self.cache_write + self.cache_read

    @property
    def hit_ratio(self) -> float:
        return self.cache_read / self.total if self.total > 0 else 0.0

    def weighted(self, cfg: SessionConfig) -> float:
        return (
            self.uncached * cfg.weight_uncached
            + self.cache_write * cfg.weight_cache_write
            + self.cache_read * cfg.weight_cache_read
        )


def _usage_dict(rec: dict[str, Any]) -> dict[str, Any] | None:
    """find a usage object on the record itself (never inside tool output text)."""
    holders: list[dict[str, Any]] = [rec]
    for key in ("message", "response"):
        inner = rec.get(key)
        if isinstance(inner, dict):
            holders.append(inner)
    for holder in holders:
        usage = holder.get("usage")
        if isinstance(usage, dict):
            return usage
    for holder in holders:
        if any(k in holder for k in _WRITE_KEYS + _READ_KEYS + _UNCACHED_KEYS):
            return holder
    return None


def extract_token_split(rec: dict[str, Any]) -> TokenSplit | None:
    """split one record's usage into uncached, cache_write and cache_read input tokens.

    Recognized shapes (vendor-agnostic by field name):
    - explicit uncached_input_tokens plus cache write/read fields;
    - input_tokens that excludes cached tokens, plus cache_creation_input_tokens
      and cache_read_input_tokens;
    - prompt_tokens that includes cached tokens, plus
      prompt_tokens_details.cached_tokens (cache writes default to 0 when the
      export does not report them).
    """
    usage = _usage_dict(rec)
    if usage is None:
        return None
    write = _first_num(usage, _WRITE_KEYS) or 0.0
    read = _first_num(usage, _READ_KEYS)
    explicit = _first_num(usage, _UNCACHED_KEYS)
    if explicit is not None:
        return TokenSplit(explicit, write, read or 0.0)
    prompt = _num(usage.get("prompt_tokens"))
    if prompt is not None:
        details = usage.get("prompt_tokens_details")
        cached = read
        if cached is None and isinstance(details, dict):
            cached = _num(details.get("cached_tokens"))
        cached = cached or 0.0
        return TokenSplit(max(prompt - cached - write, 0.0), write, cached)
    inp = _num(usage.get("input_tokens"))
    if inp is not None:
        return TokenSplit(inp, write, read or 0.0)
    if write or read:
        return TokenSplit(0.0, write, read or 0.0)
    return None


def _kind_strings(rec: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for key in ("type", "k", "t", "kind", "event", "subtype"):
        val = rec.get(key)
        if isinstance(val, str):
            out.add(val.strip().lower())
    out |= _flags(rec)
    return out


def is_compaction(rec: dict[str, Any]) -> bool:
    if rec.get("is_compaction") is True or rec.get("compacted") is True:
        return True
    return bool(_kind_strings(rec) & _COMPACTION_KINDS)


@dataclass
class SessionEvent:
    index: int
    ts: datetime | None
    kind: str  # usage | compaction | tool_result | other
    tool: str = ""
    failed: bool = False
    error_sig: str = ""
    split: TokenSplit | None = None


@dataclass
class SessionTrace:
    project: str
    source: str
    session: str
    events: list[SessionEvent] = field(default_factory=list)


def _result_failed(ev: dict[str, Any]) -> bool:
    if any(code != 0 for code in _exit_codes(ev)):
        return True
    if _flags(ev) & _FAIL_FLAGS:
        return True
    if ev.get("is_error") is True or ev.get("error") is True:
        return True
    status = ev.get("status")
    return isinstance(status, str) and status.lower() in ("error", "failed", "failure")


def _stamp_of(rec: dict[str, Any]) -> Any:
    inner = rec.get("message") if isinstance(rec.get("message"), dict) else {}
    for src in (rec, inner):
        for key in ("ts", "timestamp", "created_at", "time"):
            if src.get(key) is not None:
                return src[key]
    return None


def build_trace(project: str, source: str, session: str, recs: list[dict[str, Any]]) -> SessionTrace:
    """turn raw records into an ordered timeline; missing timestamps inherit the previous stamp."""
    trace = SessionTrace(project=project, source=source, session=session)
    last_ts: datetime | None = None
    idx = 0
    for rec in recs:
        if not isinstance(rec, dict):
            continue
        raw_ts = _stamp_of(rec)
        if raw_ts is not None:
            try:
                last_ts = parse_time(raw_ts)
            except (TimeParseError, OverflowError, OSError, ValueError):
                pass
        ts = last_ts
        if is_compaction(rec):
            trace.events.append(SessionEvent(index=idx, ts=ts, kind="compaction"))
            idx += 1
        split = extract_token_split(rec)
        if split is None and not is_compaction(rec):
            # keep plain records on the timeline so idle gaps between them stay visible
            trace.events.append(SessionEvent(index=idx, ts=ts, kind="other"))
            idx += 1
        if split is not None:
            trace.events.append(SessionEvent(index=idx, ts=ts, kind="usage", split=split))
            idx += 1
        for ev in normalize_record(rec):
            t = str(ev.get("t") or ev.get("type") or "").lower()
            if t in _RESULT_KINDS:
                failed = _result_failed(ev)
                sig = ""
                if failed:
                    text = ev.get("err") or ev.get("error_message") or ""
                    if not isinstance(text, str) or not text:
                        content = ev.get("content")
                        text = content if isinstance(content, str) else ""
                    sig = normalize_error_string(text) if text else ""
                trace.events.append(
                    SessionEvent(
                        index=idx,
                        ts=ts,
                        kind="tool_result",
                        tool=_tool_name(ev).lower(),
                        failed=failed,
                        error_sig=sig,
                    )
                )
                idx += 1
    return trace


def _expand(path_text: str) -> list[Path]:
    expanded = str(Path(path_text).expanduser())
    if any(ch in expanded for ch in "*?["):
        return [Path(p) for p in sorted(globmod.glob(expanded)) if Path(p).is_file()]
    p = Path(expanded)
    if p.is_dir():
        return sorted(x for x in p.iterdir() if x.is_file() and x.suffix in (".json", ".jsonl"))
    return [p] if p.is_file() else []


def load_traces(
    config: Config,
    *,
    paths: list[str] | None = None,
    project: str | None = None,
) -> tuple[list[SessionTrace], list[str]]:
    """load session traces from explicit paths or configured transcripts collectors."""
    warnings: list[str] = []
    sources: list[tuple[str, str, dict[str, str]]] = []
    if paths:
        for p in paths:
            sources.append((p, project or "all", {}))
    else:
        for col in config.collectors:
            if col.type == "transcripts" and col.path:
                sources.append((col.path, col.project, dict(col.project_map)))
    if not sources:
        warnings.append(
            "no transcripts found; pass --transcript PATH or configure a transcripts collector"
        )
    traces: list[SessionTrace] = []
    for raw_path, default_project, project_map in sources:
        files = _expand(raw_path)
        if not files:
            warnings.append(f"transcript path not found or empty: {raw_path}; pass --transcript PATH")
            continue
        for path in files:
            try:
                sessions = _load_transcript_file(path)
            except (OSError, ValueError, TimeParseError) as exc:
                warnings.append(f"failed to parse {path.name}: {exc}")
                continue
            proj = project_map.get(path.stem, default_project)
            if project and proj != project:
                continue
            for sid, recs, _run_at, _excerpt in sessions:
                traces.append(build_trace(proj, path.name, str(sid), recs))
    traces.sort(key=lambda t: (t.project, t.source, t.session))
    return traces, warnings


def _round(value: float) -> float:
    return round(value, 4)


def detect_idle_rewrites(trace: SessionTrace, cfg: SessionConfig) -> tuple[list[dict[str, Any]], int]:
    """flag usage turns after an idle gap that pay for a cold cache rewrite.

    Returns (flags, idle_gaps_without_usage). Recall-biased: any post-idle turn
    whose cache_write reaches min_cache_write_tokens and whose cache-hit ratio is
    at or below idle_max_cache_hit_ratio is flagged, even if the rewrite had
    another cause.
    """
    flags: list[dict[str, Any]] = []
    unmeasured = 0
    prev_ts: datetime | None = None
    seen_usage = False
    pending_idle: tuple[float, datetime] | None = None
    for ev in trace.events:
        if prev_ts is not None and ev.ts is not None and pending_idle is None:
            gap = (ev.ts - prev_ts).total_seconds()
            if gap > cfg.idle_minutes * 60:
                pending_idle = (gap, ev.ts)
        if pending_idle is not None and ev.kind == "usage" and ev.split is not None:
            gap, at = pending_idle
            pending_idle = None
            if seen_usage:
                    split = ev.split
                    if (
                        split.cache_write >= cfg.min_cache_write_tokens
                        and split.hit_ratio <= cfg.idle_max_cache_hit_ratio
                    ):
                        flags.append(
                            {
                                "kind": "cache_idle_rewrite",
                                "project": trace.project,
                                "source": trace.source,
                                "session": trace.session,
                                "turn": ev.index,
                                "ts": iso(at),
                                "idle_minutes": _round(gap / 60),
                                "uncached": split.uncached,
                                "cache_write": split.cache_write,
                                "cache_read": split.cache_read,
                                "cache_hit_ratio": _round(split.hit_ratio),
                                "weighted_cost": _round(split.weighted(cfg)),
                            }
                        )
        if ev.ts is not None:
            prev_ts = ev.ts
        if ev.kind == "usage":
            seen_usage = True
    if not seen_usage:
        stamps = [ev.ts for ev in trace.events if ev.ts is not None]
        unmeasured = sum(
            1
            for a, b in zip(stamps, stamps[1:])
            if (b - a).total_seconds() > cfg.idle_minutes * 60
        )
    return flags, unmeasured


def detect_compaction_cliffs(trace: SessionTrace, cfg: SessionConfig) -> list[dict[str, Any]]:
    """flag compaction events followed by a cache-hit drop or an input-token spike."""
    flags: list[dict[str, Any]] = []
    usage = [ev for ev in trace.events if ev.kind == "usage" and ev.split is not None]
    for pos, ev in enumerate(trace.events):
        if ev.kind != "compaction":
            continue
        before = [u for u in usage if u.index < ev.index]
        after = [u for u in usage if u.index > ev.index]
        if not before or not after:
            continue
        b = before[-1].split
        a = after[0].split
        assert b is not None and a is not None
        drop = b.hit_ratio - a.hit_ratio
        spike = a.total >= b.total * cfg.compaction_spike_ratio and a.total > b.total
        if drop >= cfg.compaction_cache_hit_drop or spike:
            flags.append(
                {
                    "kind": "compaction_cliff",
                    "project": trace.project,
                    "source": trace.source,
                    "session": trace.session,
                    "turn": after[0].index,
                    "ts": iso(after[0].ts) if after[0].ts else None,
                    "reason": "cache_hit_drop" if drop >= cfg.compaction_cache_hit_drop else "token_spike",
                    "cache_hit_ratio_before": _round(b.hit_ratio),
                    "cache_hit_ratio_after": _round(a.hit_ratio),
                    "input_tokens_before": b.total,
                    "input_tokens_after": a.total,
                }
            )
    return flags


def detect_livelocks(trace: SessionTrace, cfg: SessionConfig) -> list[dict[str, Any]]:
    """flag runs of consecutive failed results from the same tool."""
    flags: list[dict[str, Any]] = []
    run: list[SessionEvent] = []

    def close() -> None:
        if len(run) >= cfg.livelock_repeats:
            sigs = sorted({e.error_sig for e in run if e.error_sig})
            flags.append(
                {
                    "kind": "tool_error_livelock",
                    "project": trace.project,
                    "source": trace.source,
                    "session": trace.session,
                    "turn": run[0].index,
                    "ts": iso(run[0].ts) if run[0].ts else None,
                    "tool": run[0].tool,
                    "failures": len(run),
                    "error_signatures": sigs[:3],
                }
            )

    for ev in trace.events:
        if ev.kind != "tool_result":
            continue
        if ev.failed and run and ev.tool == run[-1].tool:
            run.append(ev)
            continue
        if ev.failed and not run:
            run = [ev]
            continue
        if not ev.failed and run and ev.tool != run[-1].tool:
            # a success from another tool does not break a retry streak of this tool
            continue
        close()
        run = [ev] if ev.failed else []
    close()
    return flags


def _resolve_transcript_files(config: Config, paths: list[str] | None) -> list[Path]:
    raw_sources: list[str] = []
    if paths:
        raw_sources.extend(paths)
    else:
        for col in config.collectors:
            if col.type == "transcripts" and col.path:
                raw_sources.append(col.path)
    out: list[Path] = []
    seen: set[Path] = set()
    for src in raw_sources:
        for fp in _expand(src):
            if fp not in seen:
                seen.add(fp)
                out.append(fp)
    return out


def analyze_sessions(
    config: Config,
    *,
    paths: list[str] | None = None,
    project: str | None = None,
    overrides: dict[str, float] | None = None,
    classifier: Any = None,
    classifier_mode: str | None = None,
    candidate_log_path: str | Path | None = None,
    harness_adapter: Any = None,
) -> dict[str, Any]:
    cfg = config.sessions.with_overrides(overrides or {})
    traces, warnings = load_traces(config, paths=paths, project=project)
    from agent_efficiency_dashboard.analysis.shadow_candidate_inputs import load_sessions
    from agent_efficiency_dashboard.analysis.transcript_schema import diagnose_transcripts

    schema = diagnose_transcripts(load_sessions(config, paths=paths, project=project))
    totals = {"uncached": 0.0, "cache_write": 0.0, "cache_read": 0.0}
    usage_turns = 0
    sessions_with_usage = 0
    idle_unmeasured = 0
    flags: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []
    for trace in traces:
        splits = [ev.split for ev in trace.events if ev.kind == "usage" and ev.split is not None]
        if splits:
            sessions_with_usage += 1
        usage_turns += len(splits)
        s_tot = {"uncached": 0.0, "cache_write": 0.0, "cache_read": 0.0}
        for sp in splits:
            s_tot["uncached"] += sp.uncached
            s_tot["cache_write"] += sp.cache_write
            s_tot["cache_read"] += sp.cache_read
        for k in totals:
            totals[k] += s_tot[k]
        idle, unmeasured = detect_idle_rewrites(trace, cfg)
        idle_unmeasured += unmeasured
        found = idle + detect_compaction_cliffs(trace, cfg) + detect_livelocks(trace, cfg)
        flags.extend(found)
        weighted = (
            s_tot["uncached"] * cfg.weight_uncached
            + s_tot["cache_write"] * cfg.weight_cache_write
            + s_tot["cache_read"] * cfg.weight_cache_read
        )
        sessions.append(
            {
                "project": trace.project,
                "source": trace.source,
                "session": trace.session,
                "usage_turns": len(splits),
                "input_tokens": {k: s_tot[k] for k in sorted(s_tot)},
                "weighted_cost": _round(weighted),
                "flags": len(found),
            }
        )
    order = {"cache_idle_rewrite": 0, "compaction_cliff": 1, "tool_error_livelock": 2}
    flags.sort(key=lambda f: (f["project"], f["source"], f["session"], f["turn"], order[f["kind"]]))
    counts = {k: sum(1 for f in flags if f["kind"] == k) for k in order}
    weighted_total = (
        totals["uncached"] * cfg.weight_uncached
        + totals["cache_write"] * cfg.weight_cache_write
        + totals["cache_read"] * cfg.weight_cache_read
    )
    usage_absent = bool(traces) and sessions_with_usage == 0
    if usage_absent:
        warnings.append(
            "no usage fields found in these transcripts; input token split is unavailable "
            "and idle cache rewrites cannot be confirmed"
        )
    warnings.extend(m for m in schema["messages"] if m not in warnings)
    # usage-based flags that could not be evaluated are unavailable, not a measured zero
    reported_counts: dict[str, Any] = dict(counts)
    if usage_absent or schema["status"] == "no_input":
        reported_counts["cache_idle_rewrite"] = "unavailable"
        reported_counts["compaction_cliff"] = "unavailable"
    from agent_efficiency_dashboard.adapters.classifier import build_classifier_from_spec
    from agent_efficiency_dashboard.adapters.transcript import JsonlTranscriptAdapter
    from agent_efficiency_dashboard.analysis.harness_behavior import analyze_harness_behavior
    from agent_efficiency_dashboard.analysis.transcript_diagnostics import analyze_transcript_turns

    tr_adapter = JsonlTranscriptAdapter(default_agent=project or "unknown")
    norm_turns = []
    for fp in _resolve_transcript_files(config, paths):
        if fp.suffix == ".jsonl":
            batch = tr_adapter.read_turns(fp)
            if project:
                norm_turns.extend(
                    t for t in batch.turns
                    if t.agent == project or t.parent_agent == project
                )
            else:
                norm_turns.extend(batch.turns)

    resolved_mode = classifier_mode or config.classifier.mode
    resolved_cls = classifier
    if resolved_cls is None:
        try:
            resolved_cls = build_classifier_from_spec(config.classifier.to_spec())
        except Exception:
            # optional classifier loading is fail-open.
            resolved_cls = None
    resolved_cand = (
        candidate_log_path
        if candidate_log_path is not None
        else (config.classifier.candidate_log or None)
    )
    transcript_diag = analyze_transcript_turns(
        norm_turns,
        rollup_parent=cfg.rollup_parent,
        livelock_repeats=cfg.livelock_repeats,
        oversized_threshold_chars=cfg.oversized_output_chars,
        poll_patterns=cfg.poll_patterns or None,
        classifier=resolved_cls,
        classifier_mode=resolved_mode,
        candidate_log_path=resolved_cand,
    )
    if resolved_cls is None:
        transcript_diag.pop("classifier_triage", None)
    harness_beh = analyze_harness_behavior(
        norm_turns,
        harness_adapter=harness_adapter,
        context_window_tokens=cfg.context_window_tokens,
        static_context_bytes=cfg.static_context_bytes,
        idle_gap_seconds=cfg.idle_minutes * 60.0,
    )

    return {
        "schema_diagnostics": schema,
        "transcript_diagnostics": transcript_diag,
        "harness_behavior": harness_beh,
        "usage_coverage": schema["usage_coverage"],
        "project_filter": project,
        "sessions_scanned": len(traces),
        "sessions_with_usage": sessions_with_usage,
        "usage_turns": usage_turns,
        "input_tokens": {
            "uncached": totals["uncached"],
            "cache_write": totals["cache_write"],
            "cache_read": totals["cache_read"],
            "total": sum(totals.values()),
        },
        "weighted_cost": {
            "uncached": _round(totals["uncached"] * cfg.weight_uncached),
            "cache_write": _round(totals["cache_write"] * cfg.weight_cache_write),
            "cache_read": _round(totals["cache_read"] * cfg.weight_cache_read),
            "total": _round(weighted_total),
            "unit": "relative input-token cost units",
        },
        "weights": {
            "uncached": cfg.weight_uncached,
            "cache_write": cfg.weight_cache_write,
            "cache_read": cfg.weight_cache_read,
        },
        "thresholds": cfg.to_dict(),
        "idle_gaps_without_usage": idle_unmeasured,
        "flag_counts": reported_counts,
        "flags": flags,
        "sessions": sessions,
        "warnings": warnings,
        "bias": (
            "recall-biased discovery diagnostics: defaults favor flagging a suspect turn "
            "over missing silent token burn; tune thresholds in [sessions] or with flags"
        ),
    }
