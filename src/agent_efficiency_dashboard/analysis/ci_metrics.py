"""CI-run metrics aggregation and before/after marker diff (#1716)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

from agent_efficiency_dashboard.adapters.github_forge import (
    CI_FAILURE_CLASSES,
    classify_ci_failure_deterministic,
)
from agent_efficiency_dashboard.schemas.records import CiRunRecord

_NON_NONE_CLASSES = tuple(c for c in CI_FAILURE_CLASSES if c != "none")


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(ordered[lo], 3)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 3)


def load_ci_runs(
    paths: Sequence[str | Path],
    *,
    project: str | None = None,
) -> tuple[list[CiRunRecord], list[str]]:
    """load canonical CiRunRecord JSONL files; skip missing files cleanly."""
    runs: list[CiRunRecord] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()

    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except OSError as exc:
            warnings.append(f"failed reading CI runs {p}: {exc}")
            continue
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                warnings.append(f"{p}:{line_no}: invalid JSON ({exc})")
                continue
            if not isinstance(data, dict):
                continue
            kind = data.get("record_kind")
            if kind and kind != CiRunRecord.RECORD_KIND:
                continue
            try:
                rec = CiRunRecord.from_dict(data)
            except Exception as exc:
                warnings.append(f"{p}:{line_no}: invalid ci_run ({exc})")
                continue
            if project and rec.project != project:
                continue
            if rec.id in seen_ids:
                continue
            seen_ids.add(rec.id)
            if not rec.failure_class:
                rec = CiRunRecord(
                    id=rec.id,
                    ts=rec.ts,
                    project=rec.project,
                    workflow=rec.workflow,
                    branch=rec.branch,
                    conclusion=rec.conclusion,
                    duration_s=rec.duration_s,
                    queue_wait_s=rec.queue_wait_s,
                    reused_or_skipped=rec.reused_or_skipped,
                    failure_class=classify_ci_failure_deterministic(rec.conclusion),
                    dims=dict(rec.dims),
                )
            runs.append(rec)

    runs.sort(key=lambda r: (r.ts, r.id))
    return runs, warnings


def _summarize_slice(runs: Sequence[CiRunRecord]) -> dict[str, Any]:
    total = len(runs)
    durations = [r.duration_s for r in runs]
    waits = [r.queue_wait_s for r in runs]
    reused = sum(1 for r in runs if r.reused_or_skipped)
    failure_counts = {cls: 0 for cls in _NON_NONE_CLASSES}
    failed_total = 0
    grey_triage = 0
    for r in runs:
        fcls = r.failure_class.strip().lower() or classify_ci_failure_deterministic(r.conclusion)
        if fcls in failure_counts:
            failure_counts[fcls] += 1
            failed_total += 1
        elif r.conclusion not in ("success", "skipped", "neutral"):
            failure_counts["unknown"] += 1
            failed_total += 1
        if r.dims.get("needs_triage") == "true" or r.dims.get("classifier_verdict") == "grey":
            grey_triage += 1

    failure_rates = {
        cls: (round(cnt / total, 4) if total > 0 else 0.0)
        for cls, cnt in failure_counts.items()
    }
    return {
        "total_runs": total,
        "median_duration_s": _percentile(durations, 50.0),
        "p95_duration_s": _percentile(durations, 95.0),
        "median_queue_wait_s": _percentile(waits, 50.0),
        "p95_queue_wait_s": _percentile(waits, 95.0),
        "reused_or_skipped_count": reused,
        "reused_or_skipped_rate": round(reused / total, 4) if total > 0 else None,
        "failed_runs": failed_total,
        "failure_rate": round(failed_total / total, 4) if total > 0 else None,
        "failure_counts_by_class": failure_counts,
        "failure_rates_by_class": failure_rates,
        "grey_triage_count": grey_triage,
    }


def summarize_ci_runs(runs: Sequence[CiRunRecord]) -> dict[str, Any]:
    """compute overall, per-project, and per-workflow CI run summaries."""
    overall = _summarize_slice(runs)
    by_proj_map: dict[str, list[CiRunRecord]] = {}
    by_wf_map: dict[str, list[CiRunRecord]] = {}
    for r in runs:
        by_proj_map.setdefault(r.project, []).append(r)
        by_wf_map.setdefault(f"{r.project}/{r.workflow}", []).append(r)

    return {
        "overall": overall,
        "by_project": {k: _summarize_slice(by_proj_map[k]) for k in sorted(by_proj_map)},
        "by_workflow": {k: _summarize_slice(by_wf_map[k]) for k in sorted(by_wf_map)},
    }


def _delta(before: float | None, after: float | None) -> float | None:
    if before is None or after is None:
        return None
    return round(after - before, 4)


def compute_ci_diff(
    runs: Sequence[CiRunRecord],
    *,
    split_ts: datetime,
    window: timedelta,
) -> dict[str, Any]:
    """compute before/after marker deltas for CI duration, queue wait, reuse, and failure classes."""
    lo = split_ts - window
    hi = split_ts + window
    before_runs = [r for r in runs if lo <= r.ts < split_ts]
    after_runs = [r for r in runs if split_ts <= r.ts <= hi]
    before = _summarize_slice(before_runs)
    after = _summarize_slice(after_runs)

    failure_rate_deltas = {
        cls: _delta(
            before["failure_rates_by_class"].get(cls) if before["total_runs"] else None,
            after["failure_rates_by_class"].get(cls) if after["total_runs"] else None,
        )
        for cls in _NON_NONE_CLASSES
    }
    return {
        "before": before,
        "after": after,
        "deltas": {
            "median_duration_s": _delta(before["median_duration_s"], after["median_duration_s"]),
            "p95_duration_s": _delta(before["p95_duration_s"], after["p95_duration_s"]),
            "median_queue_wait_s": _delta(before["median_queue_wait_s"], after["median_queue_wait_s"]),
            "reused_or_skipped_rate": _delta(before["reused_or_skipped_rate"], after["reused_or_skipped_rate"]),
            "failure_rate": _delta(before["failure_rate"], after["failure_rate"]),
            "failure_rates_by_class": failure_rate_deltas,
        },
    }


def render_ci_summary_lines(ci_summary: dict[str, Any]) -> list[str]:
    """compact Markdown lines for aed brief."""
    ov = ci_summary["overall"]
    def _s(v: float | None) -> str:
        return f"{v:g}s" if v is not None else "-"
    def _pct(v: float | None) -> str:
        return f"{v * 100:.1f}%" if v is not None else "N/A"
    fc = ov["failure_counts_by_class"]
    cls_str = ", ".join(f"{k}={fc[k]}" for k in _NON_NONE_CLASSES if fc.get(k, 0) > 0) or "none"
    lines = [
        "",
        "## ci runs",
        "",
        f"- runs: {ov['total_runs']} | duration median/p95: {_s(ov['median_duration_s'])} / {_s(ov['p95_duration_s'])} "
        f"| queue wait median/p95: {_s(ov['median_queue_wait_s'])} / {_s(ov['p95_queue_wait_s'])}",
        f"- reused/skipped: {_pct(ov['reused_or_skipped_rate'])} ({ov['reused_or_skipped_count']}/{ov['total_runs']}) "
        f"| failures: {cls_str} | grey triage: {ov['grey_triage_count']}",
    ]
    return lines


def render_ci_diff_lines(ci_diff: dict[str, Any]) -> list[str]:
    """compact Markdown lines for aed diff."""
    b = ci_diff["before"]
    a = ci_diff["after"]
    d = ci_diff["deltas"]
    def _s(v: float | None) -> str:
        return f"{v:g}s" if v is not None else "-"
    def _pct(v: float | None) -> str:
        return f"{v * 100:.1f}%" if v is not None else "N/A"
    def _ds(v: float | None) -> str:
        return f"{v:+g}s" if v is not None else "-"
    def _dpct(v: float | None) -> str:
        return f"{v * 100:+.1f}pp" if v is not None else "-"
    return [
        "",
        "## ci runs diff",
        "",
        "| metric | before | after | delta |",
        "|---|---:|---:|---:|",
        f"| runs | {b['total_runs']} | {a['total_runs']} | {a['total_runs'] - b['total_runs']:+d} |",
        f"| median_duration_s | {_s(b['median_duration_s'])} | {_s(a['median_duration_s'])} | {_ds(d['median_duration_s'])} |",
        f"| p95_duration_s | {_s(b['p95_duration_s'])} | {_s(a['p95_duration_s'])} | {_ds(d['p95_duration_s'])} |",
        f"| median_queue_wait_s | {_s(b['median_queue_wait_s'])} | {_s(a['median_queue_wait_s'])} | {_ds(d['median_queue_wait_s'])} |",
        f"| reused_or_skipped_rate | {_pct(b['reused_or_skipped_rate'])} | {_pct(a['reused_or_skipped_rate'])} | {_dpct(d['reused_or_skipped_rate'])} |",
        f"| failure_rate | {_pct(b['failure_rate'])} | {_pct(a['failure_rate'])} | {_dpct(d['failure_rate'])} |",
    ]
