"""cost per verified outcome (#1657, #1714, #1715).

Joins spend against verified outcomes and reports spend per outcome instead of
a raw token count.

Spend modes and sources:
- event_sum (default): sums additive per-event spend points (spend_source = "measured").
- cumulative_gauge: computes deltas between consecutive ordered snapshots per
  (project, metric) with quota reset handling (curr < prev or period_id/reset_at
  change), never summing consecutive snapshots (spend_source = "gauge_delta").
- transcripts (measured): weighted input-token cost of transcript usage turns
  when history has no spend points (spend_source = "measured").
- transcripts (estimated fallback): deterministic input/output token estimate
  from observable transcript turns + static context files when raw usage fields
  are absent (spend_source = "estimated").

Outcomes:
- Verified outcome kinds default to completed_cards and passed_remeasures (plus
  verified, non-reverted records from outcomes.jsonl).
- merged_prs is kept as a diagnostic metric by default and excluded from
  verified_outcomes unless include_merged_prs=True is explicitly requested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from agent_efficiency_dashboard.analysis.aggregation import (
    AGGREGATION_MODES,
    aggregate_cumulative_gauge_with_meta,
    aggregate_event_sum,
)
from agent_efficiency_dashboard.analysis.outcomes import (
    PROXY_OUTCOME_KINDS,
    compute_cycle_time_legs,
    filter_verified_outcomes,
    load_outcome_records,
)
from agent_efficiency_dashboard.analysis.session_diagnostics import load_traces
from agent_efficiency_dashboard.analysis.token_estimation import (
    DEFAULT_CHARS_PER_TOKEN,
    TokenEstimateConfig,
    estimate_loaded_sessions,
    resolve_static_context_bytes,
)
from agent_efficiency_dashboard.clock import iso
from agent_efficiency_dashboard.config import Config
from agent_efficiency_dashboard.domain.models import MetricPoint
from agent_efficiency_dashboard.pipeline import current_points

DEFAULT_SPEND_METRICS = (
    "tokens",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "token_spend",
    "usage_spend",
    "weighted_cost",
    "cost",
)

OUTCOME_KINDS = ("completed_cards", "merged_prs", "passed_remeasures")
DEFAULT_VERIFIED_KINDS = ("completed_cards", "passed_remeasures")
COMBINED = "verified_outcomes"

DEFAULT_OUTCOME_METRICS: dict[str, tuple[str, ...]] = {
    "completed_cards": ("completed_cards", "cards_completed", "cards_done", "closed_cards"),
    "merged_prs": ("merged_prs",),
    "passed_remeasures": (
        "passed_remeasures",
        "remeasures_passed",
        "remeasure_passed",
        "remeasure_pass",
    ),
}

TRANSCRIPT_SPEND_UNIT = "relative input-token cost units"
ESTIMATED_SPEND_UNIT = "estimated tokens"


def _round(value: float) -> float:
    return round(value, 4)


@dataclass
class _Bucket:
    spend: float = 0.0
    spend_points: int = 0
    spend_resets: int = 0
    counts: dict[str, float] = field(default_factory=lambda: {k: 0.0 for k in OUTCOME_KINDS})
    seen: dict[str, int] = field(default_factory=lambda: {k: 0 for k in OUTCOME_KINDS})
    jsonl_verified_count: float = 0.0
    jsonl_verified_seen: int = 0


def _ratio(spend: float | None, count: float | None) -> tuple[float | None, str]:
    if spend is None and count is None:
        return None, "missing_spend_and_outcomes"
    if spend is None:
        return None, "missing_spend"
    if count is None:
        return None, "missing_outcomes"
    if count == 0:
        return None, "zero_outcomes"
    return _round(spend / count), "ok"


def _outcome_count(
    bucket: _Bucket,
    kind: str,
    *,
    verified_kinds: tuple[str, ...],
) -> float | None:
    if kind == COMBINED:
        has_history = any(bucket.seen[k] for k in verified_kinds)
        has_jsonl = bucket.jsonl_verified_seen > 0
        if not has_history and not has_jsonl:
            return None
        return sum(bucket.counts[k] for k in verified_kinds) + bucket.jsonl_verified_count
    if not bucket.seen[kind]:
        return None
    return bucket.counts[kind]


def _spend_of(bucket: _Bucket, spend_available: bool) -> float | None:
    """spend of one bucket; a bucket with no spend records of its own is missing, not zero."""
    if not spend_available or not bucket.spend_points:
        return None
    return bucket.spend


def _rows(
    bucket: _Bucket,
    spend_available: bool,
    *,
    verified_kinds: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    spend = _spend_of(bucket, spend_available)
    out: dict[str, dict[str, Any]] = {}
    for kind in OUTCOME_KINDS + (COMBINED,):
        count = _outcome_count(bucket, kind, verified_kinds=verified_kinds)
        cost, status = _ratio(spend, count)
        out[kind] = {
            "outcomes": None if count is None else _round(count),
            "cost_per_outcome": cost,
            "status": status,
        }
    return out


def _names(
    values: tuple[str, ...] | list[str] | None,
    default: tuple[str, ...] | list[str],
) -> tuple[str, ...]:
    chosen = tuple(v.strip() for v in (values or ()) if v and v.strip())
    return chosen or tuple(default)


def _static_context_bytes_by_project(
    config: Config,
    extra_files: Sequence[str | Path] | None = None,
) -> dict[str, int]:
    out: dict[str, int] = {}
    extra = [Path(p) for p in (extra_files or ())]
    for agent in config.priors.agents:
        files = [Path(p) for p in (*agent.personas, *agent.skills, *agent.memories)] + extra
        out[agent.project] = resolve_static_context_bytes(files)
    if extra and "default" not in out:
        out["default"] = resolve_static_context_bytes(extra)
    return out


def compute_cost_per_outcome(
    config: Config,
    history: list[MetricPoint],
    *,
    project: str | None = None,
    since: datetime | None = None,
    spend_metrics: tuple[str, ...] | list[str] | None = None,
    card_metrics: tuple[str, ...] | list[str] | None = None,
    pr_metrics: tuple[str, ...] | list[str] | None = None,
    remeasure_metrics: tuple[str, ...] | list[str] | None = None,
    transcripts: bool = True,
    aggregation: str | None = None,
    include_merged_prs: bool = False,
    estimate_tokens: bool = True,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    static_context_files: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """build the cost-per-verified-outcome report as a deterministic dict."""
    if aggregation is not None and aggregation not in AGGREGATION_MODES:
        raise ValueError(f"aggregation must be one of {AGGREGATION_MODES}, got {aggregation!r}")

    spend_names = set(_names(spend_metrics, DEFAULT_SPEND_METRICS))
    outcome_names = {
        "completed_cards": set(_names(card_metrics, DEFAULT_OUTCOME_METRICS["completed_cards"])),
        "merged_prs": set(_names(pr_metrics, DEFAULT_OUTCOME_METRICS["merged_prs"])),
        "passed_remeasures": set(
            _names(remeasure_metrics, DEFAULT_OUTCOME_METRICS["passed_remeasures"])
        ),
    }
    verified_kinds: tuple[str, ...] = (
        OUTCOME_KINDS if include_merged_prs else DEFAULT_VERIFIED_KINDS
    )
    warnings: list[str] = []
    buckets: dict[str, _Bucket] = {}

    def bucket(name: str) -> _Bucket:
        return buckets.setdefault(name, _Bucket())

    def in_scope(proj: str, ts: datetime | None) -> bool:
        if project and proj != project:
            return False
        if since is not None and (ts is None or ts < since):
            return False
        return True

    # Group spend points by (project, metric) so cumulative_gauge never sums snapshots.
    spend_series: dict[tuple[str, str], list[MetricPoint]] = {}
    history_spend_points = 0
    spend_units: set[str] = set()
    matched_spend: set[str] = set()
    matched_outcomes: dict[str, set[str]] = {k: set() for k in OUTCOME_KINDS}

    for p in current_points(history):
        if not in_scope(p.project, p.ts):
            continue
        if p.metric in spend_names:
            spend_series.setdefault((p.project, p.metric), []).append(p)
            history_spend_points += 1
            spend_units.add(p.unit or "")
            matched_spend.add(p.metric)
            continue
        for kind in OUTCOME_KINDS:
            if p.metric in outcome_names[kind]:
                b = bucket(p.project)
                b.counts[kind] += p.value
                b.seen[kind] += 1
                matched_outcomes[kind].add(p.metric)
                break

    used_modes: set[str] = set()
    total_resets = 0
    for (proj, met), pts in sorted(spend_series.items()):
        mode = aggregation or config.metric_def(met).aggregation
        used_modes.add(mode)
        b = bucket(proj)
        if mode == "cumulative_gauge":
            delta, resets = aggregate_cumulative_gauge_with_meta(
                [(pt.ts, pt.value, pt.dims.get("period_id") or pt.dims.get("reset_at")) for pt in pts]
            )
            b.spend += delta
            b.spend_points += len(pts)
            b.spend_resets += resets
            total_resets += resets
        else:
            b.spend += aggregate_event_sum([pt.value for pt in pts])
            b.spend_points += len(pts)

    # Also incorporate canonical outcomes.jsonl records if present in data_dir.
    raw_outcome_records = load_outcome_records(config.data_dir, project=project, since=since)
    cycle_time: dict[str, Any] | None = None
    if raw_outcome_records:
        cycle_time = compute_cycle_time_legs(raw_outcome_records)
        verified_recs = filter_verified_outcomes(
            raw_outcome_records,
            include_merged_prs=include_merged_prs,
        )
        for rec in verified_recs:
            b = bucket(rec.project)
            if rec.kind in OUTCOME_KINDS:
                b.counts[rec.kind] += 1.0
                b.seen[rec.kind] += 1
            else:
                b.jsonl_verified_count += 1.0
                b.jsonl_verified_seen += 1
        if not include_merged_prs:
            for rec in raw_outcome_records:
                if rec.verified and not rec.reopened_or_reverted and rec.kind in PROXY_OUTCOME_KINDS:
                    b = bucket(rec.project)
                    b.counts["merged_prs"] += 1.0
                    b.seen["merged_prs"] += 1

    spend_source_legacy = "history" if history_spend_points else "none"
    canonical_spend_source = (
        "gauge_delta"
        if (history_spend_points and "cumulative_gauge" in used_modes)
        else ("measured" if history_spend_points else "none")
    )
    resolved_aggregation = (
        "cumulative_gauge"
        if "cumulative_gauge" in used_modes
        else (aggregation or "event_sum")
    )

    transcript_sessions = 0
    transcript_sessions_with_usage = 0
    undated_usage_turns = 0
    estimated_input_tokens = 0
    estimated_output_tokens = 0
    estimated_compactions = 0
    schema: dict[str, Any] | None = None

    if not history_spend_points and transcripts:
        traces, trace_warnings = load_traces(config, project=project)
        from agent_efficiency_dashboard.analysis.shadow_candidate_inputs import load_sessions
        from agent_efficiency_dashboard.analysis.transcript_schema import diagnose_transcripts

        loaded_sessions = load_sessions(config, project=project)
        schema = diagnose_transcripts(loaded_sessions)
        warnings.extend(w for w in trace_warnings if "no transcripts found" not in w)
        cfg = config.sessions
        for trace in traces:
            transcript_sessions += 1
            has_usage = False
            for ev in trace.events:
                if ev.kind != "usage" or ev.split is None:
                    continue
                if since is not None and ev.ts is None:
                    undated_usage_turns += 1
                    continue
                if since is not None and ev.ts is not None and ev.ts < since:
                    continue
                has_usage = True
                b = bucket(trace.project)
                b.spend += ev.split.weighted(cfg)
                b.spend_points += 1
            if has_usage:
                transcript_sessions_with_usage += 1
        if transcript_sessions_with_usage:
            spend_source_legacy = "transcripts"
            canonical_spend_source = "measured"
            spend_units.add(TRANSCRIPT_SPEND_UNIT)
        elif estimate_tokens and (loaded_sessions or traces):
            static_map = _static_context_bytes_by_project(config, static_context_files)
            est_cfg = TokenEstimateConfig(chars_per_token=chars_per_token)
            if loaded_sessions:
                est_targets = [
                    (
                        traces[i].project if i < len(traces) else (project or "default"),
                        traces[i].session if i < len(traces) else f"session-{i}",
                        recs,
                    )
                    for i, recs in enumerate(loaded_sessions)
                ]
            else:
                est_targets = traces
            estimates = estimate_loaded_sessions(
                est_targets,
                static_context_bytes_by_project=static_map,
                config=est_cfg,
                since=since,
            )
            for est in estimates:
                if est.total_tokens <= 0:
                    continue
                b = bucket(est.project)
                b.spend += float(est.total_tokens)
                b.spend_points += est.turns
                estimated_input_tokens += est.input_tokens
                estimated_output_tokens += est.output_tokens
                estimated_compactions += est.estimated_compactions
            if estimated_input_tokens + estimated_output_tokens > 0:
                spend_source_legacy = "transcripts_estimated"
                canonical_spend_source = "estimated"
                spend_units.add(ESTIMATED_SPEND_UNIT)
                warnings.append(
                    "no usage fields found in transcripts; spend is deterministically estimated "
                    f"(spend_source=estimated, chars_per_token={chars_per_token:g})"
                )
            elif transcript_sessions:
                warnings.append(
                    "no usage fields found in transcripts; token spend is unavailable and costs show N/A"
                )
        elif transcript_sessions:
            warnings.append(
                "no usage fields found in transcripts; token spend is unavailable and costs show N/A"
            )

    if undated_usage_turns:
        warnings.append(
            f"{undated_usage_turns} usage turns have no timestamp and were left out of the --since window"
        )

    if schema is not None and canonical_spend_source != "measured":
        warnings.extend(m for m in schema["messages"] if m not in warnings)
    spend_available = canonical_spend_source != "none"
    if not spend_available:
        warnings.append(
            "no spend recorded: no history points for spend metrics "
            f"({', '.join(sorted(spend_names))}) and no transcript usage; costs show N/A"
        )
    units = sorted(u for u in spend_units if u)
    if len(units) > 1:
        warnings.append(f"spend metrics use different units ({', '.join(units)}); totals mix units")

    total = _Bucket()
    for name in sorted(buckets):
        b = buckets[name]
        total.spend += b.spend
        total.spend_points += b.spend_points
        total.spend_resets += b.spend_resets
        total.jsonl_verified_count += b.jsonl_verified_count
        total.jsonl_verified_seen += b.jsonl_verified_seen
        for kind in OUTCOME_KINDS:
            total.counts[kind] += b.counts[kind]
            total.seen[kind] += b.seen[kind]

    projects = []
    for name in sorted(buckets):
        b = buckets[name]
        projects.append(
            {
                "project": name,
                "spend": _round(b.spend) if spend_available and b.spend_points else None,
                "spend_source": canonical_spend_source if (spend_available and b.spend_points) else "none",
                "per_outcome": _rows(b, spend_available, verified_kinds=verified_kinds),
            }
        )

    spend_payload: dict[str, Any] = {
        "source": spend_source_legacy,
        "spend_source": canonical_spend_source,
        "aggregation": resolved_aggregation,
        "resets": total_resets,
        "total": _round(total.spend) if spend_available else None,
        "unit": units[0] if len(units) == 1 else ("mixed" if units else None),
        "metrics": sorted(matched_spend) if spend_source_legacy == "history" else [],
        "history_points": history_spend_points,
        "transcript_sessions": transcript_sessions,
        "transcript_sessions_with_usage": transcript_sessions_with_usage,
    }
    if canonical_spend_source == "estimated":
        spend_payload["estimated_input_tokens"] = estimated_input_tokens
        spend_payload["estimated_output_tokens"] = estimated_output_tokens
        spend_payload["estimated_compactions"] = estimated_compactions

    out: dict[str, Any] = {
        "project_filter": project,
        "since": iso(since) if since is not None else None,
        "spend": spend_payload,
        "verified_outcome_kinds": list(verified_kinds),
        "include_merged_prs": include_merged_prs,
        "outcome_metrics": {k: sorted(matched_outcomes[k]) for k in OUTCOME_KINDS},
        "outcome_metric_names": {k: sorted(outcome_names[k]) for k in OUTCOME_KINDS},
        "spend_metric_names": sorted(spend_names),
        "totals": {
            "spend": _round(total.spend) if spend_available else None,
            "spend_source": canonical_spend_source,
            "per_outcome": _rows(total, spend_available, verified_kinds=verified_kinds),
        },
        "projects": projects,
        "notes": [
            "cost_per_outcome = spend / outcome count; null means N/A (see status)",
            (
                "verified_outcomes sums completed_cards, merged_prs and passed_remeasures (opt-in)"
                if include_merged_prs
                else "verified_outcomes excludes merged_prs by default (merged_prs is shown as a diagnostic row)"
            ),
            "spend_source distinguishes measured, gauge_delta, and estimated spend",
            "spend and outcomes are joined by project name",
        ],
        "warnings": warnings,
        "schema_diagnostics": schema,
    }
    if cycle_time is not None:
        out["cycle_time"] = cycle_time
    return out
