"""cost per verified outcome (#1657).

Joins token and usage spend against verified outcomes (completed cards, merged
pull requests, passed remeasures) and reports spend per outcome instead of a raw
token count.

Spend sources, in priority order:
- history: points in history.jsonl whose metric is a spend metric (defaults:
  tokens, input_tokens, output_tokens, total_tokens, token_spend, usage_spend,
  weighted_cost, cost). Values are summed as recorded.
- transcripts: when history has no spend points, the weighted input-token cost
  of transcript usage turns, using the same cache-class weights as
  `aed sessions` ([sessions] weights; relative input-token cost units, not
  currency).
- none: no spend recorded anywhere; every cost is null (shown as N/A).

Outcome sources are history points whose metric names a verified outcome
(defaults: completed_cards / cards_completed / cards_done / closed_cards,
merged_prs, passed_remeasures / remeasures_passed / remeasure_passed /
remeasure_pass). Each point value is a count.

Join: spend and outcomes are grouped by the point's project, and totals cover
every project in scope. cost = spend / outcome count. A cost is null when spend
is missing, when the outcome kind was never recorded, or when the outcome count
is zero; the status field says which. The combined row sums the three outcome
kinds, so one piece of work recorded both as a card and as a PR counts twice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from agent_efficiency_dashboard.analysis.session_diagnostics import load_traces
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


def _round(value: float) -> float:
    return round(value, 4)


@dataclass
class _Bucket:
    spend: float = 0.0
    spend_points: int = 0
    counts: dict[str, float] = field(default_factory=lambda: {k: 0.0 for k in OUTCOME_KINDS})
    seen: dict[str, int] = field(default_factory=lambda: {k: 0 for k in OUTCOME_KINDS})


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


def _outcome_count(bucket: _Bucket, kind: str) -> float | None:
    if kind == COMBINED:
        if not any(bucket.seen[k] for k in OUTCOME_KINDS):
            return None
        return sum(bucket.counts[k] for k in OUTCOME_KINDS)
    if not bucket.seen[kind]:
        return None
    return bucket.counts[kind]


def _spend_of(bucket: _Bucket, spend_available: bool) -> float | None:
    """spend of one bucket; a bucket with no spend records of its own is missing, not zero."""
    if not spend_available or not bucket.spend_points:
        return None
    return bucket.spend


def _rows(bucket: _Bucket, spend_available: bool) -> dict[str, dict[str, Any]]:
    spend = _spend_of(bucket, spend_available)
    out: dict[str, dict[str, Any]] = {}
    for kind in OUTCOME_KINDS + (COMBINED,):
        count = _outcome_count(bucket, kind)
        cost, status = _ratio(spend, count)
        out[kind] = {
            "outcomes": None if count is None else _round(count),
            "cost_per_outcome": cost,
            "status": status,
        }
    return out


def _names(values: tuple[str, ...] | list[str] | None, default: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    chosen = tuple(v.strip() for v in (values or ()) if v and v.strip())
    return chosen or tuple(default)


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
) -> dict[str, Any]:
    """build the cost-per-verified-outcome report as a deterministic dict."""
    spend_names = set(_names(spend_metrics, DEFAULT_SPEND_METRICS))
    outcome_names = {
        "completed_cards": set(_names(card_metrics, DEFAULT_OUTCOME_METRICS["completed_cards"])),
        "merged_prs": set(_names(pr_metrics, DEFAULT_OUTCOME_METRICS["merged_prs"])),
        "passed_remeasures": set(
            _names(remeasure_metrics, DEFAULT_OUTCOME_METRICS["passed_remeasures"])
        ),
    }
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

    history_spend_points = 0
    spend_units: set[str] = set()
    matched_spend: set[str] = set()
    matched_outcomes: dict[str, set[str]] = {k: set() for k in OUTCOME_KINDS}
    for p in current_points(history):
        if not in_scope(p.project, p.ts):
            continue
        if p.metric in spend_names:
            b = bucket(p.project)
            b.spend += p.value
            b.spend_points += 1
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

    spend_source = "history" if history_spend_points else "none"
    transcript_sessions = 0
    transcript_sessions_with_usage = 0
    undated_usage_turns = 0
    schema: dict[str, Any] | None = None
    if not history_spend_points and transcripts:
        traces, trace_warnings = load_traces(config, project=project)
        from agent_efficiency_dashboard.analysis.shadow_candidate_inputs import load_sessions
        from agent_efficiency_dashboard.analysis.transcript_schema import diagnose_transcripts

        schema = diagnose_transcripts(load_sessions(config, project=project))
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
            spend_source = "transcripts"
            spend_units.add(TRANSCRIPT_SPEND_UNIT)
        elif transcript_sessions:
            warnings.append(
                "no usage fields found in transcripts; token spend is unavailable and costs show N/A"
            )
    if undated_usage_turns:
        warnings.append(
            f"{undated_usage_turns} usage turns have no timestamp and were left out of the --since window"
        )

    if schema is not None and spend_source != "transcripts":
        warnings.extend(m for m in schema["messages"] if m not in warnings)
    spend_available = spend_source != "none"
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
                "per_outcome": _rows(b, spend_available),
            }
        )

    return {
        "project_filter": project,
        "since": iso(since) if since is not None else None,
        "spend": {
            "source": spend_source,
            "total": _round(total.spend) if spend_available else None,
            "unit": units[0] if len(units) == 1 else ("mixed" if units else None),
            "metrics": sorted(matched_spend) if spend_source == "history" else [],
            "history_points": history_spend_points,
            "transcript_sessions": transcript_sessions,
            "transcript_sessions_with_usage": transcript_sessions_with_usage,
        },
        "outcome_metrics": {k: sorted(matched_outcomes[k]) for k in OUTCOME_KINDS},
        "outcome_metric_names": {k: sorted(outcome_names[k]) for k in OUTCOME_KINDS},
        "spend_metric_names": sorted(spend_names),
        "totals": {
            "spend": _round(total.spend) if spend_available else None,
            "per_outcome": _rows(total, spend_available),
        },
        "projects": projects,
        "notes": [
            "cost_per_outcome = spend / outcome count; null means N/A (see status)",
            "verified_outcomes sums completed_cards, merged_prs and passed_remeasures; "
            "work recorded under more than one kind is counted once per kind",
            "spend and outcomes are joined by project name",
            "a project with outcomes but no spend records of its own shows spend and costs as N/A; "
            "totals divide all recorded spend by all recorded outcomes",
        ],
        "warnings": warnings,
        "schema_diagnostics": schema,
    }
