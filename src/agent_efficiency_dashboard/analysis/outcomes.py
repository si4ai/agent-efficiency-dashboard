"""verified outcome filtering and 3-leg pipeline cycle-time breakdown (#1715).

computes:
- verified outcome filtering (verified == True, reopened_or_reverted == False,
  excluding merged_prs proxy outcomes by default unless explicitly opted in)
- 3-leg cycle time breakdown from OutcomeRecord stage timestamps:
  1. active_build: started_at -> pr_opened_at
  2. ci_active: ci_active_s
  3. handoff_review_wait: pr_opened_at -> (merged_at | released_at | verified_at) - ci_active_s
  missing legs are explicitly reported as "unmeasured" rather than guessed.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from agent_efficiency_dashboard.schemas.records import OutcomeRecord, load_jsonl_records

PROXY_OUTCOME_KINDS = frozenset({"merged_prs", "merged_pr", "pr_merged"})


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _leg_stats(samples: Sequence[float]) -> dict[str, Any]:
    if not samples:
        return {
            "status": "unmeasured",
            "count": 0,
            "median_s": None,
            "p95_s": None,
        }
    ordered = sorted(float(x) for x in samples)
    return {
        "status": "measured",
        "count": len(ordered),
        "median_s": round(_percentile(ordered, 50.0), 3),
        "p95_s": round(_percentile(ordered, 95.0), 3),
    }


def filter_verified_outcomes(
    records: Sequence[OutcomeRecord],
    *,
    allowed_kinds: Sequence[str] | None = None,
    include_merged_prs: bool = False,
    project: str | None = None,
    since: datetime | None = None,
) -> list[OutcomeRecord]:
    """return only verified, non-reverted outcomes in scope.

    by default excludes proxy kinds (merged_prs) unless include_merged_prs=True
    or explicitly named in allowed_kinds.
    """
    allowed = set(allowed_kinds) if allowed_kinds is not None else None
    out: list[OutcomeRecord] = []
    for rec in records:
        if project and rec.project != project:
            continue
        if since is not None and rec.ts < since:
            continue
        if not rec.verified or rec.reopened_or_reverted:
            continue
        if allowed is not None:
            if rec.kind not in allowed:
                continue
        elif not include_merged_prs and rec.kind in PROXY_OUTCOME_KINDS:
            continue
        out.append(rec)
    return out


def compute_cycle_time_legs(
    records: Sequence[OutcomeRecord],
    *,
    include_unverified: bool = False,
) -> dict[str, Any]:
    """compute 3-leg pipeline cycle-time breakdown with explicit unmeasured reporting.

    legs:
    - active_build: started_at -> pr_opened_at
    - ci_active: ci_active_s
    - handoff_review_wait: pr_opened_at -> (merged_at or released_at or verified_at) minus ci_active_s
    """
    total = len(records)
    reverted = sum(1 for r in records if r.reopened_or_reverted)
    unverified = sum(1 for r in records if not r.verified)
    scoped = list(records) if include_unverified else [
        r for r in records if r.verified and not r.reopened_or_reverted
    ]

    active_build: list[float] = []
    ci_active: list[float] = []
    handoff_wait: list[float] = []

    for rec in scoped:
        if rec.started_at is not None and rec.pr_opened_at is not None:
            delta = (rec.pr_opened_at - rec.started_at).total_seconds()
            active_build.append(max(0.0, delta))
        if rec.ci_active_s is not None:
            ci_active.append(max(0.0, float(rec.ci_active_s)))
        end_ts = rec.merged_at or rec.released_at or rec.verified_at
        if rec.pr_opened_at is not None and end_ts is not None:
            span = (end_ts - rec.pr_opened_at).total_seconds()
            ci_sub = float(rec.ci_active_s) if rec.ci_active_s is not None else 0.0
            handoff_wait.append(max(0.0, span - ci_sub))

    return {
        "total_records": total,
        "scoped_records": len(scoped),
        "reverted_excluded": reverted,
        "unverified_excluded": unverified,
        "legs": {
            "active_build": _leg_stats(active_build),
            "ci_active": _leg_stats(ci_active),
            "handoff_review_wait": _leg_stats(handoff_wait),
        },
    }


def load_outcome_records(
    data_dir: Path,
    *,
    filename: str = "outcomes.jsonl",
    project: str | None = None,
    since: datetime | None = None,
) -> list[OutcomeRecord]:
    """load OutcomeRecord entries from data_dir/outcomes.jsonl if present."""
    path = Path(data_dir) / filename
    if not path.exists():
        return []
    raw = load_jsonl_records(path, "outcome")
    out: list[OutcomeRecord] = []
    for rec in raw:
        if not isinstance(rec, OutcomeRecord):
            continue
        if project and rec.project != project:
            continue
        if since is not None and rec.ts < since:
            continue
        out.append(rec)
    return out
