"""GitHub implementation of the generic ForgeAdapter interface (#1715).

ingests pull requests, releases/tags, closed issues, and CI runs into canonical
OutcomeRecord and CiRunRecord batches with cursor watermarks. transport is
injectable (defaulting to the local gh CLI or GitHub REST API via urllib) so
unit tests and offline replays need no network access.
"""

from __future__ import annotations

import json
import os
import subprocess
import http.client
from datetime import datetime
from typing import Any, Callable
from urllib.parse import urlencode

from agent_efficiency_dashboard.adapters.forge import BaseForgeAdapter, ForgeBatch
from agent_efficiency_dashboard.clock import iso, parse_time
from agent_efficiency_dashboard.schemas.records import CiRunRecord, OutcomeRecord

ApiFetcher = Callable[[str, dict[str, Any] | None], Any]


def _default_github_fetcher(endpoint: str, params: dict[str, Any] | None = None) -> Any:
    """fetch a GitHub REST API endpoint using GITHUB_TOKEN/GH_TOKEN or gh api."""
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    query = f"?{urlencode(params)}" if params else ""
    path = endpoint.lstrip("/")
    if token:
        conn = http.client.HTTPSConnection("api.github.com", timeout=30)
        try:
            conn.request(
                "GET",
                f"/{path}{query}",
                headers={
                    "accept": "application/vnd.github+json",
                    "authorization": f"token {token}",
                    "user-agent": "agent-efficiency-dashboard",
                },
            )
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
            if resp.status >= 400:
                raise RuntimeError(f"github api {path} failed ({resp.status}): {body[:200]}")
            return json.loads(body or "[]")
        finally:
            conn.close()

    cmd = ["gh", "api", f"{path}{query}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"gh api {path} failed ({proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout or "[]")


def _opt_dt(raw: Any) -> datetime | None:
    if not raw or not str(raw).strip():
        return None
    return parse_time(str(raw))


def _after_watermark(ts: datetime, since: datetime | None, watermark: datetime | None) -> bool:
    if since is not None and ts < since:
        return False
    if watermark is not None and ts <= watermark:
        return False
    return True


def _next_cursor(cursor: dict[str, Any] | None, key: str, timestamps: list[datetime]) -> dict[str, Any]:
    out = dict(cursor or {})
    if timestamps:
        out[key] = iso(max(timestamps))
    return out

import re
from pathlib import Path
from typing import Sequence

from agent_efficiency_dashboard.adapters.classifier import (
    ClassificationItem,
    ClassifierAdapter,
    classify_with_fallback,
)

CI_FAILURE_CLASSES = (
    "none",
    "code_failure",
    "infra_flake",
    "rate_limit",
    "cancelled",
    "unknown",
)
VALID_NON_NONE_FAILURE_CLASSES = (
    "code_failure",
    "infra_flake",
    "rate_limit",
    "cancelled",
)

_RATE_LIMIT_RE = re.compile(
    r"rate[-\s_]*limit|too many requests|\bhttp\s*429\b|\b429\b|secondary rate limit|api limit exceeded",
    re.IGNORECASE,
)
_INFRA_FLAKE_RE = re.compile(
    r"runner\s+(lost|shutdown|disconnected|acquisition)|failed to acquire runner|"
    r"connection reset|broken pipe|tls handshake timeout|network unreachable|"
    r"\b502\s+bad gateway\b|\b503\s+service unavailable\b|\b504\s+gateway timeout\b|"
    r"timed?\s*out waiting for runner|infrastructure error|ephemeral runner",
    re.IGNORECASE,
)
_CODE_FAILURE_RE = re.compile(
    r"assertionerror|traceback \(most recent call last\)|pytest|failed\s+test|"
    r"syntaxerror|typeerror|importerror|nameerror|compile\s+error|build\s+failed|"
    r"\bruff\b|\bmypy\b|\bflake8\b|\beslint\b|npm\s+err|cargo\s+test|go\s+test|"
    r"process completed with exit code [1-9]\d*",
    re.IGNORECASE,
)


def classify_ci_failure_deterministic(conclusion: str, log_text: str = "") -> str:
    """deterministic first-pass CI failure classifier (fast, exact matches first)."""
    conc = str(conclusion or "").strip().lower()
    if conc in ("success", "skipped", "neutral"):
        return "none"
    if conc == "cancelled":
        return "cancelled"
    text = str(log_text or "")
    if _RATE_LIMIT_RE.search(text):
        return "rate_limit"
    if conc == "timed_out" or _INFRA_FLAKE_RE.search(text):
        return "infra_flake"
    if _CODE_FAILURE_RE.search(text):
        return "code_failure"
    return "unknown"


def _matches_reused_or_skipped(
    run: dict[str, Any],
    conclusion: str,
    reused_conclusions: Sequence[str],
    reused_patterns: Sequence[str],
) -> bool:
    if conclusion in {c.lower() for c in reused_conclusions}:
        return True
    if not reused_patterns:
        return False
    haystacks = [
        str(run.get("name") or ""),
        str(run.get("display_title") or ""),
        str(run.get("conclusion_detail") or ""),
    ]
    jobs = run.get("jobs")
    if isinstance(jobs, list):
        for job in jobs:
            if isinstance(job, dict):
                haystacks.append(str(job.get("name") or ""))
                haystacks.append(str(job.get("conclusion") or ""))
                steps = job.get("steps")
                if isinstance(steps, list):
                    for step in steps:
                        if isinstance(step, dict):
                            haystacks.append(str(step.get("name") or ""))
    joined = "\n".join(haystacks)
    for pat in reused_patterns:
        if not pat:
            continue
        if re.search(pat, joined, re.IGNORECASE):
            return True
    return False


def apply_ci_reuse(
    record: CiRunRecord,
    reused_conclusions: Sequence[str],
    reused_patterns: Sequence[str],
) -> bool:
    """check a canonical CI record against configured reuse rules."""
    return _matches_reused_or_skipped(
        {"name": record.workflow, "conclusion_detail": record.dims.get("conclusion_detail", "")},
        record.conclusion.strip().lower(),
        reused_conclusions,
        reused_patterns,
    )


def _extract_failure_excerpt(run: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("failure_excerpt", "log_excerpt", "error_message", "conclusion_detail", "display_title"):
        val = run.get(key)
        if val:
            parts.append(str(val))
    jobs = run.get("jobs")
    if isinstance(jobs, list):
        for job in jobs:
            if isinstance(job, dict) and str(job.get("conclusion") or "").lower() in ("failure", "timed_out", "cancelled"):
                parts.append(str(job.get("name") or ""))
                if job.get("error"):
                    parts.append(str(job.get("error")))
    return "\n".join(p for p in parts if p)


def classify_ci_run(
    record: CiRunRecord,
    *,
    log_text: str = "",
    classifier: ClassifierAdapter | None = None,
    classifier_mode: str = "shadow",
    candidate_log_path: str | Path | None = None,
) -> CiRunRecord:
    """classify a CiRunRecord using deterministic rules first, then optional 3-way classifier.

    - deterministic rules always run first.
    - unresolved ('unknown') runs optionally route through the 3-way ClassifierAdapter.
    - in 'active' mode, 'accept' with a valid failure class adopts that label; 'grey'
      flags dims['needs_triage'] = 'true'.
    - in 'shadow' mode (default), failure_class stays deterministic while verdict/label/confidence
      are recorded and candidates are logged (fail-open, non-blocking).
    - when classifier is None or classifier_mode == 'off', unresolved runs stay 'unknown'.
    """
    base_class = record.failure_class.strip().lower()
    if not base_class or base_class == "unknown":
        base_class = classify_ci_failure_deterministic(record.conclusion, log_text)

    dims = dict(record.dims)
    final_class = base_class

    if (
        base_class == "unknown"
        and classifier is not None
        and classifier_mode in ("shadow", "active")
    ):
        item = ClassificationItem(
            item_id=record.id,
            domain="ci_failure_class",
            text=log_text or f"{record.workflow} {record.branch} {record.conclusion}",
            features={
                "workflow": record.workflow,
                "branch": record.branch,
                "conclusion": record.conclusion,
                "duration_s": record.duration_s,
                "queue_wait_s": record.queue_wait_s,
            },
            status_quo_label="unknown",
        )
        res = classify_with_fallback(
            classifier,
            [item],
            candidate_log_path=candidate_log_path,
        )[0]
        dims["classifier_verdict"] = res.verdict
        dims["classifier_label"] = res.label
        dims["classifier_confidence"] = f"{res.confidence:.4f}"
        if res.verdict == "grey":
            dims["needs_triage"] = "true"
        elif (
            classifier_mode == "active"
            and res.verdict == "accept"
            and res.label in VALID_NON_NONE_FAILURE_CLASSES
        ):
            final_class = res.label

    if final_class == record.failure_class and dims == record.dims:
        return record
    return CiRunRecord(
        id=record.id,
        ts=record.ts,
        project=record.project,
        workflow=record.workflow,
        branch=record.branch,
        conclusion=record.conclusion,
        duration_s=record.duration_s,
        queue_wait_s=record.queue_wait_s,
        reused_or_skipped=record.reused_or_skipped,
        failure_class=final_class,
        dims=dims,
    )

class GitHubForgeAdapter(BaseForgeAdapter):
    """generic GitHub forge adapter implementing ForgeAdapter."""

    name = "github"

    def __init__(
        self,
        repo: str = "",
        *,
        fetcher: ApiFetcher | None = None,
        per_page: int = 100,
        reused_patterns: Sequence[str] = (),
        reused_conclusions: Sequence[str] = ("skipped", "neutral"),
        classifier: ClassifierAdapter | None = None,
        classifier_mode: str = "shadow",
        candidate_log_path: str | Path | None = None,
    ) -> None:
        self.repo = repo.strip()
        self._fetcher: ApiFetcher = fetcher or _default_github_fetcher
        self.per_page = max(1, min(100, int(per_page)))
        self.reused_patterns = tuple(str(p) for p in reused_patterns if str(p).strip())
        self.reused_conclusions = tuple(str(c).lower() for c in reused_conclusions if str(c).strip())
        self.classifier = classifier
        self.classifier_mode = classifier_mode
        self.candidate_log_path = candidate_log_path

    def _resolve_repo(self, project: str) -> str:
        repo = self.repo or project
        if "/" not in repo:
            raise ValueError(f"GitHubForgeAdapter requires 'owner/repo', got {repo!r}")
        return repo

    def fetch_pull_requests(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]:
        repo = self._resolve_repo(project)
        wm = _opt_dt((cursor or {}).get("pr_watermark"))
        payload = self._fetcher(
            f"repos/{repo}/pulls",
            {"state": "closed", "sort": "updated", "direction": "desc", "per_page": self.per_page},
        )
        items = payload if isinstance(payload, list) else []
        records: list[OutcomeRecord] = []
        seen_ts: list[datetime] = []
        for pr in items:
            merged_at = _opt_dt(pr.get("merged_at"))
            if merged_at is None:
                continue
            if not _after_watermark(merged_at, since, wm):
                continue
            created_at = _opt_dt(pr.get("created_at"))
            started_at = _opt_dt(pr.get("started_at")) or created_at
            num = pr.get("number")
            ci_active = pr.get("ci_active_s")
            records.append(
                OutcomeRecord(
                    id=f"gh:pr:{repo}#{num}",
                    ts=merged_at,
                    project=project,
                    kind="merged_prs",
                    verified=True,
                    reopened_or_reverted=bool(pr.get("reverted", False)),
                    started_at=started_at,
                    pr_opened_at=created_at,
                    ci_active_s=float(ci_active) if ci_active is not None else None,
                    merged_at=merged_at,
                    ref=str(pr.get("html_url") or f"{repo}#{num}"),
                    dims={"repo": repo, "number": str(num)},
                )
            )
            seen_ts.append(merged_at)
        return ForgeBatch(records=records, cursor=_next_cursor(cursor, "pr_watermark", seen_ts))

    def fetch_releases(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]:
        repo = self._resolve_repo(project)
        wm = _opt_dt((cursor or {}).get("release_watermark"))
        payload = self._fetcher(f"repos/{repo}/releases", {"per_page": self.per_page})
        items = payload if isinstance(payload, list) else []
        records: list[OutcomeRecord] = []
        seen_ts: list[datetime] = []
        for rel in items:
            if rel.get("draft"):
                continue
            pub_ts = _opt_dt(rel.get("published_at") or rel.get("created_at"))
            if pub_ts is None or not _after_watermark(pub_ts, since, wm):
                continue
            tag = str(rel.get("tag_name") or rel.get("id"))
            records.append(
                OutcomeRecord(
                    id=f"gh:release:{repo}:{tag}",
                    ts=pub_ts,
                    project=project,
                    kind="shipped_release",
                    verified=not bool(rel.get("prerelease", False)),
                    reopened_or_reverted=False,
                    started_at=_opt_dt(rel.get("created_at")),
                    released_at=pub_ts,
                    verified_at=pub_ts,
                    ref=tag,
                    dims={"repo": repo, "tag": tag},
                )
            )
            seen_ts.append(pub_ts)
        return ForgeBatch(records=records, cursor=_next_cursor(cursor, "release_watermark", seen_ts))

    def fetch_issues(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]:
        repo = self._resolve_repo(project)
        wm = _opt_dt((cursor or {}).get("issue_watermark"))
        params: dict[str, Any] = {"state": "closed", "per_page": self.per_page}
        if since is not None:
            params["since"] = iso(since)
        payload = self._fetcher(f"repos/{repo}/issues", params)
        items = payload if isinstance(payload, list) else []
        records: list[OutcomeRecord] = []
        seen_ts: list[datetime] = []
        for issue in items:
            if "pull_request" in issue:
                continue
            closed_at = _opt_dt(issue.get("closed_at"))
            if closed_at is None or not _after_watermark(closed_at, since, wm):
                continue
            num = issue.get("number")
            state_reason = str(issue.get("state_reason") or "completed").lower()
            verified = state_reason != "not_planned"
            records.append(
                OutcomeRecord(
                    id=f"gh:issue:{repo}#{num}",
                    ts=closed_at,
                    project=project,
                    kind="resolved_issue",
                    verified=verified,
                    reopened_or_reverted=False,
                    started_at=_opt_dt(issue.get("created_at")),
                    verified_at=closed_at if verified else None,
                    ref=str(issue.get("html_url") or f"{repo}#{num}"),
                    dims={"repo": repo, "number": str(num), "state_reason": state_reason},
                )
            )
            seen_ts.append(closed_at)
        return ForgeBatch(records=records, cursor=_next_cursor(cursor, "issue_watermark", seen_ts))

    def fetch_ci_runs(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[CiRunRecord]:
        repo = self._resolve_repo(project)
        wm = _opt_dt((cursor or {}).get("ci_watermark"))
        payload = self._fetcher(f"repos/{repo}/actions/runs", {"per_page": self.per_page})
        items = payload.get("workflow_runs", []) if isinstance(payload, dict) else (
            payload if isinstance(payload, list) else []
        )
        records: list[CiRunRecord] = []
        seen_ts: list[datetime] = []
        for run in items:
            updated_at = _opt_dt(run.get("updated_at") or run.get("created_at"))
            if updated_at is None or not _after_watermark(updated_at, since, wm):
                continue
            created_at = _opt_dt(run.get("created_at"))
            started_at = _opt_dt(run.get("run_started_at")) or created_at
            duration_s = max(0.0, (updated_at - started_at).total_seconds()) if started_at else 0.0
            queue_wait_s = (
                max(0.0, (started_at - created_at).total_seconds())
                if (started_at and created_at)
                else 0.0
            )
            conclusion = str(run.get("conclusion") or run.get("status") or "unknown").lower()
            reused = _matches_reused_or_skipped(
                run, conclusion, self.reused_conclusions, self.reused_patterns
            )
            excerpt = _extract_failure_excerpt(run)
            base_rec = CiRunRecord(
                id=f"gh:run:{repo}:{run.get('id')}",
                ts=updated_at,
                project=project,
                workflow=str(run.get("name") or "ci"),
                branch=str(run.get("head_branch") or "unknown"),
                conclusion=conclusion,
                duration_s=round(duration_s, 3),
                queue_wait_s=round(queue_wait_s, 3),
                reused_or_skipped=reused,
                failure_class="unknown",
                dims={"repo": repo},
            )
            classified = classify_ci_run(
                base_rec,
                log_text=excerpt,
                classifier=self.classifier,
                classifier_mode=self.classifier_mode,
                candidate_log_path=self.candidate_log_path,
            )
            records.append(classified)
            seen_ts.append(updated_at)
        return ForgeBatch(records=records, cursor=_next_cursor(cursor, "ci_watermark", seen_ts))
