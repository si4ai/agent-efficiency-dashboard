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


class GitHubForgeAdapter(BaseForgeAdapter):
    """generic GitHub forge adapter implementing ForgeAdapter."""

    name = "github"

    def __init__(
        self,
        repo: str = "",
        *,
        fetcher: ApiFetcher | None = None,
        per_page: int = 100,
    ) -> None:
        self.repo = repo.strip()
        self._fetcher: ApiFetcher = fetcher or _default_github_fetcher
        self.per_page = max(1, min(100, int(per_page)))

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
            records.append(
                CiRunRecord(
                    id=f"gh:run:{repo}:{run.get('id')}",
                    ts=updated_at,
                    project=project,
                    workflow=str(run.get("name") or "ci"),
                    branch=str(run.get("head_branch") or "unknown"),
                    conclusion=conclusion,
                    duration_s=round(duration_s, 3),
                    queue_wait_s=round(queue_wait_s, 3),
                    reused_or_skipped=conclusion == "skipped",
                    failure_class="none" if conclusion == "success" else (
                        "cancelled" if conclusion == "cancelled" else "unknown"
                    ),
                    dims={"repo": repo},
                )
            )
            seen_ts.append(updated_at)
        return ForgeBatch(records=records, cursor=_next_cursor(cursor, "ci_watermark", seen_ts))
