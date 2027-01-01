"""forgeAdapter interface: pull requests, releases/tags, issues, and CI runs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

from agent_efficiency_dashboard.adapters.registry import AdapterRegistry
from agent_efficiency_dashboard.schemas.records import CiRunRecord, OutcomeRecord

FORGE_ENTRY_POINT_GROUP = "agent_efficiency_dashboard.forge_adapters"

T = TypeVar("T")


@dataclass(frozen=True)
class ForgeBatch(Generic[T]):
    """normalized batch returned by a ForgeAdapter fetch call."""

    records: list[T] = field(default_factory=list)
    cursor: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@runtime_checkable
class ForgeAdapter(Protocol):
    """protocol for pluggable code-forge adapters (pull requests, releases, issues, and CI runs)."""

    name: str

    def fetch_pull_requests(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]: ...

    def fetch_releases(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]: ...

    def fetch_issues(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]: ...

    def fetch_ci_runs(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[CiRunRecord]: ...


class BaseForgeAdapter(ABC):
    """abstract base class for concrete ForgeAdapter implementations."""

    name: str = "forge"

    @abstractmethod
    def fetch_pull_requests(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]: ...

    @abstractmethod
    def fetch_releases(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]: ...

    @abstractmethod
    def fetch_issues(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]: ...

    @abstractmethod
    def fetch_ci_runs(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[CiRunRecord]: ...


class NoOpForgeAdapter(BaseForgeAdapter):
    """deterministic no-op fallback when no forge adapter is configured."""

    name = "noop"

    def fetch_pull_requests(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]:
        return ForgeBatch(records=[], cursor=dict(cursor or {}))

    def fetch_releases(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]:
        return ForgeBatch(records=[], cursor=dict(cursor or {}))

    def fetch_issues(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[OutcomeRecord]:
        return ForgeBatch(records=[], cursor=dict(cursor or {}))

    def fetch_ci_runs(
        self,
        project: str,
        *,
        since: datetime | None = None,
        cursor: dict[str, Any] | None = None,
    ) -> ForgeBatch[CiRunRecord]:
        return ForgeBatch(records=[], cursor=dict(cursor or {}))


def build_forge_registry() -> AdapterRegistry[ForgeAdapter]:
    from agent_efficiency_dashboard.adapters.github_forge import GitHubForgeAdapter

    return AdapterRegistry(
        kind="forge",
        entry_point_group=FORGE_ENTRY_POINT_GROUP,
        builtins={"noop": NoOpForgeAdapter, "github": GitHubForgeAdapter},
    )
