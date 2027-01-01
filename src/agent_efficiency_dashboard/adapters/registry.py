"""generic adapter registry with optional entry-point plugin discovery."""

from __future__ import annotations

from importlib import metadata
from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")


class AdapterRegistrationError(KeyError):
    """raised when a requested adapter name is not registered."""


class AdapterRegistry(Generic[T]):
    """name-to-factory registry shared across all layer 2 adapter categories."""

    def __init__(
        self,
        *,
        kind: str,
        entry_point_group: str | None = None,
        builtins: dict[str, Callable[..., T]] | None = None,
    ) -> None:
        self.kind = kind
        self.entry_point_group = entry_point_group
        self._factories: dict[str, Callable[..., T]] = dict(builtins or {})
        self.plugin_errors: dict[str, str] = {}
        if entry_point_group:
            self._load_plugins(entry_point_group)

    def _load_plugins(self, group: str) -> None:
        try:
            eps = metadata.entry_points(group=group)
        except Exception:  # pragma: no cover - importlib failure
            return
        for ep in eps:
            if ep.name in self._factories and ep.value.startswith("agent_efficiency_dashboard."):
                continue
            try:
                loaded = ep.load()
            except Exception as exc:  # pragma: no cover - broken plugin
                self.plugin_errors[ep.name] = str(exc)
                continue
            if callable(loaded):
                self._factories[ep.name] = loaded

    def register(self, name: str, factory: Callable[..., T]) -> None:
        key = name.strip()
        if not key:
            raise ValueError("adapter name must be non-empty")
        self._factories[key] = factory

    def get(self, name: str) -> Callable[..., T]:
        if name not in self._factories:
            avail = ", ".join(sorted(self._factories)) or "(none)"
            raise AdapterRegistrationError(
                f"unknown {self.kind} adapter {name!r}; available: {avail}"
            )
        return self._factories[name]

    def create(self, name: str, *args: Any, **kwargs: Any) -> T:
        factory = self.get(name)
        return factory(*args, **kwargs)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._factories
