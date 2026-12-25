"""ViewRenderer strategy interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ViewRenderer(ABC):
    name = ""

    @abstractmethod
    def render(self, view: str, data: Any, meta: dict[str, Any] | None = None) -> str: ...
