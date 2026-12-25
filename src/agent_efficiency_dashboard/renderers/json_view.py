"""JsonViewRenderer: --json output for programmatic slicing."""

from __future__ import annotations

import json
from typing import Any

from agent_efficiency_dashboard.renderers.base import ViewRenderer


class JsonViewRenderer(ViewRenderer):
    name = "json"

    def render(self, view: str, data: Any, meta: dict[str, Any] | None = None) -> str:
        if view == "drags":
            payload: Any = {"view": "drags", **(meta or {}), "drags": data}
        elif isinstance(data, dict):
            payload = {"view": view, **data}
        else:
            payload = {"view": view, "data": data}
        return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
