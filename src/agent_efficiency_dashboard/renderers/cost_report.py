"""cost per verified outcome: compact markdown view."""

from __future__ import annotations

from typing import Any

_LABELS = {
    "completed_cards": "completed cards",
    "merged_prs": "merged PRs",
    "passed_remeasures": "passed remeasures",
    "verified_outcomes": "verified outcomes (combined)",
}
_ORDER = ("completed_cards", "merged_prs", "passed_remeasures", "verified_outcomes")


def _n(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _cell(value: Any) -> str:
    return str(value).replace("|", "/")


def render_cost_markdown(data: dict[str, Any]) -> str:
    spend = data["spend"]
    lines = [
        "# cost per verified outcome",
        "",
        f"- spend source: {spend['source']}",
        f"- total spend: {_n(spend['total'])}" + (f" ({spend['unit']})" if spend["unit"] else ""),
    ]
    if data.get("project_filter"):
        lines.append(f"- project filter: {_cell(data['project_filter'])}")
    if data.get("since"):
        lines.append(f"- since: {data['since']}")
    lines.extend(["", "## totals", "", "| outcome | count | cost per outcome | status |", "|---|---:|---:|---|"])
    for kind in _ORDER:
        row = data["totals"]["per_outcome"][kind]
        lines.append(
            f"| {_LABELS[kind]} | {_n(row['outcomes'])} | {_n(row['cost_per_outcome'])} | {row['status']} |"
        )
    lines.extend(["", "## by project", ""])
    if data["projects"]:
        header = "| project | spend | " + " | ".join(
            f"{_LABELS[k]} | cost/{_LABELS[k]}" for k in _ORDER
        ) + " |"
        lines.append(header)
        lines.append("|---|---:|" + "---:|---:|" * len(_ORDER))
        for p in data["projects"]:
            cells = [f"| {_cell(p['project'])} | {_n(p['spend'])} |"]
            for kind in _ORDER:
                row = p["per_outcome"][kind]
                cells.append(f" {_n(row['outcomes'])} | {_n(row['cost_per_outcome'])} |")
            lines.append("".join(cells))
    else:
        lines.append("- no spend or outcome records in scope")
    lines.extend(["", "## notes", ""])
    for note in data["notes"]:
        lines.append(f"- {note}")
    if data["warnings"]:
        lines.extend(["", "## warnings", ""])
        for w in data["warnings"]:
            lines.append(f"- {w}")
    return "\n".join(lines) + "\n"
