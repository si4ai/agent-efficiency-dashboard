"""MermaidReportRenderer: dynamic GitHub-flavored Markdown with Mermaid charts."""

from __future__ import annotations

from typing import Any

from agent_efficiency_dashboard.renderers.base import ViewRenderer

WASTE_METRICS = (
    "failed_results",
    "tracebacks",
    "repeat_calls",
    "poll_calls",
    "wakes_nothing_to_do",
    "truncated_results",
    "command_failed",
    "command_over_threshold",
)


def _clean_label(text: str, max_len: int = 22) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in " _-." else " " for ch in str(text))
    cleaned = " ".join(cleaned.split())
    return cleaned[:max_len] if len(cleaned) > max_len else cleaned


def _fmt(val: Any, unit: str = "") -> str:
    if val is None:
        return "-"
    text = f"{val:g}" if isinstance(val, float) else str(val)
    return f"{text} {unit}".strip() if unit else text


class MermaidReportRenderer(ViewRenderer):
    name = "mermaid"

    def render(self, view: str, data: Any, meta: dict[str, Any] | None = None) -> str:
        if view == "priors-review":
            return self._render_priors_report(data)
        return self._render_full_report(data)

    def _render_full_report(self, data: dict[str, Any]) -> str:
        summary = data.get("summary", data)
        entities = data.get("entities")
        priors = data.get("priors_review")
        diffs = data.get("diffs", [])
        tot = summary.get("totals", {})
        lines: list[str] = [
            "# agent efficiency report",
            "",
            f"- generated: {summary.get('generated_at', '-')}",
            f"- last refresh: {summary.get('last_refresh') or 'never'}",
            f"- measurements: {tot.get('points', 0)} points across {tot.get('projects', 0)} projects and {tot.get('metrics', 0)} metrics",
            f"- markers: {tot.get('markers', 0)}",
            "",
        ]

        waste_totals: dict[str, float] = {}
        for row in summary.get("metrics", []):
            met = row["metric"]
            if met in WASTE_METRICS and (row.get("sum") or 0) > 0:
                waste_totals[met] = waste_totals.get(met, 0.0) + float(row["sum"])
        if waste_totals:
            lines.extend([
                "## waste breakdown",
                "",
                "```mermaid",
                "pie showData",
                '    title "measured waste events"',
            ])
            for met, val in sorted(waste_totals.items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f'    "{_clean_label(met)}" : {round(val, 2):g}')
            lines.extend(["```", ""])

        drags = summary.get("drags", [])[:8]
        if drags:
            labels = [f'"{_clean_label(d["project"] + " " + d["metric"], 18)}"' for d in drags]
            vals = [f"{float(d['total']):.0f}" if abs(float(d['total'])) >= 10 else f"{float(d['total']):.2f}".rstrip("0").rstrip(".") for d in drags]
            ymax = max(1.0, max(float(d["total"]) for d in drags) * 1.15)
            lines.extend([
                "## top efficiency drags",
                "",
                "```mermaid",
                "xychart-beta",
                '    title "top drags by total impact"',
                f"    x-axis [{', '.join(labels)}]",
                f'    y-axis "total" 0 --> {ymax:.0f}',
                f"    bar [{', '.join(vals)}]",
                "```",
                "",
                "| project | metric | n | total | mean | p95 |",
                "|---|---|---:|---:|---:|---:|",
            ])
            for d in drags:
                u = d.get("unit", "")
                lines.append(
                    f"| {d['project']} | {d['metric']} | {d['n']} | {_fmt(d['total'], u)} "
                    f"| {_fmt(d['mean'], u)} | {_fmt(d['p95'], u)} |"
                )
            lines.append("")

        if entities:
            overall = entities.get("overall", [])
            if overall:
                lines.extend([
                    "## overall efficiency", "",
                    "| measure | stat | value | n | status |",
                    "|---|---|---:|---:|---|",
                ])
                for row in overall:
                    val = _fmt(row["value"], row.get("unit", "")) if row["status"] == "measured" else row["status"]
                    lines.append(f"| {row['label']} | {row['stat']} | {val} | {row['n']} | {row['status']} |")
                lines.append("")
            ent_list = entities.get("entities", [])
            if ent_list:
                lines.extend([
                    "## entity outcomes", "",
                    "| entity | kind | outcome | value | status |",
                    "|---|---|---|---:|---|",
                ])
                for ent in ent_list:
                    for o in ent.get("outcomes", []):
                        val = _fmt(o["value"], o.get("unit", "")) if o["status"] == "measured" else o["status"]
                        lines.append(f"| {ent['label']} | {ent['kind']} | {o['label']} | {val} | {o['status']} |")
                lines.append("")

        if priors:
            lines.extend(self._priors_sections(priors))

        if diffs:
            lines.extend([
                "## before/after fix validation", "",
                "| marker | project | metric | before | after | delta | verdict |",
                "|---|---|---|---:|---:|---:|---|",
            ])
            for diff in diffs:
                mlabel = diff["marker"]["label"] if diff.get("marker") else diff["split_ts"]
                for row in diff.get("rows", []):
                    dp = f"{row['delta_pct']:+.1f}%" if row["delta_pct"] is not None else "-"
                    u = row.get("unit", "")
                    lines.append(
                        f"| {mlabel} | {row['project']} | {row['metric']} | {_fmt(row['before_mean'], u)} "
                        f"| {_fmt(row['after_mean'], u)} | {dp} | {row['verdict']} |"
                    )
            lines.append("")

        lines.extend([
            "## efficiency and priors-review loop",
            "",
            "```mermaid",
            "flowchart LR",
            "    A[collect metrics] --> B[rank drags and waste]",
            "    B --> C[review skills and priors]",
            "    C --> D[apply replacement ladder]",
            "    D --> E[stamp marker with aed mark]",
            "    E --> F[validate delta with aed diff]",
            "    F --> A",
            "```",
            "",
        ])
        return "\n".join(lines)

    def _render_priors_report(self, data: dict[str, Any]) -> str:
        s = data["summary"]
        lines = [
            "# priors and skills review report",
            "",
            f"- generated: {data['generated_at']}",
            f"- agents reviewed: {s['agents_reviewed']} | files scanned: {s['files_scanned']} | context weight: {s['total_bytes']} bytes (~{s['est_tokens']} tokens)",
            f"- findings: {s['total_findings']} (unused skills: {s['unused_skills']}, duplicates: {s['duplicates']}, recurring corrections: {s['recurring_corrections']})",
            "",
        ]
        lines.extend(self._priors_sections(data))
        return "\n".join(lines)

    def _priors_sections(self, data: dict[str, Any]) -> list[str]:
        lines: list[str] = ["## skills and priors review", ""]
        by_check = data.get("summary", {}).get("findings_by_check", {})
        if by_check:
            lines.extend([
                "```mermaid",
                "pie showData",
                '    title "priors review findings by category"',
            ])
            for chk, count in sorted(by_check.items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f'    "{_clean_label(chk)}" : {count}')
            lines.extend(["```", ""])

        agents = data.get("agents", [])
        if agents:
            lines.extend([
                "| agent | files | bytes | est_tokens | unused_skills | error_events |",
                "|---|---:|---:|---:|---:|---:|",
            ])
            for ag in agents:
                lines.append(
                    f"| {ag['label']} | {ag['files']} | {ag['total_bytes']} | {ag['est_tokens']} "
                    f"| {ag['unused_skills']} | {ag['total_errors']} |"
                )
            lines.append("")

        findings = data.get("findings", [])
        if findings:
            lines.extend([
                "| id | check | tier | bytes_saved | status | owner | location | action |",
                "|---|---|---:|---:|---|---|---|---|",
            ])
            for f in findings[:25]:
                loc = str(f.get("location", f.get("path", ""))).replace("|", "/")
                act = str(f.get("action", "")).replace("|", "/")
                lines.append(
                    f"| {f['id']} | {f['check']} | tier {f['ladder_tier']} | {f['estimated_bytes_saved']} "
                    f"| {f['status']} | {f['owner']} | {loc} | {act} |"
                )
            lines.append("")

        lines.extend([
            "### replacement ladder",
            "",
            "```mermaid",
            "flowchart TD",
            "    S1[1. make the wrong move impossible] --> S2[2. else make it fail loudly]",
            "    S2 --> S3[3. else make the right move the default]",
            "    S3 --> S4[4. else write one testable sentence in one place]",
            "```",
            "",
        ])
        return lines
