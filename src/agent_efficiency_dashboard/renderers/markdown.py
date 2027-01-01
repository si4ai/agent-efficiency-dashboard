"""AgentMarkdownRenderer: compact Markdown tables for agent context."""

from __future__ import annotations

from typing import Any

from agent_efficiency_dashboard.analysis.ci_metrics import (
    render_ci_diff_lines,
    render_ci_summary_lines,
)
from agent_efficiency_dashboard.renderers.base import ViewRenderer


def _fmt(val: Any, unit: str = "") -> str:
    if val is None:
        return "-"
    text = f"{val:g}" if isinstance(val, float) else str(val)
    return f"{text} {unit}".strip() if unit else text


class AgentMarkdownRenderer(ViewRenderer):
    name = "markdown"

    def render(self, view: str, data: Any, meta: dict[str, Any] | None = None) -> str:
        if view == "brief":
            return self._render_brief(data)
        if view == "diff":
            return self._render_diff(data)
        if view == "drags":
            return self._render_drags(data, meta or {})
        if view == "entities":
            return self._render_entities(data)
        if view == "priors-review":
            return self._render_priors(data)
        if view == "retire":
            return self._render_retire(data)
        if view == "refresh":
            return self._render_refresh(data)
        return str(data) + "\n"

    def _render_refresh(self, data: dict[str, Any]) -> str:
        lines = [
            f"# refresh ({data['refreshed_at']})",
            "",
            f"- collectors run: {data['collectors_run']} (failed: {data['collectors_failed']})",
            f"- records scanned: {data['records_scanned']}",
            f"- points added: {data['points_added']}",
            "",
            "| collector | status | scanned | added |",
            "|---|---|---:|---:|",
        ]
        for row in data.get("per_collector", []):
            lines.append(
                f"| {row['name']} | {row['status']} | {row.get('records_scanned', 0)} | {row.get('points_added', 0)} |"
            )
        if data.get("diagnostics"):
            lines.extend(["", "## diagnostics"])
            for diag in data["diagnostics"]:
                nxt = f" (next: `{diag['next']}`)" if diag.get("next") else ""
                lines.append(f"- [{diag['level']}] {diag.get('source', '')}: {diag['message']}{nxt}")
        return "\n".join(lines) + "\n"

    def _render_brief(self, data: dict[str, Any]) -> str:
        tot = data["totals"]
        lines = [
            "# agent efficiency brief",
            "",
            f"- generated: {data['generated_at']} | last refresh: {data.get('last_refresh') or 'never'}",
            f"- points: {tot['points']} | metrics: {tot['metrics']} | projects: {tot['projects']} | markers: {tot['markers']}",
        ]
        if data.get("regressions"):
            lines.extend([
                "", "## regressions", "",
                "| project | metric | before | after | delta |",
                "|---|---|---:|---:|---:|",
            ])
            for row in data["regressions"]:
                dp = f"{row['delta_pct']:+.1f}%" if row["delta_pct"] is not None else "-"
                lines.append(
                    f"| {row['project']} | {row['metric']} | {_fmt(row['before_mean'], row['unit'])} "
                    f"| {_fmt(row['after_mean'], row['unit'])} | {dp} |"
                )
        if data.get("metrics"):
            lines.extend([
                "", "## metrics", "",
                "| project | metric | n | sum | mean | p95 | latest |",
                "|---|---|---:|---:|---:|---:|---:|",
            ])
            for row in data["metrics"]:
                u = row.get("unit", "")
                lines.append(
                    f"| {row['project']} | {row['metric']} | {row['n']} | {_fmt(row['sum'], u)} "
                    f"| {_fmt(row['mean'], u)} | {_fmt(row['p95'], u)} | {_fmt(row['latest'], u)} |"
                )
        if data.get("drags"):
            lines.extend([
                "", "## top drags", "",
                "| project | metric | n | total | mean | p95 |",
                "|---|---|---:|---:|---:|---:|",
            ])
            for row in data["drags"][:10]:
                u = row.get("unit", "")
                lines.append(
                    f"| {row['project']} | {row['metric']} | {row['n']} | {_fmt(row['total'], u)} "
                    f"| {_fmt(row['mean'], u)} | {_fmt(row['p95'], u)} |"
                )
        tel = data.get("cli_telemetry")
        if tel:
            ov = tel["overall"]
            def _tpct(v: Any) -> str:
                return f"{v * 100:.1f}%" if v is not None else "N/A"
            lines.extend([
                "", "## cli telemetry", "",
                f"- events: {ov['total_events']} | adoption: {_tpct(ov['adoption_rate'])} | "
                f"compression: {_tpct(ov['compression_ratio'])} | failure rate: {_tpct(ov['failure_rate'])}",
            ])
        ci_metrics = data.get("ci_metrics")
        if ci_metrics and ci_metrics.get("overall", {}).get("total_runs", 0) > 0:
            lines.extend(render_ci_summary_lines(ci_metrics))
        return "\n".join(lines) + "\n"

    def _render_diff(self, data: dict[str, Any]) -> str:
        marker = data.get("marker")
        header = (
            f"# before/after diff: {marker['id']} ({marker['label']})"
            if marker
            else f"# before/after diff at {data['split_ts']}"
        )
        lines = [header, "", f"- split: {data['split_ts']} | window: +/- {data['window']}"]
        if marker and marker.get("hypothesis"):
            lines.append(f"- hypothesis: {marker['hypothesis']}")
        lines.extend([
            "",
            "| project | metric | n_before | n_after | before_mean | after_mean | delta_pct | verdict |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ])
        for row in data.get("rows", []):
            dp = f"{row['delta_pct']:+.1f}%" if row["delta_pct"] is not None else "-"
            u = row.get("unit", "")
            lines.append(
                f"| {row['project']} | {row['metric']} | {row['n_before']} | {row['n_after']} "
                f"| {_fmt(row['before_mean'], u)} | {_fmt(row['after_mean'], u)} | {dp} | {row['verdict']} |"
            )
        if not data.get("rows"):
            lines.append("| (none) | - | 0 | 0 | - | - | - | insufficient_samples |")
        gauge_rows = [r for r in data.get("rows", []) if r.get("aggregation") == "cumulative_gauge"]
        if gauge_rows:
            lines.append("")
            lines.append("- spend_source: gauge_delta (cumulative_gauge rows report net window deltas, not summed snapshots)")
        tdiff = data.get("cli_telemetry_diff")
        if tdiff:
            def _pct(v: Any) -> str:
                return f"{v * 100:.1f}%" if v is not None else "N/A"
            def _dpct(v: Any) -> str:
                return f"{v * 100:+.1f}pp" if v is not None else "-"
            b = tdiff["before"]
            a = tdiff["after"]
            d = tdiff["deltas"]
            lines.extend([
                "",
                "## cli telemetry (diagnostic)",
                "",
                "| metric | before | after | delta |",
                "|---|---:|---:|---:|",
                f"| adoption rate | {_pct(b['adoption_rate'])} | {_pct(a['adoption_rate'])} | {_dpct(d['adoption_rate'])} |",
                f"| compression (shown/raw) | {_pct(b['compression_ratio'])} | {_pct(a['compression_ratio'])} | {_dpct(d['compression_ratio'])} |",
                f"| failure rate | {_pct(b['failure_rate'])} | {_pct(a['failure_rate'])} | {_dpct(d['failure_rate'])} |",
            ])
        ci_diff = data.get("ci_diff")
        if ci_diff:
            lines.extend(render_ci_diff_lines(ci_diff))
        return "\n".join(lines) + "\n"

    def _render_drags(self, drags: list[dict[str, Any]], meta: dict[str, Any]) -> str:
        lines = ["# top drags", ""]
        if meta.get("project"):
            lines.append(f"- project: {meta['project']}")
        if meta.get("metric"):
            lines.append(f"- metric: {meta['metric']}")
        lines.extend([
            "",
            "| project | metric | n | total | mean | p95 | max | top dims |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ])
        for row in drags:
            u = row.get("unit", "")
            dims = ", ".join(f"{d['dim']} ({d['total']:g})" for d in row.get("top_dims", [])) or "-"
            lines.append(
                f"| {row['project']} | {row['metric']} | {row['n']} | {_fmt(row['total'], u)} "
                f"| {_fmt(row['mean'], u)} | {_fmt(row['p95'], u)} | {_fmt(row['max'], u)} | {dims} |"
            )
        if not drags:
            lines.append("| (none) | - | 0 | 0 | 0 | 0 | 0 | - |")
        return "\n".join(lines) + "\n"

    def _render_entities(self, data: dict[str, Any]) -> str:
        lines = ["# overall efficiency and entity outcomes", ""]
        if data.get("since"):
            lines.append(f"- since: {data['since']}")
        lines.extend([
            "", "## overall efficiency", "",
            "| measure | stat | value | n | status |",
            "|---|---|---:|---:|---|",
        ])
        for row in data.get("overall", []):
            val = _fmt(row["value"], row.get("unit", "")) if row["status"] == "measured" else row["status"]
            lines.append(f"| {row['label']} | {row['stat']} | {val} | {row['n']} | {row['status']} |")
        for ent in data.get("entities", []):
            lines.extend([
                "",
                f"## {ent['label']} ({ent['kind']})",
                "",
                "| outcome | stat | value | n | status |",
                "|---|---|---:|---:|---|",
            ])
            for o in ent.get("outcomes", []):
                val = _fmt(o["value"], o.get("unit", "")) if o["status"] == "measured" else o["status"]
                lines.append(f"| {o['label']} | {o['stat']} | {val} | {o['n']} | {o['status']} |")
        return "\n".join(lines) + "\n"

    def _render_priors(self, data: dict[str, Any]) -> str:
        s = data["summary"]
        lines = [
            "# priors and skills review",
            "",
            f"- generated: {data['generated_at']} | window: {data.get('window', '-')}",
            f"- agents reviewed: {s['agents_reviewed']} | files scanned: {s['files_scanned']} | bytes: {s['total_bytes']} | weighted bytes: {s.get('weighted_bytes', 0)}",
            f"- findings: {s['total_findings']} | est bytes saved: {s.get('estimated_bytes_saved_total', 0)} | fixed since last run: {s.get('fixed_since_last_run', 0)} | realized bytes saved: {s.get('realized_bytes_saved_total', 0)}",
            f"- principle: {data['positive_statement_principle']}",
        ]
        sem = data.get("semantic_review")
        if sem:
            covered = ", ".join(sem.get("checks_covered", [])) or "-"
            pending = ", ".join(sem.get("checks_unconfigured", [])) or "-"
            lines.append(
                f"- deterministic checks: {', '.join(data.get('deterministic_checks', []))}"
            )
            lines.append(
                f"- semantic review: {sem.get('status')} (provider: {sem.get('provider')}) | covered: {covered} | needs semantic reviewer: {pending}"
            )
            if sem.get("error"):
                err = sem["error"]
                lines.append(f"- semantic review error: {err.get('code')}: {err.get('message')}")
        ct = data.get("classifier_triage")
        if ct and ct.get("status") != "off":
            cc = ct.get("counts", {})
            lines.append(
                f"- 3-way classifier triage ({ct.get('mode')}/{ct.get('status')}): "
                f"accept={cc.get('accept', 0)}, reject={cc.get('reject', 0)}, grey={cc.get('grey', 0)}"
            )
        if data.get("resolved_findings"):
            lines.append(
                f"- resolved findings: {len(data['resolved_findings'])} "
                f"(realized bytes saved: {s.get('realized_bytes_saved_total', 0)})"
            )
        if data.get("agents"):
            lines.extend([
                "", "## agents", "",
                "| agent | files | bytes | est_tokens | unused_skills | recurring_errors |",
                "|---|---:|---:|---:|---:|---:|",
            ])
            for ag in data["agents"]:
                lines.append(
                    f"| {ag['label']} | {ag['files']} | {ag['total_bytes']} | {ag['est_tokens']} "
                    f"| {ag['unused_skills']} | {ag['total_errors']} |"
                )
        if data.get("findings"):
            lines.extend([
                "", "## findings (sorted by estimated bytes saved)", "",
                "| id | check | tier | bytes_saved | status | owner | flags | location | action |",
                "|---|---|---:|---:|---|---|---|---|---|",
            ])
            for f in data["findings"][:40]:
                flags = []
                if f.get("low_n"):
                    flags.append("low_n")
                if f.get("adds_prose"):
                    flags.append("adds_prose")
                if f.get("confidence") == "candidate":
                    flags.append("candidate")
                if f.get("source") == "semantic":
                    flags.append("semantic")
                loc = str(f.get("location", f.get("path", ""))).replace("|", "/")
                act = str(f.get("action", "")).replace("|", "/")
                lines.append(
                    f"| {f['id']} | {f['check']} | tier {f['ladder_tier']} | {f['estimated_bytes_saved']} "
                    f"| {f['status']} | {f['owner']} | {','.join(flags) or '-'} | {loc} | {act} |"
                )
        lines.extend(["", "## replacement ladder"])
        for step in data.get("replacement_ladder", []):
            lines.append(f"{step['step']}. {step['action']}")
        return "\n".join(lines) + "\n"

    def _render_retire(self, data: dict[str, Any]) -> str:
        cov = data["help_coverage"]
        ab = data["cold_ab"]
        lines = [
            f"# zero-skill retirement gate: {data['skill']}",
            "",
            f"- path: {data['path']} ({data['bytes']} bytes, ~{data['est_tokens']} tokens)",
            f"- verdict: **{data['verdict']}**",
            f"- --help coverage: {cov['coverage_pct']}% ({len(cov['covered'])} covered, {len(cov['missing'])} missing)",
            f"- cold A/B: {'passed' if ab['passed'] else ab['reason']}",
        ]
        if cov["missing"]:
            lines.append(f"- missing from --help: {', '.join(cov['missing'])}")
        if data.get("leftover_lines"):
            lines.extend([
                "", "## leftover lines", "",
                "| lines | suggested_tier | text |",
                "|---|---|---|",
            ])
            for item in data["leftover_lines"]:
                txt = str(item["text"]).replace("|", "/")
                lines.append(
                    f"| {item['line_start']}-{item['line_end']} | {item['suggested_tier']} | {txt} |"
                )
        return "\n".join(lines) + "\n"
