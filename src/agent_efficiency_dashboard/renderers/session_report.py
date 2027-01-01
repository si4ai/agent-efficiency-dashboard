"""session report views: compact markdown and markdown+mermaid for session diagnostics."""

from __future__ import annotations

from typing import Any


def _n(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _cell(value: Any) -> str:
    return str(value if value is not None else "-").replace("|", "/")


def render_sessions_markdown(data: dict[str, Any], *, mermaid: bool = False) -> str:
    tok = data["input_tokens"]
    cost = data["weighted_cost"]
    counts = data["flag_counts"]
    lines = [
        "# session diagnostics",
        "",
        f"- sessions scanned: {data['sessions_scanned']} (with usage: {data['sessions_with_usage']}; usage turns: {data['usage_turns']})",
        f"- flags: cache idle rewrites {counts['cache_idle_rewrite']}, compaction cliffs {counts['compaction_cliff']}, tool-error livelocks {counts['tool_error_livelock']}",
        f"- idle gaps without usage data: {data['idle_gaps_without_usage']}",
        f"- bias: {data['bias']}",
        "",
        "## input tokens by cache class",
        "",
        "| class | input tokens | weight | weighted cost |",
        "|---|---:|---:|---:|",
    ]
    for key in ("uncached", "cache_write", "cache_read"):
        lines.append(f"| {key} | {_n(tok[key])} | {_n(data['weights'][key])} | {_n(cost[key])} |")
    lines.append(f"| total | {_n(tok['total'])} | - | {_n(cost['total'])} |")
    if mermaid and tok["total"]:
        lines.extend(["", "```mermaid", "pie showData", '    title "input tokens by cache class"'])
        for key in ("uncached", "cache_write", "cache_read"):
            if tok[key]:
                lines.append(f'    "{key}" : {_n(tok[key])}')
        lines.extend(["```"])
    if mermaid and any(counts.values()):
        lines.extend(["", "```mermaid", "pie showData", '    title "session diagnostic flags"'])
        for key in sorted(counts):
            if counts[key]:
                lines.append(f'    "{key}" : {counts[key]}')
        lines.extend(["```"])
    lines.extend(["", "## flags", ""])
    if data["flags"]:
        lines.extend([
            "| kind | project | session | turn | detail |",
            "|---|---|---|---:|---|",
        ])
        for f in data["flags"]:
            if f["kind"] == "cache_idle_rewrite":
                detail = (
                    f"idle {_n(f['idle_minutes'])} min, cache_write {_n(f['cache_write'])}, "
                    f"hit ratio {_n(f['cache_hit_ratio'])}, weighted {_n(f['weighted_cost'])}"
                )
            elif f["kind"] == "compaction_cliff":
                detail = (
                    f"{f['reason']}: hit ratio {_n(f['cache_hit_ratio_before'])} -> {_n(f['cache_hit_ratio_after'])}, "
                    f"input {_n(f['input_tokens_before'])} -> {_n(f['input_tokens_after'])}"
                )
            else:
                detail = f"tool {_cell(f['tool'])} failed {f['failures']} times in a row"
            lines.append(
                f"| {f['kind']} | {_cell(f['project'])} | {_cell(f['session'])} | {f['turn']} | {detail} |"
            )
    else:
        lines.append("none")
    th = data["thresholds"]
    lines.extend([
        "",
        "## thresholds",
        "",
        f"- idle_minutes: {_n(th['idle_minutes'])} (gap must be longer)",
        f"- min_cache_write_tokens: {_n(th['min_cache_write_tokens'])}",
        f"- idle_max_cache_hit_ratio: {_n(th['idle_max_cache_hit_ratio'])}",
        f"- compaction_cache_hit_drop: {_n(th['compaction_cache_hit_drop'])}",
        f"- compaction_spike_ratio: {_n(th['compaction_spike_ratio'])}",
        f"- livelock_repeats: {_n(th['livelock_repeats'])}",
    ])
    td = data.get("transcript_diagnostics")
    if td and td.get("total_turns", 0) > 0:
        ov = td["oversized_outputs"]
        pb = td["poll_breakdown"]
        lines.extend([
            "",
            "## transcript diagnostics",
            "",
            f"- normalized turns: {td['total_turns']} | failed: {td['failed_turns']} | true retry livelocks: {td['true_livelock_count']}",
            f"- oversized outputs (>= {ov['threshold_chars']} chars): {ov['oversized_count']} ({ov['oversized_share'] * 100:.1f}% of result chars)",
            f"- poll calls: {pb['total_poll_calls']}/{pb['total_tool_calls']} ({pb['poll_share'] * 100:.1f}%)",
        ])
        if td.get("top_failure_signatures"):
            lines.extend(["", "| tool | cmd_norm | err_sig | count |", "|---|---|---|---:|"])
            for sig in td["top_failure_signatures"][:5]:
                lines.append(
                    f"| {_cell(sig['tool'])} | {_cell(sig['cmd_norm'])} | {_cell(sig['err_sig'])} | {sig['count']} |"
                )
    hb = data.get("harness_behavior")
    if hb and hb.get("sessions_analyzed", 0) > 0:
        tax = hb["static_context_tax"]
        share_s = f"{tax['static_context_share'] * 100:.1f}%" if tax["static_context_share"] is not None else "N/A"
        lines.extend([
            "",
            "## harness behavior",
            "",
            f"- compaction events: {hb['compaction_events']} (source: {hb['compaction_source']}) | idle gaps: {hb['idle_gaps']}",
            f"- static-context tax: {tax['static_context_bytes'] if tax['static_context_bytes'] is not None else '-'} bytes (share: {share_s})",
        ])
    if data.get("usage_coverage") == "partial":
        lines.extend(["", f"- usage coverage: partial ({data['sessions_with_usage']} of {data['sessions_scanned']} sessions carry usage)"])
    if data.get("warnings"):
        lines.extend(["", "## warnings", ""])
        for w in data["warnings"]:
            lines.append(f"- {w}")
    return "\n".join(lines) + "\n"


def render_sessions_section(data: dict[str, Any]) -> list[str]:
    """short section appended to brief and render reports."""
    counts = data["flag_counts"]
    tok = data["input_tokens"]
    lines = [
        "",
        "## session diagnostics",
        "",
        f"- sessions scanned: {data['sessions_scanned']} | usage turns: {data['usage_turns']}",
        f"- input tokens: uncached {_n(tok['uncached'])}, cache_write {_n(tok['cache_write'])}, cache_read {_n(tok['cache_read'])} | weighted cost {_n(data['weighted_cost']['total'])}",
        f"- flags: cache idle rewrites {counts['cache_idle_rewrite']}, compaction cliffs {counts['compaction_cliff']}, tool-error livelocks {counts['tool_error_livelock']}",
    ]
    if data.get("usage_coverage") == "partial":
        lines.append(f"- usage coverage: partial ({data['sessions_with_usage']} of {data['sessions_scanned']} sessions carry usage)")
    for w in data.get("schema_diagnostics", {}).get("messages", []):
        if not w.startswith("no transcript input"):
            lines.append(f"- {w}")
    for f in data["flags"][:10]:
        lines.append(f"- {f['kind']}: {f['project']} / {f['session']} turn {f['turn']}")
    if len(data["flags"]) > 10:
        lines.append(f"- more flags: run aed sessions --json ({len(data['flags'])} total)")
    return lines
