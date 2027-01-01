"""Self-describing CLI metadata, examples, precedence notes, and structured JSON error output."""

from __future__ import annotations

import difflib
import json
from typing import Any, Sequence

COMMANDS = (
    "init",
    "refresh",
    "mark",
    "brief",
    "diff",
    "drags",
    "entities",
    "priors-review",
    "render",
    "export",
    "sessions",
    "cost",
    "ingest",
    "telemetry",
)

PRECEDENCE_NOTE = (
    "precedence: CLI flags > environment ($AED_CONFIG, $AED_DATA_DIR) > aed.toml > defaults (.aed-data)"
)

DESCRIPTIONS = {
    "init": "Create the data dir and a starter aed.toml (never overwrites an existing config).",
    "refresh": "Collect new measurements incrementally using stored cursors; re-running adds no duplicates.",
    "mark": "Record an experiment marker (skill, prompt, tool, config or release change) for before/after diffs.",
    "brief": "Compact Markdown summary of metrics, regressions, top drags and markers.",
    "diff": "Before/after comparison around a marker (--marker) or timestamp (--since).",
    "drags": "Rank the largest efficiency drags by total impact.",
    "entities": "Cross-cutting overall efficiency and per-entity outcomes (unwired slots say not yet wired).",
    "priors-review": (
        "Generic priors and skills review. The deterministic pass runs only exact mechanical checks "
        "(stale_refs from --help and the file tree, loaded_not_used, unused, bloat by bytes * loads, "
        "normalized cross-session recurring_errors, exact normalized duplicates) plus the --retire gate. "
        "Semantic checks (conflicts, paraphrased_duplicates, anti_rules, expired_premises, proxies, "
        "ladder_classification) run only when [priors.semantic_reviewer] configures a command "
        "(for example hybrid-classifier or an LLM script) that reads JSON on stdin and returns a JSON list "
        "of findings; the semantic_review block in the output reports not_configured, ran, or error. "
        "Exit 1 when a configured semantic reviewer fails."
    ),
    "render": "Render full efficiency report as dynamic Markdown+Mermaid, compact Markdown, or JSON.",
    "export": "Write latest.json dashboard payload and print its path.",
    "sessions": (
        "session diagnostics over transcript files: split input tokens into uncached, cache_write and "
        "cache_read with relative cost weights, and flag cache idle rewrites after a pause longer than "
        "--idle-minutes (default 5), post-compaction cache-hit drops or token spikes, and repeated "
        "tool-error retry livelocks. Reads --transcript PATH (repeatable) or configured transcripts "
        "collectors. Thresholds default from [sessions] in aed.toml. Defaults are recall-biased "
        "discovery settings: a false positive costs one review line, a false negative hides token burn."
    ),
    "cost": (
        "cost per verified outcome: join spend against verified outcomes in total and by project. "
        "supports event_sum (default) and cumulative_gauge (--aggregation cumulative_gauge, with reset "
        "handling) plus deterministic token estimation when raw transcript usage is absent "
        "(labeled spend_source: measured | gauge_delta | estimated). Excludes merged_prs from "
        "verified_outcomes by default (diagnostic row only; pass --include-merged-prs to opt in). "
        "reports 3-leg cycle time when outcomes.jsonl stage timestamps are present."
    ),
    "ingest": (
        "deterministic ingest of external sources into canonical aed JSONL records (outcome, spend, "
        "cli_event, ci_run) with cursoring and ID deduplication. Supports configured [[ingest]] sources "
        "or ad-hoc --type (github, regex, csv, jsonl, jsonl_map, command)."
    ),
    "telemetry": (
        "out-of-band CLI telemetry JSONL rollup across one or more host paths (globs, [telemetry].paths, "
        "and AED_TELEMETRY_PATH). Reports [[adoption]] preferred-vs-raw rates, shown_bytes/raw_bytes "
        "compression, and top (command_family, exit_code) failures."
    ),
}

EXAMPLES = {
    "ingest": (
        "examples:\n"
        "  aed ingest\n"
        "  aed ingest --type csv --kind outcome --path outcomes.csv --project demo\n"
        "  aed ingest --type regex --kind outcome --path app.log --pattern '(?P<ts>\\S+) (?P<id>\\S+) (?P<kind>\\S+)'\n"
        "  aed ingest --type github --repo owner/repo --project demo --json"
    ),
    "telemetry": (
        "examples:\n"
        "  aed telemetry\n"
        "  aed telemetry --path '/var/log/cli/*.jsonl' --json\n"
        "  AED_TELEMETRY_PATH=/tmp/cli_events.jsonl aed telemetry"
    ),
    "init": (
        "examples:\n"
        "  aed init\n"
        "  aed init --data-dir ./aed-data\n"
        "  aed init --json"
    ),
    "refresh": (
        "examples:\n"
        "  aed refresh\n"
        "  aed refresh --json\n"
        "  aed refresh --collector NAME --json\n"
        "note: NAME is a [[collectors]] name from aed.toml; "
        "the starter config from aed init has none yet"
    ),
    "mark": (
        "examples:\n"
        "  aed mark --label \"slim skill X\" --project worker-alpha --kind skill --hypothesis \"fewer tokens per wake\"\n"
        "  aed mark --label \"release 0.2.0\" --kind release --at 2026-12-25T10:36:20Z"
    ),
    "brief": (
        "examples:\n"
        "  aed brief\n"
        "  aed brief --project worker-alpha --json"
    ),
    "diff": (
        "examples:\n"
        "  aed diff --marker m1\n"
        "  aed diff --marker \"slim skill X\" --window 24h\n"
        "  aed diff --since 2026-12-25T12:00:00Z --json"
    ),
    "drags": (
        "examples:\n"
        "  aed drags\n"
        "  aed drags --project worker-alpha --limit 5 --json"
    ),
    "entities": (
        "examples:\n"
        "  aed entities\n"
        "  aed entities --entity worker-alpha --json"
    ),
    "priors-review": (
        "examples:\n"
        "  aed priors-review\n"
        "  aed priors-review --format mermaid --out priors-review.md\n"
        "  aed priors-review --json\n"
        "  aed priors-review --retire ./skills/my-tool.md --help-cmd \"my-tool --help\" --json"
    ),
    "render": (
        "examples:\n"
        "  aed render --format mermaid\n"
        "  aed render --format markdown-mermaid --out EFFICIENCY.md\n"
        "  aed render --format json\n"
        "  aed render --json"
    ),
    "export": (
        "examples:\n"
        "  aed export\n"
        "  aed export --out ./latest.json\n"
        "  aed export --json"
    ),
    "sessions": (
        "examples:\n"
        "  aed sessions\n"
        "  aed sessions --transcript ./transcripts/*.json --format mermaid\n"
        "  aed sessions --idle-minutes 10 --livelock-repeats 4 --json"
    ),
    "cost": (
        "examples:\n"
        "  aed cost\n"
        "  aed cost --project builder --since 2026-12-20T00:00:00Z --json\n"
        "  aed cost --spend-metric tokens --card-metric cards_done --remeasure-metric remeasure_pass --md"
    ),
}


def closest_match(token: str, candidates: Sequence[str]) -> str:
    matches = difflib.get_close_matches(token, list(candidates), n=1, cutoff=0.45)
    return matches[0] if matches else ""


def format_cli_error_json(
    *,
    error: str,
    valid_options: Sequence[str] = (),
    suggestion: str = "",
    example: str = "",
    command: str = "",
) -> str:
    payload: dict[str, Any] = {
        "error": error,
        "valid_options": list(valid_options),
        "suggestion": suggestion,
        "example": example or (f"aed {command} --help" if command else "aed --help"),
    }
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
