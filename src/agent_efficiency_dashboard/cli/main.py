"""aed command line: self-describing help and structured JSON self-correcting errors."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path
from typing import Any, Sequence

from agent_efficiency_dashboard import __version__
from agent_efficiency_dashboard.adapters.declarative_ingest import (
    CommandIngestAdapter,
    CsvIngestAdapter,
    JsonlFieldMapIngestAdapter,
    RegexLogIngestAdapter,
)
from agent_efficiency_dashboard.adapters.github_forge import GitHubForgeAdapter
from agent_efficiency_dashboard.adapters.ingest import DedupeLedger, JsonlIngestAdapter, default_record_id
from agent_efficiency_dashboard.analysis.ci_metrics import (
    load_ci_runs,
    summarize_ci_runs,
)
from agent_efficiency_dashboard.analysis.cli_telemetry import (
    AED_TELEMETRY_ENV,
    AdoptionGroup,
    compute_cli_telemetry_rollup,
    load_cli_events,
    render_cli_telemetry_markdown,
)
from agent_efficiency_dashboard.analysis.cost_per_outcome import compute_cost_per_outcome
from agent_efficiency_dashboard.schemas.records import append_jsonl_records
from agent_efficiency_dashboard.analysis.diff import BeforeAfterDiffAnalyzer
from agent_efficiency_dashboard.analysis.drags import TopDragsAnalyzer
from agent_efficiency_dashboard.analysis.entities import EntityReportBuilder
from agent_efficiency_dashboard.analysis.priors_review import PriorsReviewAnalyzer, evaluate_retirement
from agent_efficiency_dashboard.analysis.session_diagnostics import analyze_sessions
from agent_efficiency_dashboard.analysis.transcript_schema import (
    consolidate_shadow_hints,
    optional_features_status,
)
from agent_efficiency_dashboard.analysis.shadow_classifiers import (
    collect_session_turns,
    default_shadow_path,
    priors_shadow_items,
    run_shadow,
)
from agent_efficiency_dashboard.analysis.shadow_candidate_inputs import (
    cli_error_items,
    collected_change_records,
    dup_conflict_items,
    load_sessions,
    memory_decay_items,
    proxy_vs_outcome_items,
    rework_items,
    semantic_thrash_items,
    skill_relevance_items,
    skill_summaries_from_config,
    task_complexity_items,
)
from agent_efficiency_dashboard.analysis.shadow_candidates import (
    run_candidate_shadow,
    run_promoted_shadow,
    run_proxy_vs_outcome_shadow,
)
from agent_efficiency_dashboard.cli.usage import (
    COMMANDS,
    DESCRIPTIONS,
    EXAMPLES,
    PRECEDENCE_NOTE,
    closest_match,
    format_cli_error_json,
)
from agent_efficiency_dashboard.clock import TimeParseError, iso, now_utc, parse_duration, parse_time
from agent_efficiency_dashboard.collectors.base import CollectorError
from agent_efficiency_dashboard.collectors.registry import CollectorRegistry
from agent_efficiency_dashboard.config import (
    STARTER_CONFIG,
    ConfigError,
    load_config,
    resolve_config_path,
    resolve_data_dir,
)
from agent_efficiency_dashboard.domain.models import MARKER_KINDS, ExperimentMarker
from agent_efficiency_dashboard.pipeline import RefreshService, build_summary, current_points
from agent_efficiency_dashboard.renderers.cost_report import render_cost_markdown
from agent_efficiency_dashboard.renderers.dashboard_payload import DashboardPayloadRenderer
from agent_efficiency_dashboard.renderers.json_view import JsonViewRenderer
from agent_efficiency_dashboard.renderers.markdown import AgentMarkdownRenderer
from agent_efficiency_dashboard.renderers.mermaid_report import MermaidReportRenderer
from agent_efficiency_dashboard.renderers.session_report import render_sessions_markdown, render_sessions_section
from agent_efficiency_dashboard.storage.jsonl_store import JsonlMetricStore


class CliError(Exception):
    def __init__(
        self,
        message: str,
        *,
        valid_options: Sequence[str] = (),
        suggestion: str = "",
        example: str = "",
        command: str = "",
        code: int = 2,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.valid_options = tuple(valid_options)
        self.suggestion = suggestion
        self.example = example
        self.command = command
        self.code = code


class SelfDescribingParser(argparse.ArgumentParser):
    command_name = ""

    def _option_strings(self) -> list[str]:
        opts: list[str] = []
        for action in self._actions:
            opts.extend(action.option_strings)
        return sorted(set(opts))

    def error(self, message: str) -> None:  # type: ignore[override]
        valid = list(COMMANDS) if not self.command_name else self._option_strings()
        suggestion = ""
        bad_tokens: list[str] = []
        choice_values: list[str] | None = None
        if "invalid choice:" in message:
            after = message.split("invalid choice:", 1)[1].strip()
            tok = after.split()[0].strip("'\",()")
            if tok:
                bad_tokens.append(tok)
            if message.startswith("argument "):
                dest = message[len("argument "):].split(":", 1)[0].strip()
                for action in self._actions:
                    if dest in action.option_strings and action.choices:
                        choice_values = [str(c) for c in action.choices]
                        break
            if choice_values is not None:
                valid = choice_values
        if "unrecognized arguments:" in message:
            after = message.split("unrecognized arguments:", 1)[1].strip()
            bad_tokens.extend(t.strip("'\",") for t in after.split())
        for tok in bad_tokens:
            cand = closest_match(tok, valid)
            if cand and cand != tok:
                suggestion = cand
                break
        if self.command_name in EXAMPLES:
            example = EXAMPLES[self.command_name].splitlines()[1].strip()
        elif suggestion in COMMANDS:
            example = f"aed {suggestion} --help"
        else:
            example = "aed brief --help"
        raise CliError(
            message,
            valid_options=valid,
            suggestion=suggestion,
            example=example,
            command=self.command_name,
            code=2,
        )


TEXT_FORMATS = ("markdown", "md", "json")
REPORT_FORMATS = ("markdown", "md", "mermaid", "markdown-mermaid", "json")
RENDER_FORMATS = ("mermaid", "markdown-mermaid", "markdown", "md", "json")


KNOWN_FORMATS = frozenset(TEXT_FORMATS + REPORT_FORMATS + RENDER_FORMATS)


class _AcceptedFormats:
    """--format choices that accept every known format but list only this subcommand's.

    argparse builds the invalid-choice message and help from iteration, and tests
    membership with `in`, so a known format another subcommand supports passes
    argparse and is judged later, while unknown values fail exactly as before.
    """

    def __init__(self, shown: tuple[str, ...]) -> None:
        self._shown = tuple(shown)

    def __iter__(self):
        return iter(self._shown)

    def __contains__(self, value: object) -> bool:
        return value in self._shown or value in KNOWN_FORMATS


def _add_output_format_flags(
    p: argparse.ArgumentParser,
    *,
    default: str,
    choices: tuple[str, ...],
    lower: bool = False,
) -> None:
    """add --format (md alias for markdown) plus --md and --json shorthands."""
    fmt_help = f"output format (default: {default}); md is an alias for markdown."
    md_help = "shorthand for --format markdown."
    json_help = "shorthand for --format json."
    if not lower:
        fmt_help = fmt_help[0].upper() + fmt_help[1:]
        md_help = md_help[0].upper() + md_help[1:]
        json_help = json_help[0].upper() + json_help[1:]
    # default None marks "--format not given" so conflicting format flags can be detected.
    # choices are not enforced by argparse: a value this subcommand does not support
    # (for example mermaid on a text-only subcommand) must still reach the conflict
    # check, so _check_output_format validates choices after conflicts are reported.
    # every known format is accepted here so argparse still rejects unknown values at
    # its usual point; _check_output_format rejects known values outside choices.
    p.add_argument(
        "--format",
        default=None,
        choices=_AcceptedFormats(choices),  # type: ignore[arg-type]
        metavar="{" + ",".join(choices) + "}",
        help=fmt_help,
    )
    p.add_argument("--md", action="store_true", help=md_help)
    p.add_argument("--json", action="store_true", help=json_help)
    p.set_defaults(format_default=default, format_choices=tuple(choices))


def _normalize_format(fmt: str) -> str:
    return "markdown" if fmt == "md" else fmt




def _invalid_format_choice(command: str, fmt: str, choices: tuple[str, ...]) -> CliError:
    """same JSON usage error argparse raised for an unsupported --format value."""
    listed = ", ".join(str(c) for c in choices)
    suggestion = closest_match(fmt, list(choices))
    if command in EXAMPLES:
        example = EXAMPLES[command].splitlines()[1].strip()
    else:
        example = "aed brief --help"
    return CliError(
        f"argument --format: invalid choice: {fmt!r} (choose from {listed})",
        valid_options=tuple(choices),
        suggestion=suggestion if suggestion != fmt else "",
        example=example,
        command=command,
        code=2,
    )


def _check_output_format(args: Any) -> None:
    """report conflicting format flags before rejecting an unsupported --format value.

    argparse no longer enforces --format choices, so a known format this subcommand
    does not support (mermaid on a text-only subcommand) is checked here, after the
    conflict check. An unknown value stays an invalid choice even with --md or --json.
    """
    choices = getattr(args, "format_choices", None)
    if choices is None:
        return
    command = getattr(args, "command", "") or ""
    fmt = getattr(args, "format", None)
    if fmt is not None and fmt not in choices and fmt not in KNOWN_FORMATS:
        raise _invalid_format_choice(command, fmt, choices)
    _output_format(args)
    if fmt is not None and fmt not in choices:
        raise _invalid_format_choice(command, fmt, choices)


def _output_format(args: Any) -> str:
    """resolve the output format from --format, --md and --json (md means markdown).

    Flags that agree (for example --format json --json) are fine. Flags that name
    different formats are a usage error (exit 2) instead of a silent precedence pick.
    With no format flag, the subcommand default applies.
    """
    requested: list[tuple[str, str]] = []
    fmt = getattr(args, "format", None)
    if fmt is not None:
        requested.append((f"--format {fmt}", _normalize_format(fmt)))
    if getattr(args, "md", False):
        requested.append(("--md", "markdown"))
    if getattr(args, "json", False):
        requested.append(("--json", "json"))
    if len({name for _flag, name in requested}) > 1:
        given = " ".join(flag for flag, _name in requested)
        command = getattr(args, "command", "") or ""
        prefix = f"aed {command}" if command else "aed"
        raise CliError(
            f"conflicting output format flags: {given}; pass only one of --format, --md, --json",
            valid_options=("--format", "--md", "--json"),
            suggestion=requested[-1][0],
            example=f"{prefix} {requested[-1][0]}",
            command=command,
        )
    if requested:
        return requested[0][1]
    return _normalize_format(getattr(args, "format_default", "markdown"))


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-dir", default=None, help="Data directory (overrides $AED_DATA_DIR, default: .aed-data).")
    p.add_argument("--config", default=None, help="Path to aed.toml (overrides $AED_CONFIG, default: <data-dir>/aed.toml).")


def build_parser() -> SelfDescribingParser:
    root = SelfDescribingParser(
        prog="aed",
        description="Declarative agent token efficiency and priors review dashboard (zero-skill CLI).",
        epilog=f"{PRECEDENCE_NOTE}\n\nexamples:\n  aed init\n  aed refresh\n  aed brief\n  aed priors-review\n  aed render --format mermaid",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    root.add_argument("--version", action="version", version=f"aed {__version__}")
    _add_common_flags(root)

    sub = root.add_subparsers(dest="command", metavar="COMMAND")

    def add_cmd(name: str) -> SelfDescribingParser:
        p = sub.add_parser(
            name,
            help=DESCRIPTIONS[name],
            description=DESCRIPTIONS[name],
            epilog=f"{PRECEDENCE_NOTE}\n\n{EXAMPLES[name]}",
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        p.command_name = name
        _add_common_flags(p)
        return p  # type: ignore[return-value]

    p_init = add_cmd("init")
    _add_output_format_flags(p_init, default="markdown", choices=TEXT_FORMATS)

    p_ref = add_cmd("refresh")
    p_ref.add_argument("--collector", default=None, help="Run only one named collector.")
    _add_output_format_flags(p_ref, default="markdown", choices=TEXT_FORMATS)

    p_mark = add_cmd("mark")
    p_mark.add_argument("--label", required=True, help="Short label for the change.")
    p_mark.add_argument("--project", default="all", help="Project or agent name (default: all).")
    p_mark.add_argument("--kind", default="other", choices=MARKER_KINDS, help=f"Change kind ({', '.join(MARKER_KINDS)}).")
    p_mark.add_argument("--at", default=None, help="ISO-8601 UTC timestamp (default: now).")
    p_mark.add_argument("--hypothesis", default="", help="Expected efficiency impact.")
    p_mark.add_argument("--ref", default="", help="Optional commit, PR or URL reference.")
    _add_output_format_flags(p_mark, default="markdown", choices=TEXT_FORMATS)

    p_brief = add_cmd("brief")
    p_brief.add_argument("--project", default=None, help="Filter to one project or agent.")
    _add_output_format_flags(p_brief, default="markdown", choices=TEXT_FORMATS)

    p_diff = add_cmd("diff")
    p_diff.add_argument("--marker", default=None, help="Marker id or label to diff around.")
    p_diff.add_argument("--since", default=None, help="ISO-8601 UTC split timestamp.")
    p_diff.add_argument("--window", default=None, help="Half-window duration around split (e.g. 24h, 7d).")
    p_diff.add_argument("--project", default=None, help="Filter to one project or agent.")
    p_diff.add_argument(
        "--aggregation",
        default=None,
        choices=("event_sum", "cumulative_gauge"),
        help="override metric aggregation mode (event_sum or cumulative_gauge with reset handling).",
    )
    _add_output_format_flags(p_diff, default="markdown", choices=TEXT_FORMATS)

    p_drags = add_cmd("drags")
    p_drags.add_argument("--project", default=None, help="Filter to one project or agent.")
    p_drags.add_argument("--metric", default=None, help="Filter to one metric.")
    p_drags.add_argument("--limit", type=int, default=None, help="Maximum rows to display.")
    _add_output_format_flags(p_drags, default="markdown", choices=TEXT_FORMATS)

    p_ent = add_cmd("entities")
    p_ent.add_argument("--entity", default=None, help="Filter to one entity id or label.")
    p_ent.add_argument("--since", default=None, help="Only include points on or after ISO-8601 UTC timestamp.")
    _add_output_format_flags(p_ent, default="markdown", choices=TEXT_FORMATS)

    p_priors = add_cmd("priors-review")
    p_priors.add_argument("--agent", default=None, help="Filter to one agent id, label or project.")
    p_priors.add_argument("--since", default=None, help="Only include metrics on or after ISO-8601 UTC timestamp.")
    p_priors.add_argument("--skills-dir", action="append", default=[], help="Extra skill file or directory glob to scan.")
    p_priors.add_argument("--priors-path", action="append", default=[], help="Extra persona/memory/routine file or glob to scan.")
    p_priors.add_argument("--retire", default=None, help="Evaluate zero-skill retirement gate for one skill file path.")
    p_priors.add_argument("--help-cmd", default=None, help="Command to capture tool --help output for --retire (e.g. 'aed --help').")
    p_priors.add_argument("--ab-results", default=None, help="JSON file with paired cold A/B results for --retire.")
    p_priors.add_argument("--persist", action="store_true", help="Save finding IDs to priors-state.json for new/persisting/fixed tracking.")
    _add_output_format_flags(p_priors, default="markdown", choices=REPORT_FORMATS)
    p_priors.add_argument("--out", default=None, help="Write rendered output to a file path.")
    p_priors.add_argument(
        "--classifier-mode",
        default="shadow",
        choices=("off", "shadow"),
        help=(
            "starter classifier rollout mode (default: shadow; fail-open and non-blocking, and --classifier-mode off disables shadow logging). shadow logs aed_priors_triage "
            "plus the aed_priors_dup_conflict, aed_memory_decay and aed_proxy_vs_outcome candidates "
            "without changing findings. Rollout order is shadow -> active -> default; "
            "only off and shadow are available. The classifier is a recall-biased pre-filter: "
            "prefer false positives over missed anti-rules or replaceable prose."
        ),
    )
    p_priors.add_argument(
        "--shadow-log",
        default=None,
        help="JSONL path for --classifier-mode shadow (default: <data-dir>/shadow/aed_priors_triage.jsonl).",
    )

    p_ren = add_cmd("render")
    _add_output_format_flags(p_ren, default="mermaid", choices=RENDER_FORMATS)
    p_ren.add_argument("--project", default=None, help="Filter to one project or agent.")
    p_ren.add_argument("--out", default=None, help="Write report to a file path instead of stdout.")

    p_ses = add_cmd("sessions")
    p_ses.add_argument("--transcript", action="append", default=[], help="transcript file, directory or glob (repeatable; default: configured transcripts collectors).")
    p_ses.add_argument("--project", default=None, help="filter to one project or agent.")
    p_ses.add_argument("--idle-minutes", type=float, default=None, help="idle gap in minutes that can expire a prompt cache (default 5; gap must be longer).")
    p_ses.add_argument("--min-cache-write-tokens", type=float, default=None, help="minimum cache_write tokens on the post-idle turn to flag a rewrite (default 1).")
    p_ses.add_argument("--idle-max-cache-hit-ratio", type=float, default=None, help="maximum cache-hit ratio on the post-idle turn to call it a cold rewrite (default 0.5).")
    p_ses.add_argument("--livelock-repeats", type=int, default=None, help="consecutive failures of the same tool that count as a livelock (default 3, minimum 2).")
    p_ses.add_argument("--compaction-cache-hit-drop", type=float, default=None, help="cache-hit ratio drop after compaction that counts as a cliff (default 0.30).")
    p_ses.add_argument("--compaction-spike-ratio", type=float, default=None, help="input-token ratio after vs before compaction that counts as a spike (default 1.5).")
    _add_output_format_flags(p_ses, default="markdown", choices=REPORT_FORMATS, lower=True)
    p_ses.add_argument("--out", default=None, help="write rendered output to a file path.")
    p_ses.add_argument(
        "--classifier-mode",
        default="shadow",
        choices=("off", "shadow"),
        help=(
            "starter classifier rollout mode (default: shadow; fail-open and non-blocking, and --classifier-mode off disables shadow logging). shadow logs aed_turn_steering "
            "plus the aed_semantic_thrash, aed_skill_relevance, aed_cli_error_quality, "
            "aed_rework_attribution and aed_task_complexity candidates "
            "without changing session diagnostics. Rollout order is shadow -> active -> default; "
            "only off and shadow are available. The classifier is a recall-biased correction filter: "
            "prefer false positives over missed corrections."
        ),
    )
    p_ses.add_argument(
        "--shadow-log",
        default=None,
        help="JSONL path for --classifier-mode shadow (default: <data-dir>/shadow/aed_turn_steering.jsonl).",
    )

    p_cost = add_cmd("cost")
    p_cost.add_argument("--project", default=None, help="filter to one project or agent.")
    p_cost.add_argument("--since", default=None, help="only include spend and outcomes on or after ISO-8601 UTC timestamp.")
    p_cost.add_argument("--spend-metric", action="append", default=[], help="history metric that records token or usage spend (repeatable; default: tokens, input_tokens, output_tokens, total_tokens, token_spend, usage_spend, weighted_cost, cost).")
    p_cost.add_argument("--card-metric", action="append", default=[], help="history metric that counts completed cards (repeatable; default: completed_cards, cards_completed, cards_done, closed_cards).")
    p_cost.add_argument("--pr-metric", action="append", default=[], help="history metric that counts merged PRs (repeatable; default: merged_prs).")
    p_cost.add_argument("--remeasure-metric", action="append", default=[], help="history metric that counts passed remeasures (repeatable; default: passed_remeasures, remeasures_passed, remeasure_passed, remeasure_pass).")
    p_cost.add_argument("--no-transcripts", action="store_true", help="Do not fall back to transcript usage for spend when history has no spend points.")
    p_cost.add_argument(
        "--aggregation",
        default=None,
        choices=("event_sum", "cumulative_gauge"),
        help="spend aggregation mode override (event_sum or cumulative_gauge with reset handling).",
    )
    p_cost.add_argument(
        "--include-merged-prs",
        action="store_true",
        help="opt in to folding merged_prs into verified_outcomes (excluded by default as a diagnostic proxy).",
    )
    p_cost.add_argument(
        "--no-estimate",
        action="store_true",
        help="disable deterministic token estimation fallback when transcripts have no raw usage fields.",
    )
    p_cost.add_argument(
        "--chars-per-token",
        type=float,
        default=4.0,
        help="characters per token for deterministic token estimation fallback (default: 4.0).",
    )
    _add_output_format_flags(p_cost, default="markdown", choices=TEXT_FORMATS)

    p_ing = add_cmd("ingest")
    p_ing.add_argument("--source", default=None, help="Run only one named [[ingest]] source from aed.toml.")
    p_ing.add_argument("--type", default=None, choices=("github", "regex", "csv", "jsonl", "jsonl_map", "command"), help="Ad-hoc ingest adapter type. jsonl, jsonl_map, csv, and regex read complete final records without a trailing newline and hold incomplete final records for a later read.")
    p_ing.add_argument("--kind", default="outcome", choices=("outcome", "spend", "cli_event", "ci_run"), help="canonical record kind (default: outcome).")
    p_ing.add_argument("--path", default=None, help="input file path for regex, csv, jsonl, or jsonl_map adapters.")
    p_ing.add_argument("--pattern", default=None, help="named-group regex pattern for --type regex.")
    p_ing.add_argument("--delimiter", default=",", help="delimiter for --type csv (default: ',').")
    p_ing.add_argument("--command", dest="ingest_command", default=None, help="shell command emitting JSONL on stdout for --type command.")
    p_ing.add_argument("--project", default="default", help="project name for ad-hoc ingest (default: default).")
    p_ing.add_argument("--repo", default="", help="owner/repo for --type github.")
    p_ing.add_argument("--output", default=None, help="optional output JSONL path (default: <data-dir>/<kind>s.jsonl).")
    _add_output_format_flags(p_ing, default="markdown", choices=TEXT_FORMATS)

    p_tel = add_cmd("telemetry")
    p_tel.add_argument("--path", action="append", default=[], help="CLI telemetry JSONL path or glob (repeatable; also reads [telemetry].paths and AED_TELEMETRY_PATH).")
    p_tel.add_argument("--since", default=None, help="only include events on or after ISO-8601 UTC timestamp.")
    p_tel.add_argument("--agent", default=None, help="filter to one agent or project.")
    p_tel.add_argument("--top-failures", type=int, default=None, help="number of top (command_family, exit_code) pairs to show.")
    _add_output_format_flags(p_tel, default="markdown", choices=TEXT_FORMATS)

    p_exp = add_cmd("export")
    p_exp.add_argument("--out", default=None, help="Output path for latest.json (default: <data-dir>/latest.json).")
    _add_output_format_flags(p_exp, default="markdown", choices=TEXT_FORMATS)

    return root


def _write_or_print(text: str, out_path: str | None) -> None:
    if out_path:
        dest = Path(out_path).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        print(str(dest))
    else:
        sys.stdout.write(text)


def _run(args: argparse.Namespace) -> int:
    if not args.command:
        raise CliError(
            "missing subcommand",
            valid_options=COMMANDS,
            suggestion="brief",
            example="aed brief --help",
        )

    data_dir = resolve_data_dir(args.data_dir)
    config_path = resolve_config_path(args.config, data_dir)
    registry = CollectorRegistry()
    store = JsonlMetricStore(data_dir)

    if args.command == "init":
        store.ensure_dir()
        if not config_path.exists():
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(STARTER_CONFIG, encoding="utf-8")
            wrote = True
            message = f"initialized {data_dir} and wrote starter config: {config_path}"
        else:
            wrote = False
            message = f"data dir ready: {data_dir} (kept existing config: {config_path})"
        if _output_format(args) == "json":
            sys.stdout.write(
                JsonViewRenderer().render(
                    "init",
                    {
                        "data_dir": str(data_dir),
                        "config_path": str(config_path),
                        "config_written": wrote,
                        "message": message,
                    },
                )
            )
        else:
            print(message)
        return 0

    if args.command == "priors-review" and args.retire:
        skill_path = Path(args.retire).expanduser()
        if not skill_path.exists():
            raise CliError(
                f"skill file not found: {skill_path}",
                example="aed priors-review --retire ./skills/my-tool.md --help-cmd 'my-tool --help' --json",
                command="priors-review",
            )
        help_cmd = tuple(shlex.split(args.help_cmd)) if args.help_cmd else None
        ab_data = None
        if args.ab_results:
            ab_path = Path(args.ab_results).expanduser()
            if not ab_path.exists():
                raise CliError(
                    f"ab-results file not found: {ab_path}",
                    example="aed priors-review --retire ./skills/my-tool.md --ab-results ./ab.json --json",
                    command="priors-review",
                )
            ab_data = json.loads(ab_path.read_text(encoding="utf-8"))
        gate = evaluate_retirement(skill_path, help_command=help_cmd, ab_results=ab_data)
        fmt = _output_format(args)
        if fmt == "json":
            out = JsonViewRenderer().render("retire", gate)
        else:
            out = AgentMarkdownRenderer().render("retire", gate)
        _write_or_print(out, args.out)
        return 0

    allow_missing = args.command in ("brief", "drags", "diff", "entities", "priors-review", "render", "export", "mark", "sessions", "cost", "ingest", "telemetry")
    config = load_config(config_path, data_dir, known_types=registry.types(), allow_missing=allow_missing)

    if args.command == "refresh":
        outcome = RefreshService(config, store, registry).refresh(collector_name=args.collector)
        renderer = JsonViewRenderer() if _output_format(args) == "json" else AgentMarkdownRenderer()
        sys.stdout.write(renderer.render("refresh", outcome.to_dict()))
        return 1 if outcome.collectors_failed and outcome.points_added == 0 else 0

    if args.command == "mark":
        markers = store.read_markers()
        mid = f"m{len(markers) + 1}"
        ts = parse_time(args.at) if args.at else now_utc()
        marker = ExperimentMarker(
            id=mid,
            ts=ts,
            project=args.project,
            label=args.label,
            kind=args.kind,
            hypothesis=args.hypothesis,
            ref=args.ref,
        )
        store.append_marker(marker)
        if _output_format(args) == "json":
            sys.stdout.write(JsonViewRenderer().render("mark", marker.to_dict()))
        else:
            print(f"recorded marker {marker.id} ({marker.kind}) at {iso(marker.ts)}: {marker.label}")
        return 0

    history = store.read_history()
    markers = store.read_markers()
    state = store.load_state()

    if args.command == "brief":
        summary = build_summary(
            config,
            history,
            markers,
            state_last_refresh=state.last_refresh,
            project=args.project,
        )
        sessions = analyze_sessions(config, project=args.project)
        summary["sessions"] = sessions
        t_paths = list(config.telemetry.paths)
        default_cli_file = data_dir / "cli_events.jsonl"
        if default_cli_file.exists():
            t_paths.append(str(default_cli_file))
        cli_events, cli_dupes, cli_warns = load_cli_events(
            t_paths, agent=args.project, include_env=True
        )
        if cli_events:
            groups = [
                AdoptionGroup(name=g.name, preferred=g.preferred, raw=g.raw, agent=g.agent)
                for g in config.adoption
            ]
            summary["cli_telemetry"] = compute_cli_telemetry_rollup(
                cli_events,
                groups,
                top_failures=config.telemetry.top_failures,
                skipped_duplicates=cli_dupes,
                warnings=cli_warns,
            )
        ci_paths = list(config.ci.paths)
        default_ci_file = data_dir / "ci_runs.jsonl"
        if default_ci_file.exists():
            ci_paths.append(str(default_ci_file))
        if ci_paths:
            ci_runs, _ = load_ci_runs(ci_paths, project=args.project)
            if ci_runs:
                summary["ci_metrics"] = summarize_ci_runs(ci_runs)
        status = optional_features_status(config)
        if status:
            summary["optional_features_status"] = status
        if _output_format(args) == "json":
            sys.stdout.write(JsonViewRenderer().render("brief", summary))
        else:
            text = AgentMarkdownRenderer().render("brief", summary)
            if sessions["sessions_scanned"]:
                text = text.rstrip("\n") + "\n" + "\n".join(render_sessions_section(sessions)) + "\n"
            if status:
                text = text.rstrip("\n") + "\n- " + status + "\n"
            sys.stdout.write(text)
        return 0

    if args.command == "drags":
        drags = TopDragsAnalyzer(config).analyze(
            current_points(history),
            markers,
            project=args.project,
            metric=args.metric,
            limit=args.limit,
        )
        rows = [d.to_dict() for d in drags]
        renderer = JsonViewRenderer() if _output_format(args) == "json" else AgentMarkdownRenderer()
        sys.stdout.write(
            renderer.render("drags", rows, meta={"project": args.project, "metric": args.metric})
        )
        return 0

    if args.command == "diff":
        if not args.marker and not args.since:
            raise CliError(
                "diff requires --marker or --since",
                valid_options=("--marker", "--since", "--window", "--project", "--format", "--md", "--json"),
                suggestion="--marker",
                example="aed diff --marker m1",
                command="diff",
            )
        chosen_marker = None
        if args.marker:
            for m in markers:
                if m.id == args.marker or m.label == args.marker:
                    chosen_marker = m
                    break
            if chosen_marker is None:
                valid_ids = [m.id for m in markers]
                raise CliError(
                    f"marker not found: {args.marker}",
                    valid_options=valid_ids,
                    suggestion=closest_match(args.marker, valid_ids),
                    example="aed mark --label 'baseline' --kind other",
                    command="diff",
                )
            split_ts = chosen_marker.ts
            proj = args.project or (None if chosen_marker.project == "all" else chosen_marker.project)
        else:
            split_ts = parse_time(args.since)
            proj = args.project
        win_label = args.window or config.diff_window
        dres = BeforeAfterDiffAnalyzer(config).analyze(
            current_points(history),
            markers,
            split_ts=split_ts,
            window=parse_duration(win_label),
            window_label=win_label,
            marker=chosen_marker,
            project=proj,
        )
        renderer = JsonViewRenderer() if _output_format(args) == "json" else AgentMarkdownRenderer()
        sys.stdout.write(renderer.render("diff", dres.to_dict()))
        return 0

    if args.command == "entities":
        since_dt = parse_time(args.since) if args.since else None
        report = EntityReportBuilder(config).build(history, entity_filter=args.entity, since=since_dt)
        renderer = JsonViewRenderer() if _output_format(args) == "json" else AgentMarkdownRenderer()
        sys.stdout.write(renderer.render("entities", report))
        return 0

    if args.command == "priors-review":
        since_dt = parse_time(args.since) if args.since else None
        statements: list[dict[str, Any]] = []
        shadow_on = getattr(args, "classifier_mode", "shadow") == "shadow"
        report = PriorsReviewAnalyzer(config, classifier_mode=args.classifier_mode).analyze(
            history,
            agent_filter=args.agent,
            since=since_dt,
            extra_skills=tuple(args.skills_dir),
            extra_priors=tuple(args.priors_path),
            persist_state=args.persist,
            statement_sink=statements if shadow_on else None,
        )
        fmt = _output_format(args)
        if fmt == "json":
            out = JsonViewRenderer().render("priors-review", report)
        elif fmt in ("mermaid", "markdown-mermaid"):
            out = MermaidReportRenderer().render("priors-review", report)
        else:
            out = AgentMarkdownRenderer().render("priors-review", report)
        _write_or_print(out, args.out)
        if shadow_on:
            hints: list[str | None] = []
            try:
                log_path = Path(args.shadow_log).expanduser() if args.shadow_log else default_shadow_path(data_dir, "aed_priors_triage")
                hint = run_shadow(
                    classifier="aed_priors_triage",
                    items=priors_shadow_items(statements, report.get("findings", [])),
                    log_path=log_path,
                )
                hints.append(hint)
                findings = report.get("findings", [])
                hint = run_promoted_shadow(
                    classifier="aed_priors_dup_conflict",
                    items=dup_conflict_items(statements, findings),
                    log_path=default_shadow_path(data_dir, "aed_priors_dup_conflict"),
                )
                hints.append(hint)
                for name, items in (
                    ("aed_memory_decay", memory_decay_items(statements)),
                ):
                    hint = run_candidate_shadow(
                        classifier=name,
                        items=items,
                        log_path=default_shadow_path(data_dir, name),
                    )
                    hints.append(hint)
                hint = run_proxy_vs_outcome_shadow(
                    items=proxy_vs_outcome_items(statements),
                    log_path=default_shadow_path(data_dir, "aed_proxy_vs_outcome"),
                )
                hints.append(hint)
            except Exception as exc:  # shadow logging is fail-open: never change output or exit code
                hints.append(f"shadow logging skipped: {type(exc).__name__}: {exc}; status-quo output is unchanged")
            for hint in consolidate_shadow_hints(hints):
                sys.stderr.write(hint + "\n")
        semantic = report.get("semantic_review", {})
        if semantic.get("status") == "error":
            sys.stderr.write(
                json.dumps(
                    {
                        "schema": "aed.error/1",
                        "command": "priors-review",
                        "error": "semantic_review_failed",
                        "semantic_review": semantic,
                        "hint": "fix or remove [priors.semantic_reviewer] in aed.toml; deterministic findings were still reported",
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            return 1
        return 0

    if args.command == "sessions":
        overrides = {
            "idle_minutes": args.idle_minutes,
            "min_cache_write_tokens": args.min_cache_write_tokens,
            "idle_max_cache_hit_ratio": args.idle_max_cache_hit_ratio,
            "livelock_repeats": args.livelock_repeats,
            "compaction_cache_hit_drop": args.compaction_cache_hit_drop,
            "compaction_spike_ratio": args.compaction_spike_ratio,
        }
        report = analyze_sessions(
            config,
            paths=list(args.transcript) or None,
            project=args.project,
            overrides=overrides,
            classifier_mode=args.classifier_mode,
        )
        fmt = _output_format(args)
        if fmt == "json":
            out = JsonViewRenderer().render("sessions", report)
        else:
            out = render_sessions_markdown(report, mermaid=fmt in ("mermaid", "markdown-mermaid"))
        _write_or_print(out, args.out)
        if getattr(args, "classifier_mode", "shadow") == "shadow":
            hints = []
            try:
                log_path = Path(args.shadow_log).expanduser() if args.shadow_log else default_shadow_path(data_dir, "aed_turn_steering")
                hint = run_shadow(
                    classifier="aed_turn_steering",
                    items=collect_session_turns(
                        config,
                        paths=list(args.transcript) or None,
                        project=args.project,
                    ),
                    log_path=log_path,
                )
                hints.append(hint)
                sessions = load_sessions(
                    config,
                    paths=list(args.transcript) or None,
                    project=args.project,
                )
                collected = collected_change_records(history, config, project=args.project)
                for name, items in (
                    ("aed_semantic_thrash", semantic_thrash_items(sessions)),
                    ("aed_skill_relevance", skill_relevance_items(sessions, skill_summaries_from_config(config))),
                    ("aed_cli_error_quality", cli_error_items(sessions)),
                    ("aed_task_complexity", task_complexity_items(sessions, collected)),
                ):
                    hint = run_candidate_shadow(
                        classifier=name,
                        items=items,
                        log_path=default_shadow_path(data_dir, name),
                    )
                    hints.append(hint)
                hint = run_promoted_shadow(
                    classifier="aed_rework_attribution",
                    items=rework_items(sessions, collected),
                    log_path=default_shadow_path(data_dir, "aed_rework_attribution"),
                )
                hints.append(hint)
            except Exception as exc:  # shadow logging is fail-open: never change output or exit code
                hints.append(f"shadow logging skipped: {type(exc).__name__}: {exc}; status-quo output is unchanged")
            for hint in consolidate_shadow_hints(hints):
                sys.stderr.write(hint + "\n")
        return 0

    if args.command == "telemetry":
        since_dt = parse_time(args.since) if args.since else None
        t_paths = list(args.path) + list(config.telemetry.paths)
        default_cli_file = data_dir / "cli_events.jsonl"
        if default_cli_file.exists():
            t_paths.append(str(default_cli_file))
        events, skipped_dupes, warns = load_cli_events(
            t_paths, since=since_dt, agent=args.agent, include_env=True
        )
        groups = [
            AdoptionGroup(name=g.name, preferred=g.preferred, raw=g.raw, agent=g.agent)
            for g in config.adoption
        ]
        top_n = args.top_failures or config.telemetry.top_failures
        rollup = compute_cli_telemetry_rollup(
            events,
            groups,
            top_failures=top_n,
            skipped_duplicates=skipped_dupes,
            warnings=warns,
        )
        if _output_format(args) == "json":
            sys.stdout.write(JsonViewRenderer().render("telemetry", rollup))
        else:
            sys.stdout.write(render_cli_telemetry_markdown(rollup))
        return 0

    if args.command == "ingest":
        from agent_efficiency_dashboard.config import IngestSourceConfig

        state_path = data_dir / "ingest_state.json"
        ingest_state: dict[str, dict[str, Any]] = {}
        if state_path.exists():
            try:
                ingest_state = json.loads(state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                ingest_state = {}

        sources: list[IngestSourceConfig] = []
        if args.type:
            sources.append(
                IngestSourceConfig(
                    name=_adhoc_cursor_name(args.type, args.path, args.ingest_command, args.repo),
                    type=args.type,
                    record_kind=args.kind,
                    path=args.path or "",
                    pattern=args.pattern or "",
                    delimiter=args.delimiter,
                    command=args.ingest_command or "",
                    project=args.project,
                    repo=args.repo,
                    output=args.output or "",
                )
            )
        else:
            sources = list(config.ingest_sources)
            if args.source:
                sources = [s for s in sources if s.name == args.source]
                if not sources:
                    raise CliError(
                        f"unknown ingest source '{args.source}'",
                        valid_options=tuple(s.name for s in config.ingest_sources),
                        command="ingest",
                    )

        ci_classifier: Any = None
        ci_load_warnings: list[str] = []
        if (
            any(s.record_kind == "ci_run" for s in sources)
            and config.classifier.mode in ("shadow", "active")
        ):
            from agent_efficiency_dashboard.adapters.classifier import build_classifier_from_spec

            try:
                ci_classifier = build_classifier_from_spec(config.classifier.to_spec())
            except Exception as exc:
                ci_load_warnings.append(
                    f"classifier unavailable ({type(exc).__name__}); using deterministic classification"
                )

        per_source: list[dict[str, Any]] = []
        total_added = 0
        total_dupes = 0
        total_errors = 0
        for src in sources:
            cursor = ingest_state.get(src.name)
            defaults = dict(src.defaults)
            if src.project and "project" not in defaults and src.record_kind in ("outcome", "spend", "ci_run"):
                defaults["project"] = src.project
            out_name = src.output or f"{src.record_kind}s.jsonl"
            out_path = Path(out_name) if Path(out_name).is_absolute() else (data_dir / out_name)

            if src.type == "github":
                adapter = GitHubForgeAdapter(
                    repo=src.repo or src.project,
                    reused_patterns=config.ci.reused_patterns,
                    reused_conclusions=config.ci.reused_conclusions,
                    classifier=ci_classifier,
                    classifier_mode=config.classifier.mode,
                    candidate_log_path=config.classifier.candidate_log or None,
                )
                ledger = DedupeLedger(cursor)
                if src.record_kind == "ci_run":
                    batch = adapter.fetch_ci_runs(src.project, cursor=cursor)
                    new_recs, skipped = ledger.filter_new(batch.records, default_record_id)
                else:
                    prs = adapter.fetch_pull_requests(src.project, cursor=cursor)
                    rels = adapter.fetch_releases(src.project, cursor=prs.cursor)
                    issues = adapter.fetch_issues(src.project, cursor=rels.cursor)
                    combined = list(prs.records) + list(rels.records) + list(issues.records)
                    new_recs, skipped = ledger.filter_new(combined, default_record_id)
                    batch = issues
                added = append_jsonl_records(out_path, new_recs)
                next_cur = dict(batch.cursor)
                next_cur["seen_ids"] = ledger.to_cursor()["seen_ids"]
                ingest_state[src.name] = next_cur
                parse_errors = 0
                warns = list(batch.warnings)
                if src.record_kind == "ci_run":
                    warns.extend(ci_load_warnings)
            else:
                if src.type == "regex":
                    ing = RegexLogIngestAdapter(
                        pattern=src.pattern,
                        record_kind=src.record_kind,
                        field_map=src.field_map,
                        defaults=defaults,
                    )
                    target: str | Path = src.path
                elif src.type == "csv":
                    ing = CsvIngestAdapter(
                        record_kind=src.record_kind,
                        delimiter=src.delimiter,
                        field_map=src.field_map,
                        defaults=defaults,
                    )
                    target = src.path
                elif src.type == "jsonl_map":
                    ing = JsonlFieldMapIngestAdapter(
                        record_kind=src.record_kind,
                        field_map=src.field_map,
                        defaults=defaults,
                    )
                    target = src.path
                elif src.type == "command":
                    ing = CommandIngestAdapter(
                        record_kind=src.record_kind,
                        field_map=src.field_map,
                        defaults=defaults,
                        timeout_s=src.timeout_s,
                    )
                    target = src.command
                else:
                    ing = JsonlIngestAdapter(record_kind=src.record_kind)
                    target = src.path
                res = ing.ingest(target, cursor=cursor)
                records = res.records
                if src.record_kind == "ci_run":
                    from dataclasses import replace

                    from agent_efficiency_dashboard.adapters.github_forge import (
                        apply_ci_reuse,
                        classify_ci_run,
                    )
                    from agent_efficiency_dashboard.config import CiConfig
                    from agent_efficiency_dashboard.schemas.records import CiRunRecord

                    custom_reuse = (
                        config.ci.reused_patterns != CiConfig.reused_patterns
                        or config.ci.reused_conclusions != CiConfig.reused_conclusions
                    )
                    processed = []
                    for rec in records:
                        if isinstance(rec, CiRunRecord):
                            if custom_reuse and not rec.reused_or_skipped and apply_ci_reuse(
                                rec, config.ci.reused_conclusions, config.ci.reused_patterns
                            ):
                                rec = replace(rec, reused_or_skipped=True)
                            if ci_classifier is not None and "classifier_verdict" not in rec.dims:
                                rec = classify_ci_run(
                                    rec,
                                    classifier=ci_classifier,
                                    classifier_mode=config.classifier.mode,
                                    candidate_log_path=config.classifier.candidate_log or None,
                                )
                        processed.append(rec)
                    records = processed
                added = append_jsonl_records(out_path, records)
                ingest_state[src.name] = res.cursor
                skipped = res.skipped_duplicates
                parse_errors = res.parse_errors
                warns = list(res.warnings)
                if src.record_kind == "ci_run":
                    warns.extend(ci_load_warnings)

            total_added += added
            total_dupes += skipped
            total_errors += parse_errors
            per_source.append(
                {
                    "name": src.name,
                    "type": src.type,
                    "record_kind": src.record_kind,
                    "added": added,
                    "skipped_duplicates": skipped,
                    "parse_errors": parse_errors,
                    "output": str(out_path),
                    "warnings": warns,
                }
            )

        data_dir.mkdir(parents=True, exist_ok=True)
        state_path.write_text(
            json.dumps(ingest_state, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        payload = {
            "sources_run": len(sources),
            "records_added": total_added,
            "skipped_duplicates": total_dupes,
            "parse_errors": total_errors,
            "per_source": per_source,
        }
        if _output_format(args) == "json":
            sys.stdout.write(JsonViewRenderer().render("ingest", payload))
        else:
            lines = [
                "# ingest summary",
                "",
                f"- sources run: {len(sources)}",
                f"- records added: {total_added} (duplicates skipped: {total_dupes}, parse errors: {total_errors})",
            ]
            if per_source:
                lines.extend(["", "| source | type | kind | added | dupes | errors |", "|---|---|---|---:|---:|---:|"])
                for row in per_source:
                    lines.append(
                        f"| {row['name']} | {row['type']} | {row['record_kind']} | {row['added']} | {row['skipped_duplicates']} | {row['parse_errors']} |"
                    )
            sys.stdout.write("\n".join(lines) + "\n")
        return 0

    if args.command == "cost":
        since_dt = parse_time(args.since) if args.since else None
        report = compute_cost_per_outcome(
            config,
            history,
            project=args.project,
            since=since_dt,
            spend_metrics=args.spend_metric,
            card_metrics=args.card_metric,
            pr_metrics=args.pr_metric,
            remeasure_metrics=args.remeasure_metric,
            transcripts=not args.no_transcripts,
            aggregation=args.aggregation,
            include_merged_prs=args.include_merged_prs,
            estimate_tokens=not args.no_estimate,
            chars_per_token=args.chars_per_token,
        )
        if _output_format(args) == "json":
            sys.stdout.write(JsonViewRenderer().render("cost", report))
        else:
            sys.stdout.write(render_cost_markdown(report))
        return 0

    if args.command == "render":
        payload = DashboardPayloadRenderer(config).build(
            history,
            markers,
            state_last_refresh=state.last_refresh,
        )
        if args.project:
            payload["summary"] = build_summary(
                config,
                history,
                markers,
                state_last_refresh=state.last_refresh,
                project=args.project,
            )
        sessions = analyze_sessions(config, project=args.project)
        payload["sessions"] = sessions
        t_paths = list(config.telemetry.paths)
        default_cli_file = data_dir / "cli_events.jsonl"
        if default_cli_file.exists():
            t_paths.append(str(default_cli_file))
        cli_events, cli_dupes, cli_warns = load_cli_events(
            t_paths, agent=args.project, include_env=True
        )
        if cli_events:
            groups = [
                AdoptionGroup(name=g.name, preferred=g.preferred, raw=g.raw, agent=g.agent)
                for g in config.adoption
            ]
            payload["cli_telemetry"] = compute_cli_telemetry_rollup(
                cli_events,
                groups,
                top_failures=config.telemetry.top_failures,
                skipped_duplicates=cli_dupes,
                warnings=cli_warns,
            )
        status = optional_features_status(config)
        if status:
            payload["optional_features_status"] = status
        fmt = _output_format(args)
        if fmt == "json":
            out = JsonViewRenderer().render("render", payload)
        elif fmt == "markdown":
            out = AgentMarkdownRenderer().render("brief", payload["summary"])
        else:
            out = MermaidReportRenderer().render("render", payload)
        if sessions["sessions_scanned"] and fmt != "json":
            out = out.rstrip("\n") + "\n" + "\n".join(render_sessions_section(sessions)) + "\n"
        if status and fmt != "json":
            out = out.rstrip("\n") + "\n- " + status + "\n"
        _write_or_print(out, args.out)
        return 0

    if args.command == "export":
        payload = DashboardPayloadRenderer(config).build(
            history,
            markers,
            state_last_refresh=state.last_refresh,
        )
        if args.out:
            dest = Path(args.out).expanduser()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
            written = str(dest)
        else:
            written = store.write_latest(payload)
        if _output_format(args) == "json":
            sys.stdout.write(JsonViewRenderer().render("export", {"path": written, "payload": payload}))
        else:
            print(written)
        return 0

    raise CliError(f"unknown command: {args.command}", valid_options=COMMANDS)


def _reject_unsupported_format_in(
    parser: argparse.ArgumentParser, tokens: list[str], exc: CliError
) -> None:
    """when another parse error fired, still reject an unsupported --format first.

    argparse used to reject a bad --format choice while reading options, before it
    reported unrecognized arguments. If the early parse failed for another reason
    and the tokens name a known format the subcommand does not support, report the
    invalid choice instead, matching the old order.
    """
    if "invalid choice" in exc.message or not tokens or tokens[0] not in COMMANDS:
        raise exc
    sub = None
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            sub = action.choices.get(tokens[0])
    if sub is None:
        raise exc
    fmt_action = next((a for a in sub._actions if "--format" in a.option_strings), None)
    if fmt_action is None:
        raise exc
    choices = tuple(sub.get_default("format_choices") or ())
    values: list[str] = []
    for i, tok in enumerate(tokens):
        if tok == "--format" and i + 1 < len(tokens):
            values.append(tokens[i + 1])
        elif tok.startswith("--format="):
            values.append(tok.split("=", 1)[1])
    for value in values:
        if value in KNOWN_FORMATS and value not in choices:
            raise _invalid_format_choice(tokens[0], value, choices)
    raise exc


def _check_output_format_early(parser: argparse.ArgumentParser, argv: list[str] | None) -> None:
    """run the format checks where argparse used to reject --format choices.

    argparse reports a bad choice while reading options, before it reports a missing
    required option (for example mark without --label). Parsing once with required
    options relaxed keeps that order; the real parse below still reports them.
    Help and version requests exit during parsing, so they skip this pass.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    if any(tok in ("-h", "--help", "--version") for tok in tokens):
        return
    # only a format this subcommand may not support needs the early pass; every other
    # format error keeps its old place after argparse finishes.
    if not any(tok in ("mermaid", "markdown-mermaid") or tok.endswith(("=mermaid", "=markdown-mermaid")) for tok in tokens):
        return
    relaxed = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                relaxed.extend(a for a in sub._actions if a.required)
        elif action.required:
            relaxed.append(action)
    for action in relaxed:
        action.required = False
    try:
        args = parser.parse_args(tokens)
    except CliError as exc:
        _reject_unsupported_format_in(parser, tokens, exc)
        return
    finally:
        for action in relaxed:
            action.required = True
    _check_output_format(args)



def _adhoc_cursor_name(
    ingest_type: str,
    path: str | None,
    command: str | None,
    repo: str | None,
) -> str:
    """stable ad-hoc ingest cursor key, isolated per resolved source."""
    identity = ""
    if ingest_type in ("jsonl", "jsonl_map", "csv", "regex") and path:
        identity = str(Path(path).expanduser().resolve())
    elif ingest_type == "command" and command:
        identity = command
    elif ingest_type == "github" and repo:
        identity = repo
    if not identity:
        return f"cli-{ingest_type}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"cli-{ingest_type}-{digest}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    command = ""
    try:
        _check_output_format_early(parser, argv)
        args = parser.parse_args(argv)
        command = args.command or ""
        return _run(args)
    except CliError as exc:
        sys.stderr.write(
            format_cli_error_json(
                error=exc.message,
                valid_options=exc.valid_options,
                suggestion=exc.suggestion,
                example=exc.example,
                command=exc.command,
            )
        )
        return exc.code
    except (ConfigError, CollectorError, TimeParseError) as exc:
        valid = getattr(exc, "valid_options", ())
        suggestion = getattr(exc, "suggestion", "")
        fallback = f"aed {command} --help" if command in COMMANDS else "aed --help"
        example = getattr(exc, "next_command", "") or fallback
        sys.stderr.write(
            format_cli_error_json(
                error=str(exc),
                valid_options=valid,
                suggestion=suggestion,
                example=example,
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
