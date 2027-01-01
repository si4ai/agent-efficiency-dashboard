"""Declarative aed.toml loader and validation with self-correcting error hints."""

from __future__ import annotations

import difflib
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

from agent_efficiency_dashboard.domain.models import DIRECTIONS

DEFAULT_DATA_DIR = ".aed-data"
BUILTIN_TYPES = ("jsonl", "csv", "command", "transcripts", "command_logs")

TOP_KEYS = {"data_dir", "defaults", "metrics", "collectors", "entities", "overall", "priors", "sessions", "ingest", "telemetry", "adoption", "ci", "classifier"}
DEFAULTS_KEYS = {"regression_threshold_pct", "diff_window", "min_samples", "drag_limit"}
METRIC_KEYS = {"direction", "unit", "regression_threshold_pct", "drag", "description", "aggregation"}
AGGREGATION_MODES = ("event_sum", "cumulative_gauge")
INGEST_KEYS = {"name", "type", "record_kind", "path", "pattern", "delimiter", "field_map", "defaults", "command", "project", "repo", "timeout_s", "output"}
INGEST_TYPES = ("github", "regex", "csv", "jsonl", "jsonl_map", "command")
TELEMETRY_KEYS = {"paths", "top_failures"}
ADOPTION_KEYS = {"name", "preferred", "raw", "agent"}
CI_KEYS = {"paths", "reused_patterns", "reused_conclusions"}
CLASSIFIER_KEYS = {"type", "command", "url", "token_env", "plugin", "timeout_s", "mode", "candidate_log"}
CLASSIFIER_MODES = ("off", "shadow", "active")
COLLECTOR_KEYS = {
    "name",
    "type",
    "project",
    "project_field",
    "project_map",
    "path",
    "command",
    "records",
    "timeout_s",
    "id_field",
    "cursor_field",
    "timestamp_field",
    "observed_at",
    "dims",
    "where",
    "metrics",
    "aggregate",
    "env",
    "token_command",
    "token_env",
    "poll_pattern",
    "over_bytes_threshold",
    "sqlite_path",
}
WHERE_KEYS = {"field", "equals", "not_equals", "in", "not_in"}
METRIC_SPEC_KEYS = {
    "name",
    "field",
    "duration_from",
    "duration_to",
    "equals",
    "not_equals",
    "gt",
    "unit",
    "scale",
}
AGGREGATE_KEYS = {"metric", "group_by", "unit"}
ENTITY_KEYS = {"id", "label", "kind", "project", "outcomes", "note"}
OUTCOME_KEYS = {"id", "label", "metric", "stat", "direction", "unit", "project", "note"}
OVERALL_KEYS = {"id", "label", "metric", "stat", "direction", "unit", "note"}
ENTITY_KINDS = ("agent", "pipeline", "tool", "other")
STATS = ("sum", "mean", "median", "count", "latest")
PRIORS_KEYS = {
    "heavy_bytes_threshold",
    "recurring_error_threshold",
    "stale_days_threshold",
    "min_duplicate_line_chars",
    "min_samples",
    "loaded_not_used_lookahead",
    "window",
    "owners",
    "help_commands",
    "agents",
    "semantic_reviewer",
}
SEMANTIC_REVIEWER_KEYS = {"type", "command", "timeout_seconds", "env", "checks"}
SEMANTIC_REVIEWER_TYPES = ("none", "command")
SEMANTIC_REVIEW_CHECKS = (
    "conflicts",
    "paraphrased_duplicates",
    "anti_rules",
    "expired_premises",
    "proxies",
    "ladder_classification",
)
PRIORS_AGENT_KEYS = {"id", "label", "project", "personas", "memories", "skills", "routines"}



SESSION_KEYS = {
    "idle_minutes",
    "min_cache_write_tokens",
    "idle_max_cache_hit_ratio",
    "livelock_repeats",
    "compaction_cache_hit_drop",
    "compaction_spike_ratio",
    "weight_uncached",
    "weight_cache_write",
    "weight_cache_read",
    "oversized_output_chars",
    "context_window_tokens",
    "static_context_bytes",
    "rollup_parent",
    "poll_patterns",
}


@dataclass(frozen=True)
class SessionConfig:
    """[sessions]: thresholds for session diagnostics.

    Defaults are recall-biased discovery settings: idle_minutes 5 matches the
    common prompt-cache idle expiry window; livelock_repeats 3 matches the
    recurring-error threshold used by priors review. Weights are relative
    input-token cost units, not currency, and can be overridden per deployment.
    """

    idle_minutes: float = 5.0
    min_cache_write_tokens: float = 1.0
    idle_max_cache_hit_ratio: float = 0.5
    livelock_repeats: int = 3
    compaction_cache_hit_drop: float = 0.30
    compaction_spike_ratio: float = 1.5
    weight_uncached: float = 1.0
    weight_cache_write: float = 1.25
    weight_cache_read: float = 0.1
    oversized_output_chars: int = 4000
    context_window_tokens: int | None = None
    static_context_bytes: int | None = None
    rollup_parent: bool = True
    poll_patterns: tuple[str, ...] = ()

    def with_overrides(self, overrides: dict[str, Any]) -> "SessionConfig":
        data: dict[str, Any] = dict(self.to_dict())
        for key, value in overrides.items():
            if value is None:
                continue
            if key not in SESSION_KEYS:
                raise ConfigError(
                    f"unknown sessions override '{key}'",
                    valid_options=tuple(sorted(SESSION_KEYS)),
                )
            data[key] = value
        return _session_from_dict(data, "sessions override")

    def to_dict(self) -> dict[str, Any]:
        return {
            "idle_minutes": self.idle_minutes,
            "min_cache_write_tokens": self.min_cache_write_tokens,
            "idle_max_cache_hit_ratio": self.idle_max_cache_hit_ratio,
            "livelock_repeats": self.livelock_repeats,
            "compaction_cache_hit_drop": self.compaction_cache_hit_drop,
            "compaction_spike_ratio": self.compaction_spike_ratio,
            "weight_uncached": self.weight_uncached,
            "weight_cache_write": self.weight_cache_write,
            "weight_cache_read": self.weight_cache_read,
            "oversized_output_chars": self.oversized_output_chars,
            "context_window_tokens": self.context_window_tokens,
            "static_context_bytes": self.static_context_bytes,
            "rollup_parent": self.rollup_parent,
            "poll_patterns": list(self.poll_patterns),
        }


def _session_from_dict(raw: dict[str, Any], where: str) -> SessionConfig:
    vals: dict[str, Any] = {}
    for key in sorted(SESSION_KEYS):
        if key not in raw:
            continue
        val = raw[key]
        if key == "rollup_parent":
            if not isinstance(val, bool):
                raise ConfigError(f"{where}.rollup_parent must be a boolean")
            vals[key] = val
            continue
        if key == "poll_patterns":
            if isinstance(val, (list, tuple)):
                vals[key] = tuple(str(x) for x in val if str(x).strip())
            elif val is None:
                vals[key] = ()
            else:
                raise ConfigError(f"{where}.poll_patterns must be a list of strings")
            continue
        if key in ("context_window_tokens", "static_context_bytes") and val is None:
            vals[key] = None
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ConfigError(f"{where}.{key} must be a number")
        if val < 0:
            raise ConfigError(f"{where}.{key} must be >= 0")
        vals[key] = val
    if "livelock_repeats" in vals:
        if int(vals["livelock_repeats"]) < 2 or float(vals["livelock_repeats"]) != int(vals["livelock_repeats"]):
            raise ConfigError(f"{where}.livelock_repeats must be an integer >= 2")
        vals["livelock_repeats"] = int(vals["livelock_repeats"])
    for key in ("oversized_output_chars", "context_window_tokens", "static_context_bytes"):
        if key in vals and vals[key] is not None:
            vals[key] = int(vals[key])
    for key in ("idle_max_cache_hit_ratio", "compaction_cache_hit_drop"):
        if key in vals and vals[key] > 1:
            raise ConfigError(f"{where}.{key} must be between 0 and 1")
    return SessionConfig(**vals)


def _parse_sessions(raw: Any) -> SessionConfig:
    if raw is None:
        return SessionConfig()
    if not isinstance(raw, dict):
        raise ConfigError("'sessions' must be a table")
    _check_keys(raw, SESSION_KEYS, "sessions")
    return _session_from_dict(raw, "sessions")



class ConfigError(Exception):
    """Configuration problem with a hint, valid options, and the next command to run."""

    def __init__(
        self,
        message: str,
        hint: str = "",
        next_command: str = "",
        valid_options: tuple[str, ...] = (),
        suggestion: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.next_command = next_command
        self.valid_options = valid_options
        self.suggestion = suggestion


@dataclass(frozen=True)
class OutcomeDef:
    id: str
    label: str
    metric: str | None = None
    stat: str = "sum"
    direction: str = "higher_is_better"
    unit: str = ""
    project: str | None = None
    note: str = ""


@dataclass(frozen=True)
class EntityDef:
    id: str
    label: str
    kind: str = "agent"
    project: str | None = None
    note: str = ""
    outcomes: tuple[OutcomeDef, ...] = ()


@dataclass(frozen=True)
class OverallDef:
    id: str
    label: str
    metric: str | None = None
    stat: str = "sum"
    direction: str = "lower_is_better"
    unit: str = ""
    note: str = ""


@dataclass(frozen=True)
class MetricDef:
    name: str
    direction: str = "lower_is_better"
    unit: str = ""
    regression_threshold_pct: float | None = None
    drag: bool = True
    description: str = ""
    aggregation: str = "event_sum"


@dataclass(frozen=True)
class IngestSourceConfig:
    name: str
    type: str
    record_kind: str = "outcome"
    path: str = ""
    pattern: str = ""
    delimiter: str = ","
    field_map: dict[str, str] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)
    command: str = ""
    project: str = "default"
    repo: str = ""
    timeout_s: float = 30.0
    output: str = ""


@dataclass(frozen=True)
class TelemetryConfig:
    paths: tuple[str, ...] = ()
    top_failures: int = 10


@dataclass(frozen=True)
class AdoptionConfig:
    name: str
    preferred: tuple[str, ...] = ()
    raw: tuple[str, ...] = ()
    agent: str = ""


@dataclass(frozen=True)
class CiConfig:
    paths: tuple[str, ...] = ()
    reused_patterns: tuple[str, ...] = ()
    reused_conclusions: tuple[str, ...] = ("skipped", "neutral")


@dataclass(frozen=True)
class ClassifierConfig:
    adapter_type: str = "deterministic"
    command: tuple[str, ...] = ()
    url: str = ""
    token_env: str = ""
    plugin: str = ""
    timeout_s: float = 30.0
    mode: str = "shadow"
    candidate_log: str = ""

    def to_spec(self) -> dict[str, Any]:
        return {
            "type": self.adapter_type,
            "command": list(self.command),
            "url": self.url,
            "token_env": self.token_env,
            "plugin": self.plugin,
            "timeout_s": self.timeout_s,
            "mode": self.mode,
            "candidate_log": self.candidate_log,
        }


@dataclass(frozen=True)
class WhereRule:
    field: str
    equals: Any = None
    not_equals: Any = None
    in_: tuple[Any, ...] | None = None
    not_in: tuple[Any, ...] | None = None

    def matches(self, record: dict[str, Any], getter: Any) -> bool:
        value = getter(record, self.field)
        if self.equals is not None and value != self.equals:
            return False
        if self.not_equals is not None and value == self.not_equals:
            return False
        if self.in_ is not None and value not in self.in_:
            return False
        if self.not_in is not None and value in self.not_in:
            return False
        return True


@dataclass(frozen=True)
class MetricSpec:
    name: str
    field: str | None = None
    duration_from: str | None = None
    duration_to: str | None = None
    equals: Any = None
    not_equals: Any = None
    gt: float | None = None
    unit: str = ""
    scale: float = 1.0


@dataclass(frozen=True)
class AggregateSpec:
    metric: str
    group_by: tuple[str, ...] = ()
    unit: str = "count"


@dataclass(frozen=True)
class CollectorConfig:
    name: str
    type: str
    project: str
    project_field: str | None = None
    project_map: dict[str, str] = field(default_factory=dict)
    path: str | None = None
    command: tuple[str, ...] | None = None
    records: str | None = None
    timeout_s: float = 30.0
    id_field: str | None = None
    cursor_field: str | None = None
    timestamp_field: str | None = None
    observed_at: bool = False
    dims: tuple[str, ...] = ()
    where: tuple[WhereRule, ...] = ()
    metrics: tuple[MetricSpec, ...] = ()
    aggregate: AggregateSpec | None = None
    env: dict[str, str] = field(default_factory=dict)
    token_command: tuple[str, ...] | None = None
    token_env: str = "GH_TOKEN"
    poll_pattern: str = ""
    over_bytes_threshold: int = 16384
    sqlite_path: str | None = None


@dataclass(frozen=True)
class PriorsAgentConfig:
    id: str
    label: str
    project: str
    personas: tuple[str, ...] = ()
    memories: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    routines: tuple[str, ...] = ()


@dataclass(frozen=True)
class SemanticReviewerConfig:
    """[priors.semantic_reviewer]: optional external semantic reviewer (hc or LLM script)."""

    type: str = "none"
    command: tuple[str, ...] = ()
    timeout_seconds: float = 60.0
    env: dict[str, str] = field(default_factory=dict)
    checks: tuple[str, ...] = SEMANTIC_REVIEW_CHECKS


@dataclass(frozen=True)
class PriorsConfig:
    heavy_bytes_threshold: int = 4096
    recurring_error_threshold: int = 3
    stale_days_threshold: int = 90
    min_duplicate_line_chars: int = 32
    min_samples: int = 3
    loaded_not_used_lookahead: int = 10
    window: str = ""
    owners: dict[str, str] = field(default_factory=dict)
    help_commands: dict[str, tuple[str, ...]] = field(default_factory=dict)
    agents: tuple[PriorsAgentConfig, ...] = ()
    semantic_reviewer: SemanticReviewerConfig = field(default_factory=SemanticReviewerConfig)


@dataclass(frozen=True)
class Config:
    data_dir: Path
    config_path: Path | None
    regression_threshold_pct: float = 20.0
    diff_window: str = "24h"
    min_samples: int = 3
    drag_limit: int = 10
    metrics: dict[str, MetricDef] = field(default_factory=dict)
    collectors: tuple[CollectorConfig, ...] = ()
    entities: tuple[EntityDef, ...] = ()
    overall: tuple[OverallDef, ...] = ()
    priors: PriorsConfig = field(default_factory=PriorsConfig)
    sessions: SessionConfig = field(default_factory=SessionConfig)
    ingest_sources: tuple[IngestSourceConfig, ...] = ()
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    adoption: tuple[AdoptionConfig, ...] = ()
    ci: CiConfig = field(default_factory=CiConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)

    def metric_def(self, name: str) -> MetricDef:
        return self.metrics.get(name, MetricDef(name=name))

    def threshold_for(self, metric_name: str) -> float:
        mdef = self.metric_def(metric_name)
        return (
            mdef.regression_threshold_pct
            if mdef.regression_threshold_pct is not None
            else self.regression_threshold_pct
        )

    def projects(self) -> list[str]:
        found: set[str] = set()
        for col in self.collectors:
            found.add(col.project)
            found.update(col.project_map.values())
        for ent in self.entities:
            if ent.project:
                found.add(ent.project)
        for ag in self.priors.agents:
            if ag.project:
                found.add(ag.project)
        return sorted(found)



STARTER_CONFIG = """# agent-efficiency-dashboard (aed) configuration.
# Edit collectors, entities, and priors, then run: aed refresh

[defaults]
regression_threshold_pct = 20.0
diff_window = "24h"
min_samples = 3
drag_limit = 10

[metrics.tool_calls]
direction = "lower_is_better"
unit = "calls"
description = "tool calls in transcripts"

[metrics.failed_results]
direction = "lower_is_better"
unit = "results"
description = "failed tool results"

[metrics.poll_calls]
direction = "lower_is_better"
unit = "calls"
description = "polling or waiting calls"

[metrics.repeat_calls]
direction = "lower_is_better"
unit = "calls"
description = "consecutive duplicate tool calls"

[metrics.skill_loads]
direction = "lower_is_better"
unit = "loads"
description = "skill loads"

[[overall]]
id = "tool_calls"
label = "tool calls"
metric = "tool_calls"
stat = "sum"
direction = "lower_is_better"
unit = "calls"

[[overall]]
id = "failed_results"
label = "failed results"
metric = "failed_results"
stat = "sum"
direction = "lower_is_better"
unit = "results"

# Example transcript collector (uncomment and point path at JSON/JSONL transcript files):
# [[collectors]]
# name = "agent-transcripts"
# type = "transcripts"
# project = "worker-alpha"
# path = "./transcripts/*.json"
"""


def _check_keys(data: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    if not unknown:
        return
    bad = unknown[0]
    close = difflib.get_close_matches(bad, sorted(allowed), n=1)
    suggestion = close[0] if close else ""
    hint = f"did you mean '{suggestion}'?" if suggestion else ""
    raise ConfigError(
        f"unknown key '{bad}' in {where}",
        hint=hint,
        valid_options=tuple(sorted(allowed)),
        suggestion=suggestion,
    )


def resolve_data_dir(cli_value: str | None) -> Path:
    if cli_value:
        return Path(cli_value).expanduser()
    env = os.environ.get("AED_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path(DEFAULT_DATA_DIR)


def resolve_config_path(cli_value: str | None, data_dir: Path) -> Path:
    if cli_value:
        return Path(cli_value).expanduser()
    env = os.environ.get("AED_CONFIG")
    if env:
        return Path(env).expanduser()
    return data_dir / "aed.toml"


def _parse_command(raw: Any, where: str) -> tuple[str, ...]:
    if isinstance(raw, str):
        parts = tuple(shlex.split(raw))
    elif isinstance(raw, list) and raw and all(isinstance(x, str) for x in raw):
        parts = tuple(raw)
    else:
        raise ConfigError(f"{where} must be a non-empty command string or list of strings")
    if not parts:
        raise ConfigError(f"{where} must not be empty")
    return parts


def _parse_where(items: Any, where: str) -> tuple[WhereRule, ...]:
    if items is None:
        return ()
    if not isinstance(items, list):
        raise ConfigError(f"'where' in {where} must be a list of tables")
    rules = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ConfigError(f"where[{idx}] in {where} must be a table")
        _check_keys(item, WHERE_KEYS, f"{where}.where[{idx}]")
        if "field" not in item:
            raise ConfigError(f"where[{idx}] in {where} requires 'field'")
        rules.append(
            WhereRule(
                field=str(item["field"]),
                equals=item.get("equals"),
                not_equals=item.get("not_equals"),
                in_=tuple(item["in"]) if "in" in item else None,
                not_in=tuple(item["not_in"]) if "not_in" in item else None,
            )
        )
    return tuple(rules)


def _parse_metric_specs(items: Any, where: str) -> tuple[MetricSpec, ...]:
    if items is None:
        return ()
    if not isinstance(items, list):
        raise ConfigError(f"'metrics' in {where} must be a list of tables")
    specs = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ConfigError(f"metrics[{idx}] in {where} must be a table")
        _check_keys(item, METRIC_SPEC_KEYS, f"{where}.metrics[{idx}]")
        if "name" not in item:
            raise ConfigError(f"metrics[{idx}] in {where} requires 'name'")
        specs.append(
            MetricSpec(
                name=str(item["name"]),
                field=str(item["field"]) if "field" in item else None,
                duration_from=str(item["duration_from"]) if "duration_from" in item else None,
                duration_to=str(item["duration_to"]) if "duration_to" in item else None,
                equals=item.get("equals"),
                not_equals=item.get("not_equals"),
                gt=float(item["gt"]) if "gt" in item else None,
                unit=str(item.get("unit", "")),
                scale=float(item.get("scale", 1.0)),
            )
        )
    return tuple(specs)


def _parse_aggregate(raw: Any, where: str) -> AggregateSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"'aggregate' in {where} must be a table")
    _check_keys(raw, AGGREGATE_KEYS, f"{where}.aggregate")
    if "metric" not in raw:
        raise ConfigError(f"aggregate in {where} requires 'metric'")
    gb = raw.get("group_by", [])
    if isinstance(gb, str):
        gb = [gb]
    return AggregateSpec(
        metric=str(raw["metric"]),
        group_by=tuple(str(x) for x in gb),
        unit=str(raw.get("unit", "count")),
    )


def _parse_collector(raw: dict[str, Any], idx: int, known_types: set[str]) -> CollectorConfig:
    where = f"collectors[{idx}]"
    _check_keys(raw, COLLECTOR_KEYS, where)
    for req in ("name", "type", "project"):
        if req not in raw or not str(raw[req]).strip():
            raise ConfigError(f"{where} requires '{req}'")
    ctype = str(raw["type"])
    if ctype not in known_types:
        close = difflib.get_close_matches(ctype, sorted(known_types), n=1)
        suggestion = close[0] if close else ""
        raise ConfigError(
            f"unknown collector type '{ctype}' in {where}",
            hint=f"did you mean '{suggestion}'?" if suggestion else "",
            valid_options=tuple(sorted(known_types)),
            suggestion=suggestion,
        )
    path = str(raw["path"]) if "path" in raw else None
    command = _parse_command(raw["command"], f"{where}.command") if "command" in raw else None
    token_command = (
        _parse_command(raw["token_command"], f"{where}.token_command")
        if "token_command" in raw
        else None
    )
    if ctype in ("jsonl", "csv", "transcripts") and not path:
        raise ConfigError(f"{where} of type '{ctype}' requires 'path'")
    if ctype == "command_logs" and not path and not raw.get("sqlite_path"):
        raise ConfigError(f"{where} of type 'command_logs' requires 'path' or 'sqlite_path'")
    if ctype == "command" and not command:
        raise ConfigError(f"{where} of type 'command' requires 'command'")

    metrics = _parse_metric_specs(raw.get("metrics"), where)
    aggregate = _parse_aggregate(raw.get("aggregate"), where)
    if ctype in ("jsonl", "csv", "command") and not metrics and aggregate is None:
        raise ConfigError(f"{where} requires at least one entry in 'metrics' or an 'aggregate' block")

    dims_raw = raw.get("dims", [])
    if isinstance(dims_raw, str):
        dims_raw = [dims_raw]
    return CollectorConfig(
        name=str(raw["name"]),
        type=ctype,
        project=str(raw["project"]),
        project_field=str(raw["project_field"]) if "project_field" in raw else None,
        project_map={str(k): str(v) for k, v in dict(raw.get("project_map", {})).items()},
        path=path,
        command=command,
        records=str(raw["records"]) if "records" in raw else None,
        timeout_s=float(raw.get("timeout_s", 30.0)),
        id_field=str(raw["id_field"]) if "id_field" in raw else None,
        cursor_field=str(raw["cursor_field"]) if "cursor_field" in raw else None,
        timestamp_field=str(raw["timestamp_field"]) if "timestamp_field" in raw else None,
        observed_at=bool(raw.get("observed_at", False)),
        dims=tuple(str(x) for x in dims_raw),
        where=_parse_where(raw.get("where"), where),
        metrics=metrics,
        aggregate=aggregate,
        env={str(k): str(v) for k, v in dict(raw.get("env", {})).items()},
        token_command=token_command,
        token_env=str(raw.get("token_env", "GH_TOKEN")),
        poll_pattern=str(raw.get("poll_pattern", "")),
        over_bytes_threshold=int(raw.get("over_bytes_threshold", 16384)),
        sqlite_path=str(raw["sqlite_path"]) if "sqlite_path" in raw else None,
    )


def _parse_overall(items: Any) -> tuple[OverallDef, ...]:
    if not items:
        return ()
    if not isinstance(items, list):
        raise ConfigError("'overall' must be a list of tables ([[overall]])")
    out = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ConfigError(f"overall[{idx}] must be a table")
        _check_keys(item, OVERALL_KEYS, f"overall[{idx}]")
        if "id" not in item or "label" not in item:
            raise ConfigError(f"overall[{idx}] requires 'id' and 'label'")
        stat = str(item.get("stat", "sum"))
        if stat not in STATS:
            raise ConfigError(
                f"invalid stat '{stat}' in overall[{idx}]",
                valid_options=STATS,
            )
        direction = str(item.get("direction", "lower_is_better"))
        if direction not in DIRECTIONS:
            raise ConfigError(
                f"invalid direction '{direction}' in overall[{idx}]",
                valid_options=DIRECTIONS,
            )
        out.append(
            OverallDef(
                id=str(item["id"]),
                label=str(item["label"]),
                metric=str(item["metric"]) if item.get("metric") else None,
                stat=stat,
                direction=direction,
                unit=str(item.get("unit", "")),
                note=str(item.get("note", "")),
            )
        )
    return tuple(out)


def _parse_entities(items: Any) -> tuple[EntityDef, ...]:
    if not items:
        return ()
    if not isinstance(items, list):
        raise ConfigError("'entities' must be a list of tables ([[entities]])")
    out = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ConfigError(f"entities[{idx}] must be a table")
        _check_keys(item, ENTITY_KEYS, f"entities[{idx}]")
        if "id" not in item or "label" not in item:
            raise ConfigError(f"entities[{idx}] requires 'id' and 'label'")
        kind = str(item.get("kind", "agent"))
        if kind not in ENTITY_KINDS:
            raise ConfigError(
                f"invalid kind '{kind}' in entities[{idx}]",
                valid_options=ENTITY_KINDS,
            )
        outcomes = []
        for oidx, oitem in enumerate(item.get("outcomes", [])):
            if not isinstance(oitem, dict):
                raise ConfigError(f"entities[{idx}].outcomes[{oidx}] must be a table")
            _check_keys(oitem, OUTCOME_KEYS, f"entities[{idx}].outcomes[{oidx}]")
            if "id" not in oitem or "label" not in oitem:
                raise ConfigError(f"entities[{idx}].outcomes[{oidx}] requires 'id' and 'label'")
            stat = str(oitem.get("stat", "sum"))
            if stat not in STATS:
                raise ConfigError(
                    f"invalid stat '{stat}' in entities[{idx}].outcomes[{oidx}]",
                    valid_options=STATS,
                )
            direction = str(oitem.get("direction", "higher_is_better"))
            if direction not in DIRECTIONS:
                raise ConfigError(
                    f"invalid direction '{direction}' in entities[{idx}].outcomes[{oidx}]",
                    valid_options=DIRECTIONS,
                )
            outcomes.append(
                OutcomeDef(
                    id=str(oitem["id"]),
                    label=str(oitem["label"]),
                    metric=str(oitem["metric"]) if oitem.get("metric") else None,
                    stat=stat,
                    direction=direction,
                    unit=str(oitem.get("unit", "")),
                    project=str(oitem["project"]) if oitem.get("project") else None,
                    note=str(oitem.get("note", "")),
                )
            )
        out.append(
            EntityDef(
                id=str(item["id"]),
                label=str(item["label"]),
                kind=kind,
                project=str(item["project"]) if item.get("project") else None,
                note=str(item.get("note", "")),
                outcomes=tuple(outcomes),
            )
        )
    return tuple(out)


def _str_tuple(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,)
    if isinstance(raw, list):
        return tuple(str(x) for x in raw)
    raise ConfigError("expected a path string or list of path strings")


def _parse_semantic_reviewer(raw: Any) -> SemanticReviewerConfig:
    if raw is None:
        return SemanticReviewerConfig()
    where = "priors.semantic_reviewer"
    if not isinstance(raw, dict):
        raise ConfigError(f"'{where}' must be a table ([{where}])")
    _check_keys(raw, SEMANTIC_REVIEWER_KEYS, where)
    rtype = str(raw.get("type", "command" if "command" in raw else "none"))
    if rtype not in SEMANTIC_REVIEWER_TYPES:
        raise ConfigError(
            f"invalid type '{rtype}' in {where}",
            hint='use type = "none" or type = "command"',
            valid_options=SEMANTIC_REVIEWER_TYPES,
        )
    command = _parse_command(raw["command"], f"{where}.command") if "command" in raw else ()
    if rtype == "command" and not command:
        raise ConfigError(
            f'{where}.command is required when type = "command"',
            hint='set command = ["hc", "review"] or another command that reads JSON on stdin',
        )
    timeout = raw.get("timeout_seconds", 60)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ConfigError(f"{where}.timeout_seconds must be a number > 0")
    env_raw = raw.get("env", {})
    if not isinstance(env_raw, dict) or not all(isinstance(v, (str, int, float, bool)) for v in env_raw.values()):
        raise ConfigError(f"{where}.env must be a table of string values")
    checks = _str_tuple(raw.get("checks")) if "checks" in raw else SEMANTIC_REVIEW_CHECKS
    bad = [c for c in checks if c not in SEMANTIC_REVIEW_CHECKS]
    if bad:
        raise ConfigError(
            f"unknown semantic check '{bad[0]}' in {where}.checks",
            valid_options=SEMANTIC_REVIEW_CHECKS,
        )
    return SemanticReviewerConfig(
        type=rtype,
        command=command,
        timeout_seconds=float(timeout),
        env={str(k): str(v) for k, v in env_raw.items()},
        checks=tuple(checks),
    )


def _parse_priors(raw: Any) -> PriorsConfig:
    if not raw:
        return PriorsConfig()
    if not isinstance(raw, dict):
        raise ConfigError("'priors' must be a table ([priors])")
    _check_keys(raw, PRIORS_KEYS, "priors")
    agents = []
    for idx, item in enumerate(raw.get("agents", [])):
        if not isinstance(item, dict):
            raise ConfigError(f"priors.agents[{idx}] must be a table")
        _check_keys(item, PRIORS_AGENT_KEYS, f"priors.agents[{idx}]")
        if "id" not in item:
            raise ConfigError(f"priors.agents[{idx}] requires 'id'")
        aid = str(item["id"])
        agents.append(
            PriorsAgentConfig(
                id=aid,
                label=str(item.get("label", aid)),
                project=str(item.get("project", aid)),
                personas=_str_tuple(item.get("personas")),
                memories=_str_tuple(item.get("memories")),
                skills=_str_tuple(item.get("skills")),
                routines=_str_tuple(item.get("routines")),
            )
        )
    help_cmds: dict[str, tuple[str, ...]] = {}
    for tool_key, cmd_val in dict(raw.get("help_commands", {})).items():
        help_cmds[str(tool_key)] = _parse_command(cmd_val, f"priors.help_commands.{tool_key}")
    return PriorsConfig(
        heavy_bytes_threshold=int(raw.get("heavy_bytes_threshold", 4096)),
        recurring_error_threshold=int(raw.get("recurring_error_threshold", 3)),
        stale_days_threshold=int(raw.get("stale_days_threshold", 90)),
        min_duplicate_line_chars=int(raw.get("min_duplicate_line_chars", 32)),
        min_samples=int(raw.get("min_samples", 3)),
        loaded_not_used_lookahead=int(raw.get("loaded_not_used_lookahead", 10)),
        window=str(raw.get("window", "")),
        owners={str(k): str(v) for k, v in dict(raw.get("owners", {})).items()},
        help_commands=help_cmds,
        agents=tuple(agents),
        semantic_reviewer=_parse_semantic_reviewer(raw.get("semantic_reviewer")),
    )


def _parse_ingest_sources(items: Any) -> tuple[IngestSourceConfig, ...]:
    if not items:
        return ()
    if not isinstance(items, list):
        raise ConfigError("'ingest' must be a list of tables ([[ingest]])")
    out: list[IngestSourceConfig] = []
    seen: set[str] = set()
    for idx, raw in enumerate(items):
        if not isinstance(raw, dict):
            raise ConfigError(f"ingest[{idx}] must be a table")
        _check_keys(raw, INGEST_KEYS, f"ingest[{idx}]")
        name = str(raw.get("name", f"ingest-{idx + 1}")).strip()
        if not name:
            raise ConfigError(f"ingest[{idx}].name must be non-empty")
        if name in seen:
            raise ConfigError(f"duplicate ingest source name '{name}'")
        seen.add(name)
        itype = str(raw.get("type", "")).strip()
        if itype not in INGEST_TYPES:
            raise ConfigError(
                f"invalid ingest type '{itype}' in ingest.{name}",
                valid_options=INGEST_TYPES,
            )
        out.append(
            IngestSourceConfig(
                name=name,
                type=itype,
                record_kind=str(raw.get("record_kind", "outcome")),
                path=str(raw.get("path", "")),
                pattern=str(raw.get("pattern", "")),
                delimiter=str(raw.get("delimiter", ",")),
                field_map={str(k): str(v) for k, v in dict(raw.get("field_map", {})).items()},
                defaults=dict(raw.get("defaults", {})),
                command=str(raw.get("command", "")),
                project=str(raw.get("project", "default")),
                repo=str(raw.get("repo", "")),
                timeout_s=float(raw.get("timeout_s", 30.0)),
                output=str(raw.get("output", "")),
            )
        )
    return tuple(out)


def _parse_telemetry(raw: Any) -> TelemetryConfig:
    if not raw:
        return TelemetryConfig()
    if not isinstance(raw, dict):
        raise ConfigError("'telemetry' must be a table ([telemetry])")
    _check_keys(raw, TELEMETRY_KEYS, "telemetry")
    paths = _str_tuple(raw.get("paths"))
    top_failures = int(raw.get("top_failures", 10))
    if top_failures <= 0:
        raise ConfigError("telemetry.top_failures must be > 0")
    return TelemetryConfig(paths=paths, top_failures=top_failures)


def _parse_adoption(items: Any) -> tuple[AdoptionConfig, ...]:
    if not items:
        return ()
    if not isinstance(items, list):
        raise ConfigError("'adoption' must be a list of tables ([[adoption]])")
    out: list[AdoptionConfig] = []
    seen: set[str] = set()
    for idx, raw in enumerate(items):
        if not isinstance(raw, dict):
            raise ConfigError(f"adoption[{idx}] must be a table")
        _check_keys(raw, ADOPTION_KEYS, f"adoption[{idx}]")
        name = str(raw.get("name", "")).strip()
        if not name:
            raise ConfigError(f"adoption[{idx}] requires a non-empty 'name'")
        if name in seen:
            raise ConfigError(f"duplicate adoption group name '{name}'")
        seen.add(name)
        out.append(
            AdoptionConfig(
                name=name,
                preferred=_str_tuple(raw.get("preferred")),
                raw=_str_tuple(raw.get("raw")),
                agent=str(raw.get("agent", "")),
            )
        )
    return tuple(out)


def _parse_ci(raw: Any) -> CiConfig:
    if raw is None:
        return CiConfig()
    if not isinstance(raw, dict):
        raise ConfigError("'ci' must be a table")
    _check_keys(raw, CI_KEYS, "ci")
    reused_conc = _str_tuple(raw.get("reused_conclusions"))
    return CiConfig(
        paths=_str_tuple(raw.get("paths")),
        reused_patterns=_str_tuple(raw.get("reused_patterns")),
        reused_conclusions=reused_conc or ("skipped", "neutral"),
    )


def _parse_classifier(raw: Any) -> ClassifierConfig:
    if raw is None:
        return ClassifierConfig()
    if not isinstance(raw, dict):
        raise ConfigError("'classifier' must be a table")
    _check_keys(raw, CLASSIFIER_KEYS, "classifier")
    mode = str(raw.get("mode", "shadow")).strip().lower()
    if mode not in CLASSIFIER_MODES:
        raise ConfigError(
            f"invalid classifier mode '{mode}'",
            valid_options=CLASSIFIER_MODES,
        )
    cmd = _parse_command(raw.get("command"), "classifier.command") if raw.get("command") else ()
    return ClassifierConfig(
        adapter_type=str(raw.get("type", "deterministic")).strip().lower(),
        command=cmd,
        url=str(raw.get("url", "")).strip(),
        token_env=str(raw.get("token_env", "")).strip(),
        plugin=str(raw.get("plugin", "")).strip(),
        timeout_s=float(raw.get("timeout_s", 30.0)),
        mode=mode,
        candidate_log=str(raw.get("candidate_log", "")).strip(),
    )


def load_config(
    config_path: Path | None,
    data_dir: Path,
    known_types: set[str] | None = None,
    allow_missing: bool = False,
) -> Config:
    types = set(BUILTIN_TYPES) | (known_types or set())
    if config_path is None or not config_path.exists():
        if allow_missing:
            return Config(data_dir=data_dir, config_path=config_path)
        raise ConfigError(
            f"config file not found: {config_path}",
            hint="create a starter config with aed init, or pass --config PATH",
            next_command=f"aed init --data-dir {data_dir}",
        )
    try:
        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigError(
            f"failed to parse TOML in {config_path}: {exc}",
            hint="fix the TOML syntax error and re-run",
        ) from exc

    _check_keys(raw, TOP_KEYS, str(config_path))
    defaults = raw.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ConfigError("'defaults' must be a table")
    _check_keys(defaults, DEFAULTS_KEYS, "defaults")

    resolved_data_dir = (
        Path(str(raw["data_dir"])).expanduser() if "data_dir" in raw and not os.environ.get("AED_DATA_DIR") else data_dir
    )

    metrics: dict[str, MetricDef] = {}
    for name, mraw in dict(raw.get("metrics", {})).items():
        if not isinstance(mraw, dict):
            raise ConfigError(f"metrics.{name} must be a table")
        _check_keys(mraw, METRIC_KEYS, f"metrics.{name}")
        direction = str(mraw.get("direction", "lower_is_better"))
        if direction not in DIRECTIONS:
            raise ConfigError(
                f"invalid direction '{direction}' in metrics.{name}",
                valid_options=DIRECTIONS,
            )
        aggregation = str(mraw.get("aggregation", "event_sum"))
        if aggregation not in AGGREGATION_MODES:
            raise ConfigError(
                f"invalid aggregation '{aggregation}' in metrics.{name}",
                valid_options=AGGREGATION_MODES,
            )
        metrics[str(name)] = MetricDef(
            name=str(name),
            direction=direction,
            unit=str(mraw.get("unit", "")),
            regression_threshold_pct=(
                float(mraw["regression_threshold_pct"])
                if "regression_threshold_pct" in mraw
                else None
            ),
            drag=bool(mraw.get("drag", True)),
            description=str(mraw.get("description", "")),
            aggregation=aggregation,
        )

    collectors_raw = raw.get("collectors", [])
    if not isinstance(collectors_raw, list):
        raise ConfigError("'collectors' must be a list of tables ([[collectors]])")
    seen_names: set[str] = set()
    collectors = []
    for idx, craw in enumerate(collectors_raw):
        if not isinstance(craw, dict):
            raise ConfigError(f"collectors[{idx}] must be a table")
        col = _parse_collector(craw, idx, types)
        if col.name in seen_names:
            raise ConfigError(f"duplicate collector name '{col.name}'")
        seen_names.add(col.name)
        collectors.append(col)

    return Config(
        data_dir=resolved_data_dir,
        config_path=config_path,
        regression_threshold_pct=float(defaults.get("regression_threshold_pct", 20.0)),
        diff_window=str(defaults.get("diff_window", "24h")),
        min_samples=int(defaults.get("min_samples", 3)),
        drag_limit=int(defaults.get("drag_limit", 10)),
        metrics=metrics,
        collectors=tuple(collectors),
        entities=_parse_entities(raw.get("entities")),
        overall=_parse_overall(raw.get("overall")),
        priors=_parse_priors(raw.get("priors")),
        sessions=_parse_sessions(raw.get("sessions")),
        ingest_sources=_parse_ingest_sources(raw.get("ingest")),
        telemetry=_parse_telemetry(raw.get("telemetry")),
        adoption=_parse_adoption(raw.get("adoption")),
        ci=_parse_ci(raw.get("ci")),
        classifier=_parse_classifier(raw.get("classifier")),
    )
