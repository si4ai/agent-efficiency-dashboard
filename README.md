# agent-efficiency-dashboard

Declarative agent token efficiency and priors review dashboard with a zero-skill CLI (`aed`).

Agents spend tokens, wakes and retries on overhead: noisy wakes, bloated skills,
stale references, redundant tool calls and retry loops. `aed` collects metrics
from transcripts, command logs, JSONL/CSV files and JSON commands into a durable
local history, audits agent skills and priors quantitatively, stamps changes as
experiment markers, and computes before/after diffs and ranked drags.

No skill file is needed: every command's `--help` includes copy-pasteable
examples, defaults and precedence, and every usage/config error returns
structured JSON on stderr naming valid options, typo suggestions and an example
fix command.

## install

```
pip install -e .
aed --help
```

Python >= 3.10, standard library only (plus `tomli` on Python 3.10).
License: Apache-2.0.

## quick start

```
aed init
aed refresh
aed brief
aed drags
aed entities
aed priors-review
aed priors-review --retire ./skills/my-tool.md --help-cmd "my-tool --help" --json
aed render --format mermaid --out EFFICIENCY.md
aed mark --label "trim skill" --project worker-alpha --kind skill
aed diff --marker m1
aed export
```

Precedence: CLI flags > environment (`$AED_CONFIG`, `$AED_DATA_DIR`) > `aed.toml` > defaults (`.aed-data`).

## outputs

- **Dynamic Markdown + Mermaid** (`aed render --format mermaid`): portable GitHub-flavored Markdown with `pie` waste breakdown, `xychart-beta` top drags chart, `flowchart` efficiency/review loop, and tables.
- **Compact Markdown** (default for `brief`, `drags`, `diff`, `entities`, `priors-review`): minimal tables for agent context.
- **JSON** (`--json` or `--format json`): deterministic structured output for slicing and automation.
- **Dashboard payload** (`aed export`): writes `latest.json` for interactive pages or web UIs.

## built-in collectors

| type | source |
|---|---|
| `transcripts` | JSON or JSONL transcript files or globs (emits tool calls, result chars, failures, normalized cross-session error signatures, poll/repeat calls, skill loads, loaded-not-used skills, wakes) |
| `command_logs` | local log globs (bytes, over-threshold runs), JSON run histories, optional SQLite run tables |
| `jsonl` | incremental line-offset JSONL files |
| `csv` | incremental line-offset CSV files |
| `command` | JSON/JSONL CLI commands with optional `env` and `token_command` |

## generic priors and skills review

`aed priors-review` evaluates agent personas, memories, skills and routines
against collected transcript metrics with zero team-specific coupling:

- **High-signal checks first:** stale references (flags, verbs, or paths missing from `--help` or the tree), loaded-not-used skills, and recurring errors keyed on normalized error strings across sessions.
- **Noise control:** bloat ranked by `bytes * loads`, fuzzy duplicates marked `candidate` unless imperative + object match, and `(window, n)` + `low_n` attached to findings.
- **Zero-skill retirement gate (`--retire`):** verifies `--help`/error coverage, lists leftover policy lines, and checks paired cold A/B runs (`>=3` runs each, equal success, `<=1` retry with error naming the fix).
- **JSON-first findings:** stable `id`, `check`, `location`, `excerpt`, `evidence`, `ladder_tier`, imperative `action`, `estimated_bytes_saved`, `low_n`, `owner` from `aed.toml` globs, `status` (`new|persisting|fixed`), and `adds_prose`.
