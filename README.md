# agent-efficiency-dashboard

Declarative agent efficiency and priors-review dashboard with a zero-skill CLI (`aed`).

## the problem

Agent context is finite and noisy. Written rules in personas, memories, and
skills are soft constraints: as prose accumulates, it suffers from instruction
dilution (attention dilution / context rot), burns tokens on every turn, and
can be ignored or talked around. Prohibitive "do not do X" rules also invite
the waluigi effect -- priming the exact failure mode you tried to forbid.

Meanwhile, agents spend tokens, wakes, and retries on recurring overhead:
noisy wakes, bloated or loaded-not-used skills, stale flag and path references,
redundant tool calls, and retry loops.

## our stance

- **checks over rules:** prefer deterministic code (schemas, tests, CI gates,
  self-correcting CLIs) that costs zero model tokens over prose rules. Walk the
  **replacement ladder** in order:
  1. Make the wrong move impossible.
  2. Else make it fail loudly.
  3. Else make the right move the default.
  4. Else write one testable sentence in one place.
- **orthogonal checks:** add checks that catch failure modes the author's own
  tests miss instead of duplicating existing checks.
- **positive priors over anti-rules:** when a written prior is still needed,
  state the move to make rather than the move to avoid.
- **outcomes over proxies:** measure whether a change actually reduced waste or
  improved entity outcomes instead of optimizing stand-in metrics.
- **zero-skill tools:** move tool usage out of static skill files into
  self-describing `--help` and self-correcting error messages so an agent needs
  at most one retry without loading a skill.

## what this project is

`aed` is a local, declarative measurement and priors-review loop (`aed.toml`
plus local SQLite/JSONL history) that:

- collects telemetry from agent transcripts, command logs, JSONL/CSV files, and
  JSON commands into a durable local history;
- ranks token, retry, wake, and skill-load drags overall and per entity;
- runs a quantitative priors and skills review (`aed priors-review`) against
  collected metrics, emitting replacement-ladder findings and zero-skill
  retirement verdicts;
- stamps changes as experiment markers (`aed mark`) and computes before/after
  diffs (`aed diff`) to verify that fixes worked.

## what this project is not

- **not an LLM guardrail, prompt rewriter, or agent-reviewing-agents judge:**
  using another model to police soft rules burns tokens instead of fixing root
  causes.
- **not a model benchmark, eval harness, or billing/cost-accounting tool:** it
  measures operational agent overhead and outcomes, not model leaderboard
  scores or vendor invoices.
- **not a hosted telemetry SaaS or trace ingestion server:** everything runs
  locally against files and commands you declare in `aed.toml`.
- **not a substitute for deterministic engineering:** `aed` identifies which
  prose rules to delete in favor of code checks and measures whether the change
  helped; you still enforce invariants in code.

## zero-skill CLI

No skill file is needed: every command's `--help` includes copy-pasteable
examples, defaults, and precedence, and every usage or config error returns
structured JSON on stderr naming valid options, typo suggestions, and an
example fix command.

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

- **dynamic markdown + mermaid** (`aed render --format mermaid`): portable GitHub-flavored Markdown with `pie` waste breakdown, `xychart-beta` top drags chart, `flowchart` efficiency/review loop, and tables.
- **compact markdown** (default for `brief`, `drags`, `diff`, `entities`, `priors-review`): minimal tables for agent context.
- **JSON** (`--json` or `--format json`): deterministic structured output for slicing and automation.
- **dashboard payload** (`aed export`): writes `latest.json` for interactive pages or web UIs.

## built-in collectors

| type | source |
|---|---|
| `transcripts` | JSON or JSONL transcript files or globs (emits tool calls, result chars, failures, normalized cross-session error signatures, poll/repeat calls, skill loads, loaded-not-used skills, wakes) |
| `command_logs` | local log globs (bytes, over-threshold runs), JSON run histories, optional SQLite run tables |
| `jsonl` | incremental line-offset JSONL files |
| `csv` | incremental line-offset CSV files |
| `command` | JSON/JSONL CLI commands with optional `env` and `token_command` |

## generic priors and skills review

`aed priors-review` evaluates agent personas, memories, skills, and routines
against collected transcript metrics with zero team-specific coupling:

- **high-signal checks first:** stale references (flags, verbs, or paths missing from `--help` or the tree), loaded-not-used skills, and recurring errors keyed on normalized error strings across sessions.
- **noise control:** bloat ranked by `bytes * loads`, exact normalized duplicate lines across files (tagged `match: exact`, with `imperative_object_match`), and `(window, n)` + `low_n` attached to findings.
- **zero-skill retirement gate (`--retire`):** verifies `--help`/error coverage, lists leftover policy lines, and checks paired cold A/B runs (`>=3` runs each, equal success, `<=1` retry with error naming the fix).
- **JSON-first findings:** stable `id`, `check`, `location`, `excerpt`, `evidence`, `ladder_tier`, imperative `action`, `estimated_bytes_saved`, `low_n`, `owner` from `aed.toml` globs, `status` (`new|persisting|fixed`), and `adds_prose`.


### deterministic checks vs. semantic review

The deterministic pass is strictly mechanical: same input, same output, zero
model calls. It runs only exact checks whose result can be verified by counting,
lookup, or string equality:

| check | how it is decided |
|---|---|
| `stale_refs` | backticked tool verbs, `--flags`, and paths looked up in configured `--help` output and the file tree |
| `loaded_not_used` | `skill_loaded_not_used` events counted from transcripts |
| `unused` | skill load count is 0 in the window |
| `bloat` | `bytes * loads` above the configured threshold |
| `recurring_errors` | normalized error signatures counted across distinct sessions |
| `duplicates` | identical lines after lowercasing and whitespace collapse, across files |
| `--retire` | `--help` verb/flag coverage, leftover policy lines, paired cold A/B thresholds |

Regex guesses about meaning are not part of this pass. Conflicts, paraphrased
duplicates, anti-rules, expired premises, proxy metrics, and which rung of the
replacement ladder a rule can move to are semantic judgments. They need an LLM
or a trained classifier, so `aed` leaves them to a pluggable
`SemanticReviewer`.

Every report carries a `semantic_review` block:

```json
"semantic_review": {
  "status": "not_configured",
  "provider": "none",
  "checks_covered": [],
  "checks_unconfigured": ["conflicts", "paraphrased_duplicates", "anti_rules", "expired_premises", "proxies", "ladder_classification"]
}
```

`status` is `not_configured` (no reviewer set), `ran` (reviewer returned valid
findings, merged with `source: semantic`), or `error` (reviewer failed or
returned invalid output; deterministic findings are still reported, a JSON
`aed.error/1` line goes to stderr, and the command exits 1).

Configure a reviewer command in `aed.toml` to plug in `hybrid-classifier`
(`hc`) or an LLM script without writing `aed` code:

```toml
[priors.semantic_reviewer]
type = "command"
command = ["python", "./reviewers/semantic_review.py"]
timeout_seconds = 60
checks = ["conflicts", "paraphrased_duplicates", "anti_rules", "expired_premises", "proxies", "ladder_classification"]
```

`aed` writes one compact JSON object (`aed.semantic_review/1`) to the
command's stdin: `window`, the requested `checks`, `statements` (each prior
line with `agent`, `kind`, `path`, `line`, `text`, `owner`), and the
`deterministic_findings`. The command must print a JSON list of findings on
stdout. Each finding needs `check` and `excerpt` or `action`; `path`,
`line_start`, `line_end`, `ladder_tier` (1-4), `action`,
`estimated_bytes_saved`, `evidence`, `owner`, `confidence`, and
`adds_prose` are optional and filled with defaults. Invalid JSON, a non-list
result, a bad field, a nonzero exit, or a timeout is reported as a structured
error (`code`, `message`, and details such as `exit_code` or `stderr`).
