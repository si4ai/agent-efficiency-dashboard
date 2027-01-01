# agent-efficiency-dashboard

Declarative agent efficiency and priors-review dashboard with a zero-skill CLI (`aed`).

Bugs and requests: https://github.com/si4ai/agent-efficiency-dashboard/issues

`aed` is **vendor- and agent-agnostic**: it works with any coding or
operations agent that writes or exports JSON/JSONL transcripts, command logs,
or markdown prompt, skill, and prior files. Nothing in `aed` depends on a
specific vendor, model, or agent platform; you declare where your files and
commands are in `aed.toml`. Ready-to-copy configs live in
[`examples/recipes/`](examples/recipes/).

**Measuring and tracking skills is a first-class feature of `aed`.** Skills,
prompts, and priors are where agents pick up rules, and `aed` measures them
over time so inefficient or ineffective rules and bloated prose can be weeded
out, prose rules can be replaced through the replacement ladder, and
anti-rules can be surfaced. Each of these improves both agent token
efficiency and outcome effectiveness, for cold and long-running agents alike.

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

## cold agents vs. long-running agents (how vendors handle context rot today)

Vendors and teams run agents in two broad patterns, and context rot shows up
differently in each. `aed` measures both.

### cold (ephemeral) agents

The common vendor pattern today is a fresh session per task: clear the chat
history, then reload `AGENTS.md`, `CLAUDE.md`, `.cursorrules`, system
prompts, and skills on every run. A cold start resets *in-session* context
rot, because nothing carries over from the previous conversation. **It does
not fix static prompt and skill bloat.** Overlapping skills, stale file and
tool references, unused instructions, and prose rules that belong in linters
or CLI `--help` are loaded again on every fresh session, so they still burn
tokens and dilute attention every single time.

What to examine: the static prompt and skill files themselves. Use
`aed priors-review` on those files (see
[`examples/recipes/skills-and-priors-only.toml`](examples/recipes/skills-and-priors-only.toml))
and cold-run transcripts to see how often each skill is loaded and used.

### long-running (persistent) agents

Standing desks, persistent bots with durable memory, and multi-day threads
accumulate priors, skills, routines, and memories across sessions. They suffer
from **both** static skill and prompt bloat **and** longitudinal *priors
pollution*: stale memories, expired premises, anti-rules patched on top of
older rules, loaded-not-used skills, and recurring friction that drifts
silently across weeks.

What to examine: the same static skill and prompt files, **plus** the durable
priors (personas, memories, routines) and the transcript and command-log
history that shows recurring errors, poll and repeat loops, and wasted wakes
over time.

### why aed examines both

`aed` treats skills, prompts, durable priors, transcripts, command logs, and
outcome metrics as one measurable system:

- static files (prompts, rules, skills) are checked for stale references,
  bloat, exact duplicates, and unused or loaded-not-used skills, which
  matters for cold and long-running agents alike;
- durable priors are checked the same way, and transcript history adds
  recurring normalized errors and drift across the review window;
- outcomes (merged changes, CI pass rates, releases) show whether a cleanup
  actually helped.

All of these checks in the deterministic pass run at 0 LLM tokens. An optional
`SemanticReviewer` hook (`[priors.semantic_reviewer]`, backed by a local
classifier such as `hc` or by an LLM script) covers meaning-level checks such
as conflicts, paraphrased duplicates, anti-rules, and expired premises.

## measuring and tracking skills

Skills are tracked as a first-class input, not an afterthought. `aed` reads
skill files (and the prompts and priors next to them) and joins them with
transcript history, so each skill can be followed across refreshes: how large
it is, how often it is loaded, whether it is used after loading, and which
normalized errors keep recurring in the sessions around it.

What the skills review is for:

- **weed out inefficient rules and bloated prose:** skills ranked by
  `bytes * loads`, unused skills, and loaded-not-used skills show prose that
  costs tokens on every load without changing behavior.
- **weed out ineffective rules:** stale references (flags, verbs, or paths
  that no longer exist in `--help` or the tree), exact duplicate lines across
  files, and recurring normalized errors show rules that no longer do what
  they were written for.
- **replace prose rules through the replacement ladder:** each finding
  carries a `ladder_tier` and an imperative action, pointing to a code check,
  a loud failure, a safe default, or one testable sentence, and the
  zero-skill retirement gate (`--retire`) checks that `--help` and error
  messages cover a skill before it is removed.
- **surface anti-rules:** prohibitive "do not do X" rules that prime the
  failure they forbid are meaning-level findings, reported by the optional
  `SemanticReviewer` hook (a local classifier such as `hc`, or an LLM
  script) and listed as unconfigured until a reviewer is set.

Why it matters for both goals:

- **token efficiency:** every rule removed, shortened, or moved into code or
  `--help` is context the agent no longer loads, on every cold start and on
  every turn of a long-running thread.
- **outcome effectiveness:** rules that are stale, duplicated, contradictory,
  or phrased as anti-rules mislead the agent; replacing them with checks or
  positive priors reduces retries and failures. `aed mark` and `aed diff`
  compare skill loads, waste, and outcomes before and after a skill change,
  so a cleanup is kept only when it measurably helped.

For cold agents, this review targets the static skills and prompts reloaded
on every fresh session. For long-running agents, it also tracks durable
priors over time, where anti-rules and stale premises accumulate. The
[`skills-and-priors-only` recipe](examples/recipes/skills-and-priors-only.toml)
runs this review with no transcripts at all.

## data flow and token cost

1. **collect** (`aed refresh`, cursor-based and incremental): 0 LLM tokens
   for local files and CLIs (`transcripts`, `command_logs`, `jsonl`,
   `csv`, `command`). Only when a cloud platform keeps transcripts
   off-host is a small export step needed first, writing the incremental
   JSON/JSONL window straight to a local folder.
2. **deterministic analysis**: 0 LLM tokens. Pure Python computes per-entity
   metrics, groups normalized error signatures, finds poll and repeat loops,
   computes before/after diffs (`aed diff`), and runs the mechanical
   `aed priors-review` checks.
3. **optional semantic review**: 0 LLM tokens with a local classifier such as
   `hc`; LLM tokens are spent only when an LLM reviewer is configured.
4. **render and read**: 0 LLM tokens to render
   (`aed render --format mermaid`). Humans or agents read the compact
   (about 1 KB) `aed brief` and `aed drags` tables.

## recipes

[`examples/recipes/`](examples/recipes/) has copy-and-adapt configs:

- `local-agent-transcripts.toml`: local JSON/JSONL transcript globs plus
  prompt and skill paths (0 LLM tokens end to end).
- `exported-cloud-transcripts.toml`: exported cloud transcripts plus local
  command logs and priors/skills paths.
- `github-outcomes.toml`: `gh` `command` collectors for merged pull
  requests, CI pass rate, and releases.
- `skills-and-priors-only.toml`: static prompt, skill, and prior audit with
  no transcripts.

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
Dense shadow classifiers additionally need the optional `shadow` extra
(`uv tool install "agent-efficiency-dashboard[shadow]"` or `pip install "agent-efficiency-dashboard[shadow]"`);
see [shadow classifier rollout](#shadow-classifier-rollout).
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
aed cost
```

Precedence: CLI flags > environment (`$AED_CONFIG`, `$AED_DATA_DIR`) > `aed.toml` > defaults (`.aed-data`).

## outputs

- **dynamic markdown + mermaid** (`aed render --format mermaid`): portable GitHub-flavored Markdown with `pie` waste breakdown, `xychart-beta` top drags chart, `flowchart` efficiency/review loop, and tables.
- **compact markdown** (default for `brief`, `drags`, `diff`, `entities`, `priors-review`): minimal tables for agent context.
- **JSON** (`--json` or `--format json`): deterministic structured output for slicing and automation.
- **dashboard payload** (`aed export`): writes `latest.json` for interactive pages or web UIs.

Every subcommand accepts the same output format flags: `--format md|markdown|json`
(plus `mermaid` and `markdown-mermaid` on `render`, `sessions`, and
`priors-review`), with `--md` and `--json` as shorthands. `md` is an alias for
`markdown`. Repeating the same format is fine (for example
`--format json --json`), but flags that name different formats (for example
`--md --json` or `--format json --md`) exit 2 with a JSON usage error instead of
picking one silently. Defaults are unchanged: compact markdown or text everywhere except
`render`, which still defaults to `mermaid`. `aed init --json` prints `view`,
`data_dir`, `config_path`, `config_written`, and `message`; `aed export --json`
still writes the payload file and prints `view`, `path`, and the `payload`
itself on stdout.

## session diagnostics

`aed sessions` reads transcript files (from `--transcript PATH`, repeatable, or from configured `transcripts` collectors) and reports three deterministic diagnostics. The same block is attached to `aed brief --json`, `aed render`, and the `aed export` payload when transcript collectors are configured.

- **input token split:** each model turn's usage is split into `uncached`, `cache_write`, and `cache_read` input tokens. Field names from common export shapes are recognized (`input_tokens` with cache creation/read fields, `prompt_tokens` with `prompt_tokens_details.cached_tokens`, or explicit `uncached_input_tokens`). Weighted cost multiplies each class by a relative weight (defaults: uncached 1.0, cache_write 1.25, cache_read 0.1). Weights are relative input-token cost units, not currency.
- **cache idle rewrite:** a model turn that follows an idle gap longer than `idle_minutes` (default 5, matching the common prompt-cache idle expiry window), writes at least `min_cache_write_tokens` (default 1), and has a cache-hit ratio at or below `idle_max_cache_hit_ratio` (default 0.5).
- **compaction cliff:** a compaction or summary event after which the next model turn loses at least `compaction_cache_hit_drop` (default 0.30) of cache-hit ratio, or whose input tokens reach `compaction_spike_ratio` (default 1.5) times the turn before compaction.
- **tool-error livelock:** the same tool failing on at least `livelock_repeats` consecutive results (default 3, minimum 2). A success from the same tool ends the streak.

Precision vs recall: these are discovery diagnostics, so the defaults are recall-biased. A false positive costs one review line; a false negative hides silent token burn. Override thresholds in the `[sessions]` table of `aed.toml` or with `--idle-minutes`, `--min-cache-write-tokens`, `--idle-max-cache-hit-ratio`, `--compaction-cache-hit-drop`, `--compaction-spike-ratio`, and `--livelock-repeats`.

When transcripts carry no usage fields, the token split is reported as unavailable and idle gaps are counted under `idle_gaps_without_usage`; they are never flagged as cache rewrites, because a rewrite cannot be confirmed without cache token counts.

```bash
aed sessions
aed sessions --transcript ./transcripts/*.json --format mermaid
aed sessions --idle-minutes 10 --livelock-repeats 4 --json
```

## transcript input schema

Transcript exporters (JSON or JSONL) should keep these fields so `aed sessions`, `aed cost`, and the shadow classifiers can measure rather than guess. `aed sessions` reports a `schema_diagnostics` block (and matching warnings) that names each missing or empty field, counts the affected records, and links here. Missing fields, genuinely empty fields, measured zeros, and no input at all are reported separately: an empty transcript is `no_input`, not a schema error, and a usage block whose token counts are all 0 is a measured zero.

| field | where | accepted keys | used by |
| --- | --- | --- | --- |
| usage | model (assistant) turns | `usage` object with `input_tokens` (+ `cache_creation_input_tokens`, `cache_read_input_tokens`), `prompt_tokens` (+ `prompt_tokens_details.cached_tokens`), or explicit `uncached_input_tokens` / cache write / cache read fields | `aed sessions` cache idle rewrites and compaction cliffs, `aed cost` transcript spend |
| turn text | user turns (`role` `user` or `human`, or type `user`) | `content`, `text`, `message.content`, or compact `txt`, `msg` | `aed_turn_steering`, `aed_skill_relevance` |
| error text | failed tool results | `result`, `content`, `output`, `text`, or compact `err`, `error`, `stderr` (at least 8 characters) | `aed_cli_error_quality` |

Minimal example (JSONL):

```json
{"role": "user", "txt": "please fix the failing test", "ts": "2026-12-31T00:00:00Z"}
{"role": "assistant", "usage": {"input_tokens": 120, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 800}, "ts": "2026-12-31T00:00:01Z"}
{"k": "use", "n": "shell", "role": "assistant", "input": {"command": "pytest -q"}, "ts": "2026-12-31T00:00:02Z"}
{"k": "result", "n": "shell", "role": "tool", "exit": [1], "err": "FAILED tests/test_x.py::test_y - AssertionError", "ts": "2026-12-31T00:00:03Z"}
```

Compact exports may use the short keys `txt` or `msg` for turn text and `err`, `error`, or `stderr` for error text; lengths (`len`), flags, and exit codes are not substitutes. When usage is absent, `aed sessions` reports cache idle rewrites and compaction cliffs as `unavailable` rather than 0, and `aed cost` keeps token spend per outcome as N/A and adds the schema diagnostic. When only some model turns carry usage, the report shows partial usage coverage.

`aed_rework_attribution` and `aed_task_complexity` also read collected PR and commit records from `<data-dir>/history.jsonl` (see [shadow inputs from transcripts and collected history](#shadow-inputs-from-transcripts-and-collected-history)).

## cost per verified outcome

`aed cost` joins token and usage spend against verified outcomes (completed cards, merged PRs, and passed remeasures) and reports spend per outcome instead of a raw token count. It prints compact Markdown by default; `--json` (or `--format json`) prints deterministic JSON, and `--md` / `--format md` select Markdown explicitly.

- **spend:** history points whose metric is a spend metric (`tokens`, `input_tokens`, `output_tokens`, `total_tokens`, `token_spend`, `usage_spend`, `weighted_cost`, `cost` by default; override with `--spend-metric`, repeatable). When history has no spend points, spend falls back to the weighted input-token cost of transcript usage, using the same `[sessions]` cache-class weights as `aed sessions` (relative input-token cost units, not currency). `--no-transcripts` turns that fallback off.
- **outcomes:** history points whose metric counts a verified outcome: completed cards (`completed_cards`, `cards_completed`, `cards_done`, `closed_cards`), merged PRs (`merged_prs`), and passed remeasures (`passed_remeasures`, `remeasures_passed`, `remeasure_passed`, `remeasure_pass`). Override with `--card-metric`, `--pr-metric`, and `--remeasure-metric`. Any collector (`jsonl`, `csv`, `command`) can record these metrics.
- **join:** spend and outcomes are grouped by project, and totals cover every project in scope. `--project` and `--since` narrow the window. `cost_per_outcome = spend / outcome count` is reported per completed card, per merged PR, per passed remeasure, and per combined verified outcome. The combined count sums the three kinds, so work recorded both as a card and as a PR is counted once per kind.
- **missing data:** a cost is `N/A` in Markdown and `null` in JSON when spend is missing, when an outcome kind was never recorded, or when its count is zero. The `status` field says which: `ok`, `missing_spend`, `missing_outcomes`, `zero_outcomes`, or `missing_spend_and_outcomes`. Outcome counts that were never recorded are `null` / `N/A`, not zero.

```bash
aed cost
aed cost --project builder --since 2026-12-20T00:00:00Z --json
aed cost --spend-metric tokens --card-metric cards_done --remeasure-metric remeasure_pass --md
```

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


## shadow classifier rollout

Bundled starter classifiers live under `src/agent_efficiency_dashboard/models/<classifier>/v0001/`.
They are shadow candidates, not promoted decision makers.

Rollout order is shadow -> active -> default. This release implements stage 1 only:

- `shadow` (default): status-quo heuristics decide, and each scored input appends one JSONL row. Shadow logging is fail-open and non-blocking: a missing `[shadow]` extra, missing inputs, or a shadow runtime error never changes stdout or the exit code.
- `off`: opt out with `--classifier-mode off`; no shadow log is written.
- row fields: status-quo output stays the same, and each scored input appends one JSONL row with `input_hash`, `status_quo_decision`, `classifier_pred`, `confidence`, and `latency_ms`.

```
aed priors-review --classifier-mode shadow --shadow-log ./shadow/aed_priors_triage.jsonl
aed sessions --classifier-mode shadow --shadow-log ./shadow/aed_turn_steering.jsonl
```

`aed_priors_triage` scores prior statements from `aed priors-review`. `aed_turn_steering` scores user turns from the transcripts read by `aed sessions`. Both are recall-biased pre-filters: a missed candidate costs an unreviewed item, and a false positive costs one extra review line. while they stay in shadow, prefer false positives over false negatives.

Scoring the pinned embedding models needs optional `sentence-transformers`, provided by the `shadow` extra: `uv tool install "agent-efficiency-dashboard[shadow]"` (or `pip install "agent-efficiency-dashboard[shadow]"`). The extra pins `sentence-transformers>=3.0` and `torch>=2.1`, the same pins as the `hybrid-classifier` sentence-transformers extra. If that dependency is missing, the command prints a hint on stderr and leaves the status-quo output unchanged. `aed_turn_steering` is an ensemble of a dense `bge_base` member and a stdlib `hash_champ` member: when the dense encoder is missing or its weights are not cached locally, it falls back to scoring with `hash_champ` alone (same locked threshold), writes those rows, and prints a stderr hint saying the rows are a fallback. `aed_priors_triage` has no stdlib member, so it writes no rows and prints the hint. When a shadow classifier has 0 items to score, it prints a stderr hint and writes no empty log. `hybrid-classifier` is not a runtime dependency of `aed`.

Shadow mode also scores the bundled candidate classifiers. They write
separate logs under `<data-dir>/shadow/<classifier>.jsonl` and never change output:

| classifier | command | input | encoder | default profile | preferred error |
| --- | --- | --- | --- | --- | --- |
| `aed_priors_dup_conflict` | `aed priors-review` | statement pairs that share a content token (at most 400 pairs) | cycle 5: bge-base-en-v1.5 pairwise + cycle 3 CPU blend, or cycle 3 CPU hash projection fallback | recall | false positive |
| `aed_memory_decay` | `aed priors-review` | prior, persona, memory and skill statements | bge-base-en-v1.5 | recall | false positive |
| `aed_semantic_thrash` | `aed sessions` | 5-step work windows from transcripts | hash projection | recall | false positive |
| `aed_skill_relevance` | `aed sessions` | skill loads with the preceding user prompt | hash projection | recall | false positive |
| `aed_cli_error_quality` | `aed sessions` | failed tool results | bge-small-en-v1.5 | balanced | equal |
| `aed_rework_attribution` | `aed sessions` | transcript records that carry `subject` and `files`, plus commit or PR titles in collected history | cycle 3: all-mpnet-base-v2, or cycle 1 CPU hash projection fallback | recall | false positive |
| `aed_task_complexity` | `aed sessions` | transcript records that carry `subject` and `files`, plus commit or PR titles in collected history | hash projection | balanced | equal |

These candidates are pre-review filters: a false positive costs one extra review
line, and a false negative hides an item from review, so recall-biased profiles
prefer false positives while the candidate stays in shadow. `aed_cli_error_quality`
uses its balanced profile because its recall profile flags most errors, and
`aed_task_complexity` has no recall profile. dense-encoder candidates print a
hint and skip their log when optional `sentence-transformers` is missing.

`aed_proxy_vs_outcome` scores each distinct prior,
persona, memory, or skill statement from `aed priors-review` (shadow by default)
as `proxy_rule` or `outcome_rule` and logs to `<data-dir>/shadow/aed_proxy_vs_outcome.jsonl`.
It bundles two artifacts under `models/aed_proxy_vs_outcome/v0001/`: the cycle 2
GPU champion (`bge-small-en-v1.5` head with platt calibration, held-out micro-F1 0.75)
at the top level, and the cycle 1 zero-dependency CPU fallback (`hash-proj-v1` 128d,
held-out micro-F1 0.588) in `cpu_fallback/`. The champion scores when optional
`sentence-transformers` and the cached `bge-small-en-v1.5` weights load. Otherwise
`aed` scores with `cpu_fallback/`, writes those rows, and prints a stderr hint that
the rows are a CPU fallback. `status_quo_decision` is the frozen cycle 1 keyword
rule (held-out micro-F1 0.50). It is a recall-biased pre-filter: prefer false
positives over false negatives while it stays in shadow.

### shadow inputs from transcripts and collected history

`aed_rework_attribution` and `aed_task_complexity` read transcript records that
carry `subject` (or `commit_subject`) and `files`. When transcripts do not embed
commit or PR text, they also read commit or PR titles that `aed refresh` stored in
`<data-dir>/history.jsonl`: any history point whose `dims` include `title`,
`subject`, or `commit_subject` (for example a `gh pr list --json ...,title`
collector). Each collected item is scored once. The repo is `dims.repo`, else the
collector's configured `project`. Collected PR titles carry no file list or body
unless the collector stores `files` or `body` in `dims`, so those parts use the
builders' `none` or absent form. A collected record whose repo and subject match a
transcript-embedded record is not scored twice. Run `aed refresh` first so history
holds the collected titles.

`aed_turn_steering` needs the user turn text. It reads `content`, `text`, or
`message.content` on records whose `role` is `user` or `human` (or whose type is
`user`), and the compact keys `txt` or `msg` when those hold the turn text.

`aed_cli_error_quality` needs the failed result text and, for shell tools, the
command. A result is failed when it has a non-zero exit code, `is_error: true`, a
`failure` or `error` payload, or a failure flag (`error`, `failed`, `failure`,
`traceback`, `shell_nonzero`, `rejected`, `spawnerror`). The error text is read
from `result`, `content`, `output`, `text`, or the compact keys `err`, `error`,
or `stderr`, and must be at least 8 characters. The command comes from the
matching tool use (`input`, `args`, `arguments`, or `cmd`).

Compact transcript exports that keep only lengths (for example records with only
`p`, `k`, `n`, `role`, `len`, `cmd`, `exit`, and `flags`) have no user turn text
and no error text. On those exports `aed_turn_steering` and
`aed_cli_error_quality` score 0 items and print the 0-item hint. To score them,
the exporter must keep the turn text on user records and the failure text on
failed results. Lengths, flags, and exit codes are not substitutes for that text,
because both classifiers were trained on the text itself.

## adapter interfaces and canonical schemas (0.2.0+)

`aed` separates telemetry ingestion, optional classification, and aggregation
into four vendor-agnostic layers:

1. **canonical jsonl schemas** (`agent_efficiency_dashboard.schemas`):
   `SpendRecord` (`spend`), `OutcomeRecord` (`outcome`), `CiRunRecord` (`ci_run`),
   `TranscriptTurnRecord` (`transcript_turn`), and `CliEventRecord` (`cli_event`),
   with strict validation and deterministic JSONL round-trip helpers.
2. **pluggable adapter interfaces** (`agent_efficiency_dashboard.adapters`):
   - `ForgeAdapter` (pull requests, releases/tags, issues, CI runs; `NoOpForgeAdapter` default)
   - `TranscriptAdapter` and `HarnessAdapter` (normalized turns, `parent_agent` rollup, measured/estimated compaction and context-window signals; `DeterministicHarnessAdapter` default)
   - `IngestAdapter` (shared `DedupeLedger` cursor/ID deduplication across regex/CSV/JSONL/command ingesters; `JsonlIngestAdapter` and `NoOpIngestAdapter` built in)
   - `ClassifierAdapter` (optional 3-way `accept` / `reject` / `grey` contract with `{label, confidence}`, anonymized `CandidateLogger`, and fail-open `DeterministicFallbackClassifier`)
3. **unified aggregation and diff engine** (`agent_efficiency_dashboard.analysis.aggregation`):
   single implementation of `event_sum` vs `cumulative_gauge` (with periodic reset handling),
   `measured` / `gauge_delta` / `estimated` spend source tagging, cost-per-outcome, and
   before/after marker delta helpers.
4. **thin CLI and render layer**: keeps existing `aed` commands, config, and tests stable
   while out-of-band JSONL telemetry never bloats agent stdout.

## continuous integration

The ci workflow reads `ci/test-select.toml` to choose jobs and tests, and
`ci/gate.toml` to plan the jobs that `ci_gate` requires. Source and test
changes run on python 3.10 through 3.13. Changes to `README.md` run the
classifier documentation test, and changes under `examples/` run the recipe
tests. the core modules, ci configuration, and folds into `main` run the full
suite. Python and workflow code scanning run as separate jobs.

windows checks run for relevant changes into release branches. If an os
runner is unavailable, the shared workflow defers that check to an off-peak
daily run; a test failure on a started runner fails the gate. The daily
`pytest-os` workflow runs windows, macOS, and linux arm64 checks at 10:00 UTC
(2:00 AM PT), outside the blocking gate.
Run a specific suite by dispatching the `ci` workflow, or choose an os by
dispatching `pytest-os`. Run the full local suite with `pytest -n 1`.

## Classifiers

Every classifier bundled in `aed` is a shadow candidate. None is live: no classifier
changes a finding, a session diagnostic, or any other `aed` output. Shadow scoring
runs by default (`--classifier-mode shadow`) and is disabled with `--classifier-mode off`.

| classifier | mode | artifact | encoder | runs in | shadow log |
| --- | --- | --- | --- | --- | --- |
| `aed_priors_triage` | shadow | `v0001` (cycle 2, bge-small head) | bge-small-en-v1.5 | `aed priors-review --classifier-mode shadow` | `--shadow-log PATH`, default `<data-dir>/shadow/aed_priors_triage.jsonl` |
| `aed_turn_steering` | shadow | `v0001` (cycle 3, 0.5/0.5 bge-base + hash ensemble, locked threshold 0.25495) | bge-base-en-v1.5 + hash projection | `aed sessions --classifier-mode shadow` | `--shadow-log PATH`, default `<data-dir>/shadow/aed_turn_steering.jsonl` |
| `aed_priors_dup_conflict` | shadow | `v0001` (cycle 5 dense+CPU blend in `dense_cycle5.json`; cycle 3 CPU fallback in `v0001/`) | bge-base-en-v1.5 pairwise + cycle 3 CPU, or cycle 3 CPU hash projection when `sentence-transformers` is unavailable | `aed priors-review --classifier-mode shadow` | `<data-dir>/shadow/aed_priors_dup_conflict.jsonl` |
| `aed_memory_decay` | shadow | `v0001` | bge-base-en-v1.5 | `aed priors-review --classifier-mode shadow` | `<data-dir>/shadow/aed_memory_decay.jsonl` |
| `aed_semantic_thrash` | shadow | `v0001` | hash projection | `aed sessions --classifier-mode shadow` | `<data-dir>/shadow/aed_semantic_thrash.jsonl` |
| `aed_skill_relevance` | shadow | `v0001` | hash projection | `aed sessions --classifier-mode shadow` | `<data-dir>/shadow/aed_skill_relevance.jsonl` |
| `aed_cli_error_quality` | shadow | `v0001` | bge-small-en-v1.5 | `aed sessions --classifier-mode shadow` | `<data-dir>/shadow/aed_cli_error_quality.jsonl` |
| `aed_rework_attribution` | shadow | `v0001` (cycle 3 dense champion in `dense_cycle3.json`; cycle 1 CPU fallback in `v0001/`) | all-mpnet-base-v2, or cycle 1 CPU hash projection when `sentence-transformers` is unavailable | `aed sessions --classifier-mode shadow` | `<data-dir>/shadow/aed_rework_attribution.jsonl` |
| `aed_task_complexity` | shadow | `v0001` | hash projection | `aed sessions --classifier-mode shadow` | `<data-dir>/shadow/aed_task_complexity.jsonl` |
| `aed_proxy_vs_outcome` | shadow | `v0001` (cycle 2 GPU champion; cycle 1 CPU fallback in `cpu_fallback/`) | bge-small-en-v1.5, or hash projection when `sentence-transformers` is unavailable | `aed priors-review --classifier-mode shadow` | `<data-dir>/shadow/aed_proxy_vs_outcome.jsonl` |

`<data-dir>` is `--data-dir`, else `$AED_DATA_DIR`, else `.aed-data`. Artifacts are
compact JSON heads under `src/agent_efficiency_dashboard/models/<classifier>/v0001/`;
embedding weights are not bundled. A dense encoder loads lazily from the local
hugging face cache only (`local_files_only`), so shadow scoring never downloads
weights. When `sentence-transformers` or the cached weights are missing, `aed`
prints a hint on stderr and leaves
stdout and the exit code unchanged. For dense classifiers with no stdlib member
(`aed_priors_triage`, `aed_memory_decay`, `aed_cli_error_quality`) it writes no
shadow rows; `aed_turn_steering` instead falls back to its stdlib `hash_champ`
member and writes those rows, and the hint says the rows are a fallback.
`aed_proxy_vs_outcome` falls back to its bundled `cpu_fallback/` hash-projection
artifact and writes those rows, and the hint says the rows are a CPU fallback.

`aed_rework_attribution` and `aed_priors_dup_conflict` follow the same fallback
pattern. `aed_rework_attribution` scores with the cycle 3 dense champion
(`all-mpnet-base-v2` head with platt calibration, `dense_cycle3.json`) when
`sentence-transformers` and the cached weights load, else with the cycle 1 CPU
hash-projection head. `aed_priors_dup_conflict` scores with the cycle 5 blend
(0.8 x `bge-base-en-v1.5` pairwise head with lexical features and platt
calibration + 0.2 x cycle 3 CPU, `dense_cycle5.json`) when the dense encoder
loads, else with the cycle 3 CPU hash-projection head. Their rows add
`cycle_id` (`cycle_3` or `cycle_1_cpu` for rework; `cycle_5` or `cycle_3_cpu`
for dup/conflict) and `model_backend` (`dense` or `cpu_fallback`). A fallback
prints a stderr hint and still writes rows.

Operating profile for these two shadow classifiers: the latency budget is a few
seconds per shadow run on CPU, so sub-millisecond latency is not a goal. The
primary objective is quality: balanced micro-F1 0.8523 for rework cycle 3, and
for dup/conflict cycle 5 pos-recall 0.91 and pos-F1 0.84 at the locked balanced
threshold 0.48 (pos-recall 0.94 at the recall threshold 0.39). Runtime is the
optional `shadow` extra plus locally cached encoder weights; without them the
zero-dependency CPU fallback scores instead. Each dense artifact records this
in its `operating_profile` block.

## spend modes and token estimation (`aed cost`, `aed diff`)

Configure per-metric spend aggregation in `aed.toml` under `[metrics.<name>]` or override on the CLI with `--aggregation event_sum|cumulative_gauge`:

- `aggregation = "event_sum"` (default): sums additive per-event token or cost measurements (`spend_source = "measured"`).
- `aggregation = "cumulative_gauge"`: computes net deltas between consecutive ordered snapshots per project/metric (`spend_source = "gauge_delta"`). Never sums two snapshots. When `curr < prev` or `period_id`/`reset_at` changes, treats `curr` as post-reset consumption and increments `resets`.
- Deterministic token estimation fallback: when no history spend points and no raw transcript `usage` fields exist, `aed cost` estimates input/output tokens from observable turn text plus configured static context files (modeling cumulative turn context growth and flagging estimated compaction boundaries), explicitly labeled `spend_source = "estimated"` (disable with `--no-estimate`).

## verified outcomes, `aed ingest`, and 3-leg cycle time

`aed cost` excludes `merged_prs` from `verified_outcomes` by default (keeping `merged_prs` as a diagnostic row; pass `--include-merged-prs` to opt in). Only verified outcomes with `verified = true` and `reopened_or_reverted = false` count toward `verified_outcomes`.

Standard `outcome` JSONL schema (`<data-dir>/outcomes.jsonl`):

- Required: `id`, `ts` (UTC ISO-8601), `project`, `kind` (user-defined, e.g. `shipped_release`, `resolved_issue`, `completed_card`), `verified` (bool), `reopened_or_reverted` (bool, default `false`).
- Optional stage timestamps for 3-leg cycle time: `started_at`, `pr_opened_at`, `ci_active_s`, `merged_at`, `released_at`, `verified_at`, `ref`.
- Cycle-time legs reported as median/p95 seconds (missing legs report `status: "unmeasured"`): `active_build` (`started_at -> pr_opened_at`), `ci_active` (`ci_active_s`), and `handoff_review_wait` (`pr_opened_at -> merged/released/verified - ci_active_s`).

Deterministic `aed ingest` adapters (configured via `[[ingest]]` in `aed.toml` or ad-hoc CLI flags, with shared cursoring and ID deduplication):

- `github`: generic `ForgeAdapter` implementation ingesting PRs, releases, closed issues, and CI runs.
- `regex`: named-group regular expression log line parser.
- `csv`: CSV/TSV parser with declarative `field_map` and `defaults`.
- `jsonl` / `jsonl_map`: direct or dotted `field_map` JSONL parser.
- `command`: runs a user command emitting JSONL lines on stdout.

The `jsonl`, `jsonl_map`, `csv`, and `regex` adapters, and the `jsonl` and `csv` metric collectors, ingest a complete final record even when the file has no trailing newline. An incomplete final record is held until a later read completes it. JSON adapters accept boolean values for boolean fields; `jsonl_map` also accepts the strings `true` and `false` and rejects numeric values. CSV and regex accept text boolean values.

## out-of-band CLI telemetry (`AED_TELEMETRY_PATH`, `aed telemetry`)

To measure CLI command adoption, output compression, and failure exit codes with zero agent-facing CLI surface area, tools append one canonical `cli_event` JSONL line on exit when the shared environment variable `AED_TELEMETRY_PATH` is set (fail-open no-op when unset):

- Fields: `ts` (UTC ISO-8601), `agent` (or `project`), `cmd`, `exit_code` (int), optional `duration_ms`, `raw_bytes`, `shown_bytes`, `host`, `tool_version`, `id`.
- Configure multi-host globs in `[telemetry]` (`paths = ["/var/log/cli/*.jsonl"]`) and preferred-vs-raw command groups in `[[adoption]]` (`name`, `preferred = [...]`, `raw = [...]`).
- `aed telemetry`, `aed brief`, `aed render`, and `aed diff --marker` report per-agent and overall adoption rate (`preferred / (preferred + raw)`), output compression (`shown_bytes / raw_bytes`), failure rate, and top `(command_family, exit_code)` pairs.

## CI adapter metrics and 3-way classifier hook (`aed brief`, `aed diff`)

`ForgeAdapter.fetch_ci_runs` (with `GitHubForgeAdapter` built in) emits canonical `ci_run` JSONL records (`<data-dir>/ci_runs.jsonl` or paths configured under `[ci]`):

- Fields: `id`, `ts`, `project`, `workflow`, `branch`, `conclusion`, `duration_s`, `queue_wait_s`, `reused_or_skipped`, `failure_class` (`none|code_failure|infra_flake|rate_limit|cancelled|unknown`).
- Configure reuse detection in `[ci]` via `paths`, `reused_patterns`, and `reused_conclusions`.
- `aed brief` and `aed diff --marker` automatically surface median/p95 `duration_s`, `queue_wait_s`, `reused_or_skipped` rate, and failure rate by class.
- Optional pluggable 3-way `ClassifierAdapter` (`accept` / `reject` / `grey`) configured in `[classifier]` (`type = "command" | "http" | "plugin" | "deterministic"`, `mode = "shadow" | "active" | "off"`, `candidate_log`). Deterministic rules always run first; only unresolved items route to the adapter, and only `grey` items escalate for optional LLM or human review. When unconfigured, `aed` degrades cleanly to deterministic fallback with zero errors.

## Normalized transcript diagnostics and `HarnessAdapter` (`aed sessions`)

`TranscriptAdapter` (`JsonlTranscriptAdapter` built in) normalizes heterogeneous transcript JSONL into `TranscriptTurnRecord` (`session_id`, `agent`, `parent_agent`, `ts`, `tool`, `cmd_norm`, `result_chars`, `ok`, `err_sig`, `txt`, `err`) with optional `parent_agent` rollup:

- **Failure signatures & true retry livelocks:** groups failures by `(tool, cmd_norm, err_sig)` and separates true retry livelocks (same `(tool, cmd_norm)` or `(tool, err_sig)` repeating `>= livelock_repeats` times without an intervening edit) from normal edit-test cycles.
- **Oversized outputs & polling:** reports share of `result_chars` from outputs `>= oversized_output_chars` (default `4000`) with top drivers, plus `poll_calls` broken down by `(tool, target)`.
- **`HarnessAdapter` & compaction detection:** uses measured signals (`compaction_source = "measured"`) when explicit compaction markers or `context_window_used`/`input_tokens` drops exist, and falls back to agent-agnostic estimation (`compaction_source = "estimated"`) against `[sessions].context_window_tokens` (combining static context, dynamic tool bytes, summary markers, and post-threshold re-reads). Also reports static-context tax share and idle gaps.

## Priors finding lifecycle (`aed priors-review`)

`aed priors-review --persist` tracks per-finding lifecycle in `<data-dir>/priors-state.json`:

- Persists `first_seen`, `age_days`, status (`new | persisting | resolved | regressed`), and `realized_bytes_saved` when a flagged file shrinks or a finding clears.
- Semantic checks route through the optional 3-way `[classifier]` adapter when configured, logging anonymized candidates to `candidate_log` and escalating only `grey` items.
