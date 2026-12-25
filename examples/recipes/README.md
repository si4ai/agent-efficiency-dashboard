# collector recipes

Ready-to-copy `aed.toml` configs for common setups. `aed` is vendor- and
agent-agnostic: every recipe reads local JSON/JSONL files, local command logs,
JSON commands, or markdown prompt, skill, and prior files, whatever agent or
platform produced them.

| recipe | use it for | LLM token cost |
|---|---|---|
| [local-agent-transcripts.toml](local-agent-transcripts.toml) | agents that write JSON/JSONL transcripts to a local folder, plus their prompt and skill files | 0 tokens end to end |
| [exported-cloud-transcripts.toml](exported-cloud-transcripts.toml) | cloud-hosted multi-agent platforms: a scheduled job exports the incremental transcript window to a local folder, paired with local command logs and priors/skills paths | export step only, then 0 tokens |
| [github-outcomes.toml](github-outcomes.toml) | outcome metrics from github: merged pull requests per author or role, workflow run pass rate, and releases, via `gh` `command` collectors | 0 tokens |
| [skills-and-priors-only.toml](skills-and-priors-only.toml) | auditing static `AGENTS.md`, `CLAUDE.md`, rules files, skills, and durable priors with no transcripts, for cold or long-running agents | 0 tokens |

## copy and adapt

1. Copy one recipe to `aed.toml` (or keep it elsewhere and pass `--config`).
   Recipes can be combined: paste the `[[collectors]]`, `[[entities]]`, and
   `[[priors.agents]]` blocks from several recipes into one file, keeping
   collector `name` values unique.
2. Edit paths, globs, project names, and (for github) `owner/repo`.
3. Run the loop:

```
aed refresh --config aed.toml
aed brief --config aed.toml
aed drags --config aed.toml
aed priors-review --config aed.toml
aed render --config aed.toml --format mermaid --out EFFICIENCY.md
```

`aed refresh` is incremental: each collector keeps a cursor, so later runs
only read new or changed files and records.

Every key in these recipes is part of the `aed.toml` schema checked by
`src/agent_efficiency_dashboard/config.py`, and `tests/test_recipes.py`
loads each recipe with `load_config`.
