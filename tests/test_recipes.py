"""Every shipped recipe under examples/recipes must load with the real config loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_efficiency_dashboard.config import load_config

RECIPES_DIR = Path(__file__).resolve().parents[1] / "examples" / "recipes"
RECIPE_FILES = sorted(RECIPES_DIR.glob("*.toml"))
EXPECTED = {
    "exported-cloud-transcripts.toml",
    "github-outcomes.toml",
    "local-agent-transcripts.toml",
    "skills-and-priors-only.toml",
}


def test_expected_recipes_are_shipped() -> None:
    assert EXPECTED <= {p.name for p in RECIPE_FILES}
    assert (RECIPES_DIR / "README.md").is_file()


@pytest.mark.parametrize("recipe", RECIPE_FILES, ids=[p.name for p in RECIPE_FILES])
def test_recipe_loads_and_declares_sources_or_priors(recipe: Path, tmp_path: Path) -> None:
    cfg = load_config(recipe, tmp_path / "data")
    assert cfg.collectors or cfg.priors.agents, f"{recipe.name} declares no collectors and no priors agents"
    names = [c.name for c in cfg.collectors]
    assert len(names) == len(set(names))


def test_skills_and_priors_recipe_needs_no_transcripts() -> None:
    cfg = load_config(RECIPES_DIR / "skills-and-priors-only.toml", RECIPES_DIR)
    assert not cfg.collectors
    assert len(cfg.priors.agents) >= 2


def test_github_outcomes_recipe_uses_command_collectors() -> None:
    cfg = load_config(RECIPES_DIR / "github-outcomes.toml", RECIPES_DIR)
    assert {c.type for c in cfg.collectors} == {"command"}
    metrics = {m.name for c in cfg.collectors for m in c.metrics}
    assert {"merged_prs", "ci_runs", "ci_passed", "releases"} <= metrics
