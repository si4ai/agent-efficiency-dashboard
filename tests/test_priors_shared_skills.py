"""Tests for shared-skill deduplication and placeholder filtering in priors-review."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from agent_efficiency_dashboard.analysis.priors_review import PriorsReviewAnalyzer, _is_placeholder_ref
from agent_efficiency_dashboard.config import Config, PriorsAgentConfig, PriorsConfig
from agent_efficiency_dashboard.domain.models import MetricPoint


NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def _shared_config(tmp_path: Path, skills: Path, agents: tuple[str, ...]) -> Config:
    return Config(
        data_dir=tmp_path / "data",
        config_path=tmp_path / "aed.toml",
        priors=PriorsConfig(
            heavy_bytes_threshold=100,
            agents=tuple(
                PriorsAgentConfig(
                    id=agent,
                    label=agent,
                    project=agent,
                    skills=(str(skills / "**" / "SKILL.md"),),
                )
                for agent in agents
            ),
        ),
    )


def test_shared_skill_loads_aggregate_and_findings_dedupe(tmp_path: Path) -> None:
    skills = tmp_path / "skills"
    shared = skills / "shared-kit"
    shared.mkdir(parents=True)
    body = "# shared-kit\n" + ("Shared guidance line that is long enough to count as heavy. " * 6) + "\n"
    body += "See `release/X.Y.Z` and `docs/missing-real.md`.\n"
    (shared / "SKILL.md").write_text(body, encoding="utf-8")
    lonely = skills / "lonely-kit"
    lonely.mkdir()
    (lonely / "SKILL.md").write_text("# lonely\nshort\n", encoding="utf-8")

    agents = ("desk-a", "desk-b", "desk-c")
    cfg = _shared_config(tmp_path, skills, agents)
    pts = [
        MetricPoint(
            ts=NOW,
            project="desk-b",
            metric="skill_loads",
            value=3.0,
            source="tx",
            key="s1",
            dims={"session": "s1", "skill": "shared-kit"},
        )
    ]
    report = PriorsReviewAnalyzer(cfg).analyze(pts, now=NOW)

    unused = [f for f in report["findings"] if f["check"] == "unused"]
    assert [Path(f["path"]).parent.name for f in unused] == ["lonely-kit"]
    assert unused[0]["evidence"]["agents"] == ["desk-a", "desk-b", "desk-c"]
    assert unused[0]["agent"] == "desk-a,desk-b,desk-c"
    assert len(report["unused_skills"]) == 1

    stale = [f for f in report["findings"] if f["check"] == "stale_refs"]
    missing = sorted(f["evidence"]["missing_path"] for f in stale)
    assert missing == ["docs/missing-real.md"]
    assert stale[0]["evidence"]["agents"] == ["desk-a", "desk-b", "desk-c"]

    bloat = [f for f in report["findings"] if f["check"] == "bloat"]
    assert len(bloat) == 1
    assert bloat[0]["evidence"]["loads"] == 3
    assert bloat[0]["evidence"]["agents"] == ["desk-a", "desk-b", "desk-c"]

    ids = [f["id"] for f in report["findings"]]
    assert len(ids) == len(set(ids))


def test_unshared_skill_still_uses_its_own_project_loads(tmp_path: Path) -> None:
    skills = tmp_path / "skills"
    kit = skills / "solo-kit"
    kit.mkdir(parents=True)
    (kit / "SKILL.md").write_text("# solo\n", encoding="utf-8")
    cfg = _shared_config(tmp_path, skills, ("desk-a",))
    pts = [
        MetricPoint(
            ts=NOW,
            project="desk-z",
            metric="skill_loads",
            value=4.0,
            source="tx",
            key="s1",
            dims={"session": "s1", "skill": "solo-kit"},
        )
    ]
    report = PriorsReviewAnalyzer(cfg).analyze(pts, now=NOW)
    unused = [f for f in report["findings"] if f["check"] == "unused"]
    assert len(unused) == 1
    assert unused[0]["agent"] == "desk-a"


def test_placeholder_refs_are_ignored_but_real_missing_paths_are_kept() -> None:
    for ref in (
        "release/X.Y.Z",
        "./X.Y.Z",
        "<dir>/file.md",
        "{repo}/file.md",
        "owner/repo.md",
        "path/to/file.md",
        "foo/bar.md",
        "docs/.../file.md",
    ):
        assert _is_placeholder_ref(ref), ref
    for ref in ("docs/dev/BUILD.md", "reference/measuring-protocol.md", "release/0.9.5/notes.md", "src/app.py"):
        assert not _is_placeholder_ref(ref), ref
