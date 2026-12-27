"""tests for prior statement extraction: YAML frontmatter and raw JSON config lines are not statements."""

from __future__ import annotations

from pathlib import Path

from agent_efficiency_dashboard.analysis.priors_review import (
    PriorsReviewAnalyzer,
    _frontmatter_line_numbers,
    _is_json_config_line,
)
from agent_efficiency_dashboard.config import Config, PriorsAgentConfig, PriorsConfig


def _analyze(tmp_path: Path, *, skills: tuple[str, ...] = (), personas: tuple[str, ...] = ()) -> tuple[list[dict], dict]:
    cfg = Config(
        data_dir=tmp_path / "data",
        config_path=tmp_path / "aed.toml",
        priors=PriorsConfig(
            agents=(PriorsAgentConfig(id="worker-a", label="worker a", project="worker-a", skills=skills, personas=personas),),
        ),
    )
    sink: list[dict] = []
    report = PriorsReviewAnalyzer(cfg).analyze([], statement_sink=sink, help_texts={})
    return sink, report


def test_frontmatter_line_numbers_cover_closed_leading_block() -> None:
    lines = ["---", "name: demo", "description: >-", "  folded text", "---", "body line."]
    assert _frontmatter_line_numbers(lines) == {1, 2, 3, 4, 5}
    assert _frontmatter_line_numbers(["---", "title: x", "...", "body."]) == {1, 2, 3}
    # no frontmatter, or an opener that never closes, leaves every line as content
    assert _frontmatter_line_numbers(["body.", "---", "name: x", "---"]) == set()
    assert _frontmatter_line_numbers(["---", "name: x", "body."]) == set()


def test_json_config_line_detection(tmp_path: Path) -> None:
    md = tmp_path / "skill.md"
    assert _is_json_config_line(tmp_path / "profile.json", "you are a plain text line.")
    assert _is_json_config_line(md, "{")
    assert _is_json_config_line(md, "},")
    assert _is_json_config_line(md, '"avatarColor": "blue",')
    assert not _is_json_config_line(md, 'use the "shadow" extra when scoring.')
    assert not _is_json_config_line(md, "keep one rule per line.")


def test_yaml_frontmatter_is_not_extracted_as_statements(tmp_path: Path) -> None:
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "demo.md").write_text(
        "---\n"
        "name: demo skill\n"
        "description: >-\n"
        "  use when reviewing demo output for the demo skill.\n"
        "---\n"
        "# demo\n"
        "check the demo output before you report the result.\n"
        "---\n"
        "record the demo result in the report.\n",
        encoding="utf-8",
    )
    sink, _ = _analyze(tmp_path, skills=(str(skills / "*.md"),))
    texts = [s["text"] for s in sink]
    assert "check the demo output before you report the result." in texts
    # a horizontal rule after the frontmatter does not open a second block
    assert "record the demo result in the report." in texts
    assert not any(t.startswith(("name:", "description:")) for t in texts)
    assert not any("reviewing demo output" in t for t in texts)
    assert "---" not in texts


def test_json_persona_config_lines_are_not_extracted_as_statements(tmp_path: Path) -> None:
    persona = tmp_path / "profile.json"
    persona.write_text(
        "{\n"
        '  "name": "worker-a",\n'
        '  "description": "you are worker-a. review every change before you report.",\n'
        '  "avatarColor": "blue",\n'
        '  "harness": "temporal"\n'
        "}\n",
        encoding="utf-8",
    )
    notes = tmp_path / "notes.md"
    notes.write_text(
        "keep the persona notes short.\n"
        '{"inline": "json object line"}\n'
        '"quotedKey": "value",\n',
        encoding="utf-8",
    )
    sink, _ = _analyze(tmp_path, personas=(str(persona), str(notes)))
    texts = [s["text"] for s in sink]
    assert texts == ["keep the persona notes short."]


def test_filtering_statements_keeps_duplicate_findings(tmp_path: Path) -> None:
    skills = tmp_path / "skills"
    skills.mkdir()
    body = "---\nname: {name}\n---\nverify the output schema before saving any artifact to disk.\n"
    (skills / "one.md").write_text(body.format(name="one"), encoding="utf-8")
    (skills / "two.md").write_text(body.format(name="two"), encoding="utf-8")
    sink, report = _analyze(tmp_path, skills=(str(skills / "*.md"),))
    assert [s["text"] for s in sink] == ["verify the output schema before saving any artifact to disk."] * 2
    assert report["summary"]["duplicates"] == 1
