"""Tests for zero-skill aed CLI: --help examples, structured JSON errors, and end-to-end commands."""

from __future__ import annotations

import json
from pathlib import Path

from agent_efficiency_dashboard.cli.main import main
from agent_efficiency_dashboard.cli.usage import COMMANDS


def test_help_for_every_subcommand_includes_examples_and_precedence(capsys) -> None:
    for cmd in COMMANDS:
        try:
            main([cmd, "--help"])
        except SystemExit as exc:
            assert exc.code == 0
        out = capsys.readouterr().out
        assert "examples:" in out
        assert "precedence:" in out


def test_cli_errors_return_structured_json_with_suggestion(capsys) -> None:
    code = main(["bref"])  # typo for brief
    assert code == 2
    err = capsys.readouterr().err
    payload = json.loads(err)
    assert "error" in payload
    assert "valid_options" in payload
    assert payload["suggestion"] == "brief"
    assert "example" in payload


def test_cli_end_to_end_init_mark_brief_render_priors_retire(tmp_path: Path, capsys) -> None:
    data_dir = tmp_path / "data"
    assert main(["init", "--data-dir", str(data_dir)]) == 0
    capsys.readouterr()

    assert main(["mark", "--data-dir", str(data_dir), "--label", "slim skill", "--kind", "skill", "--json"]) == 0
    m = json.loads(capsys.readouterr().out)
    assert m["id"] == "m1"

    assert main(["brief", "--data-dir", str(data_dir)]) == 0
    assert "# agent efficiency brief" in capsys.readouterr().out

    out_md = tmp_path / "EFFICIENCY.md"
    assert main(["render", "--data-dir", str(data_dir), "--format", "mermaid", "--out", str(out_md)]) == 0
    capsys.readouterr()
    assert out_md.exists()
    assert "flowchart LR" in out_md.read_text(encoding="utf-8")

    skill = tmp_path / "demo-skill.md"
    skill.write_text("# demo\nRun `aed brief --json`.\n", encoding="utf-8")
    assert main(["priors-review", "--data-dir", str(data_dir), "--retire", str(skill), "--json"]) == 0
    gate = json.loads(capsys.readouterr().out)
    assert gate["skill"] == "demo-skill"
    assert "verdict" in gate
