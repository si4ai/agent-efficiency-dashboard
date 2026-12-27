"""Tests for zero-skill aed CLI: --help examples, structured JSON errors, and end-to-end commands."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

import pytest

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


def test_refresh_help_examples_run_after_fresh_init(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["refresh", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "agent-transcripts" not in out
    examples = [line.strip() for line in out.split("examples:", 1)[1].splitlines() if line.strip().startswith("aed ")]
    assert examples
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    cwd = os.getcwd()
    os.chdir(fresh)
    try:
        assert main(["init"]) == 0
        capsys.readouterr()
        for example in examples:
            argv = shlex.split(example.split("(", 1)[0].strip())
            assert argv[0] == "aed"
            if "NAME" in argv:
                continue
            assert main(argv[1:]) == 0, example
            capsys.readouterr()
    finally:
        os.chdir(cwd)


def _has_unquoted_shell_meta(line: str) -> bool:
    quote = ""
    for ch in line:
        if quote:
            if ch == quote:
                quote = ""
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch in "([":
            return True
    return bool(quote)


def test_refresh_help_example_lines_are_valid_shell_syntax(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["refresh", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    lines = out.split("examples:", 1)[1].splitlines()
    examples = [line.strip() for line in lines if line.strip().startswith("aed ")]
    assert "aed refresh --collector NAME --json" in examples
    for example in examples:
        assert not _has_unquoted_shell_meta(example), example
        argv = shlex.split(example)
        assert argv[0] == "aed"
