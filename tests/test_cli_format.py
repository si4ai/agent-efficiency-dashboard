"""output format flags: --json, --md, and --format md|markdown|json across aed subcommands."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from agent_efficiency_dashboard.cli.main import main
from agent_efficiency_dashboard.cli.usage import COMMANDS

MD_FLAGS = (["--md"], ["--format", "md"], ["--format", "markdown"])
JSON_FLAGS = (["--json"], ["--format", "json"])
DEFAULT_TEXT_COMMANDS = ("init", "refresh", "brief", "drags", "entities", "export", "diff", "sessions", "priors-review")
MERMAID_FENCE = "`" * 3 + "mermaid"


def _setup(tmp_path: Path, capsys) -> str:
    data = str(tmp_path / "data")
    assert main(["init", "--data-dir", data]) == 0
    assert main(["mark", "--data-dir", data, "--label", "baseline"]) == 0
    capsys.readouterr()
    return data


def _argv(cmd: str, data: str, flags: list[str]) -> list[str]:
    extra = {
        "mark": ["--label", "probe"],
        "diff": ["--marker", "m1"],
    }.get(cmd, [])
    return [cmd, "--data-dir", data, *extra, *flags]


def _run(argv: list[str], capsys) -> str:
    assert main(argv) == 0, argv
    return capsys.readouterr().out


def _stable(text: str) -> list[str]:
    # drop or normalize lines that carry wall-clock timestamps so runs compare equal.
    return [
        re.sub(r"^# refresh \([^)]+\)$", "# refresh (<normalized>)", line)
        for line in text.splitlines()
        if "generated:" not in line
    ]


@pytest.mark.parametrize("cmd", COMMANDS)
def test_every_subcommand_help_lists_format_flags(cmd: str, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main([cmd, "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--format", "--md", "--json"):
        assert flag in out, (cmd, flag)
    assert "md is an alias for markdown" in " ".join(out.split())


@pytest.mark.parametrize("cmd", COMMANDS)
@pytest.mark.parametrize("flags", JSON_FLAGS)
def test_json_flags_print_json_object(cmd: str, flags: list[str], tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    payload = json.loads(_run(_argv(cmd, data, flags), capsys))
    assert isinstance(payload, dict)
    assert "view" in payload


@pytest.mark.parametrize("cmd", COMMANDS)
@pytest.mark.parametrize("flags", MD_FLAGS)
def test_md_flags_print_non_json_text(cmd: str, flags: list[str], tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    out = _run(_argv(cmd, data, flags), capsys)
    assert out.strip()
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)


@pytest.mark.parametrize("cmd", DEFAULT_TEXT_COMMANDS)
@pytest.mark.parametrize("flags", MD_FLAGS)
def test_md_flags_match_default_output(cmd: str, flags: list[str], tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    default = _run(_argv(cmd, data, []), capsys)
    chosen = _run(_argv(cmd, data, flags), capsys)
    assert _stable(chosen) == _stable(default)


def test_mark_md_flags_keep_default_text_shape(tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    for flags in MD_FLAGS:
        out = _run(_argv("mark", data, flags), capsys)
        assert out.startswith("recorded marker m")
        assert out.rstrip().endswith(": probe")


def test_defaults_stay_compact_text_and_render_stays_mermaid(tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    assert _run(["init", "--data-dir", data], capsys).startswith("data dir ready:")
    assert _run(["export", "--data-dir", data], capsys).strip() == str(Path(data) / "latest.json")
    assert _run(["brief", "--data-dir", data], capsys).startswith("# agent efficiency brief")
    rendered = _run(["render", "--data-dir", data], capsys)
    assert MERMAID_FENCE in rendered
    explicit_md = _run(["render", "--data-dir", data, "--md"], capsys)
    assert explicit_md.startswith("# agent efficiency brief")
    assert MERMAID_FENCE not in explicit_md
    by_format = _run(["render", "--data-dir", data, "--format", "md"], capsys)
    assert _stable(by_format) == _stable(explicit_md)


def test_init_json_reports_written_then_kept_config(tmp_path: Path, capsys) -> None:
    data = str(tmp_path / "fresh")
    first = json.loads(_run(["init", "--data-dir", data, "--json"], capsys))
    assert first["view"] == "init"
    assert first["config_written"] is True
    assert first["config_path"] == str(Path(data) / "aed.toml")
    assert first["message"].startswith("initialized ")
    second = json.loads(_run(["init", "--data-dir", data, "--format", "json"], capsys))
    assert second["config_written"] is False
    assert second["message"].startswith("data dir ready:")


def test_export_json_reports_path_and_payload_and_still_writes_file(tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    out = tmp_path / "dash.json"
    result = json.loads(_run(["export", "--data-dir", data, "--out", str(out), "--json"], capsys))
    assert result["view"] == "export"
    assert result["path"] == str(out)
    assert result["payload"] == json.loads(out.read_text(encoding="utf-8"))
    default = json.loads(_run(["export", "--data-dir", data, "--format", "json"], capsys))
    assert default["path"] == str(Path(data) / "latest.json")
    assert (Path(data) / "latest.json").exists()


def test_render_json_shorthand_matches_format_json(tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    short = json.loads(_run(["render", "--data-dir", data, "--json"], capsys))
    full = json.loads(_run(["render", "--data-dir", data, "--format", "json"], capsys))
    assert short["view"] == "render"
    assert set(short) == set(full)


def test_md_shorthand_selects_markdown_on_mermaid_default(tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    out = _run(["sessions", "--data-dir", data, "--md"], capsys)
    assert MERMAID_FENCE not in out
    as_json = json.loads(_run(["brief", "--data-dir", data, "--json"], capsys))
    assert as_json["view"] == "brief"


CONFLICTS = (
    ["--md", "--json"],
    ["--json", "--md"],
    ["--format", "md", "--json"],
    ["--format", "markdown", "--json"],
    ["--format", "json", "--md"],
    ["--json", "--format", "md"],
)
CONSISTENT = (
    ["--format", "json", "--json"],
    ["--json", "--format", "json"],
    ["--md", "--format", "markdown"],
    ["--format", "md", "--md"],
    ["--md"],
    ["--json"],
    ["--format", "md"],
    [],
)


@pytest.mark.parametrize("cmd", COMMANDS)
@pytest.mark.parametrize("flags", CONFLICTS)
def test_conflicting_format_flags_exit_2_with_self_correcting_error(
    cmd: str, flags: list[str], tmp_path: Path, capsys
) -> None:
    data = _setup(tmp_path, capsys)
    assert main(_argv(cmd, data, flags)) == 2, (cmd, flags)
    captured = capsys.readouterr()
    assert captured.out == ""
    err = json.loads(captured.err)
    assert "conflicting output format flags" in err["error"]
    assert "pass only one of --format, --md, --json" in err["error"]
    assert err["example"].startswith(f"aed {cmd} ")


@pytest.mark.parametrize("cmd", COMMANDS)
@pytest.mark.parametrize("flags", CONSISTENT)
def test_consistent_or_single_format_flags_stay_valid(cmd: str, flags: list[str], tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    assert main(_argv(cmd, data, flags)) == 0, (cmd, flags)
    out = capsys.readouterr().out
    if "--json" in flags or flags[-2:] == ["--format", "json"]:
        assert json.loads(out)["view"] == cmd


@pytest.mark.parametrize("cmd", ("render", "sessions", "priors-review"))
@pytest.mark.parametrize("flags", (["--md", "--format", "mermaid"], ["--json", "--format", "mermaid"], ["--format", "markdown-mermaid", "--md"]))
def test_mermaid_conflicts_with_md_or_json(cmd: str, flags: list[str], tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    assert main(_argv(cmd, data, flags)) == 2
    assert "conflicting output format flags" in json.loads(capsys.readouterr().err)["error"]


@pytest.mark.parametrize("cmd", ("render", "sessions", "priors-review"))
def test_mermaid_alone_stays_valid(cmd: str, tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    assert main(_argv(cmd, data, ["--format", "mermaid"])) == 0


TEXT_ONLY = ("init", "export", "refresh", "mark", "brief", "diff", "drags", "entities")


@pytest.mark.parametrize("cmd", TEXT_ONLY)
def test_bad_format_on_text_commands_lists_choices(cmd: str, tmp_path: Path, capsys) -> None:
    data = _setup(tmp_path, capsys)
    assert main(_argv(cmd, data, ["--format", "bogus"])) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["valid_options"] == ["markdown", "md", "json"]


NON_MERMAID = ("init", "export", "refresh", "mark", "brief", "diff", "drags", "entities")


@pytest.mark.parametrize("cmd", NON_MERMAID)
@pytest.mark.parametrize(
    "flags",
    (
        ["--md", "--format", "mermaid"],
        ["--json", "--format", "mermaid"],
        ["--format", "mermaid", "--md"],
        ["--format=mermaid", "--json"],
        ["--md", "--format", "markdown-mermaid"],
    ),
)
def test_mermaid_conflict_on_non_mermaid_commands_reports_conflict(
    cmd: str, flags: list[str], tmp_path: Path, capsys
) -> None:
    data = _setup(tmp_path, capsys)
    assert main(_argv(cmd, data, flags)) == 2, (cmd, flags)
    captured = capsys.readouterr()
    assert captured.out == ""
    err = json.loads(captured.err)
    assert "conflicting output format flags" in err["error"]
    assert "pass only one of --format, --md, --json" in err["error"]
    assert err["example"].startswith(f"aed {cmd} ")


@pytest.mark.parametrize("cmd", NON_MERMAID)
@pytest.mark.parametrize("value", ("mermaid", "markdown-mermaid"))
def test_mermaid_alone_on_non_mermaid_commands_stays_invalid_choice(
    cmd: str, value: str, tmp_path: Path, capsys
) -> None:
    data = _setup(tmp_path, capsys)
    assert main(_argv(cmd, data, ["--format", value])) == 2
    err = json.loads(capsys.readouterr().err)
    assert f"invalid choice: '{value}'" in err["error"]
    assert err["valid_options"] == ["markdown", "md", "json"]


@pytest.mark.parametrize("cmd", NON_MERMAID)
@pytest.mark.parametrize("flags", (["--format", "bogus", "--md"], ["--json", "--format", "bogus"]))
def test_unknown_format_with_shorthand_stays_invalid_choice(
    cmd: str, flags: list[str], tmp_path: Path, capsys
) -> None:
    data = _setup(tmp_path, capsys)
    assert main(_argv(cmd, data, flags)) == 2
    err = json.loads(capsys.readouterr().err)
    assert "invalid choice: 'bogus'" in err["error"]
