"""regression tests for the five aed 0.1.0 remeasure CLI/UX nits."""

from __future__ import annotations

import json
from pathlib import Path

from agent_efficiency_dashboard.cli.main import main

T0 = 1798200000000
MIN = 60_000
NO_TRANSCRIPTS = "no transcripts found; pass --transcript PATH or configure a transcripts collector"


def _usage(ts: int, uncached: int, write: int, read: int) -> dict:
    return {
        "type": "assistant",
        "ts": ts,
        "usage": {
            "input_tokens": uncached,
            "cache_creation_input_tokens": write,
            "cache_read_input_tokens": read,
        },
    }


def _flagged_session() -> list[dict]:
    return [
        _usage(T0, 100, 900, 0),
        _usage(T0 + MIN, 50, 0, 1000),
        _usage(T0 + 8 * MIN, 100, 1200, 100),
    ]


def test_nit1_sessions_without_transcript_or_collector_warns(tmp_path: Path, capsys) -> None:
    data = tmp_path / "data"
    assert main(["sessions", "--data-dir", str(data)]) == 0
    out = capsys.readouterr().out
    assert "sessions scanned: 0" in out
    assert "## warnings" in out
    assert NO_TRANSCRIPTS in out

    assert main(["sessions", "--data-dir", str(data), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert NO_TRANSCRIPTS in payload["warnings"]


def test_nit1_sessions_with_transcript_has_no_missing_warning(tmp_path: Path, capsys) -> None:
    p = tmp_path / "session-a.json"
    p.write_text(json.dumps(_flagged_session()), encoding="utf-8")
    assert main(["sessions", "--data-dir", str(tmp_path / "data"), "--transcript", str(p), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert NO_TRANSCRIPTS not in payload["warnings"]
    assert payload["sessions_scanned"] == 1


def test_nit2_typo_example_follows_suggestion(capsys) -> None:
    assert main(["sesions"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["suggestion"] == "sessions"
    assert err["example"] == "aed sessions --help"


def test_nit3_bad_since_on_priors_review_points_to_its_help(tmp_path: Path, capsys) -> None:
    assert main(["priors-review", "--data-dir", str(tmp_path / "data"), "--since", "bad"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert "invalid timestamp" in err["error"]
    assert err["example"] == "aed priors-review --help"


def test_nit4_bad_format_lists_format_choices(tmp_path: Path, capsys) -> None:
    data = str(tmp_path / "data")
    for cmd, choices in (
        ("sessions", ["markdown", "md", "mermaid", "markdown-mermaid", "json"]),
        ("priors-review", ["markdown", "md", "mermaid", "markdown-mermaid", "json"]),
        ("render", ["mermaid", "markdown-mermaid", "markdown", "md", "json"]),
    ):
        assert main([cmd, "--data-dir", data, "--format", "bogus"]) == 2
        err = json.loads(capsys.readouterr().err)
        assert "invalid choice" in err["error"]
        assert err["valid_options"] == choices


def test_nit4_bad_subcommand_still_lists_commands(capsys) -> None:
    assert main(["sesions"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert "sessions" in err["valid_options"]
    assert "--format" not in err["valid_options"]


def test_nit5_session_id_defaults_to_file_stem(tmp_path: Path, capsys) -> None:
    p = tmp_path / "session-a.json"
    p.write_text(json.dumps(_flagged_session()), encoding="utf-8")
    data = str(tmp_path / "data")
    assert main(["sessions", "--data-dir", data, "--transcript", str(p)]) == 0
    out = capsys.readouterr().out
    assert "| cache_idle_rewrite | all | session-a |" in out
    assert "| main |" not in out

    assert main(["sessions", "--data-dir", data, "--transcript", str(p), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["flags"]
    assert {f["session"] for f in payload["flags"]} == {"session-a"}


def test_nit5_explicit_session_id_is_kept(tmp_path: Path, capsys) -> None:
    p = tmp_path / "session-b.json"
    p.write_text(json.dumps({"id": "run-7", "recs": _flagged_session()}), encoding="utf-8")
    assert main(["sessions", "--data-dir", str(tmp_path / "data"), "--transcript", str(p), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["flags"]
    assert {f["session"] for f in payload["flags"]} == {"run-7"}
