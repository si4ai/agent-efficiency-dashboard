"""tests for session diagnostics: cache idle rewrites, compaction cliffs, and tool-error livelocks."""

from __future__ import annotations

import json
from pathlib import Path

from agent_efficiency_dashboard.analysis.session_diagnostics import (
    analyze_sessions,
    extract_token_split,
)
from agent_efficiency_dashboard.cli.main import main
from agent_efficiency_dashboard.config import Config

T0 = 1798200000000
MIN = 60_000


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


def _write(tmp_path: Path, name: str, payload: object) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def _cfg(tmp_path: Path) -> Config:
    return Config(data_dir=tmp_path, config_path=None)


def test_token_split_shapes() -> None:
    a = extract_token_split(_usage(T0, 100, 50, 850))
    assert a is not None and (a.uncached, a.cache_write, a.cache_read) == (100, 50, 850)
    b = extract_token_split({"usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 600}}})
    assert b is not None and (b.uncached, b.cache_write, b.cache_read) == (400, 0, 600)
    c = extract_token_split({"uncached_input_tokens": 10, "cache_write": 20, "cache_read": 30})
    assert c is not None and (c.uncached, c.cache_write, c.cache_read) == (10, 20, 30)
    assert extract_token_split({"k": "text", "len": 5}) is None


def test_idle_cache_rewrite_flagged_after_pause_over_five_minutes(tmp_path: Path) -> None:
    recs = [
        _usage(T0, 100, 900, 0),
        _usage(T0 + 1 * MIN, 50, 0, 1000),
        _usage(T0 + 8 * MIN, 100, 1200, 100),
        _usage(T0 + 9 * MIN, 40, 0, 1300),
    ]
    p = _write(tmp_path, "s.json", recs)
    rep = analyze_sessions(_cfg(tmp_path), paths=[str(p)])
    assert rep["input_tokens"] == {
        "uncached": 290.0,
        "cache_write": 2100.0,
        "cache_read": 2400.0,
        "total": 4790.0,
    }
    assert rep["weighted_cost"]["cache_write"] == 2625.0
    assert rep["weighted_cost"]["cache_read"] == 240.0
    idle = [f for f in rep["flags"] if f["kind"] == "cache_idle_rewrite"]
    assert len(idle) == 1
    assert idle[0]["idle_minutes"] == 7
    assert idle[0]["cache_write"] == 1200


def test_pause_of_exactly_five_minutes_or_warm_cache_is_not_flagged(tmp_path: Path) -> None:
    recs = [
        _usage(T0, 10, 0, 1000),
        _usage(T0 + 5 * MIN, 10, 900, 0),
        _usage(T0 + 20 * MIN, 10, 100, 2000),
    ]
    p = _write(tmp_path, "s.json", recs)
    rep = analyze_sessions(_cfg(tmp_path), paths=[str(p)])
    assert [f for f in rep["flags"] if f["kind"] == "cache_idle_rewrite"] == []


def test_idle_threshold_override(tmp_path: Path) -> None:
    recs = [_usage(T0, 10, 0, 1000), _usage(T0 + 7 * MIN, 10, 900, 0)]
    p = _write(tmp_path, "s.json", recs)
    assert analyze_sessions(_cfg(tmp_path), paths=[str(p)])["flag_counts"]["cache_idle_rewrite"] == 1
    rep = analyze_sessions(_cfg(tmp_path), paths=[str(p)], overrides={"idle_minutes": 10})
    assert rep["flag_counts"]["cache_idle_rewrite"] == 0
    assert rep["thresholds"]["idle_minutes"] == 10


def test_compaction_cliff_cache_hit_drop_and_token_spike(tmp_path: Path) -> None:
    recs = [
        _usage(T0, 100, 0, 1900),
        {"type": "compaction", "ts": T0 + MIN},
        _usage(T0 + 2 * MIN, 1500, 300, 200),
    ]
    p = _write(tmp_path, "s.json", recs)
    rep = analyze_sessions(_cfg(tmp_path), paths=[str(p)])
    cliffs = [f for f in rep["flags"] if f["kind"] == "compaction_cliff"]
    assert len(cliffs) == 1
    assert cliffs[0]["reason"] == "cache_hit_drop"


def test_compaction_without_drop_is_not_flagged(tmp_path: Path) -> None:
    recs = [
        _usage(T0, 100, 0, 900),
        {"type": "summary", "ts": T0 + MIN},
        _usage(T0 + 2 * MIN, 100, 0, 950),
    ]
    p = _write(tmp_path, "s.json", recs)
    rep = analyze_sessions(_cfg(tmp_path), paths=[str(p)])
    assert rep["flag_counts"]["compaction_cliff"] == 0


def _result(tool: str, exit_code: int | None = None, flags: list[str] | None = None) -> dict:
    row: dict = {"k": "result", "n": tool, "role": "tool", "len": 20, "exit": [], "flags": flags or []}
    if exit_code is not None:
        row["exit"] = [exit_code]
    return row


def test_tool_error_livelock_three_consecutive_failures(tmp_path: Path) -> None:
    recs = [
        {"k": "use", "n": "shell_tool", "role": "assistant", "len": 5},
        _result("shell_tool", 1),
        _result("shell_tool", flags=["traceback"]),
        _result("other_tool", 0),
        _result("shell_tool", 2),
        _result("shell_tool", 0),
        _result("shell_tool", 1),
        _result("shell_tool", 1),
    ]
    p = _write(tmp_path, "s.json", recs)
    rep = analyze_sessions(_cfg(tmp_path), paths=[str(p)])
    locks = [f for f in rep["flags"] if f["kind"] == "tool_error_livelock"]
    assert len(locks) == 1
    assert locks[0]["tool"] == "shell_tool"
    assert locks[0]["failures"] == 3
    rep2 = analyze_sessions(_cfg(tmp_path), paths=[str(p)], overrides={"livelock_repeats": 4})
    assert rep2["flag_counts"]["tool_error_livelock"] == 0


def test_transcripts_without_usage_report_unavailable_and_count_idle_gaps(tmp_path: Path) -> None:
    recs = [
        {"k": "text", "role": "user", "len": 10, "ts": T0},
        {"k": "text", "role": "user", "len": 10, "ts": T0 + 9 * MIN},
        {"k": "text", "role": "user", "len": 10, "ts": T0 + 30 * MIN},
    ]
    p = _write(tmp_path, "s.json", recs)
    rep = analyze_sessions(_cfg(tmp_path), paths=[str(p)])
    assert rep["usage_turns"] == 0
    assert rep["idle_gaps_without_usage"] == 2
    assert rep["flag_counts"]["cache_idle_rewrite"] == "unavailable"
    assert rep["flag_counts"]["compaction_cliff"] == "unavailable"
    assert any("no usage fields" in w for w in rep["warnings"])


def test_output_order_is_deterministic(tmp_path: Path) -> None:
    a = [_usage(T0, 10, 0, 900), _usage(T0 + 9 * MIN, 10, 800, 0)]
    _write(tmp_path, "b.json", a)
    _write(tmp_path, "a.json", a)
    rep1 = analyze_sessions(_cfg(tmp_path), paths=[str(tmp_path)])
    rep2 = analyze_sessions(_cfg(tmp_path), paths=[str(tmp_path)])
    assert rep1 == rep2
    assert [s["source"] for s in rep1["sessions"]] == ["a.json", "b.json"]


def test_cli_sessions_markdown_mermaid_json_and_errors(tmp_path: Path, capsys) -> None:
    recs = [
        _usage(T0, 100, 0, 1900),
        {"type": "compaction", "ts": T0 + MIN},
        _usage(T0 + 9 * MIN, 200, 1500, 100),
        _result("shell_tool", 1),
        _result("shell_tool", 1),
        _result("shell_tool", 1),
    ]
    p = _write(tmp_path, "s.json", recs)
    data = tmp_path / "data"
    assert main(["sessions", "--data-dir", str(data), "--transcript", str(p)]) == 0
    out = capsys.readouterr().out
    assert "# session diagnostics" in out
    assert "cache_idle_rewrite" in out
    assert "compaction_cliff" in out
    assert "tool_error_livelock" in out

    assert main(["sessions", "--data-dir", str(data), "--transcript", str(p), "--format", "mermaid"]) == 0
    assert "```mermaid" in capsys.readouterr().out

    assert main(["sessions", "--data-dir", str(data), "--transcript", str(p), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["view"] == "sessions"
    assert payload["input_tokens"]["cache_write"] == 1500
    assert payload["flag_counts"]["tool_error_livelock"] == 1

    assert main(["sessions", "--data-dir", str(data), "--transcript", str(p), "--livelock-repeats", "1"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert "livelock_repeats" in err["error"]

    try:
        main(["sessions", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    assert "examples:" in capsys.readouterr().out


def test_cli_brief_includes_session_section_from_config(tmp_path: Path, capsys) -> None:
    tx = tmp_path / "tx"
    tx.mkdir()
    _write(tx, "one.json", [_usage(T0, 10, 0, 100), _usage(T0 + 9 * MIN, 10, 500, 0)])
    data = tmp_path / "data"
    data.mkdir()
    (data / "aed.toml").write_text(
        f'[[collectors]]\nname = "tx"\ntype = "transcripts"\nproject = "desk"\npath = "{tx}/*.json"\n\n'
        "[sessions]\nidle_minutes = 5\n",
        encoding="utf-8",
    )
    assert main(["brief", "--data-dir", str(data), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sessions"]["flag_counts"]["cache_idle_rewrite"] == 1
    assert main(["brief", "--data-dir", str(data)]) == 0
    assert "## session diagnostics" in capsys.readouterr().out
    assert main(["render", "--data-dir", str(data), "--format", "json"]) == 0
    rendered = json.loads(capsys.readouterr().out)
    assert rendered["sessions"]["sessions_scanned"] == 1
    assert main(["export", "--data-dir", str(data)]) == 0
    capsys.readouterr()
    latest = json.loads((data / "latest.json").read_text(encoding="utf-8"))
    assert latest["sessions"]["input_tokens"]["cache_write"] == 500
