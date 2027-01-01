"""card #1687: transcript schema diagnostics, unavailable usage metrics, consolidated optional-feature status."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_efficiency_dashboard.analysis import shadow_candidates as candidates
from agent_efficiency_dashboard.analysis import shadow_classifiers as shadow
from agent_efficiency_dashboard.cli.main import main

SCHEMA = "README.md#transcript-input-schema"
T0 = 1798200000000
MIN = 60_000

MISSING = [
    {"k": "text", "role": "user", "len": 10, "ts": T0},
    {"k": "use", "n": "shell", "role": "assistant", "len": 5, "ts": T0 + 1000},
    {"k": "result", "n": "shell", "role": "tool", "len": 20, "exit": [1], "ts": T0 + 2000},
    {"type": "compaction", "ts": T0 + 3000},
    {"k": "text", "role": "user", "len": 10, "ts": T0 + 9 * MIN},
]

FULL = [
    {"role": "user", "txt": "please fix the failing test", "ts": T0},
    {"role": "assistant", "usage": {"input_tokens": 100, "cache_creation_input_tokens": 900, "cache_read_input_tokens": 0}, "ts": T0 + 1000},
    {"k": "use", "n": "shell", "role": "assistant", "input": {"command": "pytest -q"}, "ts": T0 + 2000},
    {"k": "result", "n": "shell", "role": "tool", "exit": [1], "err": "FAILED tests/test_x.py::test_y - AssertionError: expected 1 got 2", "ts": T0 + 3000},
    {"role": "assistant", "usage": {"input_tokens": 100, "cache_creation_input_tokens": 1200, "cache_read_input_tokens": 50}, "ts": T0 + 9 * MIN},
]


def _stub(dim: int):
    def encode(texts):
        rows = []
        for text in texts:
            seed = sum(ord(ch) for ch in text) or 1
            vec = [((seed + i) % 17) / 17.0 for i in range(dim)]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            rows.append([v / norm for v in vec])
        return rows

    return encode


def _setup(tmp_path: Path, records: list | None, name: str = "s.jsonl") -> tuple[Path, Path, Path]:
    tx = tmp_path / "tx"
    tx.mkdir(exist_ok=True)
    if records is not None:
        (tx / name).write_text(json.dumps(records), encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    cfg = data / "aed.toml"
    cfg.write_text(
        "[[collectors]]\n"
        'name = "tx"\n'
        'type = "transcripts"\n'
        'project = "desk"\n'
        f'path = "{tx}/*.jsonl"\n',
        encoding="utf-8",
    )
    return tx, data, cfg


def _history(data: Path) -> None:
    rows = [
        {"ts": "2026-12-20T12:00:00Z", "project": "desk", "metric": "merged_prs", "value": 2, "source": "test", "key": "k1"},
    ]
    (data / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _run(capsys, args: list[str]) -> tuple[int, str, str]:
    rc = main(args)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_a_missing_usage_is_diagnosed_and_not_reported_as_zero(tmp_path: Path, capsys) -> None:
    tx, data, cfg = _setup(tmp_path, MISSING)
    _history(data)
    rc, out, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--json", "--classifier-mode", "off"])
    assert rc == 0
    rep = json.loads(out)
    assert rep["usage_turns"] == 0
    assert rep["flag_counts"]["cache_idle_rewrite"] == "unavailable"
    assert rep["flag_counts"]["compaction_cliff"] == "unavailable"
    diag = rep["schema_diagnostics"]
    assert diag["status"] == "missing_fields" and diag["usage_coverage"] == "none"
    assert diag["usage"]["missing"] + diag["usage"]["empty"] == 0 and diag["model_turns"] == 0
    assert any("usage" in m and SCHEMA in m for m in diag["messages"])
    rc, md, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--classifier-mode", "off"])
    assert "cache idle rewrites unavailable, compaction cliffs unavailable" in md
    assert SCHEMA in md

    rc, out, _ = _run(capsys, ["cost", "--config", str(cfg), "--data-dir", str(data), "--json"])
    assert rc == 0
    cost = json.loads(out)
    assert cost["totals"]["per_outcome"]["merged_prs"]["cost_per_outcome"] is None
    assert any("usage" in m and SCHEMA in m for m in cost["warnings"])
    rc, md, _ = _run(capsys, ["cost", "--config", str(cfg), "--data-dir", str(data)])
    assert "N/A" in md and SCHEMA in md


def test_b_complete_usage_and_text_fields_score_normally(tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _stub(384)
    monkeypatch.setattr(shadow, "encode_with_sentence_transformer", lambda m, t: _stub(768 if "base" in m else 384)(t))
    monkeypatch.setattr(candidates, "encode_with_sentence_transformer", lambda m, t: _stub(768 if "base" in m or "mpnet" in m else 384)(t))
    tx, data, cfg = _setup(tmp_path, FULL)
    _history(data)
    rc, out, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--json"])
    assert rc == 0
    rep = json.loads(out)
    assert rep["usage_turns"] == 2
    assert isinstance(rep["flag_counts"]["cache_idle_rewrite"], int)
    assert rep["flag_counts"]["cache_idle_rewrite"] == 1
    assert rep["usage_coverage"] == "complete"
    assert rep["schema_diagnostics"]["status"] == "ok"
    assert (data / "shadow" / "aed_turn_steering.jsonl").read_text(encoding="utf-8").strip()
    assert (data / "shadow" / "aed_cli_error_quality.jsonl").read_text(encoding="utf-8").strip()

    rc, out, _ = _run(capsys, ["cost", "--config", str(cfg), "--data-dir", str(data), "--json"])
    cost = json.loads(out)
    assert cost["spend"]["source"] == "transcripts"
    assert cost["totals"]["per_outcome"]["merged_prs"]["cost_per_outcome"] > 0


def test_b_partial_usage_coverage_is_shown(tmp_path: Path, capsys) -> None:
    recs = FULL + [{"role": "assistant", "content": "no usage on this turn", "ts": T0 + 10 * MIN}]
    tx, data, cfg = _setup(tmp_path, recs)
    rc, out, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--classifier-mode", "off"])
    assert "usage coverage: partial" in out
    assert "partial coverage, 2 of 3 model turns carry usage" in out


def test_c_missing_text_fields_name_fields_and_schema(tmp_path: Path, capsys) -> None:
    tx, data, cfg = _setup(tmp_path, MISSING)
    rc, out, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--json", "--classifier-mode", "off"])
    diag = json.loads(out)["schema_diagnostics"]
    turn = [m for m in diag["messages"] if m.startswith("aed_turn_steering")]
    err = [m for m in diag["messages"] if m.startswith("aed_cli_error_quality")]
    assert turn and "txt" in turn[0] and SCHEMA in turn[0] and diag["turn_text"]["missing"] == 2
    assert err and "err" in err[0] and SCHEMA in err[0] and diag["error_text"]["missing"] == 1


def test_c_empty_text_field_is_distinct_from_missing(tmp_path: Path, capsys) -> None:
    tx, data, cfg = _setup(tmp_path, [{"role": "user", "txt": "", "ts": T0}])
    rc, out, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--json", "--classifier-mode", "off"])
    diag = json.loads(out)["schema_diagnostics"]
    assert diag["turn_text"] == {"present": 0, "empty": 1, "missing": 0}


def test_d_empty_input_is_no_input_not_schema_error(tmp_path: Path, capsys) -> None:
    tx, data, cfg = _setup(tmp_path, None)
    (tx / "empty.jsonl").write_text("", encoding="utf-8")
    rc, out, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--json", "--classifier-mode", "off"])
    assert rc == 0
    diag = json.loads(out)["schema_diagnostics"]
    assert diag["status"] == "no_input"
    assert any("no transcript input" in m for m in diag["messages"])
    assert not any("missing or empty" in m for m in diag["messages"])


def test_d_measured_zero_usage_is_not_missing(tmp_path: Path, capsys) -> None:
    recs = [{"role": "assistant", "usage": {"input_tokens": 0, "cache_read_input_tokens": 0}, "ts": T0}]
    tx, data, cfg = _setup(tmp_path, recs)
    rc, out, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--json", "--classifier-mode", "off"])
    rep = json.loads(out)
    assert rep["schema_diagnostics"]["usage"]["measured_zero"] == 1
    assert rep["flag_counts"]["cache_idle_rewrite"] == 0


def test_e_brief_and_render_show_one_consolidated_status_line(tmp_path: Path, capsys) -> None:
    tx, data, cfg = _setup(tmp_path, FULL)
    for cmd in ("brief", "render"):
        args = [cmd, "--config", str(cfg), "--data-dir", str(data)]
        if cmd == "render":
            args += ["--format", "markdown"]
        rc, out, _ = _run(capsys, args)
        assert rc == 0
        lines = [ln for ln in out.splitlines() if ln.startswith("- optional features:")]
        assert len(lines) == 1, (cmd, out)
        assert "[shadow] extra missing" in lines[0]
        assert "[priors.semantic_reviewer] unconfigured" in lines[0]
        assert "agent-efficiency-dashboard[shadow]" in lines[0]
        rc, out, _ = _run(capsys, [cmd, "--config", str(cfg), "--data-dir", str(data), "--json"])
        assert "optional features:" in json.loads(out)["optional_features_status"]


def test_shadow_default_is_shadow_and_off_disables(tmp_path: Path, capsys) -> None:
    tx, data, cfg = _setup(tmp_path, FULL)
    rc, out, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--json"])
    assert rc == 0
    assert (data / "shadow" / "aed_turn_steering.jsonl").exists()
    off_dir = tmp_path / "off"
    rc, out_off, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(off_dir), "--json", "--classifier-mode", "off"])
    assert rc == 0
    assert not (off_dir / "shadow").exists()
    assert out == out_off


def test_shadow_failure_is_fail_open(tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    tx, data, cfg = _setup(tmp_path, FULL)

    def boom(*a, **k):
        raise RuntimeError("shadow runtime broke")

    monkeypatch.setattr("agent_efficiency_dashboard.cli.main.collect_session_turns", boom)
    rc, out, err = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--json"])
    assert rc == 0
    json.loads(out)
    assert "shadow logging skipped" in err
    rc, out_off, _ = _run(capsys, ["sessions", "--config", str(cfg), "--data-dir", str(data), "--json", "--classifier-mode", "off"])
    assert out == out_off


def test_help_documents_shadow_default(capsys) -> None:
    for cmd in ("sessions", "priors-review"):
        with pytest.raises(SystemExit):
            main([cmd, "--help"])
        assert "default: shadow" in capsys.readouterr().out
