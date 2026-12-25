"""Tests for generic priors_review: high-signal checks, noise control, retirement gate, JSON schema."""

from __future__ import annotations

import json
import sys

from datetime import datetime, timezone
from pathlib import Path

from agent_efficiency_dashboard.analysis.priors_review import PriorsReviewAnalyzer, evaluate_retirement
from agent_efficiency_dashboard.config import Config, PriorsAgentConfig, PriorsConfig
from agent_efficiency_dashboard.domain.models import MetricPoint

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def test_high_signal_checks_and_json_schema(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    # Skill with stale path, stale flag, and duplicate imperative rule
    s1 = skills_dir / "tool-a.md"
    s1.write_text(
        "# tool-a\n"
        "Run `mytool deploy --gone-flag` using `./missing/file.toml`.\n"
        "Verify the output schema before saving any artifact to disk.\n"
        "Verified passing on 2025-01-01.\n"
        "Never skip the unit tests when editing code.\n",
        encoding="utf-8",
    )
    s2 = skills_dir / "unused-skill.md"
    s2.write_text(
        "# unused\n"
        "Verify the output schema before saving any artifact to disk.\n"
        "Temporary workaround until upstream bug is fixed.\n",
        encoding="utf-8",
    )

    cfg = Config(
        data_dir=tmp_path / "data",
        config_path=tmp_path / "aed.toml",
        priors=PriorsConfig(
            heavy_bytes_threshold=100,
            recurring_error_threshold=3,
            stale_days_threshold=90,
            min_samples=3,
            owners={"*skills*": "docs-owner", "worker-a": "code-owner"},
            agents=(
                PriorsAgentConfig(
                    id="worker-a",
                    label="worker a",
                    project="worker-a",
                    skills=(str(skills_dir / "*.md"),),
                ),
            ),
        ),
    )

    # Metrics: tool-a loaded 2x and loaded-not-used 1x; cross-session error across 3 sessions
    pts = [
        MetricPoint(ts=NOW, project="worker-a", metric="skill_loads", value=2.0, source="tx", key="k1", dims={"session": "s1", "skill": "tool-a"}),
        MetricPoint(ts=NOW, project="worker-a", metric="skill_loaded_not_used", value=1.0, source="tx", key="k2", dims={"session": "s1", "skill": "tool-a"}),
        MetricPoint(ts=NOW, project="worker-a", metric="failed_results", value=1.0, source="tx", key="e1", dims={"session": "s1", "error_signature": "missing flag --foo"}),
        MetricPoint(ts=NOW, project="worker-a", metric="failed_results", value=1.0, source="tx", key="e2", dims={"session": "s2", "error_signature": "missing flag --foo"}),
        MetricPoint(ts=NOW, project="worker-a", metric="failed_results", value=1.0, source="tx", key="e3", dims={"session": "s3", "error_signature": "missing flag --foo"}),
    ]

    analyzer = PriorsReviewAnalyzer(cfg)
    rep1 = analyzer.analyze(
        pts,
        help_texts={"mytool": "usage: mytool deploy [--real-flag]\n"},
        persist_state=True,
        now=NOW,
    )

    checks = {f["check"] for f in rep1["findings"]}
    assert "stale_refs" in checks
    assert "loaded_not_used" in checks
    assert "recurring_errors" in checks
    assert "unused" in checks
    assert "duplicates" in checks
    assert "stale_evidence" not in checks
    assert "expired_premises" not in checks
    assert "misalignment" not in checks

    # Verify JSON-first schema on every finding
    required_keys = {
        "id", "check", "path", "line_start", "line_end", "location",
        "excerpt", "evidence", "ladder_tier", "action",
        "estimated_bytes_saved", "low_n", "owner", "status", "adds_prose", "confidence",
    }
    for f in rep1["findings"]:
        assert required_keys <= set(f.keys())
        assert len(f["excerpt"]) <= 200
        assert "window" in f["evidence"] and "n" in f["evidence"]
        assert f["status"] == "new"

    # Verify owner glob resolution
    stale = [f for f in rep1["findings"] if f["check"] == "stale_refs"]
    assert all(f["owner"] == "docs-owner" for f in stale)

    # Verify imperative+object duplicate is confirmed
    dups = [f for f in rep1["findings"] if f["check"] == "duplicates"]
    assert dups[0]["confidence"] == "exact"
    assert dups[0]["evidence"]["match"] == "exact"
    assert dups[0]["evidence"]["imperative_object_match"] is True
    assert dups[0]["source"] == "deterministic"

    # No semantic reviewer configured: the report says so explicitly.
    sem = rep1["semantic_review"]
    assert sem["status"] == "not_configured"
    assert sem["provider"] == "none"
    assert sem["checks_covered"] == []
    assert sem["checks_unconfigured"] == [
        "conflicts", "paraphrased_duplicates", "anti_rules",
        "expired_premises", "proxies", "ladder_classification",
    ]

    # Second run marks findings as persisting
    rep2 = analyzer.analyze(
        pts,
        help_texts={"mytool": "usage: mytool deploy [--real-flag]\n"},
        persist_state=False,
        now=NOW,
    )
    assert all(f["status"] == "persisting" for f in rep2["findings"])


def test_zero_skill_retirement_gate_ready_and_blocked(tmp_path: Path) -> None:
    clean_skill = tmp_path / "clean-tool.md"
    clean_skill.write_text("# clean-tool\nRun `mytool status --json` to check status.\n", encoding="utf-8")
    help_text = "usage: mytool status [--json]\n"

    # Blocked without A/B
    g_no_ab = evaluate_retirement(clean_skill, help_text=help_text)
    assert g_no_ab["retire_ready"] is False
    assert "blocked by" in g_no_ab["verdict"]

    # Ready with passing paired cold A/B (>=3 runs each, equal success, <=1 retry naming fix)
    ab_pass = {
        "with_skill": {"runs": 3, "success_rate": 1.0},
        "without_skill": {"runs": 3, "success_rate": 1.0, "max_retries": 1, "error_names_fix": True},
    }
    g_ready = evaluate_retirement(clean_skill, help_text=help_text, ab_results=ab_pass)
    assert g_ready["retire_ready"] is True
    assert g_ready["verdict"] == "retire ready"

    # Blocked by leftover policy lines
    policy_skill = tmp_path / "policy-tool.md"
    policy_skill.write_text(
        "# policy-tool\n"
        "Run `mytool status --json`.\n"
        "Always notify the owner before rotating any secret token.\n",
        encoding="utf-8",
    )
    g_blocked = evaluate_retirement(policy_skill, help_text=help_text, ab_results=ab_pass)
    assert g_blocked["retire_ready"] is False
    assert "lines 3-3 -> move to" in g_blocked["verdict"]


MECHANICAL_CHECKS = {"stale_refs", "loaded_not_used", "unused", "bloat", "recurring_errors", "duplicates"}


def _write_priors(tmp_path: Path) -> Path:
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "tool-a.md").write_text(
        "# tool-a\n"
        "Run `mytool deploy --gone-flag`.\n"
        "Verified passing on 2025-01-01.\n"
        "Never skip the unit tests when editing code.\n"
        "Temporary workaround until upstream bug is fixed.\n",
        encoding="utf-8",
    )
    return skills_dir


def _config_with_reviewer(tmp_path: Path, skills_dir: Path, reviewer_table: str) -> Path:
    cfg_path = tmp_path / "aed.toml"
    cfg_path.write_text(
        "[priors]\n"
        f'[[priors.agents]]\nid = "worker-a"\nskills = ["{skills_dir}/*.md"]\n'
        + reviewer_table,
        encoding="utf-8",
    )
    return cfg_path


def _fake_reviewer(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "fake_reviewer.py"
    script.write_text("import json, sys\n" + body, encoding="utf-8")
    return script


def test_deterministic_pass_emits_only_mechanical_checks(tmp_path: Path) -> None:
    skills_dir = _write_priors(tmp_path)
    cfg = Config(
        data_dir=tmp_path / "data",
        config_path=tmp_path / "aed.toml",
        priors=PriorsConfig(
            agents=(PriorsAgentConfig(id="worker-a", label="a", project="worker-a", skills=(str(skills_dir / "*.md"),)),),
        ),
    )
    rep = PriorsReviewAnalyzer(cfg).analyze([], help_texts={"mytool": "usage: mytool deploy\n"}, now=NOW)
    checks = {f["check"] for f in rep["findings"]}
    assert "stale_refs" in checks
    assert checks <= MECHANICAL_CHECKS
    assert all(f["source"] == "deterministic" for f in rep["findings"])
    assert rep["deterministic_checks"] == [
        "stale_refs", "loaded_not_used", "unused", "bloat", "recurring_errors", "duplicates",
    ]
    assert rep["semantic_review"]["status"] == "not_configured"


def test_command_semantic_reviewer_round_trip(tmp_path: Path) -> None:
    from agent_efficiency_dashboard.config import load_config

    skills_dir = _write_priors(tmp_path)
    script = _fake_reviewer(
        tmp_path,
        "payload = json.load(sys.stdin)\n"
        "assert payload['schema'] == 'aed.semantic_review/1'\n"
        "texts = [s['text'] for s in payload['statements']]\n"
        "assert any(t.startswith('Never skip') for t in texts)\n"
        "json.dump([\n"
        "  {'check': 'anti_rules', 'path': payload['statements'][0]['path'], 'line_start': 4,\n"
        "   'excerpt': 'Never skip the unit tests when editing code.', 'ladder_tier': 4,\n"
        "   'action': 'Rewrite as a positive statement naming the move to make.'},\n"
        "  {'check': 'conflicts', 'excerpt': 'two rules disagree', 'action': 'Resolve the conflict.'},\n"
        "  {'check': 'ladder_classification', 'excerpt': 'Never skip the unit tests', 'ladder_tier': 2,\n"
        "   'action': 'Make the missing test run fail loudly in CI.'},\n"
        "], sys.stdout)\n",
    )
    cfg_path = _config_with_reviewer(
        tmp_path,
        skills_dir,
        "\n[priors.semantic_reviewer]\ntype = \"command\"\n"
        f'command = ["{sys.executable}", "{script}"]\ntimeout_seconds = 30\n',
    )
    cfg = load_config(cfg_path, tmp_path / "data")
    assert cfg.priors.semantic_reviewer.type == "command"
    rep = PriorsReviewAnalyzer(cfg).analyze([], now=NOW)
    sem = rep["semantic_review"]
    assert sem["status"] == "ran"
    assert sem["provider"] == "command"
    assert sem["findings"] == 3
    assert sem["checks_unconfigured"] == []
    semantic = [f for f in rep["findings"] if f["source"] == "semantic"]
    assert {f["check"] for f in semantic} == {"anti_rules", "conflicts", "ladder_classification"}
    required_keys = {
        "id", "check", "path", "line_start", "line_end", "location",
        "excerpt", "evidence", "ladder_tier", "action",
        "estimated_bytes_saved", "low_n", "owner", "status", "adds_prose", "confidence",
    }
    for f in semantic:
        assert required_keys <= set(f.keys())
        assert f["status"] == "new"
    anti = [f for f in semantic if f["check"] == "anti_rules"][0]
    assert anti["location"].endswith(":4")


def test_command_semantic_reviewer_malformed_json_fails_loudly(tmp_path: Path, capsys) -> None:
    from agent_efficiency_dashboard.cli.main import main

    skills_dir = _write_priors(tmp_path)
    script = _fake_reviewer(tmp_path, "sys.stdin.read()\nsys.stdout.write('not json at all')\n")
    cfg_path = _config_with_reviewer(
        tmp_path,
        skills_dir,
        f'\n[priors.semantic_reviewer]\ntype = "command"\ncommand = ["{sys.executable}", "{script}"]\n',
    )
    data_dir = tmp_path / "data"
    rc = main(["priors-review", "--config", str(cfg_path), "--data-dir", str(data_dir), "--json"])
    captured = capsys.readouterr()
    assert rc == 1
    report = json.loads(captured.out)
    sem = report["semantic_review"]
    assert sem["status"] == "error"
    assert sem["error"]["code"] == "invalid_json"
    assert sem["checks_covered"] == []
    assert "anti_rules" in sem["checks_unconfigured"]
    assert {f["check"] for f in report["findings"]} <= MECHANICAL_CHECKS
    err = json.loads(captured.err.strip().splitlines()[-1])
    assert err["error"] == "semantic_review_failed"
    assert err["semantic_review"]["error"]["code"] == "invalid_json"


def test_command_semantic_reviewer_nonzero_exit_and_bad_shape(tmp_path: Path) -> None:
    from agent_efficiency_dashboard.config import load_config

    skills_dir = _write_priors(tmp_path)
    failing = _fake_reviewer(tmp_path, "sys.stdin.read()\nsys.stderr.write('model unavailable')\nsys.exit(3)\n")
    cfg_path = _config_with_reviewer(
        tmp_path,
        skills_dir,
        f'\n[priors.semantic_reviewer]\ntype = "command"\ncommand = ["{sys.executable}", "{failing}"]\n',
    )
    rep = PriorsReviewAnalyzer(load_config(cfg_path, tmp_path / "data")).analyze([], now=NOW)
    sem = rep["semantic_review"]
    assert sem["status"] == "error"
    assert sem["error"]["code"] == "nonzero_exit"
    assert sem["error"]["exit_code"] == 3
    assert "model unavailable" in sem["error"]["stderr"]

    bad_shape = tmp_path / "shape_reviewer.py"
    bad_shape.write_text("import json, sys\nsys.stdin.read()\njson.dump({'findings': []}, sys.stdout)\n", encoding="utf-8")
    cfg_path = _config_with_reviewer(
        tmp_path,
        skills_dir,
        f'\n[priors.semantic_reviewer]\ntype = "command"\ncommand = ["{sys.executable}", "{bad_shape}"]\n',
    )
    rep = PriorsReviewAnalyzer(load_config(cfg_path, tmp_path / "data2")).analyze([], now=NOW)
    assert rep["semantic_review"]["status"] == "error"
    assert rep["semantic_review"]["error"]["code"] == "invalid_shape"

    bad_item = tmp_path / "item_reviewer.py"
    bad_item.write_text("import json, sys\nsys.stdin.read()\njson.dump([{'excerpt': 'no check'}], sys.stdout)\n", encoding="utf-8")
    cfg_path = _config_with_reviewer(
        tmp_path,
        skills_dir,
        f'\n[priors.semantic_reviewer]\ntype = "command"\ncommand = ["{sys.executable}", "{bad_item}"]\n',
    )
    rep = PriorsReviewAnalyzer(load_config(cfg_path, tmp_path / "data3")).analyze([], now=NOW)
    assert rep["semantic_review"]["error"]["code"] == "invalid_finding"


def test_semantic_reviewer_config_validation(tmp_path: Path) -> None:
    import pytest

    from agent_efficiency_dashboard.config import ConfigError, load_config

    skills_dir = _write_priors(tmp_path)
    cfg_path = _config_with_reviewer(tmp_path, skills_dir, '\n[priors.semantic_reviewer]\ntype = "command"\n')
    with pytest.raises(ConfigError):
        load_config(cfg_path, tmp_path / "data")
    cfg_path = _config_with_reviewer(
        tmp_path, skills_dir, '\n[priors.semantic_reviewer]\ntype = "llm"\ncommand = ["x"]\n'
    )
    with pytest.raises(ConfigError):
        load_config(cfg_path, tmp_path / "data")
