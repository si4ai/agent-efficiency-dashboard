"""Tests for generic priors_review: high-signal checks, noise control, retirement gate, JSON schema."""

from __future__ import annotations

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
    assert "stale_evidence" in checks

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
    assert dups[0]["confidence"] == "confirmed"

    # Verify prose-adding fix is flagged
    neg = [f for f in rep1["findings"] if f["check"] == "misalignment"]
    assert any(f["adds_prose"] is True for f in neg)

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
