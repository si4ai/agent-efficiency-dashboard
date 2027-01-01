"""tests for #1720: HarnessAdapter measured/estimated compaction, static-context tax, priors lifecycle, and 3-way ClassifierAdapter wiring."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_efficiency_dashboard.adapters.classifier import (
    BaseClassifierAdapter,
    ClassificationItem,
    ClassificationResult,
)
from agent_efficiency_dashboard.adapters.transcript import DeterministicHarnessAdapter
from agent_efficiency_dashboard.analysis.harness_behavior import analyze_harness_behavior
from agent_efficiency_dashboard.analysis.priors_review import PriorsReviewAnalyzer
from agent_efficiency_dashboard.config import Config, PriorsAgentConfig, PriorsConfig
from agent_efficiency_dashboard.schemas.records import TranscriptTurnRecord


class _PriorsStubClassifier(BaseClassifierAdapter):
    name = "priors_3way"

    def classify(self, item: ClassificationItem) -> ClassificationResult:
        if "always check twice" in item.text.lower():
            return ClassificationResult(verdict="accept", label="paraphrased_duplicates", confidence=0.95, source=self.name)
        if "maybe prefer" in item.text.lower():
            return ClassificationResult(verdict="grey", label="proxy_vs_outcome", confidence=0.52, source=self.name)
        return ClassificationResult(verdict="reject", label="ok", confidence=0.90, source=self.name)


def _ts(minute: int) -> datetime:
    return datetime(2026, 6, 3, 9, minute, tzinfo=timezone.utc)


def test_harness_measured_vs_estimated_compaction_and_static_context_tax() -> None:
    # 1. Measured compaction via context_window_used drop > 50%
    measured_turns = [
        TranscriptTurnRecord("s-meas", "dev", _ts(0), tool="read_file", cmd_norm="a.py", result_chars=1000, context_window_used=80000, static_context_bytes=4000),
        TranscriptTurnRecord("s-meas", "dev", _ts(10), tool="shell", cmd_norm="pytest", result_chars=1000, context_window_used=20000, static_context_bytes=4000),
    ]
    meas = analyze_harness_behavior(
        measured_turns,
        harness_adapter=DeterministicHarnessAdapter(),
        context_window_tokens=100000,
        idle_gap_seconds=300.0,
    )
    assert meas["compaction_source"] == "measured"
    assert meas["compaction_events"] == 1
    assert meas["idle_gaps"] == 1
    tax = meas["static_context_tax"]
    assert tax["static_context_bytes"] == 4000
    assert tax["mean_dynamic_bytes_per_turn"] == 1000.0
    assert tax["static_context_share"] == 0.8

    # 2. Estimated compaction via cumulative static + tool text crossing context_window_tokens
    # context_window_tokens=1000 => ~4000 chars threshold
    estimated_turns = [
        TranscriptTurnRecord("s-est", "dev", _ts(0), tool="read_file", cmd_norm="src/core.py", result_chars=2500, static_context_bytes=2000),
        TranscriptTurnRecord("s-est", "dev", _ts(1), tool="read_file", cmd_norm="src/core.py", result_chars=1500, txt="conversation summary generated", static_context_bytes=2000),
    ]
    est = analyze_harness_behavior(
        estimated_turns,
        context_window_tokens=1000,
    )
    assert est["compaction_source"] == "estimated"
    assert est["compaction_events"] >= 1
    notes = est["per_session"][0]["notes"]
    assert any(n.startswith("post_threshold_rereads:") for n in notes)
    assert any(n.startswith("summary_markers:") for n in notes)


def test_priors_finding_lifecycle_age_resolved_realized_bytes_and_regressed(tmp_path: Path) -> None:
    persona = tmp_path / "persona.md"
    # Exceed heavy_bytes_threshold (200 bytes)
    heavy_text = "# persona\n" + ("keep every deployment runbook line concise and accurate.\n" * 6)
    persona.write_text(heavy_text, encoding="utf-8")

    cfg = Config(
        data_dir=tmp_path / "data",
        config_path=tmp_path / "aed.toml",
        priors=PriorsConfig(
            heavy_bytes_threshold=100,
            agents=(PriorsAgentConfig(id="dev", label="dev", project="dev", personas=(str(persona),)),),
        ),
    )
    analyzer = PriorsReviewAnalyzer(cfg, classifier_mode="off")
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)

    # Run 1: finding is new, age_days == 0.0
    rep1 = analyzer.analyze([], persist_state=True, now=t0)
    heavy1 = [f for f in rep1["findings"] if f["check"] == "bloat"]
    assert len(heavy1) == 1
    assert heavy1[0]["status"] == "new"
    assert heavy1[0]["age_days"] == 0.0

    # Run 2 (2 days later): finding is persisting with age_days == 2.0
    rep2 = analyzer.analyze([], persist_state=True, now=t0 + timedelta(days=2))
    heavy2 = [f for f in rep2["findings"] if f["check"] == "bloat"]
    assert len(heavy2) == 1
    assert heavy2[0]["status"] == "persisting"
    assert heavy2[0]["age_days"] == 2.0

    # Run 3 (3 days later): file trimmed below threshold -> resolved with realized_bytes_saved > 0
    trimmed_text = "# persona\nstay concise.\n"
    persona.write_text(trimmed_text, encoding="utf-8")
    expected_saved = len(heavy_text.encode("utf-8")) - len(trimmed_text.encode("utf-8"))
    rep3 = analyzer.analyze([], persist_state=True, now=t0 + timedelta(days=3))
    assert rep3["summary"]["resolved_count"] >= 1
    resolved_heavy = [r for r in rep3["resolved_findings"] if r["check"] == "bloat"]
    assert len(resolved_heavy) == 1
    assert resolved_heavy[0]["status"] == "resolved"
    assert resolved_heavy[0]["realized_bytes_saved"] == expected_saved
    assert rep3["summary"]["realized_bytes_saved_total"] >= expected_saved

    # Run 4 (4 days later): file bloats again -> status == regressed
    persona.write_text(heavy_text, encoding="utf-8")
    rep4 = analyzer.analyze([], persist_state=True, now=t0 + timedelta(days=4))
    heavy4 = [f for f in rep4["findings"] if f["check"] == "bloat"]
    assert len(heavy4) == 1
    assert heavy4[0]["status"] == "regressed"
    assert rep4["summary"]["regressed_count"] >= 1


def test_priors_review_routes_semantic_checks_through_3way_classifier(tmp_path: Path) -> None:
    persona = tmp_path / "persona.md"
    persona.write_text(
        "# persona\n"
        "- always check twice before merging any branch into release.\n"
        "- maybe prefer running local lint before opening a pull request.\n"
        "- keep tests deterministic and fast.\n",
        encoding="utf-8",
    )
    cfg = Config(
        data_dir=tmp_path / "data",
        config_path=tmp_path / "aed.toml",
        priors=PriorsConfig(
            heavy_bytes_threshold=10000,
            agents=(PriorsAgentConfig(id="dev", label="dev", project="dev", personas=(str(persona),)),),
        ),
    )
    cand_log = tmp_path / "priors_candidates.jsonl"

    # Active mode: accept emits classifier finding, grey escalates to grey_items, reject filtered
    active_analyzer = PriorsReviewAnalyzer(
        cfg,
        classifier_adapter=_PriorsStubClassifier(),
        classifier_mode="active",
        candidate_log_path=cand_log,
    )
    rep = active_analyzer.analyze([], persist_state=False)
    triage = rep["classifier_triage"]
    assert triage["status"] == "configured"
    assert triage["counts"]["accept"] == 1
    assert triage["counts"]["grey"] == 1
    assert triage["counts"]["reject"] >= 1
    assert any(f.get("source") == "classifier" and f["check"] == "paraphrased_duplicates" for f in rep["findings"])
    assert cand_log.exists()
    rows = [json.loads(ln) for ln in cand_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) >= 3

    # Unconfigured setup degrades cleanly with zero errors
    unconf = PriorsReviewAnalyzer(cfg, classifier_adapter=None, classifier_mode="shadow")
    rep_fb = unconf.analyze([], persist_state=False)
    assert "classifier_triage" not in rep_fb
