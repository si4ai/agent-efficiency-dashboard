"""tests for dup_conflict_items status-quo decisions taken from priors-review findings."""

from __future__ import annotations

from agent_efficiency_dashboard.analysis.shadow_candidate_inputs import dup_conflict_items


def _st(path: str, line: int, text: str) -> dict:
    return {"agent": "worker-a", "kind": "skill", "path": path, "line": line, "text": text, "owner": "docs"}


STATEMENTS = [
    _st("skills/a.md", 3, "- always run the full test suite before opening a pull request."),
    _st("skills/b.md", 7, "always run the full test suite before opening a pull request for review."),
    _st("skills/c.md", 9, "write the release notes before tagging a release pull request."),
]


def _decisions(findings: list[dict]) -> dict[str, str]:
    items = dup_conflict_items(STATEMENTS, findings)
    return {item.text: item.status_quo_decision for item in items}


def _pair_decision(findings: list[dict], a: str, b: str) -> str:
    items = dup_conflict_items(STATEMENTS, findings)
    hits = [item.status_quo_decision for item in items if a in item.text and b in item.text]
    assert len(hits) == 1, hits
    return hits[0]


def test_no_findings_leaves_pairs_distinct() -> None:
    assert set(_decisions([]).values()) == {"distinct"}


def test_duplicate_finding_marks_cited_pair_duplicate() -> None:
    finding = {
        "check": "duplicates",
        "path": "skills/a.md",
        "line_start": 3,
        "location": "skills/a.md:3",
        "excerpt": "always run the full test suite before opening a pull request.",
        "evidence": {"locations": ["skills/a.md:3", "skills/b.md:7"]},
    }
    assert _pair_decision([finding], "before opening a pull request.", "for review.") == "duplicate"
    assert _pair_decision([finding], "release notes", "for review.") == "distinct"


def test_conflict_finding_marks_cited_pair_conflict() -> None:
    finding = {
        "check": "conflicts",
        "path": "skills/b.md",
        "line_start": 7,
        "location": "skills/b.md:7",
        "excerpt": "two rules disagree about pull requests",
        "evidence": {"locations": ["skills/b.md:7", "skills/c.md:9"]},
    }
    assert _pair_decision([finding], "for review.", "release notes") == "conflict"
    assert _pair_decision([finding], "before opening a pull request.", "release notes") == "distinct"


def test_single_location_finding_matches_excerpt_text() -> None:
    finding = {
        "check": "duplicates",
        "path": "skills/b.md",
        "line_start": 7,
        "location": "skills/b.md:7",
        "excerpt": "always run the full test suite before opening a pull request for review.",
        "evidence": {},
    }
    # only one cited location, so the excerpt text ties the finding to its statement;
    # a pair needs two statements, and the other statement does not repeat the excerpt
    assert set(_decisions([finding]).values()) == {"distinct"}


def test_unrelated_findings_do_not_change_status_quo() -> None:
    finding = {
        "check": "stale_refs",
        "path": "skills/a.md",
        "line_start": 3,
        "location": "skills/a.md:3",
        "excerpt": "missing",
        "evidence": {"locations": ["skills/a.md:3", "skills/b.md:7"]},
    }
    assert set(_decisions([finding]).values()) == {"distinct"}
