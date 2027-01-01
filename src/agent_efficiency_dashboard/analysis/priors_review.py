"""Generic priors and skills review analyzer.

Implements:
- High-signal checks first: stale references (flags/verbs/paths absent from --help
  or the file tree), loaded-not-used skills, and recurring errors keyed on normalized
  error strings across distinct sessions.
- Noise reduction: bloat ranked by bytes * loads, exact normalized duplicate lines
  across files (tagged match=exact), and (window, n) + low_n on every finding.
- Honest boundary: the deterministic pass is strictly mechanical. Semantic
  judgments (conflicts, paraphrased duplicates, anti-rules, expired premises,
  proxies, replacement-ladder classification) come only from a configured
  SemanticReviewer ([priors.semantic_reviewer]); the report's semantic_review
  block says whether one ran.
- Zero-skill retirement gate: --help/error coverage, leftover lines, paired cold A/B
  (>=3 runs each, equal success, <=1 retry with error naming fix) -> retire ready or
  blocked by lines X-Y -> move to <tier>.
- JSON-first finding schema with stable id, path:line-range, <=200 char excerpt,
  evidence, ladder_tier, imperative action, estimated_bytes_saved, low_n, owner
  resolved from aed.toml globs, status (new|persisting|fixed), and adds_prose flag.
"""

from __future__ import annotations

import fnmatch
import glob as globmod
import hashlib
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_efficiency_dashboard.adapters.classifier import (
    ClassificationItem,
    ClassifierAdapter,
    build_classifier_from_spec,
    classify_with_fallback,
)
from agent_efficiency_dashboard.clock import iso, now_utc, parse_time
from agent_efficiency_dashboard.config import Config, PriorsAgentConfig
from agent_efficiency_dashboard.analysis.semantic_reviewer import (
    SEMANTIC_CHECKS,
    SemanticReviewError,
    SemanticReviewInput,
    NullSemanticReviewer,
    SemanticReviewer,
    normalize_semantic_finding,
    build_semantic_reviewer,
)
from agent_efficiency_dashboard.domain.models import MetricPoint
from agent_efficiency_dashboard.pipeline import current_points

POSITIVE_STATEMENT_PRINCIPLE = (
    "Write each prior as a positive statement: name the move to make, not the move to avoid."
)

REPLACEMENT_LADDER: tuple[dict[str, Any], ...] = (
    {"step": 1, "tier": "tier-1-impossible", "action": "Make the wrong move impossible."},
    {"step": 2, "tier": "tier-2-fail-loudly", "action": "Else make it fail loudly."},
    {"step": 3, "tier": "tier-3-default", "action": "Else make the right move the default."},
    {"step": 4, "tier": "tier-4-one-sentence", "action": "Else write one testable sentence in one place."},
)

TIER_LABELS = {
    1: "tier-1 (make wrong move impossible)",
    2: "tier-2 (fail loudly)",
    3: "tier-3 (make right move default)",
    4: "tier-4 (one testable sentence)",
}

CHECKLIST_ITEMS: tuple[dict[str, str], ...] = (
    {"id": "stale_refs", "label": "stale references", "description": "Verbs, flags or file paths cited in priors that no longer exist in --help or the tree."},
    {"id": "loaded_not_used", "label": "loaded-not-used skills", "description": "Skills loaded in transcripts without a matching follow-up tool call."},
    {"id": "recurring_errors", "label": "recurring corrections", "description": "Normalized error strings recurring across multiple sessions instead of becoming a check."},
    {"id": "conflicts", "label": "conflicts", "description": "Priors or written rules that conflict or combine into a bad outcome."},
    {"id": "misalignment", "label": "misalignment", "description": "Priors that pull an agent away from shared goals."},
    {"id": "expired_premises", "label": "expired premises", "description": "Decisions, exemptions or N/A reasons whose premise no longer holds."},
    {"id": "duplicates", "label": "duplicates", "description": "The same rule repeated across more than one file."},
    {"id": "unused", "label": "unused", "description": "A skill or rule unused in transcripts or logs during the review window."},
    {"id": "proxies", "label": "proxies", "description": "Metrics or checks that measure a stand-in instead of the outcome."},
    {"id": "untraceable_reasons", "label": "untraceable reasons", "description": "A prior that cannot be traced to a reason or source."},
    {"id": "already_enforced", "label": "already-enforced rules", "description": "A prose rule that an automated check already enforces."},
    {"id": "dead_or_repeating_checks", "label": "dead or repeating checks", "description": "Checks that never catch anything or only repeat another check."},
    {"id": "stale_evidence", "label": "stale evidence", "description": "Verified or covered claims whose evidence is old or points at nothing."},
)

HIGH_SIGNAL_RANK = {
    "stale_refs": 0,
    "loaded_not_used": 1,
    "recurring_errors": 2,
    "unused": 3,
    "bloat": 4,
    "duplicates": 5,
}

# Exact mechanical checks run by the deterministic pass (plus the --retire gate).
DETERMINISTIC_CHECKS: tuple[str, ...] = (
    "stale_refs",
    "loaded_not_used",
    "unused",
    "bloat",
    "recurring_errors",
    "duplicates",
)

FENCE = chr(96) * 3
BT = chr(96)
WS_RE = re.compile(r"\s+")
FLAG_RE = re.compile(r"(?<![A-Za-z0-9_-])(--[a-z][a-z0-9-]{1,30})\b")
CODE_CMD_RE = re.compile(BT + r"([a-z][a-z0-9_-]{1,24})\s+([a-z][a-z0-9_-]{1,24})(?:\s+[^" + BT + r"]*)?" + BT)
PATH_REF_RE = re.compile(BT + r"((?:\./|\.\./|[a-zA-Z0-9_-]+/)[a-zA-Z0-9_./-]+\.[a-zA-Z0-9]{1,8})" + BT)
IMPERATIVE_OBJ_RE = re.compile(
    r"^(?:always\s+|never\s+|do\s+not\s+|don't\s+)?([a-z]{3,16})\s+(?:the\s+|a\s+|an\s+|all\s+|every\s+)?([a-z0-9_./-]{3,32})",
    re.IGNORECASE,
)
POLICY_HINT_RE = re.compile(
    r"\b(order|first|before|after|secret|token|credential|notify|escalate|approval|owner|policy|never|always)\b",
    re.IGNORECASE,
)


def _stable_id(check: str, path: str, line_start: int | None, key: str) -> str:
    seed = f"{check}|{path}|{line_start or 0}|{key}"
    return f"pr-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:10]}"


def _location(path: str, line_start: int | None, line_end: int | None) -> str:
    if line_start is None:
        return path
    if line_end is not None and line_end != line_start:
        return f"{path}:{line_start}-{line_end}"
    return f"{path}:{line_start}"


def _resolve_owner(path: str, owners: dict[str, str]) -> str:
    norm = path.replace("\\", "/")
    for pattern, owner in owners.items():
        if fnmatch.fnmatch(norm, pattern) or fnmatch.fnmatch(Path(norm).name, pattern):
            return owner
        if pattern in norm:
            return owner
    return "unassigned"


def _expand_patterns(patterns: tuple[str, ...], base_dir: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in patterns:
        p = Path(raw).expanduser()
        pat = str(p) if p.is_absolute() else str(base_dir / raw)
        matches = (
            [Path(m) for m in sorted(globmod.glob(pat, recursive=True))]
            if any(ch in pat for ch in "*?[")
            else [Path(pat)]
        )
        for m in matches:
            if m.is_file():
                resolved = m.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
            elif m.is_dir():
                for child in sorted(m.rglob("*")):
                    if child.is_file() and child.suffix.lower() in (".md", ".txt", ".toml", ".yaml", ".yml"):
                        resolved = child.resolve()
                        if resolved not in seen:
                            seen.add(resolved)
                            found.append(resolved)
    return found


def _skill_key(path: Path) -> str:
    if path.name.lower() == "skill.md" and path.parent.name:
        return path.parent.name.lower()
    return path.stem.lower()


def _normalize_line(line: str) -> str:
    stripped = line.strip()
    if stripped.startswith(("- ", "* ", "+ ")):
        stripped = stripped[2:].strip()
    return WS_RE.sub(" ", stripped).lower()


def _imperative_object(line: str) -> tuple[str, str] | None:
    norm = _normalize_line(line)
    m = IMPERATIVE_OBJ_RE.match(norm)
    if not m:
        return None
    return (m.group(1).lower(), m.group(2).lower())


def _run_help_command(cmd: tuple[str, ...]) -> str:
    try:
        proc = subprocess.run(list(cmd), capture_output=True, text=True, timeout=10.0, check=False)
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _extract_skill_refs(text: str) -> tuple[set[str], set[tuple[str, str]]]:
    flags = set(FLAG_RE.findall(text))
    verbs = {(m.group(1), m.group(2)) for m in CODE_CMD_RE.finditer(text)}
    return flags, verbs



_PLACEHOLDER_SEGMENTS = {"owner", "repo", "foo", "bar", "baz", "path", "to", "your-repo", "your_repo", "example"}
_VERSION_PLACEHOLDER_RE = re.compile(r"^(?:v)?[xyz](?:\.[xyz])+$|^[xyz]$|^[nN]$|^\d*\.?[xyz]$", re.IGNORECASE)
_SHARED_FILE_CHECKS = {"unused", "bloat", "stale_refs", "loaded_not_used"}


def _is_placeholder_ref(ref: str) -> bool:
    """True for template or placeholder path patterns that are not real local files.

    Examples: release/X.Y.Z, X.Y.Z, <name>/file.md, {repo}/x.md, owner/repo,
    path/to/file.md, foo/bar.md.
    """
    text = str(ref or "").strip()
    if not text:
        return False
    if any(ch in text for ch in "<>{}*") or "..." in text or chr(0x2026) in text:
        return True
    parts = [seg for seg in text.replace("\\", "/").split("/") if seg and seg not in (".", "..")]
    if not parts:
        return False
    lowered = [seg.lower() for seg in parts]
    if "path" in lowered and "to" in lowered and lowered.index("path") < lowered.index("to"):
        return True
    if len(lowered) >= 2 and lowered[0] in ("owner", "foo") and lowered[1].split(".")[0] in ("repo", "bar", "baz"):
        return True
    for seg in parts:
        stem = seg
        if _VERSION_PLACEHOLDER_RE.match(stem):
            return True
        # release/X.Y.Z style: every dot-separated piece is a single placeholder letter
        pieces = [pc for pc in stem.split(".") if pc]
        if len(pieces) >= 2 and all(pc.lower() in ("x", "y", "z", "n") for pc in pieces):
            return True
    return False


def _dedupe_shared_file_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse file-level findings repeated once per agent that shares the file.

    The kept finding lists every affected agent in evidence["agents"] and joins
    them in the "agent" field when more than one agent shares the file.
    """
    out: list[dict[str, Any]] = []
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for f in findings:
        if f.get("check") not in _SHARED_FILE_CHECKS:
            out.append(f)
            continue
        key = (str(f.get("check")), str(f.get("id")))
        agent = str(f.get("agent", ""))
        kept = index.get(key)
        if kept is None:
            kept = dict(f)
            kept["evidence"] = dict(f.get("evidence") or {})
            kept["evidence"]["agents"] = [agent] if agent else []
            index[key] = kept
            out.append(kept)
            continue
        agents = kept["evidence"]["agents"]
        if agent and agent not in agents:
            agents.append(agent)
    for kept in index.values():
        agents = kept["evidence"]["agents"]
        if len(agents) > 1:
            kept["agent"] = ",".join(agents)
            kept["evidence"]["shared_by"] = len(agents)
    return out


def evaluate_retirement(
    skill_path: Path,
    *,
    help_text: str | None = None,
    help_command: tuple[str, ...] | None = None,
    ab_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Zero-skill retirement gate for one skill file."""
    text = skill_path.read_text(encoding="utf-8", errors="replace")
    resolved_help = (
        help_text
        if help_text is not None
        else (_run_help_command(help_command) if help_command else "")
    )
    help_lower = resolved_help.lower()

    flags, verbs = _extract_skill_refs(text)
    covered_refs: list[str] = []
    missing_refs: list[str] = []

    for flg in sorted(flags):
        if flg.lower() in help_lower:
            covered_refs.append(flg)
        else:
            missing_refs.append(flg)
    for tool, verb in sorted(verbs):
        if verb.lower() in help_lower:
            covered_refs.append(f"{tool} {verb}")
        else:
            missing_refs.append(f"{tool} {verb}")

    leftover_lines: list[dict[str, Any]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(FENCE):
            continue
        has_ref = bool(FLAG_RE.search(stripped) or CODE_CMD_RE.search(stripped))
        if not has_ref and POLICY_HINT_RE.search(stripped) and len(stripped) >= 20:
            tier = (
                1
                if any(w in stripped.lower() for w in ("secret", "credential", "token"))
                else (2 if any(w in stripped.lower() for w in ("before", "after", "order")) else 4)
            )
            leftover_lines.append(
                {
                    "line_start": lineno,
                    "line_end": lineno,
                    "text": stripped[:200],
                    "suggested_tier": TIER_LABELS[tier],
                    "ladder_tier": tier,
                }
            )

    ab_eval: dict[str, Any] = {
        "provided": ab_results is not None,
        "passed": False,
        "reason": "missing paired cold A/B results (>=3 runs with_skill and >=3 runs without_skill)",
    }
    if ab_results is not None:
        ws = ab_results.get("with_skill", {})
        wo = ab_results.get("without_skill", {})
        n_ws = int(ws.get("runs", 0))
        n_wo = int(wo.get("runs", 0))
        s_ws = float(ws.get("success_rate", 0.0))
        s_wo = float(wo.get("success_rate", 0.0))
        max_retries = int(wo.get("max_retries", 99))
        error_names_fix = bool(wo.get("error_names_fix", False))
        reasons = []
        if n_ws < 3 or n_wo < 3:
            reasons.append(f"need >=3 runs each (got with_skill={n_ws}, without_skill={n_wo})")
        if s_wo < s_ws:
            reasons.append(f"without_skill success_rate ({s_wo:.2f}) < with_skill ({s_ws:.2f})")
        if max_retries > 1:
            reasons.append(f"without_skill max_retries ({max_retries}) > 1")
        if max_retries >= 1 and not error_names_fix:
            reasons.append("retry error output did not name the fix")
        ab_eval = {
            "provided": True,
            "passed": len(reasons) == 0,
            "with_skill": {"runs": n_ws, "success_rate": s_ws},
            "without_skill": {
                "runs": n_wo,
                "success_rate": s_wo,
                "max_retries": max_retries,
                "error_names_fix": error_names_fix,
            },
            "reason": "passed" if not reasons else "; ".join(reasons),
        }

    blockers: list[str] = []
    if missing_refs:
        blockers.append(
            f"missing --help/error coverage for {', '.join(missing_refs[:5])} -> move to {TIER_LABELS[2]}"
        )
    if leftover_lines:
        first_ln = leftover_lines[0]["line_start"]
        last_ln = leftover_lines[-1]["line_end"]
        top_tier = min(item["ladder_tier"] for item in leftover_lines)
        blockers.append(f"lines {first_ln}-{last_ln} -> move to {TIER_LABELS[top_tier]}")
    if not ab_eval["passed"]:
        blockers.append(f"cold A/B: {ab_eval['reason']}")

    verdict = "retire ready" if not blockers else f"blocked by {'; '.join(blockers)}"
    return {
        "skill": _skill_key(skill_path),
        "path": str(skill_path),
        "bytes": len(text.encode("utf-8")),
        "est_tokens": max(1, len(text) // 4) if text else 0,
        "help_coverage": {
            "covered": covered_refs,
            "missing": missing_refs,
            "coverage_pct": round(
                100.0 * len(covered_refs) / max(1, len(covered_refs) + len(missing_refs)), 1
            ),
        },
        "leftover_lines": leftover_lines,
        "cold_ab": ab_eval,
        "verdict": verdict,
        "retire_ready": verdict == "retire ready",
    }


def _make_finding(
    *,
    check: str,
    path: str,
    line_start: int | None,
    line_end: int | None,
    excerpt: str,
    evidence: dict[str, Any],
    ladder_tier: int,
    action: str,
    estimated_bytes_saved: int,
    low_n: bool,
    owner: str,
    status: str,
    adds_prose: bool = False,
    confidence: str = "confirmed",
    agent: str = "default",
    key: str = "",
) -> dict[str, Any]:
    fid = _stable_id(check, path, line_start, key or excerpt[:60])
    return {
        "id": fid,
        "check": check,
        "agent": agent,
        "path": path,
        "line_start": line_start,
        "line_end": line_end,
        "location": _location(path, line_start, line_end),
        "excerpt": excerpt[:200],
        "evidence": evidence,
        "ladder_tier": ladder_tier,
        "action": action,
        "estimated_bytes_saved": int(max(0, estimated_bytes_saved)),
        "low_n": bool(low_n),
        "owner": owner,
        "status": status,
        "adds_prose": bool(adds_prose),
        "confidence": confidence,
    }


def _semantic_status_block(
    status: str,
    provider: str,
    configured_checks: tuple[str, ...],
    *,
    ran: bool,
    error: dict[str, Any] | None = None,
    findings_count: int = 0,
) -> dict[str, Any]:
    covered = list(configured_checks) if ran else []
    block: dict[str, Any] = {
        "status": status,
        "provider": provider,
        "checks_covered": covered,
        "checks_unconfigured": [c for c in SEMANTIC_CHECKS if c not in covered],
        "findings": findings_count,
    }
    if error is not None:
        block["error"] = error
    return block


_JSON_KEY_LINE_RE = re.compile(r'^"(?:[^"\\]|\\.)*"\s*:')
_JSON_BRACKET_LINES = {"{", "}", "[", "]", "},", "],"}
_FRONTMATTER_FENCE = "---"


def _frontmatter_line_numbers(lines: list[str]) -> set[int]:
    """1-based line numbers of a leading YAML frontmatter block (both fences included).

    Only a block that opens on the first line with '---' and has a closing '---'
    or '...' counts; an unclosed opener is treated as ordinary content.
    """
    if not lines or lines[0].strip() != _FRONTMATTER_FENCE:
        return set()
    for idx in range(1, len(lines)):
        if lines[idx].strip() in (_FRONTMATTER_FENCE, "..."):
            return set(range(1, idx + 2))
    return set()


def _is_json_config_line(path: Path, stripped: str) -> bool:
    """true for raw JSON config lines: any line of a .json file, or a line that is a
    JSON object/array bracket or a '"key": value' entry."""
    if path.suffix.lower() == ".json":
        return True
    if stripped in _JSON_BRACKET_LINES:
        return True
    if stripped[:1] in ("{", "[") and stripped[-1:] in ("}", "]", ","):
        return True
    return bool(_JSON_KEY_LINE_RE.match(stripped))


class PriorsReviewAnalyzer:
    """Runs high-signal quantitative priors and skills review checks across configured agents."""

    def __init__(
        self,
        config: Config,
        semantic_reviewer: SemanticReviewer | None = None,
        *,
        classifier_adapter: ClassifierAdapter | None = None,
        classifier_mode: str | None = None,
        candidate_log_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.semantic_reviewer = semantic_reviewer or build_semantic_reviewer(config.priors.semantic_reviewer)
        self.classifier_adapter = classifier_adapter
        if self.classifier_adapter is None:
            try:
                self.classifier_adapter = build_classifier_from_spec(config.classifier.to_spec())
            except Exception:
                # optional classifier loading is fail-open.
                self.classifier_adapter = None
        self.classifier_mode = classifier_mode or config.classifier.mode
        self.candidate_log_path: str | Path | None = (
            candidate_log_path
            if candidate_log_path is not None
            else (config.classifier.candidate_log or None)
        )

    def _load_previous_state(self) -> dict[str, dict[str, Any]]:
        state_file = self.config.data_dir / "priors-state.json"
        if not state_file.exists():
            return {}
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        records: dict[str, dict[str, Any]] = {}
        raw_findings = data.get("findings")
        if isinstance(raw_findings, dict):
            for fid, entry in raw_findings.items():
                if isinstance(entry, dict):
                    records[str(fid)] = dict(entry)
        for fid in data.get("finding_ids", []):
            key = str(fid)
            if key not in records:
                records[key] = {"status": "new"}
        return records

    def _load_previous_ids(self) -> set[str]:
        state = self._load_previous_state()
        return {
            fid for fid, entry in state.items()
            if entry.get("status") != "resolved"
        }

    def _save_current_state(
        self,
        ids: list[str],
        lifecycle: dict[str, dict[str, Any]],
    ) -> None:
        state_file = self.config.data_dir / "priors-state.json"
        try:
            state_file.parent.mkdir(parents=True, exist_ok=True)
            state_file.write_text(
                json.dumps(
                    {
                        "finding_ids": sorted(set(ids)),
                        "findings": lifecycle,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass

    def _run_classifier_triage(
        self,
        *,
        statements: list[dict[str, Any]],
        deterministic_findings: list[dict[str, Any]],
        window_label: str,
        status_for: Any,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """route semantic priors checks through the generic optional 3-way ClassifierAdapter."""
        mode = self.classifier_mode
        if mode == "off":
            return (
                {
                    "mode": "off",
                    "status": "off",
                    "evaluated": 0,
                    "counts": {"accept": 0, "reject": 0, "grey": 0},
                    "grey_items": [],
                    "accepted_items": [],
                },
                [],
            )

        det_keys = {(f.get("path", ""), f.get("line_start")) for f in deterministic_findings}
        items: list[ClassificationItem] = []
        stmt_by_id: dict[str, dict[str, Any]] = {}
        for idx, stmt in enumerate(statements):
            if (stmt.get("path", ""), stmt.get("line")) in det_keys:
                continue
            iid = f"{stmt.get('path', 'unknown')}:{stmt.get('line', idx)}"
            stmt_by_id[iid] = stmt
            items.append(
                ClassificationItem(
                    item_id=iid,
                    domain="priors_semantic",
                    text=str(stmt.get("text") or ""),
                    features={
                        "path": str(stmt.get("path") or ""),
                        "kind": str(stmt.get("kind") or ""),
                        "agent": str(stmt.get("agent") or ""),
                    },
                    status_quo_label="ok",
                )
            )

        counts = {"accept": 0, "reject": 0, "grey": 0}
        grey_items: list[dict[str, Any]] = []
        accepted_items: list[dict[str, Any]] = []
        emitted_findings: list[dict[str, Any]] = []

        if items:
            results = classify_with_fallback(
                self.classifier_adapter,
                items,
                candidate_log_path=self.candidate_log_path,
            )
            for item, res in zip(items, results):
                counts[res.verdict] = counts.get(res.verdict, 0) + 1
                stmt = stmt_by_id[item.item_id]
                if res.verdict == "grey":
                    grey_items.append({
                        "item_id": item.item_id,
                        "path": stmt.get("path", ""),
                        "line": stmt.get("line"),
                        "label": res.label,
                        "confidence": res.confidence,
                        "source": res.source,
                    })
                elif res.verdict == "accept":
                    accepted_items.append({
                        "item_id": item.item_id,
                        "path": stmt.get("path", ""),
                        "line": stmt.get("line"),
                        "label": res.label,
                        "confidence": res.confidence,
                        "source": res.source,
                    })
                    if mode == "active":
                        spath = str(stmt.get("path") or "")
                        sline = stmt.get("line")
                        stext = str(stmt.get("text") or "")
                        fid = _stable_id(res.label, spath, sline, stext[:40])
                        finding = _make_finding(
                            check=res.label,
                            path=spath,
                            line_start=sline,
                            line_end=sline,
                            excerpt=stext,
                            evidence={
                                "window": window_label,
                                "verdict": res.verdict,
                                "confidence": res.confidence,
                                "classifier_source": res.source,
                            },
                            ladder_tier=4,
                            action=f"review classifier-flagged {res.label} statement and consolidate or trim.",
                            estimated_bytes_saved=len(stext.encode("utf-8")),
                            low_n=False,
                            owner=str(stmt.get("owner") or "unassigned"),
                            status=status_for(fid),
                            adds_prose=False,
                            confidence="candidate",
                            agent=str(stmt.get("agent") or "unknown"),
                            key=stext[:40],
                        )
                        finding["source"] = "classifier"
                        emitted_findings.append(finding)

        return (
            {
                "mode": mode,
                "status": "configured" if self.classifier_adapter is not None else "fallback",
                "evaluated": len(items),
                "counts": counts,
                "grey_items": grey_items[:20],
                "accepted_items": accepted_items[:20],
            },
            emitted_findings,
        )

    def _run_semantic_review(
        self,
        *,
        window_label: str,
        statements: list[dict[str, Any]],
        deterministic_findings: list[dict[str, Any]],
        status_for: Any,
    ) -> dict[str, Any]:
        """Run the configured semantic reviewer; never raises, reports errors in the block."""
        scfg = self.config.priors.semantic_reviewer
        reviewer = self.semantic_reviewer
        provider = getattr(reviewer, "provider", "unknown")
        if isinstance(reviewer, NullSemanticReviewer):
            block = _semantic_status_block("not_configured", "none", tuple(scfg.checks), ran=False)
            block["_findings"] = []
            return block
        context = SemanticReviewInput(
            window=window_label,
            checks=tuple(scfg.checks),
            statements=tuple(statements),
            deterministic_findings=tuple(
                {k: f[k] for k in ("id", "check", "path", "location", "excerpt") if k in f}
                for f in deterministic_findings
            ),
        )
        try:
            raw = reviewer.review(context)
        except SemanticReviewError as exc:
            block = _semantic_status_block("error", provider, tuple(scfg.checks), ran=False, error=exc.to_dict())
            block["_findings"] = []
            return block
        except Exception as exc:  # a reviewer bug must fail loudly, not crash the report
            err = SemanticReviewError("reviewer_exception", f"{type(exc).__name__}: {exc}")
            block = _semantic_status_block("error", provider, tuple(scfg.checks), ran=False, error=err.to_dict())
            block["_findings"] = []
            return block
        try:
            normalized = [
                normalize_semantic_finding(item, idx, window_label) for idx, item in enumerate(raw)
            ]
        except SemanticReviewError as exc:
            block = _semantic_status_block("error", provider, tuple(scfg.checks), ran=False, error=exc.to_dict())
            block["_findings"] = []
            return block
        except TypeError:
            err = SemanticReviewError("invalid_shape", "semantic reviewer must return a list of findings")
            block = _semantic_status_block("error", provider, tuple(scfg.checks), ran=False, error=err.to_dict())
            block["_findings"] = []
            return block
        out: list[dict[str, Any]] = []
        for f in normalized:
            item = dict(f)
            item["source"] = "semantic"
            item["status"] = status_for(str(item["id"]))
            out.append(item)
        block = _semantic_status_block("ran", provider, tuple(scfg.checks), ran=True, findings_count=len(out))
        block["_findings"] = out
        return block

    def analyze(
        self,
        history: list[MetricPoint],
        *,
        agent_filter: str | None = None,
        since: datetime | None = None,
        extra_skills: tuple[str, ...] = (),
        extra_priors: tuple[str, ...] = (),
        help_texts: dict[str, str] | None = None,
        persist_state: bool = False,
        now: datetime | None = None,
        statement_sink: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        ts_now = now or now_utc()
        points = current_points(history)
        if since is not None:
            points = [p for p in points if p.ts >= since]
        window_label = (
            f"since:{iso(since)}"
            if since
            else (self.config.priors.window or self.config.diff_window)
        )

        base_dir = self.config.config_path.parent if self.config.config_path else Path.cwd()
        pconf = self.config.priors
        min_n = max(1, pconf.min_samples)
        prev_state = self._load_previous_state()
        prev_ids = {fid for fid, entry in prev_state.items() if entry.get("status") != "resolved"}
        prev_resolved_ids = {fid for fid, entry in prev_state.items() if entry.get("status") == "resolved"}

        resolved_help: dict[str, str] = dict(help_texts or {})
        for tool_name, cmd in pconf.help_commands.items():
            if tool_name not in resolved_help:
                resolved_help[tool_name] = _run_help_command(cmd)

        agents: list[PriorsAgentConfig] = list(pconf.agents)
        if not agents and (extra_skills or extra_priors):
            agents = [
                PriorsAgentConfig(
                    id="default",
                    label="default",
                    project="all",
                    personas=extra_priors,
                    skills=extra_skills,
                )
            ]
        elif extra_skills or extra_priors:
            agents = [
                PriorsAgentConfig(
                    id=a.id,
                    label=a.label,
                    project=a.project,
                    personas=a.personas + extra_priors,
                    memories=a.memories,
                    skills=a.skills + extra_skills,
                    routines=a.routines,
                )
                for a in agents
            ]

        if agent_filter:
            agents = [
                a
                for a in agents
                if agent_filter.lower() in (a.id.lower(), a.label.lower(), a.project.lower())
            ]

        skill_loads_by_proj: dict[tuple[str, str], int] = {}
        skill_loads_global: dict[str, int] = {}
        loaded_not_used_by_proj: dict[tuple[str, str], int] = {}
        loaded_not_used_global: dict[str, int] = {}
        error_sessions_by_proj: dict[str, dict[str, set[str]]] = {}
        error_counts_by_proj: dict[str, dict[str, int]] = {}
        sessions_by_proj: dict[str, set[str]] = {}

        for p in points:
            proj_key = p.project.lower()
            sid = str(p.dims.get("session") or p.key)
            sessions_by_proj.setdefault(proj_key, set()).add(sid)

            if p.metric == "skill_loads":
                sname = str(p.dims.get("skill", "")).strip().lower()
                if sname:
                    inc = int(round(p.value))
                    skill_loads_by_proj[(proj_key, sname)] = (
                        skill_loads_by_proj.get((proj_key, sname), 0) + inc
                    )
                    skill_loads_global[sname] = skill_loads_global.get(sname, 0) + inc
            elif p.metric == "skill_loaded_not_used":
                sname = str(p.dims.get("skill", "")).strip().lower()
                if sname:
                    inc = int(round(p.value))
                    loaded_not_used_by_proj[(proj_key, sname)] = (
                        loaded_not_used_by_proj.get((proj_key, sname), 0) + inc
                    )
                    loaded_not_used_global[sname] = loaded_not_used_global.get(sname, 0) + inc
            elif p.metric in ("failed_results", "tracebacks"):
                sig = str(p.dims.get("error_signature") or p.metric)
                error_sessions_by_proj.setdefault(proj_key, {}).setdefault(sig, set()).add(sid)
                error_counts_by_proj.setdefault(proj_key, {})[sig] = (
                    error_counts_by_proj.setdefault(proj_key, {}).get(sig, 0)
                    + int(round(p.value))
                )

        inventory: list[dict[str, Any]] = []
        findings: list[dict[str, Any]] = []
        unused_skills: list[dict[str, Any]] = []
        recurring_corrections: list[dict[str, Any]] = []
        line_locations: dict[str, list[tuple[str, int, str, str]]] = {}
        agent_summaries: list[dict[str, Any]] = []
        statements: list[dict[str, Any]] = []

        def status_for(fid: str) -> str:
            if fid in prev_ids:
                return "persisting"
            if fid in prev_resolved_ids:
                return "regressed"
            return "new"

        skill_sharers: dict[Path, list[PriorsAgentConfig]] = {}
        for sharer in agents:
            for spath in _expand_patterns(sharer.skills, base_dir):
                bucket = skill_sharers.setdefault(spath, [])
                if all(existing.id != sharer.id for existing in bucket):
                    bucket.append(sharer)

        for agent in agents:
            buckets = [
                ("persona", _expand_patterns(agent.personas, base_dir)),
                ("memory", _expand_patterns(agent.memories, base_dir)),
                ("skill", _expand_patterns(agent.skills, base_dir)),
                ("routine", _expand_patterns(agent.routines, base_dir)),
            ]
            agent_bytes = 0
            agent_files = 0
            agent_unused_skills = 0
            proj_key = agent.project.lower()
            proj_sessions = (
                len(sessions_by_proj.get(proj_key, set()))
                if proj_key != "all"
                else sum(len(v) for v in sessions_by_proj.values())
            )

            for kind, paths in buckets:
                for fpath in paths:
                    text = fpath.read_text(encoding="utf-8", errors="replace")
                    frontmatter_lines = _frontmatter_line_numbers(text.splitlines())
                    nbytes = len(text.encode("utf-8"))
                    nchars = len(text)
                    est_tokens = max(1, nchars // 4) if nchars else 0
                    agent_bytes += nbytes
                    agent_files += 1
                    skey = _skill_key(fpath)
                    owner = _resolve_owner(str(fpath), pconf.owners)

                    loads = 0
                    not_used = 0
                    if kind == "skill":
                        sharers = skill_sharers.get(fpath, [agent])
                        if len(sharers) > 1:
                            share_projects = {a.project.lower() for a in sharers}
                            if "all" in share_projects:
                                loads = skill_loads_global.get(skey, 0)
                                not_used = loaded_not_used_global.get(skey, 0)
                            else:
                                loads = sum(skill_loads_by_proj.get((sp, skey), 0) for sp in share_projects)
                                not_used = sum(
                                    loaded_not_used_by_proj.get((sp, skey), 0) for sp in share_projects
                                )
                        else:
                            loads = (
                                skill_loads_global.get(skey, 0)
                                if proj_key == "all"
                                else skill_loads_by_proj.get((proj_key, skey), 0)
                            )
                            not_used = (
                                loaded_not_used_global.get(skey, 0)
                                if proj_key == "all"
                                else loaded_not_used_by_proj.get((proj_key, skey), 0)
                            )
                    else:
                        loads = max(1, proj_sessions)

                    weighted_bytes = nbytes * loads

                    for lineno, raw_line in enumerate(text.splitlines(), 1):
                        for pm in PATH_REF_RE.finditer(raw_line):
                            ref_rel = pm.group(1)
                            if _is_placeholder_ref(ref_rel):
                                continue
                            candidate = fpath.parent / ref_rel
                            alt = base_dir / ref_rel
                            if not candidate.exists() and not alt.exists():
                                fid = _stable_id("stale_refs", str(fpath), lineno, ref_rel)
                                findings.append(
                                    _make_finding(
                                        check="stale_refs",
                                        path=str(fpath),
                                        line_start=lineno,
                                        line_end=lineno,
                                        excerpt=raw_line.strip(),
                                        evidence={"window": window_label, "n": 1, "missing_path": ref_rel},
                                        ladder_tier=2,
                                        action=f"Remove or update stale path reference '{ref_rel}'.",
                                        estimated_bytes_saved=len(raw_line.encode("utf-8")),
                                        low_n=False,
                                        owner=owner,
                                        status=status_for(fid),
                                        adds_prose=False,
                                        agent=agent.id,
                                        key=ref_rel,
                                    )
                                )
                        for cm in CODE_CMD_RE.finditer(raw_line):
                            tool_name, verb = cm.group(1), cm.group(2)
                            if tool_name in resolved_help and resolved_help[tool_name]:
                                hlow = resolved_help[tool_name].lower()
                                if verb.lower() not in hlow:
                                    ref_key = f"{tool_name} {verb}"
                                    fid = _stable_id("stale_refs", str(fpath), lineno, ref_key)
                                    findings.append(
                                        _make_finding(
                                            check="stale_refs",
                                            path=str(fpath),
                                            line_start=lineno,
                                            line_end=lineno,
                                            excerpt=raw_line.strip(),
                                            evidence={"window": window_label, "n": 1, "missing_verb": ref_key},
                                            ladder_tier=2,
                                            action=f"Delete or update stale subcommand '{ref_key}' absent from --help.",
                                            estimated_bytes_saved=len(raw_line.encode("utf-8")),
                                            low_n=False,
                                            owner=owner,
                                            status=status_for(fid),
                                            adds_prose=False,
                                            agent=agent.id,
                                            key=ref_key,
                                        )
                                    )
                                for flg in FLAG_RE.findall(raw_line):
                                    if flg.lower() not in hlow:
                                        fid = _stable_id("stale_refs", str(fpath), lineno, flg)
                                        findings.append(
                                            _make_finding(
                                                check="stale_refs",
                                                path=str(fpath),
                                                line_start=lineno,
                                                line_end=lineno,
                                                excerpt=raw_line.strip(),
                                                evidence={
                                                    "window": window_label,
                                                    "n": 1,
                                                    "missing_flag": flg,
                                                    "tool": tool_name,
                                                },
                                                ladder_tier=2,
                                                action=f"Delete or update stale flag '{flg}' absent from {tool_name} --help.",
                                                estimated_bytes_saved=len(raw_line.encode("utf-8")),
                                                low_n=False,
                                                owner=owner,
                                                status=status_for(fid),
                                                adds_prose=False,
                                                agent=agent.id,
                                                key=flg,
                                            )
                                        )

                    if kind == "skill" and not_used > 0:
                        fid = _stable_id("loaded_not_used", str(fpath), 1, skey)
                        findings.append(
                            _make_finding(
                                check="loaded_not_used",
                                path=str(fpath),
                                line_start=1,
                                line_end=len(text.splitlines()) or 1,
                                excerpt=f"skill '{skey}' loaded {loads}x, unused after load {not_used}x",
                                evidence={
                                    "window": window_label,
                                    "n": loads,
                                    "loaded_not_used": not_used,
                                    "bytes_per_load": nbytes,
                                },
                                ladder_tier=3,
                                action=f"Tighten trigger description or retire skill '{skey}' so agents stop loading it without using it.",
                                estimated_bytes_saved=nbytes * not_used,
                                low_n=loads < min_n,
                                owner=owner,
                                status=status_for(fid),
                                adds_prose=False,
                                agent=agent.id,
                                key=skey,
                            )
                        )

                    if kind == "skill" and loads == 0:
                        agent_unused_skills += 1
                        unused_skills.append(
                            {
                                "agent": agent.id,
                                "skill": skey,
                                "path": str(fpath),
                                "bytes": nbytes,
                                "est_tokens": est_tokens,
                                "loads": 0,
                            }
                        )
                        fid = _stable_id("unused", str(fpath), 1, skey)
                        findings.append(
                            _make_finding(
                                check="unused",
                                path=str(fpath),
                                line_start=1,
                                line_end=len(text.splitlines()) or 1,
                                excerpt=f"skill '{skey}' had 0 loads ({nbytes} bytes, ~{est_tokens} tokens)",
                                evidence={"window": window_label, "n": proj_sessions, "loads": 0},
                                ladder_tier=4,
                                action=f"Archive or remove unused skill '{skey}'.",
                                estimated_bytes_saved=nbytes,
                                low_n=proj_sessions < min_n,
                                owner=owner,
                                status=status_for(fid),
                                adds_prose=False,
                                agent=agent.id,
                                key=skey,
                            )
                        )

                    is_heavy = nbytes >= pconf.heavy_bytes_threshold
                    if is_heavy and weighted_bytes >= pconf.heavy_bytes_threshold * 2:
                        fid = _stable_id("bloat", str(fpath), 1, fpath.name)
                        findings.append(
                            _make_finding(
                                check="bloat",
                                path=str(fpath),
                                line_start=1,
                                line_end=len(text.splitlines()) or 1,
                                excerpt=f"{kind} '{fpath.name}' costs {weighted_bytes} weighted bytes ({nbytes} bytes x {loads} loads)",
                                evidence={
                                    "window": window_label,
                                    "n": loads,
                                    "bytes": nbytes,
                                    "loads": loads,
                                    "weighted_bytes": weighted_bytes,
                                },
                                ladder_tier=3,
                                action=f"Trim '{fpath.name}' and move enforceable rules into CLI defaults or checks.",
                                estimated_bytes_saved=int(weighted_bytes * 0.4),
                                low_n=loads < min_n,
                                owner=owner,
                                status=status_for(fid),
                                adds_prose=False,
                                agent=agent.id,
                                key=fpath.name,
                            )
                        )

                    inventory.append(
                        {
                            "agent": agent.id,
                            "kind": kind,
                            "name": skey if kind == "skill" else fpath.name,
                            "path": str(fpath),
                            "bytes": nbytes,
                            "chars": nchars,
                            "est_tokens": est_tokens,
                            "loads": loads,
                            "loaded_not_used": not_used,
                            "weighted_bytes": weighted_bytes,
                            "heavy": is_heavy,
                            "owner": owner,
                        }
                    )

                    for lineno, raw_line in enumerate(text.splitlines(), 1):
                        stripped = raw_line.strip()
                        if not stripped or stripped.startswith("#") or set(stripped) <= {"-", "=", "|", " "}:
                            continue
                        norm = _normalize_line(stripped)
                        if len(norm) >= pconf.min_duplicate_line_chars:
                            line_locations.setdefault(norm, []).append((str(fpath), lineno, stripped, owner))
                        # shadow statement inputs skip YAML frontmatter and raw JSON
                        # config lines; they are metadata, not prior statements.
                        # duplicate-line tracking above still sees every line.
                        if lineno in frontmatter_lines or _is_json_config_line(fpath, stripped):
                            continue
                        statements.append(
                            {
                                "agent": agent.id,
                                "kind": kind,
                                "path": str(fpath),
                                "line": lineno,
                                "text": stripped[:400],
                                "owner": owner,
                            }
                        )


            proj_sig_sessions = (
                error_sessions_by_proj.get(proj_key, {})
                if proj_key != "all"
                else {
                    sig: set().union(*[m.get(sig, set()) for m in error_sessions_by_proj.values()])
                    for sig in {s for m in error_sessions_by_proj.values() for s in m}
                }
            )
            proj_sig_counts = (
                error_counts_by_proj.get(proj_key, {})
                if proj_key != "all"
                else {
                    sig: sum(m.get(sig, 0) for m in error_counts_by_proj.values())
                    for sig in {s for m in error_counts_by_proj.values() for s in m}
                }
            )
            total_cross_session_errs = 0
            for sig, sids in sorted(proj_sig_sessions.items()):
                n_sessions = len(sids)
                n_events = proj_sig_counts.get(sig, n_sessions)
                if n_sessions >= 2 and n_events >= pconf.recurring_error_threshold:
                    total_cross_session_errs += n_events
                    rc = {
                        "agent": agent.id,
                        "project": agent.project,
                        "error_signature": sig,
                        "distinct_sessions": n_sessions,
                        "occurrences": n_events,
                        "ladder_tier": 1 if n_sessions >= 3 else 2,
                    }
                    recurring_corrections.append(rc)
                    fid = _stable_id("recurring_errors", f"metrics:{agent.project}", None, sig)
                    findings.append(
                        _make_finding(
                            check="recurring_errors",
                            path=f"metrics:{agent.project}",
                            line_start=None,
                            line_end=None,
                            excerpt=f"error '{sig}' recurred {n_events}x across {n_sessions} sessions",
                            evidence={
                                "window": window_label,
                                "n": n_sessions,
                                "occurrences": n_events,
                                "error_signature": sig,
                            },
                            ladder_tier=rc["ladder_tier"],
                            action=f"Encode a guard or self-correcting error for '{sig[:60]}' so it stops recurring across sessions.",
                            estimated_bytes_saved=n_events * 512,
                            low_n=n_sessions < min_n,
                            owner=_resolve_owner(agent.project, pconf.owners),
                            status=status_for(fid),
                            adds_prose=False,
                            agent=agent.id,
                            key=sig,
                        )
                    )

            agent_summaries.append(
                {
                    "id": agent.id,
                    "label": agent.label,
                    "project": agent.project,
                    "files": agent_files,
                    "total_bytes": agent_bytes,
                    "est_tokens": max(0, agent_bytes // 4),
                    "unused_skills": agent_unused_skills,
                    "total_errors": total_cross_session_errs,
                }
            )

        findings = _dedupe_shared_file_findings(findings)
        seen_unused: set[str] = set()
        deduped_unused: list[dict[str, Any]] = []
        for item in unused_skills:
            if item["path"] in seen_unused:
                for kept in deduped_unused:
                    if kept["path"] == item["path"]:
                        agents_list = kept.setdefault("agents", [kept["agent"]])
                        if item["agent"] not in agents_list:
                            agents_list.append(item["agent"])
                        break
                continue
            seen_unused.add(item["path"])
            deduped_unused.append(dict(item))
        unused_skills = deduped_unused

        duplicates: list[dict[str, Any]] = []
        for norm, locs in sorted(line_locations.items()):
            unique_files = {loc[0] for loc in locs}
            if len(unique_files) < 2:
                continue
            sample_text = locs[0][2]
            imp_obj = _imperative_object(sample_text)
            all_same_imp = imp_obj is not None and all(_imperative_object(x[2]) == imp_obj for x in locs)
            # Every duplicate here is an exact normalized-line match across files.
            # imperative_object_match records whether the lines also share the
            # same leading (verb, object); paraphrased duplicates are semantic.
            confidence = "exact"
            cites = [f"{p}:{ln}" for p, ln, _, _ in locs[:6]]
            duplicates.append(
                {
                    "text": sample_text[:140],
                    "file_count": len(unique_files),
                    "occurrences": len(locs),
                    "match": "exact",
                    "imperative_object_match": all_same_imp,
                    "confidence": confidence,
                    "locations": cites,
                }
            )
            first_path, first_ln, _, first_owner = locs[0]
            fid = _stable_id("duplicates", first_path, first_ln, norm[:40])
            findings.append(
                _make_finding(
                    check="duplicates",
                    path=first_path,
                    line_start=first_ln,
                    line_end=first_ln,
                    excerpt=sample_text,
                    evidence={
                        "window": window_label,
                        "n": len(unique_files),
                        "occurrences": len(locs),
                        "locations": cites,
                        "match": "exact",
                        "imperative_object_match": all_same_imp,
                    },
                    ladder_tier=4,
                    action="Keep one testable sentence in one file and delete the duplicate copies.",
                    estimated_bytes_saved=len(sample_text.encode("utf-8")) * (len(locs) - 1),
                    low_n=False,
                    owner=first_owner,
                    status=status_for(fid),
                    adds_prose=False,
                    confidence=confidence,
                    agent="cross-file",
                    key=norm[:40],
                )
            )

        for f in findings:
            f["source"] = "deterministic"

        if statement_sink is not None:
            statement_sink.extend(statements)

        semantic_review = self._run_semantic_review(
            window_label=window_label,
            statements=statements,
            deterministic_findings=findings,
            status_for=status_for,
        )
        findings.extend(semantic_review.pop("_findings"))
        semantic_failed = semantic_review["status"] == "error"

        classifier_triage, classifier_findings = self._run_classifier_triage(
            statements=statements,
            deterministic_findings=findings,
            window_label=window_label,
            status_for=status_for,
        )
        findings.extend(classifier_findings)

        inv_bytes_by_path: dict[str, int] = {
            str(item["path"]): int(item["bytes"]) for item in inventory
        }

        now_iso = iso(ts_now)
        for f in findings:
            prev_entry = prev_state.get(f["id"], {})
            first_seen_str = str(prev_entry.get("first_seen") or now_iso)
            try:
                first_dt = parse_time(first_seen_str)
                age_days = round(max(0.0, (ts_now - first_dt).total_seconds() / 86400.0), 2)
            except Exception:
                age_days = 0.0
            f["first_seen"] = first_seen_str
            f["age_days"] = age_days

        findings.sort(
            key=lambda f: (
                -int(f["estimated_bytes_saved"]),
                HIGH_SIGNAL_RANK.get(f["check"], 99),
                f["id"],
            )
        )

        current_ids = [f["id"] for f in findings]
        current_id_set = set(current_ids)
        # A failed semantic reviewer drops its findings; do not report those as fixed
        # and do not overwrite the saved state with a partial run.
        fixed_ids = [] if semantic_failed else sorted(prev_ids - current_id_set)

        resolved_findings: list[dict[str, Any]] = []
        next_lifecycle: dict[str, dict[str, Any]] = {}
        for fid, entry in prev_state.items():
            if entry.get("status") == "resolved" and fid not in current_id_set:
                next_lifecycle[fid] = dict(entry)

        for f in findings:
            fpath = str(f.get("path") or "")
            prev_entry = prev_state.get(f["id"], {})
            baseline_bytes = prev_entry.get("baseline_bytes")
            if baseline_bytes is None:
                baseline_bytes = inv_bytes_by_path.get(fpath, int(f.get("estimated_bytes_saved", 0)))
            next_lifecycle[f["id"]] = {
                "first_seen": f["first_seen"],
                "last_seen": now_iso,
                "resolved_at": None,
                "status": f["status"],
                "check": f["check"],
                "path": fpath,
                "baseline_bytes": int(baseline_bytes),
                "estimated_bytes_saved": int(f.get("estimated_bytes_saved", 0)),
            }

        for fid in fixed_ids:
            prev_entry = prev_state.get(fid, {})
            fpath = str(prev_entry.get("path") or "")
            baseline_bytes = int(prev_entry.get("baseline_bytes") or 0)
            est_saved = int(prev_entry.get("estimated_bytes_saved") or 0)
            if fpath and fpath in inv_bytes_by_path:
                realized = max(0, baseline_bytes - inv_bytes_by_path[fpath])
                if realized == 0 and est_saved > 0:
                    realized = est_saved
            elif fpath:
                p_obj = Path(fpath)
                if p_obj.exists():
                    realized = max(0, baseline_bytes - len(p_obj.read_bytes()))
                    if realized == 0 and est_saved > 0:
                        realized = est_saved
                else:
                    realized = baseline_bytes if baseline_bytes > 0 else est_saved
            else:
                realized = est_saved

            first_seen_str = str(prev_entry.get("first_seen") or now_iso)
            try:
                age_days = round(max(0.0, (ts_now - parse_time(first_seen_str)).total_seconds() / 86400.0), 2)
            except Exception:
                age_days = 0.0

            rec = {
                "id": fid,
                "check": str(prev_entry.get("check") or "unknown"),
                "path": fpath,
                "status": "resolved",
                "first_seen": first_seen_str,
                "resolved_at": now_iso,
                "age_days": age_days,
                "realized_bytes_saved": realized,
            }
            resolved_findings.append(rec)
            next_lifecycle[fid] = {
                "first_seen": first_seen_str,
                "last_seen": str(prev_entry.get("last_seen") or now_iso),
                "resolved_at": now_iso,
                "status": "resolved",
                "check": rec["check"],
                "path": fpath,
                "baseline_bytes": baseline_bytes,
                "estimated_bytes_saved": est_saved,
                "realized_bytes_saved": realized,
            }

        if persist_state and not semantic_failed:
            self._save_current_state(current_ids, next_lifecycle)

        inventory.sort(key=lambda item: (-int(item["weighted_bytes"]), -int(item["bytes"]), item["path"]))

        by_check: dict[str, int] = {}
        for f in findings:
            by_check[f["check"]] = by_check.get(f["check"], 0) + 1

        return {
            "generated_at": iso(ts_now),
            "window": window_label,
            "since": iso(since) if since else None,
            "agent_filter": agent_filter,
            "positive_statement_principle": POSITIVE_STATEMENT_PRINCIPLE,
            "replacement_ladder": list(REPLACEMENT_LADDER),
            "checklist": list(CHECKLIST_ITEMS),
            "deterministic_checks": list(DETERMINISTIC_CHECKS),
            "semantic_review": semantic_review,
            **({"classifier_triage": classifier_triage} if self.classifier_adapter is not None else {}),
            "summary": {
                "agents_reviewed": len(agent_summaries),
                "files_scanned": len(inventory),
                "total_bytes": sum(i["bytes"] for i in inventory),
                "weighted_bytes": sum(i["weighted_bytes"] for i in inventory),
                "est_tokens": sum(i["est_tokens"] for i in inventory),
                "unused_skills": len(unused_skills),
                "duplicates": len(duplicates),
                "recurring_corrections": len(recurring_corrections),
                "total_findings": len(findings),
                "fixed_since_last_run": len(fixed_ids),
                "resolved_count": len(resolved_findings),
                "regressed_count": sum(1 for f in findings if f.get("status") == "regressed"),
                "realized_bytes_saved_total": sum(int(r["realized_bytes_saved"]) for r in resolved_findings),
                "estimated_bytes_saved_total": sum(int(f["estimated_bytes_saved"]) for f in findings),
                "findings_by_check": by_check,
            },
            "agents": agent_summaries,
            "inventory": inventory,
            "unused_skills": unused_skills,
            "duplicates": duplicates,
            "recurring_corrections": recurring_corrections,
            "fixed_ids": fixed_ids,
            "resolved_findings": resolved_findings,
            "findings": findings,
        }
