"""shared optional 3-way ClassifierAdapter (accept / reject / grey) and candidate logger."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from agent_efficiency_dashboard.adapters.registry import AdapterRegistry
from agent_efficiency_dashboard.clock import iso

CLASSIFIER_ENTRY_POINT_GROUP = "agent_efficiency_dashboard.classifier_adapters"
VERDICTS = ("accept", "reject", "grey")


@dataclass(frozen=True)
class ClassificationItem:
    """one item routed through the shared 3-way classifier contract."""

    item_id: str
    domain: str
    text: str
    features: dict[str, Any] = field(default_factory=dict)
    status_quo_label: str = ""


@dataclass(frozen=True)
class ClassificationResult:
    """normalized 3-way decision: accept, reject, or grey with label and confidence."""

    verdict: str
    label: str
    confidence: float
    source: str = "deterministic"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(
                f"verdict must be one of {VERDICTS}, got {self.verdict!r}"
            )
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError(
                f"confidence must be in [0.0, 1.0], got {self.confidence!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "verdict": self.verdict,
            "label": self.label,
            "confidence": float(self.confidence),
            "source": self.source,
        }
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


@runtime_checkable
class ClassifierAdapter(Protocol):
    """protocol for pluggable 3-way classifiers reused across CI, transcripts, and priors."""

    name: str

    def classify(self, item: ClassificationItem) -> ClassificationResult: ...

    def classify_batch(
        self, items: Sequence[ClassificationItem]
    ) -> list[ClassificationResult]: ...


class BaseClassifierAdapter(ABC):
    """abstract base class for ClassifierAdapter implementations."""

    name: str = "classifier"

    @abstractmethod
    def classify(self, item: ClassificationItem) -> ClassificationResult: ...

    def classify_batch(
        self, items: Sequence[ClassificationItem]
    ) -> list[ClassificationResult]:
        return [self.classify(item) for item in items]


class DeterministicFallbackClassifier(BaseClassifierAdapter):
    """clean deterministic fallback used when no classifier adapter is configured."""

    name = "deterministic_fallback"

    def __init__(
        self,
        rule_fn: Callable[[ClassificationItem], ClassificationResult] | None = None,
    ) -> None:
        self._rule_fn = rule_fn

    def classify(self, item: ClassificationItem) -> ClassificationResult:
        if self._rule_fn is not None:
            return self._rule_fn(item)
        return ClassificationResult(
            verdict="grey",
            label=item.status_quo_label or "unclassified",
            confidence=0.0,
            source=self.name,
        )


def _sha256_prefix(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


class CandidateLogger:
    """append-only anonymized candidate JSONL logger for downstream classifier training.

    hashes item_id and raw text so sensitive payloads are never persisted in clear text.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def log(
        self,
        item: ClassificationItem,
        result: ClassificationResult,
        *,
        ts: datetime | None = None,
    ) -> dict[str, Any]:
        row = {
            "ts": iso(ts or datetime.now(timezone.utc)),
            "domain": item.domain,
            "item_hash": _sha256_prefix(item.item_id),
            "text_hash": _sha256_prefix(item.text),
            "text_len": len(item.text),
            "status_quo_label": item.status_quo_label,
            "verdict": result.verdict,
            "label": result.label,
            "confidence": float(result.confidence),
            "source": result.source,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
        return row


def classify_with_fallback(
    adapter: ClassifierAdapter | None,
    items: Sequence[ClassificationItem],
    *,
    fallback: ClassifierAdapter | None = None,
    candidate_log_path: str | Path | None = None,
) -> list[ClassificationResult]:
    """run items through an optional classifier adapter, failing open to fallback."""
    if not items:
        return []
    fb = fallback or DeterministicFallbackClassifier()
    results: list[ClassificationResult]
    if adapter is None:
        results = fb.classify_batch(items)
    else:
        try:
            results = adapter.classify_batch(items)
            if len(results) != len(items):
                raise RuntimeError(
                    f"classifier returned {len(results)} results for {len(items)} items"
                )
        except Exception:
            results = fb.classify_batch(items)

    if candidate_log_path is not None:
        logger = CandidateLogger(candidate_log_path)
        for item, res in zip(items, results):
            logger.log(item, res)
    return results


def build_classifier_registry() -> AdapterRegistry[ClassifierAdapter]:
    return AdapterRegistry(
        kind="classifier",
        entry_point_group=CLASSIFIER_ENTRY_POINT_GROUP,
        builtins={"deterministic_fallback": DeterministicFallbackClassifier},
    )
