"""shadow-mode scoring for bundled #1665 candidate classifiers.

stage 1 of the rollout (shadow -> active -> default) is opt-in. These candidates
only append JSONL rows beside the status-quo decision; they never change output.

Each bundled artifact is a small JSON head under
models/<classifier>/v0001/. Hash-projection candidates score on the CPU with no
extra dependency. The two dense-encoder candidates (aed_cli_error_quality and
aed_memory_decay) need optional sentence-transformers; when it is missing the
caller prints a hint and the status-quo output is unchanged. hybrid-classifier
is not imported at runtime and no judge is ever called (allow_judge=False).

Precision-vs-recall: every candidate here is a pre-review filter or a bucketing
aid. A false positive costs one extra review line; a false negative hides an
item from review. While a candidate stays in shadow, prefer false positives
over false negatives, except aed_task_complexity, which has no recall profile
and uses its balanced preset (equal error weight) because a wrong bucket only
skews a cost report rather than hiding an item.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_efficiency_dashboard.analysis.shadow_classifiers import (
    ShadowItem,
    ShadowUnavailable,
    append_shadow_rows,
    bundled_version_dir,
    encode_with_sentence_transformer,
    hash_projection,
    input_hash,
    no_items_hint,
    SHADOW_INSTALL_HINT,
    _reason,
)



@dataclass(frozen=True)
class CandidateSpec:
    name: str
    encoder: str  # "hash" or a pinned sentence-transformer model id
    head_type: str  # "linear_logistic" or "multiclass_softmax"
    labels: tuple[str, ...]
    positive_label: str | None
    default_profile: str
    source: str  # "sessions" or "priors"


CANDIDATES: dict[str, CandidateSpec] = {
    spec.name: spec
    for spec in (
        CandidateSpec(
            "aed_semantic_thrash", "hash", "linear_logistic", ("semantic_thrash",),
            "semantic_thrash", "recall", "sessions",
        ),
        CandidateSpec(
            "aed_skill_relevance", "hash", "multiclass_softmax", ("needed", "loaded_not_used"),
            "loaded_not_used", "recall", "sessions",
        ),
        CandidateSpec(
            "aed_cli_error_quality", "BAAI/bge-small-en-v1.5", "linear_logistic",
            ("vague_or_retry_inducing",), "vague_or_retry_inducing", "balanced", "sessions",
        ),
        CandidateSpec(
            "aed_rework_attribution", "hash", "linear_logistic", ("preventable_rework",),
            "preventable_rework", "recall", "sessions",
        ),
        CandidateSpec(
            "aed_task_complexity", "hash", "linear_logistic", ("trivial", "small", "medium", "large"),
            None, "balanced", "sessions",
        ),
        CandidateSpec(
            "aed_priors_dup_conflict", "hash", "linear_logistic", ("independent", "duplicate_or_conflict"),
            "duplicate_or_conflict", "recall", "priors",
        ),
        CandidateSpec(
            "aed_memory_decay", "BAAI/bge-base-en-v1.5", "linear_logistic",
            ("stale_or_ephemeral_or_superseded",), "stale_or_ephemeral_or_superseded", "recall", "priors",
        ),
    )
}

SESSION_CANDIDATES = tuple(name for name, spec in CANDIDATES.items() if spec.source == "sessions")
PRIORS_CANDIDATES = tuple(name for name, spec in CANDIDATES.items() if spec.source == "priors")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sigmoid(z: float) -> float:
    z = max(-60.0, min(60.0, z))
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


@dataclass(frozen=True)
class LoadedCandidate:
    spec: CandidateSpec
    head: dict[str, Any]
    calibrator: dict[str, Any] | None
    profiles: dict[str, Any]
    manifest: dict[str, Any]

    @property
    def dims(self) -> int:
        return int(self.head["dims"])


def load_candidate(name: str) -> LoadedCandidate:
    spec = CANDIDATES[name]
    base = bundled_version_dir(name)
    head = _read_json(base / "head.json")
    if head.get("type") != spec.head_type:
        raise ValueError(f"unexpected head type {head.get('type')!r} for {name}")
    if tuple(head.get("labels", ())) != spec.labels:
        raise ValueError(f"unexpected labels for {name}")
    manifest = _read_json(base / "manifest.json")
    calibrator_path = base / "calibrator.json"
    calibrator = _read_json(calibrator_path) if calibrator_path.is_file() else None
    profiles = _read_json(base / "profiles.json")
    return LoadedCandidate(spec, head, calibrator, profiles, manifest)


def _weights_for(head: dict[str, Any], index: int, label: str) -> tuple[list[float], float]:
    weights = head["weights"]
    biases = head["biases"]
    if isinstance(weights, list):
        return [float(w) for w in weights[index]], float(biases[index])
    return [float(w) for w in weights[label]], float(biases[label])


def raw_scores(loaded: LoadedCandidate, vector: list[float]) -> dict[str, float]:
    """per-label probability before calibration, matching hybrid-classifier heads."""
    if len(vector) != loaded.dims:
        raise ValueError(f"expected feature dim {loaded.dims}, got {len(vector)}")
    logits: dict[str, float] = {}
    for index, label in enumerate(loaded.spec.labels):
        weights, bias = _weights_for(loaded.head, index, label)
        logits[label] = bias + sum(w * float(x) for w, x in zip(weights, vector))
    if loaded.spec.head_type == "multiclass_softmax":
        top = max(logits.values())
        exps = {label: math.exp(z - top) for label, z in logits.items()}
        total = sum(exps.values())
        return {label: value / total for label, value in exps.items()}
    return {label: _sigmoid(z) for label, z in logits.items()}


def calibrate(loaded: LoadedCandidate, scores: dict[str, float]) -> dict[str, float]:
    cal = loaded.calibrator
    if not cal or cal.get("method") in (None, "none"):
        return scores
    method = cal["method"]
    if method == "temperature":
        temp = float(cal["temperature"])
        return {label: _sigmoid(_logit(p) / temp) for label, p in scores.items()}
    if method == "platt":
        slope = float(cal["slope"])
        intercept = float(cal["intercept"])
        return {label: _sigmoid(slope * _logit(p) + intercept) for label, p in scores.items()}
    raise ValueError(f"unsupported calibrator {method!r}")


def profile_names(loaded: LoadedCandidate) -> tuple[str, ...]:
    if "gates" in loaded.profiles:
        return tuple(loaded.profiles["gates"])
    return tuple(name for name, value in loaded.profiles.items() if isinstance(value, dict) and "preset" in value)


def profile_decision(loaded: LoadedCandidate, scores: dict[str, float], profile: str) -> str:
    """map calibrated scores to accept | gray | reject under one bundled profile preset."""
    if "gates" in loaded.profiles:
        gate = loaded.profiles["gates"][profile]
        ranked = sorted(scores.values(), reverse=True)
        top1 = ranked[0]
        margin = top1 - (ranked[1] if len(ranked) > 1 else 0.0)
        if top1 >= float(gate["min_top1"]) and margin >= float(gate["min_margin"]):
            return "accept"
        fallback = gate.get("gray_fallback", "undecided")
        return {"accept": "accept", "reject": "reject"}.get(fallback, "gray")
    prof = loaded.profiles[profile]
    label = loaded.spec.positive_label
    if label is None:
        label = max(scores, key=lambda name: (scores[name], name))
        band = prof["class_bands"].get(label, prof["default_band"])
        score = scores[label]
        if score >= float(band["high"]):
            return "accept"
        if score < float(band["low"]):
            return "gray" if prof.get("gray_fallback") == "undecided" else "reject"
        return "gray"
    band = prof["class_bands"].get(label, prof["default_band"])
    score = scores[label]
    low, high = float(band["low"]), float(band["high"])
    if score >= high:
        return "accept"
    if score < low:
        return "reject"
    fallback = prof.get("gray_fallback", "undecided")
    return {"accept": "accept", "reject": "reject"}.get(fallback, "gray")


def predict_label(loaded: LoadedCandidate, scores: dict[str, float]) -> tuple[str, float]:
    spec = loaded.spec
    if spec.positive_label is None or len(spec.labels) > 2 or spec.head_type == "multiclass_softmax":
        label = max(scores, key=lambda name: (scores[name], name))
        return label, float(scores[label])
    positive = spec.positive_label
    p = float(scores[positive])
    decision = profile_decision(loaded, scores, spec.default_profile)
    if decision == "accept":
        return positive, p
    negative = next((label for label in spec.labels if label != positive), f"not_{positive}")
    return negative, 1.0 - p


def score_candidate(
    name: str,
    items: list[ShadowItem],
    *,
    encoder: Any | None = None,
) -> list[dict[str, Any]]:
    if not items:
        return []
    loaded = load_candidate(name)
    texts = [item.text for item in items]
    started = time.perf_counter()
    if loaded.spec.encoder == "hash":
        vectors = hash_projection(texts, dims=loaded.dims)
    else:
        encode = encoder or (lambda batch: encode_with_sentence_transformer(loaded.spec.encoder, batch))
        vectors = encode(texts)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    per_item = elapsed_ms / len(items)
    rows: list[dict[str, Any]] = []
    for item, vector in zip(items, vectors):
        scores = calibrate(loaded, raw_scores(loaded, vector))
        label, confidence = predict_label(loaded, scores)
        rows.append(
            {
                "input_hash": input_hash(item.text),
                "status_quo_decision": item.status_quo_decision,
                "classifier_pred": label,
                "confidence": round(float(confidence), 6),
                "latency_ms": round(per_item, 3),
            }
        )
    return rows


def run_candidate_shadow(
    *,
    classifier: str,
    items: list[ShadowItem],
    log_path: Path,
    encoder: Any | None = None,
) -> str | None:
    """score items with one bundled candidate and append shadow rows; return a hint on failure."""
    if not items:
        return no_items_hint(classifier)
    try:
        rows = score_candidate(classifier, items, encoder=encoder)
        if rows:
            append_shadow_rows(log_path, rows)
        else:
            return no_items_hint(classifier)
    except ShadowUnavailable as exc:
        return f"{classifier}: {exc.hint}"
    except OSError as exc:
        return f"could not write shadow log {log_path.name}: {exc}; status-quo output is unchanged"
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return f"shadow classifier {classifier} could not score bundled artifacts: {exc}; status-quo output is unchanged"
    return None


# aed_proxy_vs_outcome (#1665 item 4, #1686): proxy_rule vs outcome_rule on single
# prior, persona, memory, or skill statements from aed priors-review.
#
# Two bundled artifacts, scored as alternatives rather than an ensemble:
# - v0001/: cycle 2 GPU champion, BAAI/bge-small-en-v1.5 + linear head + Platt,
#   recall band 0.45/0.65. Used when sentence-transformers and the cached weights load.
# - v0001/cpu_fallback/: cycle 1 zero-dependency hash-proj-v1 128d head, recall band
#   0.30/0.55. Used when the dense encoder is unavailable.
#
# Precision-vs-recall: recall-biased pre-LLM filter. A missed proxy rule costs an
# unreviewed rule; a false positive costs one extra review line. Prefer false
# positives over false negatives while it stays in shadow (recall profile, gray
# falls back to accept).
PROXY_VS_OUTCOME = "aed_proxy_vs_outcome"
PROXY_DENSE_ENCODER = "BAAI/bge-small-en-v1.5"
PROXY_POSITIVE = "proxy_rule"
PROXY_NEGATIVE = "outcome_rule"

PROXY_DENSE_SPEC = CandidateSpec(
    PROXY_VS_OUTCOME, PROXY_DENSE_ENCODER, "linear_logistic", (PROXY_POSITIVE,),
    PROXY_POSITIVE, "recall", "priors",
)
PROXY_CPU_SPEC = CandidateSpec(
    PROXY_VS_OUTCOME, "hash", "linear_logistic", (PROXY_POSITIVE,),
    PROXY_POSITIVE, "recall", "priors",
)

PROXY_FALLBACK_HINT = (
    "shadow classifier aed_proxy_vs_outcome: dense encoder unavailable ({reason}); "
    "scored with the zero-dependency cpu_fallback artifact (cycle 1 hash projection), "
    "so rows are a CPU fallback and not the bge-small champion; "
    + SHADOW_INSTALL_HINT + " to score the champion; status-quo output is unchanged"
)

# Status-quo keyword rule frozen on train+val by the cycle 1 baseline: flag proxy_rule
# when (# positive cues present) - (# negative cues present) >= 1.
_PROXY_STATUS_QUO_POSITIVE = (
    re.compile(r"\bbytes?\b"),
    re.compile(r"\bcounts?\b|\bnumber of\b"),
    re.compile(r"\bsaved?\b|\bfewer\b|\bsmaller\b|\bshrink\b"),
    re.compile(r"\bruns?\b|\bcards? per\b|\bmerged\b|\bprs\b"),
)
_PROXY_STATUS_QUO_NEGATIVE = re.compile(r"\boutcomes?\b")


def proxy_status_quo(text: str) -> str:
    """status-quo keyword rule decision for one statement: proxy_rule or outcome_rule."""
    lowered = text.lower()
    score = sum(1 for cue in _PROXY_STATUS_QUO_POSITIVE if cue.search(lowered))
    if _PROXY_STATUS_QUO_NEGATIVE.search(lowered):
        score -= 1
    return PROXY_POSITIVE if score >= 1 else PROXY_NEGATIVE


def load_proxy_artifact(cpu_fallback: bool = False) -> LoadedCandidate:
    spec = PROXY_CPU_SPEC if cpu_fallback else PROXY_DENSE_SPEC
    base = bundled_version_dir(PROXY_VS_OUTCOME)
    if cpu_fallback:
        base = base / "cpu_fallback"
    head = _read_json(base / "head.json")
    if head.get("type") != spec.head_type:
        raise ValueError(f"unexpected head type {head.get('type')!r} for {PROXY_VS_OUTCOME}")
    if tuple(head.get("labels", ())) != spec.labels:
        raise ValueError(f"unexpected labels for {PROXY_VS_OUTCOME}")
    manifest = _read_json(base / "manifest.json")
    calibrator_path = base / "calibrator.json"
    calibrator = _read_json(calibrator_path) if calibrator_path.is_file() else None
    profiles = _read_json(base / "profiles.json")
    return LoadedCandidate(spec, head, calibrator, profiles, manifest)


def _proxy_rows(
    loaded: LoadedCandidate,
    items: list[ShadowItem],
    vectors: list[list[float]],
    per_item_ms: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item, vector in zip(items, vectors):
        scores = calibrate(loaded, raw_scores(loaded, vector))
        p = float(scores[PROXY_POSITIVE])
        decision = profile_decision(loaded, scores, loaded.spec.default_profile)
        if decision == "accept":
            label, confidence = PROXY_POSITIVE, p
        else:
            label, confidence = PROXY_NEGATIVE, 1.0 - p
        rows.append(
            {
                "input_hash": input_hash(item.text),
                "status_quo_decision": item.status_quo_decision,
                "classifier_pred": label,
                "confidence": round(float(confidence), 6),
                "latency_ms": round(per_item_ms, 3),
            }
        )
    return rows


def score_proxy_vs_outcome(
    items: list[ShadowItem],
    *,
    encoder: Any | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """score with the bge-small champion, falling back to the CPU artifact.

    Returns (rows, hint). hint is set only when the CPU fallback scored the rows.
    """
    if not items:
        return [], None
    texts = [item.text for item in items]
    started = time.perf_counter()
    encode = encoder or (lambda batch: encode_with_sentence_transformer(PROXY_DENSE_ENCODER, batch))
    hint: str | None = None
    try:
        dense = load_proxy_artifact(cpu_fallback=False)
        vectors = encode(texts)
        loaded = dense
    except ShadowUnavailable as exc:
        hint = PROXY_FALLBACK_HINT.format(reason=_reason(exc))
        loaded = load_proxy_artifact(cpu_fallback=True)
        vectors = hash_projection(texts, dims=loaded.dims)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return _proxy_rows(loaded, items, vectors, elapsed_ms / len(items)), hint


def run_proxy_vs_outcome_shadow(
    *,
    items: list[ShadowItem],
    log_path: Path,
    encoder: Any | None = None,
) -> str | None:
    """append aed_proxy_vs_outcome shadow rows; return a hint when scoring falls back or cannot run."""
    if not items:
        return no_items_hint(PROXY_VS_OUTCOME)
    try:
        rows, hint = score_proxy_vs_outcome(items, encoder=encoder)
        if rows:
            append_shadow_rows(log_path, rows)
        else:
            return no_items_hint(PROXY_VS_OUTCOME)
    except OSError as exc:
        return f"could not write shadow log {log_path.name}: {exc}; status-quo output is unchanged"
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return (
            f"shadow classifier {PROXY_VS_OUTCOME} could not score bundled artifacts: {exc}; "
            "status-quo output is unchanged"
        )
    return hint
