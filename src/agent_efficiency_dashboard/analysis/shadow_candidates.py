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



# Promoted dense shadow champions with a zero-dependency CPU fallback.
#
# - aed_rework_attribution: cycle 3 dense champion (all-mpnet-base-v2 + linear head +
#   Platt) in v0001/dense_cycle3.json. Fallback: the bundled cycle 1 CPU
#   hash-projection head in v0001/ (unchanged).
# - aed_priors_dup_conflict: cycle 5 blend, 0.8 * (bge-base-en-v1.5 pairwise
#   logistic head + lexical features, Platt) + 0.2 * cycle 3 CPU, in
#   v0001/dense_cycle5.json. Fallback: the bundled cycle 3 CPU hash-projection
#   head in v0001/ (unchanged).
#
# Both stay shadow-only (allow_judge=False). Rows add cycle_id and model_backend
# ("dense" or "cpu_fallback") so a reader can tell which artifact scored them.
# The dense path needs optional sentence-transformers and locally cached weights;
# when either is missing, or a pair text does not parse, the CPU artifact scores
# the rows and a stderr hint says so. Status-quo output never changes.
#
# Precision-vs-recall: both are recall-biased pre-filters, so the recall profile
# decides the label and its gray band falls back to accept (prefer false
# positives over false negatives while in shadow).

REWORK = "aed_rework_attribution"
DUP_CONFLICT = "aed_priors_dup_conflict"
REWORK_DENSE_ENCODER = "sentence-transformers/all-mpnet-base-v2"
DUP_DENSE_ENCODER = "BAAI/bge-base-en-v1.5"
DENSE_ARTIFACT_FILES = {REWORK: "dense_cycle3.json", DUP_CONFLICT: "dense_cycle5.json"}
DENSE_CYCLE_IDS = {REWORK: "cycle_3", DUP_CONFLICT: "cycle_5"}
CPU_CYCLE_IDS = {REWORK: "cycle_1_cpu", DUP_CONFLICT: "cycle_3_cpu"}
DENSE_BACKEND = "dense"
CPU_BACKEND = "cpu_fallback"

REWORK_DENSE_SPEC = CandidateSpec(
    REWORK, REWORK_DENSE_ENCODER, "linear_logistic", ("preventable_rework",),
    "preventable_rework", "recall", "sessions",
)
DUP_DENSE_SPEC = CandidateSpec(
    DUP_CONFLICT, DUP_DENSE_ENCODER, "linear_logistic", ("independent", "duplicate_or_conflict"),
    "duplicate_or_conflict", "recall", "priors",
)

DENSE_FALLBACK_HINT = (
    "shadow classifier {classifier}: dense encoder unavailable ({reason}); "
    "scored with the zero-dependency {cpu_cycle} hash-projection artifact, "
    "so rows are a CPU fallback (model_backend=cpu_fallback) and not the {dense_cycle} "
    "dense champion; " + SHADOW_INSTALL_HINT + " to score the champion; "
    "status-quo output is unchanged"
)


def load_dense_artifact(name: str) -> dict[str, Any]:
    art = _read_json(bundled_version_dir(name) / DENSE_ARTIFACT_FILES[name])
    if art.get("classifier") != name:
        raise ValueError(f"unexpected dense artifact for {name}")
    if art.get("allow_judge") is not False:
        raise ValueError(f"dense artifact for {name} must keep allow_judge=False")
    return art


def _dense_loaded(name: str, art: dict[str, Any]) -> LoadedCandidate:
    spec = REWORK_DENSE_SPEC if name == REWORK else DUP_DENSE_SPEC
    return LoadedCandidate(spec, {}, None, art["profiles"], art)


def _platt(p: float, slope: float, intercept: float) -> float:
    return _sigmoid(slope * _logit(p) + intercept)


def _dense_row(
    loaded: LoadedCandidate,
    item: ShadowItem,
    positive_p: float,
    per_item_ms: float,
    cycle_id: str,
    backend: str,
) -> dict[str, Any]:
    positive = loaded.spec.positive_label or ""
    scores = {positive: positive_p}
    decision = profile_decision(loaded, scores, loaded.spec.default_profile)
    if decision == "accept":
        label, confidence = positive, positive_p
    else:
        label = next((lab for lab in loaded.spec.labels if lab != positive), f"not_{positive}")
        confidence = 1.0 - positive_p
    return {
        "input_hash": input_hash(item.text),
        "status_quo_decision": item.status_quo_decision,
        "classifier_pred": label,
        "confidence": round(float(confidence), 6),
        "latency_ms": round(per_item_ms, 3),
        "cycle_id": cycle_id,
        "model_backend": backend,
    }


def rework_dense_probability(art: dict[str, Any], vector: list[float]) -> float:
    weights = [float(w) for w in art["weights"][0]]
    if len(vector) != len(weights):
        raise ValueError(f"expected feature dim {len(weights)}, got {len(vector)}")
    raw = _sigmoid(float(art["biases"][0]) + sum(w * float(x) for w, x in zip(weights, vector)))
    cal = art["calibration"]
    return _platt(raw, float(cal["slope"]), float(cal["intercept"]))


# cycle 5 pairwise lexical / structural features (pure stdlib port of the training code)
_PAIR_RE = re.compile(r"RULE_A \(([^)]*)\): (.*)\nRULE_B \(([^)]*)\): (.*)\Z", re.S)
_PAIR_TOK = re.compile(r"[a-z0-9_]+")
_PAIR_NEG_WORDS = {"not", "never", "no", "none", "cannot", "cant", "don't", "dont", "without", "neither", "nor", "n't"}
_PAIR_CONTRA = {"instead", "rather", "unlike", "versus", "vs", "however", "but", "except", "unless", "only"}
_PAIR_STOP = set("a an the and or of to in on for with is are be by at as it its this that from into than then so if".split())
_PAIR_NUM = re.compile(r"\d+(?:\.\d+)?")
_PAIR_IDENT = re.compile(r"`([^`]+)`|\b([A-Za-z_][A-Za-z0-9]*_[A-Za-z0-9_]+)\b|\b([a-z]+[A-Z][A-Za-z0-9]*)\b")
_PAIR_META = re.compile(
    r"^\s*\"?\s*(name|description|avatar|avatarcolor|avatarshape|serverid|short-description|title)\"?\s*:",
    re.I | re.M,
)
_PAIR_FEATS = re.compile(r"^FEATS: (.*)$", re.M)


def split_pair_text(text: str) -> tuple[str, str, str, str]:
    """return (kind_a, rule_a, kind_b, rule_b) from a dup/conflict pair text."""
    match = _PAIR_RE.search(text)
    if not match:
        raise ValueError("dup/conflict pair text does not match the RULE_A/RULE_B layout")
    return match.group(1), match.group(2), match.group(3), match.group(4)


def _pair_chargrams(s: str, n: int) -> set[str]:
    s = re.sub(r"\s+", " ", s.lower()).strip()
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def _pair_jac(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _pair_idents(s: str) -> set[str]:
    out: set[str] = set()
    for match in _PAIR_IDENT.finditer(s):
        for group in match.groups():
            if group:
                out.add(group.lower())
    return out


def _pair_neg_count(tokens: list[str]) -> int:
    return sum(1 for t in tokens if t in _PAIR_NEG_WORDS or t.endswith("n't"))


def pair_lexical_features(text: str) -> dict[str, float]:
    kind_a, a, kind_b, b = split_pair_text(text)
    ta, tb = _PAIR_TOK.findall(a.lower()), _PAIR_TOK.findall(b.lower())
    sa, sb = set(ta), set(tb)
    f: dict[str, float] = {}
    f["jac_tok"] = _pair_jac(sa, sb)
    f["jac_content"] = _pair_jac(sa - _PAIR_STOP, sb - _PAIR_STOP)
    f["jac_c3"] = _pair_jac(_pair_chargrams(a, 3), _pair_chargrams(b, 3))
    f["jac_c4"] = _pair_jac(_pair_chargrams(a, 4), _pair_chargrams(b, 4))
    la, lb = max(1, len(ta)), max(1, len(tb))
    f["len_ratio"] = min(la, lb) / max(la, lb)
    f["len_logdiff"] = abs(math.log(la) - math.log(lb))
    f["len_min"] = math.log1p(min(la, lb))
    na, nb = _pair_neg_count(ta), _pair_neg_count(tb)
    f["neg_a"] = float(na > 0)
    f["neg_b"] = float(nb > 0)
    f["neg_mismatch"] = float((na > 0) != (nb > 0))
    f["neg_both"] = float(na > 0 and nb > 0)
    f["contra_diff"] = float(abs(len(set(ta) & _PAIR_CONTRA) - len(set(tb) & _PAIR_CONTRA)))
    nums_a, nums_b = set(_PAIR_NUM.findall(a)), set(_PAIR_NUM.findall(b))
    f["num_shared"] = float(len(nums_a & nums_b))
    f["num_disjoint"] = float(bool(nums_a) and bool(nums_b) and not (nums_a & nums_b))
    f["num_one_sided"] = float(bool(nums_a) != bool(nums_b))
    ia, ib = _pair_idents(a), _pair_idents(b)
    f["id_shared"] = float(len(ia & ib))
    f["id_disjoint"] = float(bool(ia) and bool(ib) and not (ia & ib))
    f["id_jac"] = _pair_jac(ia, ib)
    f["same_kind"] = float(kind_a == kind_b)
    meta_a, meta_b = bool(_PAIR_META.search(a)), bool(_PAIR_META.search(b))
    f["meta_a"] = float(meta_a)
    f["meta_b"] = float(meta_b)
    f["meta_either"] = float(meta_a or meta_b)
    f["short_either"] = float(min(la, lb) <= 4)
    feats = _PAIR_FEATS.search(text)
    for tag in feats.group(1).split() if feats else []:
        f["tag_" + tag] = 1.0
    return f


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    mu = _mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))


def dense_pair_stats(ea: list[float], eb: list[float]) -> list[float]:
    """18 permutation-invariant pair statistics, in the cycle 5 training order."""
    if len(ea) != len(eb) or not ea:
        raise ValueError("pair embeddings must share a nonzero dimension")
    diff = [abs(float(x) - float(y)) for x, y in zip(ea, eb)]
    prod = [float(x) * float(y) for x, y in zip(ea, eb)]
    cos = sum(prod)
    l2 = math.sqrt(sum(d * d for d in diff))
    return [
        cos, l2,
        _mean(diff), max(diff), min(diff), _std(diff),
        _mean(prod), max(prod), min(prod), _std(prod),
        *sorted(diff)[-8:],
    ]


def dup_dense_probability(
    art: dict[str, Any],
    text: str,
    ea: list[float],
    eb: list[float],
    cpu_positive_p: float,
) -> float:
    lex = pair_lexical_features(text)
    vocab = list(art["lexical_vocab"])
    features = dense_pair_stats(ea, eb) + [float(lex.get(key, 0.0)) for key in vocab]
    mu = [float(v) for v in art["standardize"]["mu"]]
    sd = [float(v) for v in art["standardize"]["sd"]]
    weights = [float(v) for v in art["model"]["w"]]
    if not (len(features) == len(mu) == len(sd) == len(weights)):
        raise ValueError("cycle 5 feature dimension mismatch")
    z = float(art["model"]["b"]) + sum(
        w * ((x - m) / s) for w, x, m, s in zip(weights, features, mu, sd)
    )
    p = _sigmoid(z)
    if art["spec"].get("cal") == "platt":
        slope, intercept = art["spec"]["platt"]
        p = _platt(p, float(slope), float(intercept))
    if art.get("kind") == "blend":
        alpha = float(art["alpha_model"])
        p = alpha * p + (1.0 - alpha) * cpu_positive_p
    return p


def _cpu_fallback_rows(name: str, items: list[ShadowItem]) -> list[dict[str, Any]]:
    rows = score_candidate(name, items)
    for row in rows:
        row["cycle_id"] = CPU_CYCLE_IDS[name]
        row["model_backend"] = CPU_BACKEND
    return rows


def _fallback_hint(name: str, reason: str) -> str:
    return DENSE_FALLBACK_HINT.format(
        classifier=name,
        reason=reason,
        cpu_cycle=CPU_CYCLE_IDS[name].replace("_", " "),
        dense_cycle=DENSE_CYCLE_IDS[name].replace("_", " "),
    )


def _encode_dense(encoder: Any | None, model_name: str, texts: list[str]) -> list[list[float]]:
    encode = encoder or (lambda batch: encode_with_sentence_transformer(model_name, batch))
    vectors = encode(texts)
    if len(vectors) != len(texts):
        raise ValueError("encoder returned the wrong number of vectors")
    return [[float(x) for x in vec] for vec in vectors]


def score_promoted_shadow(
    name: str,
    items: list[ShadowItem],
    *,
    encoder: Any | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """score rework_attribution or priors_dup_conflict with the dense champion.

    Falls back to the bundled CPU artifact when the dense encoder is unavailable
    or a pair cannot be scored densely. Returns (rows, hint); hint is set only
    when the CPU fallback scored the rows.
    """
    if name not in DENSE_ARTIFACT_FILES:
        raise ValueError(f"{name} has no promoted dense shadow artifact")
    if not items:
        return [], None
    started = time.perf_counter()
    try:
        if name == REWORK:
            art = load_dense_artifact(REWORK)
            loaded = _dense_loaded(REWORK, art)
            vectors = _encode_dense(encoder, REWORK_DENSE_ENCODER, [item.text for item in items])
            probs = [rework_dense_probability(art, vector) for vector in vectors]
        else:
            art = load_dense_artifact(DUP_CONFLICT)
            loaded = _dense_loaded(DUP_CONFLICT, art)
            sides = [split_pair_text(item.text) for item in items]
            encoded = _encode_dense(
                encoder,
                DUP_DENSE_ENCODER,
                [side[1] for side in sides] + [side[3] for side in sides],
            )
            n = len(items)
            cpu = load_candidate(DUP_CONFLICT)
            cpu_vectors = hash_projection([item.text for item in items], dims=cpu.dims)
            cpu_probs = [
                float(calibrate(cpu, raw_scores(cpu, vec))["duplicate_or_conflict"]) for vec in cpu_vectors
            ]
            probs = [
                dup_dense_probability(art, item.text, encoded[i], encoded[n + i], cpu_probs[i])
                for i, item in enumerate(items)
            ]
    except ShadowUnavailable as exc:
        return _cpu_fallback_rows(name, items), _fallback_hint(name, _reason(exc))
    except (ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError, OSError) as exc:
        return _cpu_fallback_rows(name, items), _fallback_hint(name, f"{type(exc).__name__}: {exc}")
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    per_item = elapsed_ms / len(items)
    rows = [
        _dense_row(loaded, item, p, per_item, DENSE_CYCLE_IDS[name], DENSE_BACKEND)
        for item, p in zip(items, probs)
    ]
    return rows, None


def run_promoted_shadow(
    *,
    classifier: str,
    items: list[ShadowItem],
    log_path: Path,
    encoder: Any | None = None,
) -> str | None:
    """append dense-champion or CPU-fallback shadow rows; return a hint on fallback or failure."""
    if not items:
        return no_items_hint(classifier)
    try:
        rows, hint = score_promoted_shadow(classifier, items, encoder=encoder)
        if rows:
            append_shadow_rows(log_path, rows)
        else:
            return no_items_hint(classifier)
    except OSError as exc:
        return f"could not write shadow log {log_path.name}: {exc}; status-quo output is unchanged"
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return (
            f"shadow classifier {classifier} could not score bundled artifacts: {exc}; "
            "status-quo output is unchanged"
        )
    return hint
