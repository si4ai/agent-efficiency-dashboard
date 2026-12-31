"""shadow-mode scoring for bundled starter classifiers.

stage 1 of the rollout (shadow -> active -> default) is opt-in. The status-quo
heuristics stay the decision maker. shadow mode only appends JSONL rows.

Rollout stages:
- shadow: log classifier predictions beside the status-quo decision; do not change output.
- active: classifier may advise, status quo still decides (not enabled here).
- default: classifier may become the decision maker (not enabled here).

Both bundled classifiers are recall-biased pre-filters: a missed candidate costs
an unreviewed item, while a false positive costs one extra review line. Prefer
false positives over false negatives while they stay in shadow.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

PRIORS_MODEL = "BAAI/bge-small-en-v1.5"
TURN_MODEL = "BAAI/bge-base-en-v1.5"
TURN_THRESHOLD = 0.25495

SHADOW_FIELDS = (
    "input_hash",
    "status_quo_decision",
    "classifier_pred",
    "confidence",
    "latency_ms",
)

SHADOW_INSTALL_HINT = (
    'install the optional shadow extra: uv tool install "agent-efficiency-dashboard[shadow]" '
    '(or pip install "agent-efficiency-dashboard[shadow]")'
)

MISSING_ENCODER_HINT = (
    "shadow classifier encoder is unavailable: " + SHADOW_INSTALL_HINT
    + " to score the pinned embedding model; status-quo output is unchanged"
)

FALLBACK_HINT = (
    "shadow classifier {classifier}: dense encoder unavailable ({reason}); "
    "scored with the stdlib hash_champ member only, so rows are a hash_champ fallback "
    "and not the full ensemble; " + SHADOW_INSTALL_HINT + " to score the ensemble; "
    "status-quo output is unchanged"
)

NO_ITEMS_HINT = (
    "shadow classifier {classifier} scored 0 items: no inputs to score, so no shadow rows "
    "were written; status-quo output is unchanged"
)


def no_items_hint(classifier: str) -> str:
    return NO_ITEMS_HINT.format(classifier=classifier)


def _reason(exc: "ShadowUnavailable") -> str:
    text = exc.hint
    if text == MISSING_ENCODER_HINT:
        return "sentence-transformers is not installed"
    suffix = "; status-quo output is unchanged"
    if text.endswith(suffix):
        text = text[: -len(suffix)]
    if SHADOW_INSTALL_HINT in text:
        text = text.replace(SHADOW_INSTALL_HINT + " to score the pinned embedding model", "")
        text = text.replace(SHADOW_INSTALL_HINT, "")
        text = text.strip(" ;:.")
    return text.strip() or "dense encoder unavailable"

encoder_fn = Any


class ShadowUnavailable(Exception):
    """optional encoder dependency is missing; callers should hint and continue."""

    def __init__(self, hint: str = MISSING_ENCODER_HINT) -> None:
        super().__init__(hint)
        self.hint = hint


def model_root() -> Path:
    return Path(str(resources.files("agent_efficiency_dashboard").joinpath("models")))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def bundled_version_dir(classifier: str, version: str = "v0001") -> Path:
    return model_root() / classifier / version


def load_linear_head(path: Path) -> dict[str, Any]:
    head = _read_json(path)
    if head.get("type") != "linear_logistic":
        raise ValueError(f"unsupported head type in {path.name}")
    return head


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def score_linear(head: dict[str, Any], vector: list[float]) -> dict[str, float]:
    dims = int(head["dims"])
    if len(vector) != dims:
        raise ValueError(f"expected feature dim {dims}, got {len(vector)}")
    out: dict[str, float] = {}
    for label in head["labels"]:
        weights = head["weights"][label]
        bias = float(head["biases"][label])
        z = bias + sum(float(w) * float(x) for w, x in zip(weights, vector))
        out[str(label)] = _sigmoid(z)
    return out


def hash_projection(texts: list[str], dims: int = 512) -> list[list[float]]:
    """match hybrid-classifier hash_projection: word tokens plus char 3-grams."""
    rows: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dims
        tokens = TOKEN_RE.findall(text.lower())
        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(f"c:{tok[i:i + 3]}")
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            idx = raw % dims
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            inv = 1.0 / norm
            vec = [v * inv for v in vec]
        rows.append(vec)
    return rows


def encode_with_sentence_transformer(model_name: str, texts: list[str]) -> list[list[float]]:
    """load a pinned sentence-transformer by model id. optional dependency."""
    if not texts:
        return []
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ShadowUnavailable() from exc
    try:
        # local_files_only: never download weights from shadow scoring; uncached weights fail open.
        model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        raw = model.encode(list(texts), normalize_embeddings=True)
    except Exception as exc:  # missing cached weights or runtime failure must not change status quo
        raise ShadowUnavailable(
            "shadow classifier could not load the pinned embedding model "
            f"{model_name}: {type(exc).__name__}; status-quo output is unchanged"
        ) from exc
    return [[float(x) for x in row] for row in raw]


def input_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ShadowItem:
    text: str
    status_quo_decision: str


def _argmax(scores: dict[str, float]) -> tuple[str, float]:
    label = max(scores, key=lambda name: (scores[name], name))
    return label, float(scores[label])


def score_priors_triage(
    items: list[ShadowItem],
    *,
    encoder: encoder_fn | None = None,
) -> list[dict[str, Any]]:
    if not items:
        return []
    head = load_linear_head(bundled_version_dir("aed_priors_triage") / "head.json")
    texts = [item.text for item in items]
    encode = encoder or (lambda batch: encode_with_sentence_transformer(PRIORS_MODEL, batch))
    started = time.perf_counter()
    vectors = encode(texts)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    per_item = elapsed_ms / len(items)
    rows: list[dict[str, Any]] = []
    for item, vector in zip(items, vectors):
        scores = score_linear(head, vector)
        label, confidence = _argmax(scores)
        rows.append(
            {
                "input_hash": input_hash(item.text),
                "status_quo_decision": item.status_quo_decision,
                "classifier_pred": label,
                "confidence": round(confidence, 6),
                "latency_ms": round(per_item, 3),
            }
        )
    return rows


def score_turn_steering(
    items: list[ShadowItem],
    *,
    encoder: encoder_fn | None = None,
) -> list[dict[str, Any]]:
    rows, _hint = score_turn_steering_with_fallback(items, encoder=encoder)
    return rows


def score_turn_steering_with_fallback(
    items: list[ShadowItem],
    *,
    encoder: encoder_fn | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """score the bge_base + hash_champ ensemble.

    When the dense encoder is unavailable, fall back to the stdlib hash_champ
    member alone (same locked threshold) and return a stderr hint saying so.
    """
    if not items:
        return [], None
    base = bundled_version_dir("aed_turn_steering")
    ensemble = _read_json(base / "ensemble.json")
    threshold = float(ensemble["threshold"]["locked"])
    weights = ensemble["ensemble"]["weights"]
    bge_head = load_linear_head(base / "members" / "bge_base" / "head.json")
    hash_head = load_linear_head(base / "members" / "hash_champ" / "head.json")
    texts = [item.text for item in items]
    encode = encoder or (lambda batch: encode_with_sentence_transformer(TURN_MODEL, batch))
    started = time.perf_counter()
    hint: str | None = None
    bge_vectors: list[list[float]] = []
    fallback = False
    try:
        bge_vectors = encode(texts)
    except ShadowUnavailable as exc:
        fallback = True
        hint = FALLBACK_HINT.format(classifier="aed_turn_steering", reason=_reason(exc))
    hash_vectors = hash_projection(texts, dims=int(hash_head["dims"]))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    per_item = elapsed_ms / len(items)
    rows: list[dict[str, Any]] = []
    w_bge = float(weights["bge_base"])
    w_hash = float(weights["hash_champ"])
    if fallback:
        bge_vectors = [[] for _ in items]
    for item, bge_vec, hash_vec in zip(items, bge_vectors, hash_vectors):
        hash_scores = score_linear(hash_head, hash_vec)
        if fallback:
            p_corr = hash_scores["correction"]
        else:
            bge_scores = score_linear(bge_head, bge_vec)
            p_corr = w_bge * bge_scores["correction"] + w_hash * hash_scores["correction"]
        if p_corr >= threshold:
            label = "correction"
            confidence = p_corr
        else:
            label = "new_ask"
            confidence = 1.0 - p_corr
        rows.append(
            {
                "input_hash": input_hash(item.text),
                "status_quo_decision": item.status_quo_decision,
                "classifier_pred": label,
                "confidence": round(float(confidence), 6),
                "latency_ms": round(per_item, 3),
            }
        )
    return rows, hint


def append_shadow_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")


def default_shadow_path(data_dir: Path, classifier: str) -> Path:
    return data_dir / "shadow" / f"{classifier}.jsonl"


def priors_model_text(statement: dict[str, Any]) -> str:
    text = str(statement.get("text", "")).strip()
    return re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", text)


def status_quo_for_statement(statement: dict[str, Any], findings: list[dict[str, Any]]) -> str:
    path = str(statement.get("path", ""))
    line = statement.get("line")
    checks: list[str] = []
    for finding in findings:
        if str(finding.get("path", "")) != path:
            continue
        start = finding.get("line_start")
        end = finding.get("line_end", start)
        if line is None or start is None:
            continue
        if isinstance(start, int) and isinstance(line, int) and start <= line <= (end if isinstance(end, int) else start):
            checks.append(str(finding.get("check", "flagged")))
    if not checks:
        return "keep"
    return ",".join(sorted(set(checks)))


def priors_shadow_items(
    statements: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> list[ShadowItem]:
    items: list[ShadowItem] = []
    seen: set[tuple[Any, Any, str]] = set()
    for statement in statements:
        text = priors_model_text(statement)
        if not text:
            continue
        key = (statement.get("path"), statement.get("line"), text)
        if key in seen:
            continue
        seen.add(key)
        items.append(ShadowItem(text=text, status_quo_decision=status_quo_for_statement(statement, findings)))
    return items


def _record_text(rec: dict[str, Any]) -> str:
    inner = rec.get("message") if isinstance(rec.get("message"), dict) else None
    if inner is not None and "content" in inner:
        return _content_text(inner.get("content"))
    if "content" in rec:
        return _content_text(rec.get("content"))
    if "text" in rec:
        return _content_text(rec.get("text"))
    # compact exports that keep the turn text under a short key.
    for key in ("txt", "msg"):
        if isinstance(rec.get(key), str):
            return rec[key]
    return ""


def _content_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict) and item.get("type") not in (None, "text"):
                continue
            parts.append(_content_text(item.get("text") if isinstance(item, dict) and "text" in item else item))
        return "\n".join(part for part in parts if part)
    if isinstance(value, dict):
        if "text" in value:
            return _content_text(value.get("text"))
        if "content" in value:
            return _content_text(value.get("content"))
        return ""
    return str(value)


def _is_user_record(rec: dict[str, Any]) -> bool:
    inner = rec.get("message") if isinstance(rec.get("message"), dict) else {}
    role = str(rec.get("role") or inner.get("role") or "").lower()
    kind = str(rec.get("type") or rec.get("t") or "").lower()
    return role in ("user", "human") or kind in ("user", "human")


def turn_model_text(user_text: str) -> str:
    text = user_text.strip()
    if text.startswith("USER:"):
        return text
    return f"USER: {text}"


def collect_user_turns(records: list[dict[str, Any]]) -> list[str]:
    turns: list[str] = []
    for rec in records:
        if not isinstance(rec, dict) or not _is_user_record(rec):
            continue
        text = _record_text(rec).strip()
        if text:
            turns.append(turn_model_text(text))
    return turns


def collect_session_turns(
    config: Any,
    *,
    paths: list[str] | None = None,
    project: str | None = None,
) -> list[ShadowItem]:
    """collect user turns from the same transcript sources as aed sessions."""
    from agent_efficiency_dashboard.analysis.session_diagnostics import _expand
    from agent_efficiency_dashboard.collectors.transcripts import _load_transcript_file

    sources: list[tuple[str, str, dict[str, str]]] = []
    if paths:
        for path_text in paths:
            sources.append((path_text, project or "all", {}))
    else:
        for col in config.collectors:
            if col.type == "transcripts" and col.path:
                sources.append((col.path, col.project, dict(col.project_map)))
    items: list[ShadowItem] = []
    for raw_path, default_project, project_map in sources:
        for path in _expand(raw_path):
            try:
                sessions = _load_transcript_file(path)
            except (OSError, ValueError):
                continue
            proj = project_map.get(path.stem, default_project)
            if project and proj != project:
                continue
            for _sid, recs, _run_at, _excerpt in sessions:
                for text in collect_user_turns(recs):
                    # sessions has no turn-steering heuristic; status quo leaves the turn unclassified.
                    items.append(ShadowItem(text=text, status_quo_decision="unclassified"))
    return items


def run_shadow(
    *,
    classifier: str,
    items: list[ShadowItem],
    log_path: Path,
    encoder: encoder_fn | None = None,
) -> str | None:
    """score items and append shadow rows. Return a hint when scoring cannot run."""
    hint: str | None = None
    if classifier not in ("aed_priors_triage", "aed_turn_steering"):
        return f"unknown shadow classifier: {classifier}; status-quo output is unchanged"
    if not items:
        return no_items_hint(classifier)
    try:
        if classifier == "aed_priors_triage":
            rows = score_priors_triage(items, encoder=encoder)
        else:
            rows, hint = score_turn_steering_with_fallback(items, encoder=encoder)
        if rows:
            append_shadow_rows(log_path, rows)
        else:
            return no_items_hint(classifier)
    except ShadowUnavailable as exc:
        return exc.hint
    except OSError as exc:
        return f"could not write shadow log {log_path.name}: {exc}; status-quo output is unchanged"
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        return f"shadow classifier {classifier} could not score bundled artifacts: {exc}; status-quo output is unchanged"
    return hint
