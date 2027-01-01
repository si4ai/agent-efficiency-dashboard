"""shared optional 3-way ClassifierAdapter (accept / reject / grey) and candidate logger."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable
from urllib.parse import urlparse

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "domain": self.domain,
            "text": self.text,
            "features": dict(self.features),
            "status_quo_label": self.status_quo_label,
        }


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

    @property
    def decision(self) -> str:
        """alias for verdict matching the {decision, label, confidence} wire contract."""
        return self.verdict

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "verdict": self.verdict,
            "decision": self.verdict,
            "label": self.label,
            "confidence": float(self.confidence),
            "source": self.source,
        }
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


def parse_classification_payload(
    payload: dict[str, Any],
    *,
    source: str = "external",
    default_label: str = "unclassified",
) -> ClassificationResult:
    """parse a {decision|verdict, label, confidence} dict into ClassificationResult."""
    raw_verdict = payload.get("decision")
    if raw_verdict is None:
        raw_verdict = payload.get("verdict")
    verdict = str(raw_verdict or "").strip().lower()
    if verdict not in VERDICTS:
        raise ValueError(f"classifier decision/verdict must be one of {VERDICTS}, got {raw_verdict!r}")
    label = str(payload.get("label") or default_label).strip() or default_label
    conf_raw = payload.get("confidence", 0.0)
    confidence = float(conf_raw)
    meta = payload.get("metadata")
    metadata = dict(meta) if isinstance(meta, dict) else {}
    return ClassificationResult(
        verdict=verdict,
        label=label,
        confidence=confidence,
        source=str(payload.get("source") or source),
        metadata=metadata,
    )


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


class CommandClassifierAdapter(BaseClassifierAdapter):
    """pluggable local CLI 3-way classifier adapter.

    sends JSON on stdin and expects JSON on stdout:
    - single item: {"item_id", "domain", "text", "features", "status_quo_label"}
      -> {"decision"|"verdict": "accept"|"reject"|"grey", "label": "...", "confidence": 0.0..1.0}
    - batch: {"items": [...]} -> {"results": [...]} or a JSON list of result objects.
    """

    name = "command"

    def __init__(
        self,
        command: Sequence[str],
        *,
        timeout_s: float = 30.0,
        env: dict[str, str] | None = None,
    ) -> None:
        cmd = tuple(str(part) for part in command if str(part).strip())
        if not cmd:
            raise ValueError("CommandClassifierAdapter requires a non-empty command")
        self.command = cmd
        self.timeout_s = max(1.0, float(timeout_s))
        self.env = dict(env) if env else None

    def _invoke(self, payload: Any) -> Any:
        run_env = os.environ.copy()
        if self.env:
            run_env.update(self.env)
        proc = subprocess.run(
            list(self.command),
            input=json.dumps(payload, ensure_ascii=True),
            capture_output=True,
            text=True,
            check=False,
            timeout=self.timeout_s,
            env=run_env,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"classifier command exited {proc.returncode}: {proc.stderr.strip()[:200]}"
            )
        return json.loads(proc.stdout.strip() or "{}")

    def classify(self, item: ClassificationItem) -> ClassificationResult:
        raw = self._invoke(item.to_dict())
        if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict):
            raw = raw[0]
        if isinstance(raw, dict) and "results" in raw and isinstance(raw["results"], list) and len(raw["results"]) == 1:
            raw = raw["results"][0]
        if not isinstance(raw, dict):
            raise ValueError("classifier command must return a JSON object")
        return parse_classification_payload(
            raw,
            source=self.name,
            default_label=item.status_quo_label or "unclassified",
        )

    def classify_batch(
        self, items: Sequence[ClassificationItem]
    ) -> list[ClassificationResult]:
        if not items:
            return []
        if len(items) == 1:
            return [self.classify(items[0])]
        raw = self._invoke({"items": [it.to_dict() for it in items]})
        rows: Any
        if isinstance(raw, dict) and isinstance(raw.get("results"), list):
            rows = raw["results"]
        elif isinstance(raw, list):
            rows = raw
        else:
            # fallback to single-item invocation if the command only supports one item.
            return [self.classify(it) for it in items]
        if len(rows) != len(items):
            raise ValueError(
                f"classifier command returned {len(rows)} results for {len(items)} items"
            )
        out: list[ClassificationResult] = []
        for item, row in zip(items, rows):
            if not isinstance(row, dict):
                raise ValueError("classifier batch entry must be a JSON object")
            out.append(
                parse_classification_payload(
                    row,
                    source=self.name,
                    default_label=item.status_quo_label or "unclassified",
                )
            )
        return out


HttpTransport = Callable[[str, dict[str, Any], dict[str, str], float], Any]


def _default_http_transport(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
) -> Any:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid classifier URL: {url!r}")
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(parsed.netloc, timeout=timeout_s)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    req_headers = {"content-type": "application/json", "accept": "application/json"}
    req_headers.update(headers)
    try:
        conn.request(
            "POST",
            path,
            body=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
            headers=req_headers,
        )
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        if resp.status >= 400:
            raise RuntimeError(f"classifier HTTP {resp.status}: {body[:200]}")
        return json.loads(body or "{}")
    finally:
        conn.close()


class HttpClassifierAdapter(BaseClassifierAdapter):
    """pluggable HTTP / registry 3-way classifier adapter with injectable transport."""

    name = "http"

    def __init__(
        self,
        url: str,
        *,
        timeout_s: float = 15.0,
        token_env: str = "",
        headers: dict[str, str] | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        clean_url = url.strip()
        if not clean_url:
            raise ValueError("HttpClassifierAdapter requires a non-empty url")
        self.url = clean_url
        self.timeout_s = max(1.0, float(timeout_s))
        self.token_env = token_env.strip()
        self.headers = dict(headers) if headers else {}
        self._transport: HttpTransport = transport or _default_http_transport

    def _build_headers(self) -> dict[str, str]:
        hdrs = dict(self.headers)
        if self.token_env:
            token = os.environ.get(self.token_env, "").strip()
            if token and "authorization" not in {k.lower() for k in hdrs}:
                hdrs["authorization"] = f"bearer {token}"
        return hdrs

    def classify(self, item: ClassificationItem) -> ClassificationResult:
        raw = self._transport(self.url, item.to_dict(), self._build_headers(), self.timeout_s)
        if not isinstance(raw, dict):
            raise ValueError("classifier HTTP response must be a JSON object")
        return parse_classification_payload(
            raw,
            source=self.name,
            default_label=item.status_quo_label or "unclassified",
        )

    def classify_batch(
        self, items: Sequence[ClassificationItem]
    ) -> list[ClassificationResult]:
        if not items:
            return []
        if len(items) == 1:
            return [self.classify(items[0])]
        raw = self._transport(
            self.url,
            {"items": [it.to_dict() for it in items]},
            self._build_headers(),
            self.timeout_s,
        )
        rows: Any
        if isinstance(raw, dict) and isinstance(raw.get("results"), list):
            rows = raw["results"]
        elif isinstance(raw, list):
            rows = raw
        else:
            return [self.classify(it) for it in items]
        if len(rows) != len(items):
            raise ValueError(
                f"classifier HTTP returned {len(rows)} results for {len(items)} items"
            )
        return [
            parse_classification_payload(
                row,
                source=self.name,
                default_label=item.status_quo_label or "unclassified",
            )
            for item, row in zip(items, rows)
        ]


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
            "decision": result.verdict,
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
    log_only_grey: bool = False,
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
            if any(not isinstance(res, ClassificationResult) for res in results):
                raise RuntimeError("classifier returned an invalid classification result")
        except Exception:
            results = fb.classify_batch(items)

    if candidate_log_path is not None:
        try:
            logger = CandidateLogger(candidate_log_path)
            for item, res in zip(items, results):
                if log_only_grey and res.verdict != "grey":
                    continue
                logger.log(item, res)
        except OSError:
            pass
    return results


def build_classifier_from_spec(spec: dict[str, Any] | None) -> ClassifierAdapter | None:
    """instantiate a ClassifierAdapter from a config table dict, or None if unconfigured."""
    if not spec:
        return None
    kind = str(spec.get("type") or spec.get("adapter") or "deterministic").strip().lower()
    if kind in ("", "none", "off", "deterministic", "deterministic_fallback"):
        return None
    if kind == "command":
        cmd = spec.get("command") or ()
        return CommandClassifierAdapter(
            cmd,
            timeout_s=float(spec.get("timeout_s", 30.0)),
            env=spec.get("env"),
        )
    if kind == "http":
        return HttpClassifierAdapter(
            str(spec.get("url") or ""),
            timeout_s=float(spec.get("timeout_s", 15.0)),
            token_env=str(spec.get("token_env") or ""),
            headers=spec.get("headers"),
        )
    if kind == "plugin":
        plugin_name = str(spec.get("plugin") or spec.get("name") or "").strip()
        registry = build_classifier_registry()
        return registry.create(plugin_name)
    registry = build_classifier_registry()
    if kind in registry:
        return registry.create(kind)
    raise ValueError(f"unsupported classifier adapter type: {kind!r}")


def build_classifier_registry() -> AdapterRegistry[ClassifierAdapter]:
    return AdapterRegistry(
        kind="classifier",
        entry_point_group=CLASSIFIER_ENTRY_POINT_GROUP,
        builtins={
            "deterministic_fallback": DeterministicFallbackClassifier,
            "command": CommandClassifierAdapter,
            "http": HttpClassifierAdapter,
        },
    )
