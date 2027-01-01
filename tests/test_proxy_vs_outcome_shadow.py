"""tests for the shadow-only aed_proxy_vs_outcome classifier (GPU champion + CPU fallback)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from agent_efficiency_dashboard.analysis import shadow_candidate_inputs as inputs
from agent_efficiency_dashboard.analysis import shadow_candidates as candidates
from agent_efficiency_dashboard.analysis import shadow_classifiers as shadow
from agent_efficiency_dashboard.analysis.shadow_classifiers import ShadowItem, ShadowUnavailable
from agent_efficiency_dashboard.cli.main import main

PKG = Path(__file__).resolve().parents[1] / "src" / "agent_efficiency_dashboard"
BASE = PKG / "models" / "aed_proxy_vs_outcome" / "v0001"
FIELDS = {"input_hash", "status_quo_decision", "classifier_pred", "confidence", "latency_ms"}

# locked 19-row test split rows with hc 0.2.1 predict decisions and positive scores
# (recall profile). CPU rows come from the cycle 1 artifact, GPU rows from the cycle 2 champion.
CPU_REFERENCE = [
    ("rco exists to save tokens before a merge.", "outcome_rule", 0.111),
    ("If rco works, merging costs no tokens.", "proxy_rule", 0.5671),
]
STATEMENTS = [
    "score views: a score nobody acts on gets dropped.",
    "prefer verified outcomes over proxy metrics.",
    "run pytest before every push.",
]


def _stub_encoder(dim: int = 384):
    def encode(texts):
        rows = []
        for text in texts:
            seed = sum(ord(ch) for ch in text) or 1
            vec = [((seed + i) % 17) / 17.0 for i in range(dim)]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            rows.append([v / norm for v in vec])
        return rows

    return encode


def _boom(texts):
    raise ShadowUnavailable()


def _items(texts=STATEMENTS):
    return [ShadowItem(text=t, status_quo_decision=candidates.proxy_status_quo(t)) for t in texts]


def _manifest_ok(directory: Path) -> bool:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != manifest["manifest_sha256"]:
        return False
    return all(
        hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
        for name, digest in manifest["files"].items()
    )


def test_both_bundled_artifacts_load_with_valid_checksums() -> None:
    dense = candidates.load_proxy_artifact()
    cpu = candidates.load_proxy_artifact(cpu_fallback=True)
    assert dense.dims == 384
    assert cpu.dims == 128
    assert dense.manifest["encoder"]["type"] == "sentence_transformer"
    assert cpu.manifest["encoder"]["type"] == "hash_projection"
    assert dense.calibrator is not None and dense.calibrator["method"] == "platt"
    assert dense.spec.default_profile == cpu.spec.default_profile == "recall"
    assert _manifest_ok(BASE)
    assert _manifest_ok(BASE / "cpu_fallback")
    for path in list(BASE.iterdir()) + list((BASE / "cpu_fallback").iterdir()):
        if not path.is_file():
            continue
        raw = path.read_bytes()
        assert all(byte < 128 for byte in raw), path.name
        text = raw.decode("ascii").lower()
        assert "omen" not in text, path.name
        assert "/home/" not in text and "/workspace/" not in text, path.name


def test_dense_champion_scores_in_shadow_with_encoder() -> None:
    rows, hint = candidates.score_proxy_vs_outcome(_items(), encoder=_stub_encoder())
    assert hint is None
    assert len(rows) == len(STATEMENTS)
    for row, text in zip(rows, STATEMENTS):
        assert set(row) == FIELDS
        assert row["input_hash"] == hashlib.sha256(text.encode()).hexdigest()
        assert row["classifier_pred"] in {"proxy_rule", "outcome_rule"}
        assert 0.0 <= row["confidence"] <= 1.0
    again, _ = candidates.score_proxy_vs_outcome(_items(), encoder=_stub_encoder())
    assert [r["classifier_pred"] for r in again] == [r["classifier_pred"] for r in rows]
    assert [r["confidence"] for r in again] == [r["confidence"] for r in rows]


def test_falls_back_to_cpu_artifact_when_encoder_unavailable() -> None:
    items = _items()
    rows, hint = candidates.score_proxy_vs_outcome(items, encoder=_boom)
    assert hint is not None
    assert "cpu_fallback" in hint
    assert "status-quo output is unchanged" in hint
    cpu = candidates.load_proxy_artifact(cpu_fallback=True)
    vectors = candidates.hash_projection([i.text for i in items], dims=cpu.dims)
    expected = candidates._proxy_rows(cpu, items, vectors, 0.0)
    assert [r["classifier_pred"] for r in rows] == [r["classifier_pred"] for r in expected]
    assert [r["confidence"] for r in rows] == [r["confidence"] for r in expected]
    dense_rows, _ = candidates.score_proxy_vs_outcome(items, encoder=_stub_encoder())
    assert [r["confidence"] for r in dense_rows] != [r["confidence"] for r in rows]


def test_missing_sentence_transformers_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(model_name, texts):
        raise ShadowUnavailable()

    monkeypatch.setattr(candidates, "encode_with_sentence_transformer", unavailable)
    rows, hint = candidates.score_proxy_vs_outcome(_items())
    assert len(rows) == len(STATEMENTS)
    assert hint is not None and "cpu_fallback" in hint


def test_cpu_fallback_matches_hc_reference_decisions() -> None:
    texts = [text for text, _pred, _score in CPU_REFERENCE]
    rows, _ = candidates.score_proxy_vs_outcome(_items(texts), encoder=_boom)
    for row, (_text, pred, score) in zip(rows, CPU_REFERENCE):
        assert row["classifier_pred"] == pred
        confidence = score if pred == "proxy_rule" else 1.0 - score
        assert abs(row["confidence"] - confidence) < 2e-4


def test_status_quo_is_frozen_keyword_rule() -> None:
    assert candidates.proxy_status_quo("output size in bytes per command") == "proxy_rule"
    assert candidates.proxy_status_quo("count bytes against outcomes") == "proxy_rule"
    assert candidates.proxy_status_quo("bytes and outcomes and counts") == "proxy_rule"
    assert candidates.proxy_status_quo("prefer verified outcomes") == "outcome_rule"
    assert candidates.proxy_status_quo("keep reports short") == "outcome_rule"
    items = inputs.proxy_vs_outcome_items([
        {"text": "- output size in bytes per command"},
        {"text": "output size in bytes per command"},
        {"text": ""},
    ])
    assert len(items) == 1
    assert items[0].text == "output size in bytes per command"
    assert items[0].status_quo_decision == "proxy_rule"


def _priors_fixture(tmp_path: Path) -> tuple[Path, Path]:
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "demo.md").write_text(
        "# demo\n\n- Never paste secrets into chat.\n- score views: a score nobody acts on gets dropped.\n"
        "- run pytest before every push.\n- prefer verified outcomes over proxy metrics.\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cfg = tmp_path / "aed.toml"
    cfg.write_text(
        f'data_dir = "{data_dir}"\n\n[[priors.agents]]\nid = "demo"\nlabel = "demo"\nproject = "demo"\nskills = ["{skills / "demo.md"}"]\n',
        encoding="utf-8",
    )
    return cfg, data_dir


def _stable(text: str) -> object:
    data = json.loads(text)
    if isinstance(data, dict):
        data["generated_at"] = "<normalized>"
    return data


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_priors_shadow_logs_proxy_rows_without_changing_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shadow, "encode_with_sentence_transformer", lambda m, t: _stub_encoder(384 if "small" in m else 768)(t))
    monkeypatch.setattr(candidates, "encode_with_sentence_transformer", lambda m, t: _stub_encoder(384 if "small" in m else 768)(t))
    cfg, data_dir = _priors_fixture(tmp_path)
    assert main(["priors-review", "--config", str(cfg), "--data-dir", str(data_dir), "--json", "--classifier-mode", "off"]) == 0
    baseline = capsys.readouterr().out
    assert not (data_dir / "shadow").exists()
    assert main([
        "priors-review", "--config", str(cfg), "--data-dir", str(data_dir), "--json",
        "--classifier-mode", "shadow",
    ]) == 0
    assert _stable(capsys.readouterr().out) == _stable(baseline)
    log = data_dir / "shadow" / "aed_proxy_vs_outcome.jsonl"
    rows = _read_rows(log)
    assert rows
    for row in rows:
        assert set(row) == FIELDS
        assert len(row["input_hash"]) == 64
        assert row["status_quo_decision"] in {"proxy_rule", "outcome_rule"}
        assert row["classifier_pred"] in {"proxy_rule", "outcome_rule"}
    # the dense champion scored these rows, not the fallback
    expected, hint = candidates.score_proxy_vs_outcome(
        [ShadowItem(text=t, status_quo_decision="x") for t in STATEMENTS], encoder=_stub_encoder()
    )
    assert hint is None


def test_priors_shadow_falls_back_and_still_writes_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(model_name, texts):
        raise ShadowUnavailable()

    monkeypatch.setattr(shadow, "encode_with_sentence_transformer", unavailable)
    monkeypatch.setattr(candidates, "encode_with_sentence_transformer", unavailable)
    cfg, data_dir = _priors_fixture(tmp_path)
    assert main(["priors-review", "--config", str(cfg), "--data-dir", str(data_dir), "--json"]) == 0
    baseline = capsys.readouterr().out
    assert main([
        "priors-review", "--config", str(cfg), "--data-dir", str(data_dir), "--json",
        "--classifier-mode", "shadow",
    ]) == 0
    captured = capsys.readouterr()
    assert _stable(captured.out) == _stable(baseline)
    assert "aed_proxy_vs_outcome" in captured.err
    assert "cpu_fallback" in captured.err
    rows = _read_rows(data_dir / "shadow" / "aed_proxy_vs_outcome.jsonl")
    assert rows
    assert all(set(row) == FIELDS for row in rows)


def test_readme_lists_proxy_vs_outcome_shadow() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    lines = readme.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("## ") and "| classifier | mode |" in " ".join(lines[i:i + 9]))
    section = "\n".join(lines[start:])
    assert "`aed_proxy_vs_outcome` | shadow" in section
    assert "cpu_fallback/" in section
    assert "is not bundled" not in readme


def test_fallback_hints_do_not_duplicate_shadow_install_command() -> None:
    def missing(_texts: list[str]):
        raise ShadowUnavailable()

    items = [ShadowItem(text="save 100 bytes and fewer runs", status_quo_decision="proxy_rule")]
    _rows, proxy_hint = candidates.score_proxy_vs_outcome(items, encoder=missing)
    assert proxy_hint is not None
    assert proxy_hint.count(shadow.SHADOW_INSTALL_HINT) == 1

    _trows, turn_hint = shadow.score_turn_steering_with_fallback(items, encoder=missing)
    assert turn_hint is not None
    assert turn_hint.count(shadow.SHADOW_INSTALL_HINT) == 1
