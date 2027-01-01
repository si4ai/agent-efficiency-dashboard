"""tests for bundled shadow classifiers and opt-in shadow logging."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent_efficiency_dashboard.analysis import shadow_classifiers as shadow
from agent_efficiency_dashboard.cli.main import main

PKG = Path(__file__).resolve().parents[1] / "src" / "agent_efficiency_dashboard"
MODELS = PKG / "models"
FIELDS = {
    "input_hash",
    "status_quo_decision",
    "classifier_pred",
    "confidence",
    "latency_ms",
}


def _stub_encoder(dim: int):
    def encode(texts):
        rows = []
        for text in texts:
            seed = sum(ord(ch) for ch in text) or 1
            vec = [((seed + i) % 17) / 17.0 for i in range(dim)]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            rows.append([v / norm for v in vec])
        return rows

    return encode


def _walk_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_strings(item)


def test_bundled_v0001_trees_are_portable_json() -> None:
    priors = MODELS / "aed_priors_triage" / "v0001"
    turn = MODELS / "aed_turn_steering" / "v0001"
    assert sorted(p.name for p in priors.iterdir()) == ["head.json", "manifest.json", "profiles.json"]
    assert (turn / "ensemble.json").is_file()
    assert (turn / "members" / "bge_base" / "head.json").is_file()
    assert (turn / "members" / "hash_champ" / "head.json").is_file()
    names = {p.name for p in MODELS.rglob("*") if p.is_dir()}
    assert "preds" not in names
    assert "threshold_fit" not in names
    for path in MODELS.rglob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        raw = path.read_bytes()
        assert all(byte < 128 for byte in raw)
        for text in _walk_strings(data):
            assert not text.startswith("/")
            assert "/workspace/" not in text
            assert ("/" + "home" + "/") not in text
    manifest = json.loads((priors / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["encoder_id"] == "bge-small-en-v1.5"
    ensemble = json.loads((turn / "ensemble.json").read_text(encoding="utf-8"))
    assert ensemble["threshold"]["locked"] == 0.25495
    assert ensemble["allow_judge"] is False
    bge = json.loads((turn / "members" / "bge_base" / "manifest.json").read_text(encoding="utf-8"))
    assert bge["encoder_id"] == "bge-base-en-v1.5"


def _priors_fixture(tmp_path: Path) -> tuple[Path, Path]:
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "demo.md").write_text(
        "# demo\n\n- Never paste secrets into chat.\n- keep the report short.\n",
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


def _sessions_fixture(tmp_path: Path) -> Path:
    transcript = tmp_path / "session.jsonl"
    rows = [
        {"role": "user", "content": "please start the review"},
        {"role": "assistant", "content": "starting the review"},
        {"role": "user", "content": "no, that is wrong, use the other file"},
    ]
    transcript.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return transcript


_CLOCK_KEYS = {"generated_at", "first_seen", "last_seen", "resolved_at", "age_days"}


def _normalize_clock_fields(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: ("<normalized>" if key in _CLOCK_KEYS else _normalize_clock_fields(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_normalize_clock_fields(item) for item in value]
    return value


def _stable_output(text: str) -> object:
    """parse JSON output with wall-clock timestamps normalized."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text
    return _normalize_clock_fields(data)


def test_default_priors_review_and_sessions_shadow_on_and_off_opt_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, data_dir = _priors_fixture(tmp_path)
    base = ["priors-review", "--config", str(cfg), "--data-dir", str(data_dir), "--json"]
    assert main(base + ["--classifier-mode", "off"]) == 0
    off = capsys.readouterr()
    assert not (data_dir / "shadow").exists()
    assert main(base) == 0
    default = capsys.readouterr()
    assert main(base + ["--classifier-mode", "shadow"]) == 0
    explicit = capsys.readouterr()
    assert _normalize_clock_fields(json.loads(default.out)["findings"]) == _normalize_clock_fields(
        json.loads(off.out)["findings"]
    )
    assert _stable_output(default.out) == _stable_output(explicit.out)
    assert (data_dir / "shadow").exists()

    transcript = _sessions_fixture(tmp_path)
    sbase = ["sessions", "--transcript", str(transcript), "--data-dir", str(data_dir), "--json"]
    assert main(sbase + ["--classifier-mode", "off"]) == 0
    off_sessions = capsys.readouterr()
    assert main(sbase) == 0
    default_sessions = capsys.readouterr()
    assert main(sbase + ["--classifier-mode", "shadow"]) == 0
    shadow_sessions = capsys.readouterr()
    assert _stable_output(default_sessions.out) == _stable_output(off_sessions.out) == _stable_output(shadow_sessions.out)

def test_shadow_mode_writes_rows_without_changing_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        shadow,
        "encode_with_sentence_transformer",
        lambda model_name, texts: _stub_encoder(384 if "small" in model_name else 768)(texts),
    )
    cfg, data_dir = _priors_fixture(tmp_path)
    rc = main(["priors-review", "--config", str(cfg), "--data-dir", str(data_dir), "--json"])
    assert rc == 0
    baseline = capsys.readouterr().out

    log_path = tmp_path / "priors-shadow.jsonl"
    rc = main([
        "priors-review",
        "--config",
        str(cfg),
        "--data-dir",
        str(data_dir),
        "--json",
        "--classifier-mode",
        "shadow",
        "--shadow-log",
        str(log_path),
    ])
    assert rc == 0
    shadowed = capsys.readouterr()
    assert _stable_output(shadowed.out) == _stable_output(baseline)
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert rows
    for row in rows:
        assert set(row) == FIELDS
        assert isinstance(row["input_hash"], str) and len(row["input_hash"]) == 64
        assert isinstance(row["status_quo_decision"], str)
        assert row["classifier_pred"] in {"keep", "anti_rule", "check_replaceable"}
        assert isinstance(row["confidence"], float)
        assert isinstance(row["latency_ms"], (int, float))

    transcript = _sessions_fixture(tmp_path)
    rc = main(["sessions", "--transcript", str(transcript), "--data-dir", str(data_dir), "--json"])
    assert rc == 0
    base_sessions = capsys.readouterr().out
    turn_log = tmp_path / "turn-shadow.jsonl"
    rc = main([
        "sessions",
        "--transcript",
        str(transcript),
        "--data-dir",
        str(data_dir),
        "--json",
        "--classifier-mode",
        "shadow",
        "--shadow-log",
        str(turn_log),
    ])
    assert rc == 0
    shadowed_sessions = capsys.readouterr()
    assert _stable_output(shadowed_sessions.out) == _stable_output(base_sessions)
    turn_rows = [json.loads(line) for line in turn_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(turn_rows) == 2
    for row in turn_rows:
        assert set(row) == FIELDS
        assert row["status_quo_decision"] == "unclassified"
        assert row["classifier_pred"] in {"correction", "new_ask"}


def test_missing_encoder_prints_hint_and_keeps_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(model_name, texts):
        raise shadow.ShadowUnavailable()

    monkeypatch.setattr(shadow, "encode_with_sentence_transformer", boom)
    cfg, data_dir = _priors_fixture(tmp_path)
    rc = main(["priors-review", "--config", str(cfg), "--data-dir", str(data_dir), "--json"])
    assert rc == 0
    baseline = capsys.readouterr().out
    log_path = tmp_path / "missing.jsonl"
    rc = main([
        "priors-review",
        "--config",
        str(cfg),
        "--data-dir",
        str(data_dir),
        "--json",
        "--classifier-mode",
        "shadow",
        "--shadow-log",
        str(log_path),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert _stable_output(captured.out) == _stable_output(baseline)
    assert "agent-efficiency-dashboard[shadow]" in captured.err
    assert "status-quo output is unchanged" in captured.err
    assert not log_path.exists()

    transcript = _sessions_fixture(tmp_path)
    rc = main(["sessions", "--transcript", str(transcript), "--data-dir", str(data_dir), "--json"])
    assert rc == 0
    base_sessions = capsys.readouterr().out
    turn_log = tmp_path / "missing-turn.jsonl"
    rc = main([
        "sessions",
        "--transcript",
        str(transcript),
        "--data-dir",
        str(data_dir),
        "--json",
        "--classifier-mode",
        "shadow",
        "--shadow-log",
        str(turn_log),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert _stable_output(captured.out) == _stable_output(base_sessions)
    assert "agent-efficiency-dashboard[shadow]" in captured.err
    # aed_turn_steering falls back to its stdlib hash_champ member and says so.
    assert "hash_champ" in captured.err
    assert "status-quo output is unchanged" in captured.err
    turn_rows = [json.loads(line) for line in turn_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(turn_rows) == 2
    for row in turn_rows:
        assert set(row) == FIELDS


def test_hash_projection_matches_hybrid_classifier() -> None:
    hc = pytest.importorskip("hybrid_classifier")
    from hybrid_classifier.encoders.hash_projection import HashProjectionEncoder

    texts = ["USER: no, that is wrong", "keep the report short."]
    ours = shadow.hash_projection(texts, dims=512)
    theirs = HashProjectionEncoder(dims=512).encode_texts(texts)
    assert ours == theirs
    assert hc is not None


def test_help_documents_shadow_tradeoff(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["priors-review", "--help"])
    assert exc.value.code == 0
    priors_help = capsys.readouterr().out
    assert "--classifier-mode" in priors_help
    assert "recall-biased" in priors_help
    with pytest.raises(SystemExit) as exc:
        main(["sessions", "--help"])
    assert exc.value.code == 0
    sessions_help = capsys.readouterr().out
    assert "--classifier-mode" in sessions_help
    assert "recall-biased" in sessions_help


def test_encoder_loads_local_files_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    calls: list[dict[str, object]] = []

    class FakeModel:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            calls.append({"model_name": model_name, **kwargs})

        def encode(self, texts: list[str], normalize_embeddings: bool = False) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    assert shadow.encode_with_sentence_transformer("BAAI/bge-small-en-v1.5", ["a"]) == [[1.0, 0.0]]
    assert calls == [{"model_name": "BAAI/bge-small-en-v1.5", "device": "cpu", "local_files_only": True}]


def test_uncached_encoder_weights_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    class FakeModel:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            raise OSError("weights not cached")

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    with pytest.raises(shadow.ShadowUnavailable):
        shadow.encode_with_sentence_transformer("BAAI/bge-base-en-v1.5", ["a"])


def _boom_encoder(texts):
    raise shadow.ShadowUnavailable()


def _boom_model_encoder(model_name, texts):
    raise shadow.ShadowUnavailable()


def test_turn_steering_falls_back_to_hash_champ_when_encoder_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    items = [
        shadow.ShadowItem(text="USER: please start the review", status_quo_decision="unclassified"),
        shadow.ShadowItem(text="USER: no, that is wrong, use the other file", status_quo_decision="unclassified"),
    ]
    rows, hint = shadow.score_turn_steering_with_fallback(items, encoder=_boom_encoder)
    assert hint is not None
    assert "aed_turn_steering" in hint
    assert "hash_champ" in hint
    assert "fallback" in hint
    assert "status-quo output is unchanged" in hint

    # the fallback rows are exactly the stdlib hash_champ member at the locked threshold.
    base = shadow.bundled_version_dir("aed_turn_steering")
    head = shadow.load_linear_head(base / "members" / "hash_champ" / "head.json")
    threshold = float(json.loads((base / "ensemble.json").read_text(encoding="utf-8"))["threshold"]["locked"])
    vectors = shadow.hash_projection([item.text for item in items], dims=int(head["dims"]))
    assert len(rows) == len(items)
    for row, vec in zip(rows, vectors):
        p_corr = shadow.score_linear(head, vec)["correction"]
        expected = "correction" if p_corr >= threshold else "new_ask"
        assert row["classifier_pred"] == expected
        assert set(row) == FIELDS


def test_turn_steering_ensemble_unchanged_when_encoder_available() -> None:
    items = [shadow.ShadowItem(text="USER: no, that is wrong", status_quo_decision="unclassified")]
    rows, hint = shadow.score_turn_steering_with_fallback(items, encoder=_stub_encoder(768))
    assert hint is None
    plain = shadow.score_turn_steering(items, encoder=_stub_encoder(768))
    drop = lambda rs: [{k: v for k, v in r.items() if k != "latency_ms"} for r in rs]
    assert drop(rows) == drop(plain)


def test_sessions_shadow_fallback_writes_rows_and_hints_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shadow, "encode_with_sentence_transformer", _boom_model_encoder)
    transcript = _sessions_fixture(tmp_path)
    data_dir = tmp_path / "data"
    rc = main(["sessions", "--transcript", str(transcript), "--data-dir", str(data_dir), "--json"])
    assert rc == 0
    baseline = capsys.readouterr().out
    log_path = tmp_path / "fallback-turn.jsonl"
    rc = main([
        "sessions", "--transcript", str(transcript), "--data-dir", str(data_dir), "--json",
        "--classifier-mode", "shadow", "--shadow-log", str(log_path),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert _stable_output(captured.out) == _stable_output(baseline)
    assert "dense encoder unavailable" in captured.err
    assert "hash_champ" in captured.err
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 2


def test_turn_steering_fallback_when_encoder_cannot_load_locally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    class FakeModel:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            raise OSError("weights not cached")

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    log_path = tmp_path / "uncached.jsonl"
    items = [shadow.ShadowItem(text="USER: stop, redo it", status_quo_decision="unclassified")]
    hint = shadow.run_shadow(classifier="aed_turn_steering", items=items, log_path=log_path)
    assert hint is not None
    assert "could not load the pinned embedding model" in hint
    assert "hash_champ" in hint
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1

    priors_log = tmp_path / "uncached-priors.jsonl"
    hint = shadow.run_shadow(classifier="aed_priors_triage", items=items, log_path=priors_log)
    assert hint is not None
    assert "could not load the pinned embedding model" in hint
    assert not priors_log.exists()


def test_zero_items_prints_hint_and_writes_no_empty_log(tmp_path: Path) -> None:
    from agent_efficiency_dashboard.analysis import shadow_candidates as candidates

    for classifier in ("aed_turn_steering", "aed_priors_triage"):
        log_path = tmp_path / f"{classifier}.jsonl"
        hint = shadow.run_shadow(classifier=classifier, items=[], log_path=log_path)
        assert hint is not None, classifier
        assert "scored 0 items" in hint
        assert "status-quo output is unchanged" in hint
        assert not log_path.exists()
    for classifier in candidates.SESSION_CANDIDATES:
        log_path = tmp_path / f"{classifier}.jsonl"
        hint = candidates.run_candidate_shadow(classifier=classifier, items=[], log_path=log_path)
        assert hint is not None and "scored 0 items" in hint, classifier
        assert not log_path.exists()


def test_sessions_shadow_without_user_turns_hints_zero_items(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    transcript = tmp_path / "no-user.jsonl"
    transcript.write_text(json.dumps({"role": "assistant", "content": "done"}) + "\n", encoding="utf-8")
    data_dir = tmp_path / "data"
    rc = main([
        "sessions", "--transcript", str(transcript), "--data-dir", str(data_dir), "--json",
        "--classifier-mode", "shadow",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    json.loads(captured.out)
    assert "aed_turn_steering scored 0 items" in captured.err
    assert not (data_dir / "shadow" / "aed_turn_steering.jsonl").exists()


def test_turn_steering_fallback_confidence_is_exact_hash_champ_probability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pin the fallback confidence to the hash_champ probability itself.

    A mutant that scales the fallback p_corr by the ensemble weight (w_hash=0.5)
    keeps the label logic plausible but changes the confidence, so the exact
    value is asserted, and the weighted value is asserted to differ.
    """
    monkeypatch.setattr(shadow, "encode_with_sentence_transformer", _boom_model_encoder)
    items = [
        shadow.ShadowItem(text="USER: please start the review", status_quo_decision="unclassified"),
        shadow.ShadowItem(text="USER: no, that is wrong, use the other file", status_quo_decision="unclassified"),
        shadow.ShadowItem(text="USER: thanks, ship it", status_quo_decision="unclassified"),
    ]
    rows, hint = shadow.score_turn_steering_with_fallback(items)
    assert hint is not None and "hash_champ" in hint

    base = shadow.bundled_version_dir("aed_turn_steering")
    head = shadow.load_linear_head(base / "members" / "hash_champ" / "head.json")
    ensemble = json.loads((base / "ensemble.json").read_text(encoding="utf-8"))
    threshold = float(ensemble["threshold"]["locked"])
    w_hash = float(ensemble["ensemble"]["weights"]["hash_champ"])
    vectors = shadow.hash_projection([item.text for item in items], dims=int(head["dims"]))
    assert len(rows) == len(items)
    differs_from_weighted = 0
    for row, vec in zip(rows, vectors):
        p_corr = shadow.score_linear(head, vec)["correction"]
        expected = p_corr if p_corr >= threshold else 1.0 - p_corr
        assert row["confidence"] == round(float(expected), 6)
        weighted = w_hash * p_corr
        weighted_conf = weighted if weighted >= threshold else 1.0 - weighted
        if round(float(weighted_conf), 6) != round(float(expected), 6):
            differs_from_weighted += 1
    assert differs_from_weighted == len(items)
