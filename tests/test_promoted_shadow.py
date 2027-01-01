"""tests for the promoted dense shadow champions and their CPU fallbacks.

aed_rework_attribution: cycle 3 dense (all-mpnet-base-v2) with cycle 1 CPU fallback.
aed_priors_dup_conflict: cycle 5 blend (bge-base-en-v1.5 pairwise + cycle 3 CPU) with
cycle 3 CPU fallback.

Dense paths use deterministic stub embeddings, so no HuggingFace weights are loaded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from agent_efficiency_dashboard.analysis import shadow_candidates as candidates
from agent_efficiency_dashboard.analysis import shadow_classifiers as shadow
from agent_efficiency_dashboard.analysis.shadow_classifiers import ShadowItem, ShadowUnavailable
from agent_efficiency_dashboard.cli.main import main

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "src" / "agent_efficiency_dashboard" / "models"
FIELDS = {"input_hash", "status_quo_decision", "classifier_pred", "confidence", "latency_ms"}
PROMOTED_FIELDS = FIELDS | {"cycle_id", "model_backend"}

REWORK_TEXT = (
    "META: repo=aed files=le1(1) new_files=0 del_files=0 add=le10(2) del=le0(0) "
    "churn=mostly_add areas=root exts=.md\nSUBJECT: add link\nPATHS: README.md"
)
PAIR_TEXT = (
    "FEATS: SIM_JAC_lt_035 SIM_OVL_lt_085 NEG_no_neg KIND_doc__doc\n"
    "SHARED: branch merge\n"
    "DIFF_A: card goes main\n"
    "DIFF_B: gate green later\n"
    "RULE_A (doc): Every card merge goes onto that branch, not onto `main`.\n"
    "RULE_B (doc): Every later push or merge onto the branch still needs a green `ci_gate`."
)
PAIR_TEXT_2 = (
    "FEATS: SIM_JAC_lt_05 NEG_one_neg KIND_persona__skill\n"
    "SHARED: tests\n"
    "DIFF_A: never skip\n"
    "DIFF_B: run\n"
    "RULE_A (persona): Never skip the tests before a push.\n"
    "RULE_B (skill): Run tests and record the result."
)


def _stub_encoder(dim: int = 768):
    def encode(texts):
        rows = []
        for text in texts:
            seed = sum(ord(ch) for ch in text) or 1
            vec = [math.sin(seed * 0.37 + i * 0.11) for i in range(dim)]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            rows.append([v / norm for v in vec])
        return rows

    return encode


def _boom(texts):
    raise ShadowUnavailable()


def _rework_items():
    return [ShadowItem(text=REWORK_TEXT, status_quo_decision="unclassified")]


def _dup_items():
    return [
        ShadowItem(text=PAIR_TEXT, status_quo_decision="distinct"),
        ShadowItem(text=PAIR_TEXT_2, status_quo_decision="duplicate"),
    ]


def _without_latency(rows):
    return [{k: v for k, v in row.items() if k != "latency_ms"} for row in rows]


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


def _logit(p):
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


# ---------------------------------------------------------------- artifacts


def test_dense_artifacts_are_bundled_shadow_only_and_portable() -> None:
    rework = candidates.load_dense_artifact("aed_rework_attribution")
    dup = candidates.load_dense_artifact("aed_priors_dup_conflict")
    assert rework["cycle_id"] == "cycle_3"
    assert rework["encoder"] == "sentence-transformers/all-mpnet-base-v2"
    assert rework["calibration"]["method"] == "platt"
    assert len(rework["weights"][0]) == 768
    assert dup["cycle_id"] == "cycle_5"
    assert dup["encoder"] == "BAAI/bge-base-en-v1.5"
    assert dup["kind"] == "blend" and dup["alpha_model"] == 0.8
    assert dup["thresholds"]["recall"] == pytest.approx(0.39)
    assert "champion_blend" not in dup
    for name in ("aed_rework_attribution", "aed_priors_dup_conflict"):
        path = MODELS / name / "v0001" / candidates.DENSE_ARTIFACT_FILES[name]
        raw = path.read_bytes()
        assert all(byte < 128 for byte in raw)
        assert b"/workspace/" not in raw
        art = json.loads(raw)
        assert art["allow_judge"] is False and art["shadow_only"] is True
        profile = art["operating_profile"]
        assert {"latency_budget", "primary_objective", "runtime", "runtime_fallback"} <= set(profile)
    # the CPU fallback heads stay exactly where they were bundled
    assert (MODELS / "aed_rework_attribution" / "v0001" / "head.json").is_file()
    assert (MODELS / "aed_priors_dup_conflict" / "v0001" / "head.json").is_file()


def test_base_dependencies_do_not_require_sentence_transformers() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    deps = text.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert "sentence-transformers" not in deps
    assert "shadow = [" in text and "sentence-transformers" in text


# ---------------------------------------------------------------- dense path


def test_rework_dense_path_matches_reference_formula() -> None:
    items = _rework_items()
    rows, hint = candidates.score_promoted_shadow("aed_rework_attribution", items, encoder=_stub_encoder())
    assert hint is None
    assert len(rows) == 1
    row = rows[0]
    assert set(row) == PROMOTED_FIELDS
    assert row["cycle_id"] == "cycle_3" and row["model_backend"] == "dense"
    art = candidates.load_dense_artifact("aed_rework_attribution")
    vec = _stub_encoder()([REWORK_TEXT])[0]
    raw = _sigmoid(art["biases"][0] + sum(w * x for w, x in zip(art["weights"][0], vec)))
    p = _sigmoid(art["calibration"]["slope"] * _logit(raw) + art["calibration"]["intercept"])
    low = art["profiles"]["recall"]["default_band"]["low"]
    if p >= low:
        assert row["classifier_pred"] == "preventable_rework"
        assert row["confidence"] == pytest.approx(p, abs=1e-6)
    else:
        assert row["classifier_pred"] == "not_preventable_rework"
        assert row["confidence"] == pytest.approx(1.0 - p, abs=1e-6)


def _reference_dup_probability(text: str, ea: list[float], eb: list[float], cpu_p: float) -> float:
    art = candidates.load_dense_artifact("aed_priors_dup_conflict")
    diff = [abs(x - y) for x, y in zip(ea, eb)]
    prod = [x * y for x, y in zip(ea, eb)]

    def mean(v):
        return sum(v) / len(v)

    def std(v):
        m = mean(v)
        return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))

    stats = [
        sum(prod), math.sqrt(sum(d * d for d in diff)),
        mean(diff), max(diff), min(diff), std(diff),
        mean(prod), max(prod), min(prod), std(prod),
        *sorted(diff)[-8:],
    ]
    lex = candidates.pair_lexical_features(text)
    feats = stats + [lex.get(k, 0.0) for k in art["lexical_vocab"]]
    z = art["model"]["b"] + sum(
        w * (x - m) / s
        for w, x, m, s in zip(art["model"]["w"], feats, art["standardize"]["mu"], art["standardize"]["sd"])
    )
    p = _sigmoid(z)
    a, b = art["spec"]["platt"]
    p = _sigmoid(a * _logit(p) + b)
    return 0.8 * p + 0.2 * cpu_p


def test_dup_conflict_dense_path_is_cycle5_blend_with_cycle3_cpu() -> None:
    items = _dup_items()
    rows, hint = candidates.score_promoted_shadow("aed_priors_dup_conflict", items, encoder=_stub_encoder())
    assert hint is None
    assert len(rows) == 2
    enc = _stub_encoder()
    cpu = candidates.load_candidate("aed_priors_dup_conflict")
    for item, row in zip(items, rows):
        assert set(row) == PROMOTED_FIELDS
        assert row["cycle_id"] == "cycle_5" and row["model_backend"] == "dense"
        _ka, a, _kb, b = candidates.split_pair_text(item.text)
        ea, eb = enc([a])[0], enc([b])[0]
        vec = candidates.hash_projection([item.text], dims=cpu.dims)[0]
        cpu_p = candidates.calibrate(cpu, candidates.raw_scores(cpu, vec))["duplicate_or_conflict"]
        p = _reference_dup_probability(item.text, ea, eb, cpu_p)
        if p >= 0.39:
            assert row["classifier_pred"] == "duplicate_or_conflict"
            assert row["confidence"] == pytest.approx(p, abs=1e-6)
        else:
            assert row["classifier_pred"] == "independent"
            assert row["confidence"] == pytest.approx(1.0 - p, abs=1e-6)


def test_dup_conflict_dense_encodes_rule_sides_not_feature_header() -> None:
    seen: list[str] = []
    stub = _stub_encoder()

    def spy(texts):
        seen.extend(texts)
        return stub(texts)

    candidates.score_promoted_shadow("aed_priors_dup_conflict", _dup_items(), encoder=spy)
    assert len(seen) == 4
    assert all(not text.startswith("FEATS:") for text in seen)
    assert seen[0].startswith("Every card merge goes onto that branch")
    assert seen[2].startswith("Every later push or merge")


def test_pair_lexical_features_read_tags_and_sides() -> None:
    feats = candidates.pair_lexical_features(PAIR_TEXT)
    assert feats["same_kind"] == 1.0
    assert feats["tag_KIND_doc__doc"] == 1.0
    assert feats["neg_a"] == 1.0 and feats["neg_mismatch"] == 1.0
    assert candidates.pair_lexical_features(PAIR_TEXT_2)["same_kind"] == 0.0
    with pytest.raises(ValueError):
        candidates.split_pair_text("not a pair")


# ---------------------------------------------------------------- CPU fallback


@pytest.mark.parametrize(
    ("name", "items_fn", "cycle"),
    [
        ("aed_rework_attribution", _rework_items, "cycle_1_cpu"),
        ("aed_priors_dup_conflict", _dup_items, "cycle_3_cpu"),
    ],
)
def test_cpu_fallback_matches_previous_cpu_rows(name, items_fn, cycle) -> None:
    items = items_fn()
    rows, hint = candidates.score_promoted_shadow(name, items, encoder=_boom)
    assert hint is not None
    assert "cpu_fallback" in hint and "status-quo output is unchanged" in hint
    assert name in hint
    previous = candidates.score_candidate(name, items)
    assert len(rows) == len(previous)
    for row, old in zip(rows, previous):
        assert row["cycle_id"] == cycle and row["model_backend"] == "cpu_fallback"
        stripped = {k: v for k, v in row.items() if k not in {"cycle_id", "model_backend", "latency_ms"}}
        assert stripped == {k: v for k, v in old.items() if k != "latency_ms"}


def test_missing_sentence_transformers_falls_back_without_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(model_name, texts):
        raise ShadowUnavailable()

    monkeypatch.setattr(candidates, "encode_with_sentence_transformer", unavailable)
    for name, items, cycle in (
        ("aed_rework_attribution", _rework_items(), "cycle_1_cpu"),
        ("aed_priors_dup_conflict", _dup_items(), "cycle_3_cpu"),
    ):
        rows, hint = candidates.score_promoted_shadow(name, items)
        assert rows and hint is not None
        assert all(r["model_backend"] == "cpu_fallback" and r["cycle_id"] == cycle for r in rows)


def test_unparsable_pair_falls_back_to_cycle3_cpu() -> None:
    items = [ShadowItem(text="plain statement without pair layout", status_quo_decision="distinct")]
    rows, hint = candidates.score_promoted_shadow("aed_priors_dup_conflict", items, encoder=_stub_encoder())
    assert hint is not None and "RULE_A/RULE_B" in hint
    assert rows[0]["model_backend"] == "cpu_fallback"


def test_wrong_embedding_dim_falls_back() -> None:
    rows, hint = candidates.score_promoted_shadow("aed_rework_attribution", _rework_items(), encoder=_stub_encoder(16))
    assert hint is not None
    assert rows[0]["model_backend"] == "cpu_fallback"


# ---------------------------------------------------------------- CLI invariance


def _session_fixture(tmp_path: Path) -> Path:
    transcript = tmp_path / "session.jsonl"
    rows: list[dict] = [
        {"role": "user", "message": {"role": "user", "content": [{"type": "text", "text": "please fix the failing tests"}]}},
        {"role": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "read", "input": {"path": "skills/demo/SKILL.md"}}]}},
        {"role": "tool", "message": {"role": "tool", "content": [{"type": "tool_result", "name": "read", "result": {"success": {}}}]}},
    ]
    for i in range(8):
        cmd = "pytest tests/test_parser.py" if i % 2 == 0 else "sed -i 's/a/b/' src/parser.py"
        rows.append({"role": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "shell", "input": {"command": cmd}}]}})
        if i % 3 == 0:
            rows.append({"role": "tool", "message": {"role": "tool", "content": [{"type": "tool_result", "name": "shell", "result": {"failure": {"exitCode": 1, "stderr": "AssertionError: expected 3 got 4"}}}]}})
        else:
            rows.append({"role": "tool", "message": {"role": "tool", "content": [{"type": "tool_result", "name": "shell", "result": {"success": {"exitCode": 0}}}]}})
    rows.append({"role": "user", "message": {"role": "user", "content": [{"type": "text", "text": "no, that is wrong"}]}})
    rows.append(
        {
            "subject": "fix(cli): handle empty input",
            "body": "Return a structured error.",
            "repo": "aed",
            "files": [{"path": "src/cli.py", "status": "modified", "added": 4, "deleted": 1}],
        }
    )
    transcript.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return transcript


def _priors_fixture(tmp_path: Path) -> tuple[Path, Path]:
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "demo.md").write_text(
        "# demo\n\n- Never paste secrets into chat.\n- Run tests before every push.\n"
        "- Every push needs passing tests before merge.\n- keep reports short.\n",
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


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _patch_encoder(monkeypatch: pytest.MonkeyPatch, fn) -> None:
    monkeypatch.setattr(shadow, "encode_with_sentence_transformer", fn)
    monkeypatch.setattr(candidates, "encode_with_sentence_transformer", fn)


@pytest.mark.parametrize("mode", ["dense", "cpu_fallback"])
def test_sessions_shadow_rework_rows_keep_output_and_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    stub = _stub_encoder()
    _patch_encoder(monkeypatch, (lambda m, t: stub(t)) if mode == "dense" else (lambda m, t: _boom(t)))
    transcript = _session_fixture(tmp_path)
    data_dir = tmp_path / "data"
    base_args = ["sessions", "--transcript", str(transcript), "--data-dir", str(data_dir), "--json"]
    assert main(base_args + ["--classifier-mode", "off"]) == 0
    baseline = capsys.readouterr()
    assert not (data_dir / "shadow").exists()
    assert main(base_args + ["--classifier-mode", "shadow"]) == 0
    shadowed = capsys.readouterr()
    assert _stable(shadowed.out) == _stable(baseline.out)
    rows = _rows(data_dir / "shadow" / "aed_rework_attribution.jsonl")
    assert rows
    for row in rows:
        assert set(row) == PROMOTED_FIELDS
        assert row["model_backend"] == mode
        assert row["cycle_id"] == ("cycle_3" if mode == "dense" else "cycle_1_cpu")
    if mode == "cpu_fallback":
        assert "aed_rework_attribution" in shadowed.err and "cpu_fallback" in shadowed.err


@pytest.mark.parametrize("mode", ["dense", "cpu_fallback"])
def test_priors_shadow_dup_rows_keep_output_and_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    stub = _stub_encoder()
    _patch_encoder(monkeypatch, (lambda m, t: stub(t)) if mode == "dense" else (lambda m, t: _boom(t)))
    cfg, data_dir = _priors_fixture(tmp_path)
    base_args = ["priors-review", "--config", str(cfg), "--data-dir", str(data_dir), "--json"]
    assert main(base_args + ["--classifier-mode", "off"]) == 0
    baseline = capsys.readouterr().out
    assert not (data_dir / "shadow").exists()
    assert main(base_args + ["--classifier-mode", "shadow"]) == 0
    captured = capsys.readouterr()
    assert _stable(captured.out) == _stable(baseline)
    rows = _rows(data_dir / "shadow" / "aed_priors_dup_conflict.jsonl")
    assert rows
    for row in rows:
        assert set(row) == PROMOTED_FIELDS
        assert row["model_backend"] == mode
        assert row["cycle_id"] == ("cycle_5" if mode == "dense" else "cycle_3_cpu")
    if mode == "cpu_fallback":
        assert "aed_priors_dup_conflict" in captured.err and "cpu_fallback" in captured.err


def test_readme_lists_both_promoted_shadow_models() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme[readme.lower().index("## classifiers"):]
    table = [line for line in section.splitlines() if line.startswith("| `aed_")]
    rework = next(line for line in table if line.startswith("| `aed_rework_attribution`"))
    dup = next(line for line in table if line.startswith("| `aed_priors_dup_conflict`")).lower()
    rework = rework.lower()
    assert "cycle 3" in rework and "cycle 1 cpu" in rework and "shadow" in rework
    assert "cycle 5" in dup and "cycle 3 cpu" in dup and "shadow" in dup
    assert "operating profile" in readme.lower()
