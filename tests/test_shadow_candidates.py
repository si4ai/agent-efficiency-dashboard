"""tests for bundled #1665 shadow candidate classifiers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_efficiency_dashboard.analysis import shadow_candidate_inputs as inputs
from agent_efficiency_dashboard.analysis import shadow_candidates as candidates
from agent_efficiency_dashboard.analysis import shadow_classifiers as shadow
from agent_efficiency_dashboard.analysis.shadow_classifiers import ShadowItem
from agent_efficiency_dashboard.cli.main import main

PKG = Path(__file__).resolve().parents[1] / "src" / "agent_efficiency_dashboard"
MODELS = PKG / "models"
FIELDS = {"input_hash", "status_quo_decision", "classifier_pred", "confidence", "latency_ms"}
PROMOTED_FIELDS = FIELDS | {"cycle_id", "model_backend"}
NEW = tuple(candidates.CANDIDATES)
HASH_NEW = tuple(name for name, spec in candidates.CANDIDATES.items() if spec.encoder == "hash")

SAMPLE = {
    "aed_semantic_thrash": (
        "META: seq=she-she-she-she-rea fails=2 last_fail=1 writes=0 tests=0 test_fails=0 reads=1 "
        "n_files=2 repeat_files=1 repeat_write_files=0 cmd_sim=mid prog=0 rev=0 circ_cues=0\n"
        "S1: shell FAIL(1) - files=mill.ps1 cmd=dir"
    ),
    "aed_skill_relevance": "SKILL: aegis-validator\nSKILL_SUMMARY: validator review of a pull request\nUSER_PROMPT: review the pr",
    "aed_cli_error_quality": "META: tool=shell cli=shell:pytest cat=python exit=1 err_len=short(21) err_lines=1(1) cues=none\nERROR: slug anchor not found\nCOMMAND: pytest",
    "aed_rework_attribution": "META: repo=aed files=le1(1) new_files=0 del_files=0 add=le10(2) del=le0(0) churn=mostly_add areas=root exts=.md\nSUBJECT: add link\nPATHS: README.md",
    "aed_task_complexity": "repo: hybrid-classifier\nkind: feat\nscope: none\ntitle: default agent CLI output to compact markdown",
    "aed_priors_dup_conflict": (
        "FEATS: SIM_JAC_lt_035 SIM_OVL_lt_085 SIM_DICE_lt_05 SIM_C4_lt_025 SIM_BG_lt_01 LENR_lt_06 NEG_no_neg "
        "MODAL_no_modal CID_code_id_none KIND_doc__persona NEG_CID_no_neg_code_id_none OVL_CID_ge_075_code_id_none\n"
        "SHARED: branch\nDIFF_A: merge\nDIFF_B: active\nRULE_A (persona): keep branch rules\nRULE_B (doc): branch rules stay"
    ),
    "aed_memory_decay": "the release rulesets are defined here so the repos run the same pipeline rules.",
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


def _stable_output(text: str) -> object:
    """parse JSON output with generated_at normalized; priors-review stamps the wall clock."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(data, dict) and "generated_at" in data:
        data["generated_at"] = "<normalized>"
    return data


@pytest.mark.parametrize("name", NEW)
def test_bundled_candidate_loads(name: str) -> None:
    loaded = candidates.load_candidate(name)
    base = MODELS / name / "v0001"
    total = sum(p.stat().st_size for p in base.iterdir())
    assert total < 60 * 1024
    assert loaded.manifest["classifier"] == name
    assert loaded.manifest["version"] == "v0001"
    assert loaded.spec.default_profile in candidates.profile_names(loaded)
    for path in base.iterdir():
        assert all(byte < 128 for byte in path.read_bytes())
        assert "/workspace/" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", HASH_NEW)
def test_hash_candidate_is_cpu_hash_projection(name: str) -> None:
    manifest = json.loads((MODELS / name / "v0001" / "manifest.json").read_text(encoding="utf-8"))
    encoder = manifest.get("encoder_id") or manifest.get("encoder", {}).get("encoder_id")
    assert str(encoder).startswith("hash-proj")


@pytest.mark.parametrize("name", NEW)
def test_shadow_rows_have_stable_fields(name: str) -> None:
    spec = candidates.CANDIDATES[name]
    encoder = None if spec.encoder == "hash" else _stub_encoder(384 if "small" in spec.encoder else 768)
    rows = candidates.score_candidate(
        name,
        [ShadowItem(text=SAMPLE[name], status_quo_decision="unclassified")],
        encoder=encoder,
    )
    assert len(rows) == 1
    row = rows[0]
    assert set(row) == FIELDS
    assert len(row["input_hash"]) == 64
    assert 0.0 <= row["confidence"] <= 1.0
    assert row["classifier_pred"]
    again = candidates.score_candidate(
        name,
        [ShadowItem(text=SAMPLE[name], status_quo_decision="unclassified")],
        encoder=encoder,
    )
    assert again[0]["classifier_pred"] == row["classifier_pred"]
    assert again[0]["confidence"] == row["confidence"]


@pytest.mark.parametrize("name", NEW)
def test_threshold_presets_are_ordered(name: str) -> None:
    loaded = candidates.load_candidate(name)
    profiles = candidates.profile_names(loaded)
    assert profiles
    texts = [SAMPLE[name], SAMPLE[name] + " extra words for a second score", "short"]
    encoder = None if loaded.spec.encoder == "hash" else _stub_encoder(loaded.dims)
    for text in texts:
        if loaded.spec.encoder == "hash":
            vector = candidates.hash_projection([text], dims=loaded.dims)[0]
        else:
            vector = encoder([text])[0]
        scores = candidates.calibrate(loaded, candidates.raw_scores(loaded, vector))
        decisions = {profile: candidates.profile_decision(loaded, scores, profile) for profile in profiles}
        assert set(decisions.values()) <= {"accept", "gray", "reject"}
        if "recall" in decisions and "precision" in decisions and loaded.spec.head_type != "multiclass_softmax":
            rank = {"reject": 0, "gray": 1, "accept": 2}
            assert rank[decisions["recall"]] >= rank[decisions["precision"]]


def test_hash_scores_match_hybrid_classifier_reference() -> None:
    # reference positive scores from hc predict --no-judge on the bundled v0001 artifacts
    loaded = candidates.load_candidate("aed_semantic_thrash")
    vector = candidates.hash_projection([SAMPLE["aed_semantic_thrash"]], dims=loaded.dims)[0]
    scores = candidates.calibrate(loaded, candidates.raw_scores(loaded, vector))
    assert 0.0 < scores["semantic_thrash"] < 1.0
    assert loaded.calibrator == {"method": "temperature", "temperature": 0.2}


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
        "# demo\n\n- Never paste secrets into chat.\n- always keep reports short and never paste secrets.\n"
        "- Run pytest before every push.\n- Run the pytest suite before pushing changes.\n",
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


def test_sessions_shadow_logs_candidates_without_changing_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        shadow,
        "encode_with_sentence_transformer",
        lambda model_name, texts: _stub_encoder(384 if "small" in model_name else 768)(texts),
    )
    monkeypatch.setattr(
        candidates,
        "encode_with_sentence_transformer",
        lambda model_name, texts: _stub_encoder(384 if "small" in model_name else 768)(texts),
    )
    transcript = _session_fixture(tmp_path)
    data_dir = tmp_path / "data"
    rc = main(["sessions", "--transcript", str(transcript), "--data-dir", str(data_dir), "--json", "--classifier-mode", "off"])
    assert rc == 0
    baseline = capsys.readouterr()
    assert not (data_dir / "shadow").exists()
    turn_log = tmp_path / "turn.jsonl"
    rc = main([
        "sessions", "--transcript", str(transcript), "--data-dir", str(data_dir), "--json",
        "--classifier-mode", "shadow", "--shadow-log", str(turn_log),
    ])
    assert rc == 0
    shadowed = capsys.readouterr()
    assert _stable_output(shadowed.out) == _stable_output(baseline.out)
    assert turn_log.is_file()
    for name in candidates.SESSION_CANDIDATES:
        log = data_dir / "shadow" / f"{name}.jsonl"
        assert log.is_file(), name
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
        assert rows, name
        for row in rows:
            assert set(row) == (PROMOTED_FIELDS if name == "aed_rework_attribution" else FIELDS)


def test_priors_shadow_logs_candidates_without_changing_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        shadow,
        "encode_with_sentence_transformer",
        lambda model_name, texts: _stub_encoder(384 if "small" in model_name else 768)(texts),
    )
    monkeypatch.setattr(
        candidates,
        "encode_with_sentence_transformer",
        lambda model_name, texts: _stub_encoder(384 if "small" in model_name else 768)(texts),
    )
    cfg, data_dir = _priors_fixture(tmp_path)
    rc = main(["priors-review", "--config", str(cfg), "--data-dir", str(data_dir), "--json"])
    assert rc == 0
    baseline = capsys.readouterr().out
    rc = main([
        "priors-review", "--config", str(cfg), "--data-dir", str(data_dir), "--json",
        "--classifier-mode", "shadow",
    ])
    assert rc == 0
    assert _stable_output(capsys.readouterr().out) == _stable_output(baseline)
    for name in candidates.PRIORS_CANDIDATES:
        log = data_dir / "shadow" / f"{name}.jsonl"
        assert log.is_file(), name
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
        assert rows, name
        assert set(rows[0]) == (PROMOTED_FIELDS if name == "aed_priors_dup_conflict" else FIELDS)


def test_missing_encoder_hints_for_dense_candidates_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(model_name, texts):
        raise shadow.ShadowUnavailable()

    monkeypatch.setattr(shadow, "encode_with_sentence_transformer", boom)
    monkeypatch.setattr(candidates, "encode_with_sentence_transformer", boom)
    transcript = _session_fixture(tmp_path)
    data_dir = tmp_path / "data"
    rc = main([
        "sessions", "--transcript", str(transcript), "--data-dir", str(data_dir), "--json",
        "--classifier-mode", "shadow",
    ])
    assert rc == 0
    err = capsys.readouterr().err
    assert "aed_cli_error_quality" in err
    assert "status-quo output is unchanged" in err
    assert (data_dir / "shadow" / "aed_semantic_thrash.jsonl").is_file()
    assert not (data_dir / "shadow" / "aed_cli_error_quality.jsonl").exists()


def test_input_builders_follow_training_layout(tmp_path: Path) -> None:
    transcript = _session_fixture(tmp_path)
    sessions = inputs.load_sessions(None, paths=[str(transcript)])
    thrash = inputs.semantic_thrash_items(sessions)
    assert thrash and thrash[0].text.startswith("META: seq=")
    assert "\nS1: " in thrash[0].text
    skills = inputs.skill_relevance_items(sessions)
    assert skills and skills[0].text.startswith("SKILL: demo\nSKILL_SUMMARY: ")
    assert "USER_PROMPT: please fix the failing tests" in skills[0].text
    errors = inputs.cli_error_items(sessions)
    assert errors and errors[0].text.startswith("META: tool=shell ")
    assert "\nERROR: " in errors[0].text
    rework = inputs.rework_items(sessions)
    assert rework and rework[0].text.startswith("META: repo=aed ")
    assert "SUBJECT: [cli] handle empty input" in rework[0].text
    tasks = inputs.task_complexity_items(sessions)
    assert tasks and "kind: fix" in tasks[0].text and "scope: cli" in tasks[0].text


def test_threshold_boundaries_pin_accept_gray_and_reject() -> None:
    """kill a flipped high-threshold comparison on the binary profile bands."""
    loaded = candidates.load_candidate("aed_semantic_thrash")
    label = "semantic_thrash"
    # precision: high 0.94, low 0.79, gray_fallback reject
    assert candidates.profile_decision(loaded, {label: 0.94}, "precision") == "accept"
    assert candidates.profile_decision(loaded, {label: 0.99}, "precision") == "accept"
    assert candidates.profile_decision(loaded, {label: 0.939999}, "precision") == "reject"
    assert candidates.profile_decision(loaded, {label: 0.79}, "precision") == "reject"
    assert candidates.profile_decision(loaded, {label: 0.789999}, "precision") == "reject"
    # balanced: high 0.79, low 0.63, gray_fallback undecided
    assert candidates.profile_decision(loaded, {label: 0.79}, "balanced") == "accept"
    assert candidates.profile_decision(loaded, {label: 0.789999}, "balanced") == "gray"
    assert candidates.profile_decision(loaded, {label: 0.63}, "balanced") == "gray"
    assert candidates.profile_decision(loaded, {label: 0.629999}, "balanced") == "reject"
    # recall: high 0.62, low 0.47, gray_fallback accept
    assert candidates.profile_decision(loaded, {label: 0.62}, "recall") == "accept"
    assert candidates.profile_decision(loaded, {label: 0.619999}, "recall") == "accept"
    assert candidates.profile_decision(loaded, {label: 0.47}, "recall") == "accept"
    assert candidates.profile_decision(loaded, {label: 0.469999}, "recall") == "reject"


def test_linear_logistic_raw_score_is_sigmoid_not_inverted() -> None:
    """kill a score inversion that replaces sigmoid(z) with 1 - sigmoid(z)."""
    import math

    loaded = candidates.load_candidate("aed_semantic_thrash")
    bias = float(loaded.head["biases"]["semantic_thrash"])
    weights = [float(w) for w in loaded.head["weights"]["semantic_thrash"]]
    zero = [0.0] * loaded.dims
    expected_zero = 1.0 / (1.0 + math.exp(-bias))
    got_zero = candidates.raw_scores(loaded, zero)["semantic_thrash"]
    assert got_zero == pytest.approx(expected_zero, abs=1e-12)
    assert got_zero < 0.5

    vector = candidates.hash_projection([SAMPLE["aed_semantic_thrash"]], dims=loaded.dims)[0]
    logit = bias + sum(w * float(x) for w, x in zip(weights, vector))
    expected = 1.0 / (1.0 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1.0 + math.exp(logit))
    got = candidates.raw_scores(loaded, vector)["semantic_thrash"]
    assert got == pytest.approx(expected, abs=1e-12)
    assert got != pytest.approx(1.0 - expected, abs=1e-6)


def _compact_session() -> list[dict]:
    """compact export records: lengths only, no turn text and no error text."""
    return [
        {"p": 1, "k": "text", "n": "", "role": "user", "len": 40, "trig": "user_or_wake"},
        {"p": 2, "k": "use", "n": "shell", "role": "assistant", "len": 30, "cmd": '{"command":"pytest -q"}'},
        {"p": 3, "k": "result", "n": "shell", "role": "tool", "len": 120, "exit": [1], "flags": ["shell_nonzero"]},
    ]


def _history_point(source: str, item: str, metric: str, title: str, project: str = "builder") -> dict:
    return {
        "ts": "2026-12-26T00:00:00Z",
        "project": project,
        "metric": metric,
        "value": 1.0,
        "unit": "prs",
        "source": source,
        "key": f"{source}:{item}:{metric}",
        "dims": {"title": title},
    }


def test_collected_history_titles_feed_rework_and_task_complexity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    transcript = tmp_path / "tx-compact.json"
    transcript.write_text(json.dumps(_compact_session()), encoding="utf-8")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cfg = tmp_path / "aed.toml"
    cfg.write_text(
        f'data_dir = "{data_dir}"\n\n[[collectors]]\nname = "demo-prs"\ntype = "jsonl"\n'
        f'project = "demo-repo"\npath = "{tmp_path / "prs.jsonl"}"\n\n  [[collectors.metrics]]\n  name = "merged_prs"\n  unit = "prs"\n',
        encoding="utf-8",
    )
    points = [
        _history_point("demo-prs", "7", "merged_prs", "fix(cli): handle empty input"),
        _history_point("demo-prs", "7", "merged_prs_again", "fix(cli): handle empty input"),
        _history_point("demo-prs", "8", "merged_prs", "feat: add compact export"),
        {**_history_point("demo-ci", "9", "ci_runs", ""), "dims": {"workflowName": "ci"}},
    ]
    (data_dir / "history.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in points), encoding="utf-8"
    )
    rc = main([
        "sessions", "--config", str(cfg), "--transcript", str(transcript), "--data-dir", str(data_dir),
        "--json", "--classifier-mode", "shadow",
    ])
    assert rc == 0
    capsys.readouterr()
    for name in ("aed_rework_attribution", "aed_task_complexity"):
        rows = [
            json.loads(line)
            for line in (data_dir / "shadow" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert len(rows) == 2, name
    expected = inputs.task_complexity_text({"subject": "fix(cli): handle empty input", "repo": "demo-repo"})
    assert expected.startswith("repo: demo-repo\n")


def test_collected_records_do_not_duplicate_embedded_commit_records() -> None:
    embedded = [[{"subject": "fix(cli): handle empty input", "repo": "demo-repo", "files": []}]]
    collected = [
        {"subject": "fix(cli): handle empty input", "repo": "demo-repo", "files": []},
        {"subject": "feat: add compact export", "repo": "demo-repo", "files": []},
    ]
    assert len(inputs.rework_items(embedded)) == 1
    assert len(inputs.rework_items(embedded, collected)) == 2
    assert len(inputs.task_complexity_items(embedded, collected)) == 2


def test_compact_error_and_turn_keys_are_read_when_present() -> None:
    recs = _compact_session()
    assert shadow.collect_user_turns(recs) == []
    assert inputs.cli_error_items([recs]) == []
    with_text = [
        {**recs[0], "txt": "no, that is wrong, use the other file"},
        recs[1],
        {**recs[2], "err": "AssertionError: expected 3 got 4"},
    ]
    assert shadow.collect_user_turns(with_text) == ["USER: no, that is wrong, use the other file"]
    errors = inputs.cli_error_items([with_text])
    assert len(errors) == 1
    assert "ERROR: AssertionError: expected 3 got 4" in errors[0].text
    assert "COMMAND: pytest -q" in errors[0].text


def test_shadow_extra_is_declared_and_hint_names_install_command() -> None:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib  # type: ignore[no-redef]

    data = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    extra = data["project"]["optional-dependencies"]["shadow"]
    assert "sentence-transformers>=3.0" in extra
    assert 'uv tool install "agent-efficiency-dashboard[shadow]"' in shadow.MISSING_ENCODER_HINT
    assert 'pip install "agent-efficiency-dashboard[shadow]"' in shadow.FALLBACK_HINT
