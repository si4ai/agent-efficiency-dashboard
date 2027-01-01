"""regression tests for ingest cursor isolation and strict boolean fields."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent_efficiency_dashboard.adapters.declarative_ingest import (
    CsvIngestAdapter,
    JsonlFieldMapIngestAdapter,
    RegexLogIngestAdapter,
)
from agent_efficiency_dashboard.adapters.ingest import JsonlIngestAdapter
from agent_efficiency_dashboard.cli.main import main
from agent_efficiency_dashboard.schemas.records import OutcomeRecord, SchemaValidationError

T0 = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)


def _outcome(oid: str) -> dict[str, object]:
    return {
        "id": oid,
        "ts": "2027-01-01T12:00:00Z",
        "project": "demo",
        "kind": "release",
        "verified": True,
    }


def _write_jsonl(path: Path, ids: list[str], *, trailing_newline: bool = True) -> None:
    text = "".join(json.dumps(_outcome(oid)) + "\n" for oid in ids)
    if not trailing_newline and text.endswith("\n"):
        text = text[:-1]
    path.write_text(text, encoding="utf-8")


def _ids(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_adhoc_ingest_of_second_file_does_not_reuse_first_cursor(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_dir = tmp_path / "data"
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    _write_jsonl(first, ["a-1", "a-2"])
    _write_jsonl(second, ["b-1", "b-2", "b-3"])
    for path in (first, second):
        assert main([
            "ingest", "--data-dir", str(data_dir), "--type", "jsonl", "--kind", "outcome",
            "--path", str(path), "--project", "demo", "--json",
        ]) == 0
        capsys.readouterr()
    assert _ids(data_dir / "outcomes.jsonl") == ["a-1", "a-2", "b-1", "b-2", "b-3"]
    state = json.loads((data_dir / "ingest_state.json").read_text(encoding="utf-8"))
    assert len([key for key in state if key.startswith("cli-jsonl-")]) == 2


def test_adhoc_csv_and_regex_cursors_are_isolated_by_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_dir = tmp_path / "data"
    csv_a = tmp_path / "a.csv"
    csv_b = tmp_path / "b.csv"
    csv_a.write_text("id,ts,kind,verified\nc-a,2027-01-01T12:00:00Z,release,true\n", encoding="utf-8")
    csv_b.write_text("id,ts,kind,verified\nc-b,2027-01-01T12:00:00Z,release,true\n", encoding="utf-8")
    for path in (csv_a, csv_b):
        assert main([
            "ingest", "--data-dir", str(data_dir), "--type", "csv", "--kind", "outcome",
            "--path", str(path), "--project", "demo", "--json",
        ]) == 0
        capsys.readouterr()
    assert _ids(data_dir / "outcomes.jsonl") == ["c-a", "c-b"]


def test_unfinished_trailing_line_is_held_until_completed(tmp_path: Path) -> None:
    path = tmp_path / "partial.jsonl"
    complete = json.dumps(_outcome("p-1")) + "\n"
    partial = json.dumps(_outcome("p-2"))
    path.write_text(complete + partial, encoding="utf-8")
    ingester = JsonlIngestAdapter(record_kind="outcome")
    first = ingester.ingest(path)
    assert [rec.id for rec in first.records] == ["p-1"]
    assert first.cursor["offset"] == len(complete.encode("utf-8"))
    path.write_text(complete + partial + "\n", encoding="utf-8")
    second = ingester.ingest(path, cursor=first.cursor)
    assert [rec.id for rec in second.records] == ["p-2"]


def test_replaced_larger_file_is_read_from_the_start(tmp_path: Path) -> None:
    path = tmp_path / "replace.jsonl"
    _write_jsonl(path, ["old-1"])
    ingester = JsonlIngestAdapter(record_kind="outcome")
    first = ingester.ingest(path)
    assert [rec.id for rec in first.records] == ["old-1"]
    replacement = tmp_path / "replacement.jsonl"
    _write_jsonl(replacement, ["new-1", "new-2", "new-3"])
    replacement.replace(path)
    second = ingester.ingest(path, cursor=first.cursor)
    assert [rec.id for rec in second.records] == ["new-1", "new-2", "new-3"]


def test_in_place_replacement_with_larger_different_content_is_reread(tmp_path: Path) -> None:
    path = tmp_path / "inplace.jsonl"
    _write_jsonl(path, ["old-1"])
    ingester = JsonlIngestAdapter(record_kind="outcome")
    first = ingester.ingest(path)
    _write_jsonl(path, ["fresh-1", "fresh-2", "fresh-3"])
    second = ingester.ingest(path, cursor=first.cursor)
    assert [rec.id for rec in second.records] == ["fresh-1", "fresh-2", "fresh-3"]


def test_declarative_adapters_hold_unfinished_trailing_line(tmp_path: Path) -> None:
    log_file = tmp_path / "app.log"
    log_file.write_text(
        "2027-01-01T10:00:00Z id=out-1 kind=release verified=true\n"
        "2027-01-01T11:00:00Z id=out-2 kind=release verified=true",
        encoding="utf-8",
    )
    regex_ad = RegexLogIngestAdapter(
        pattern=r"(?P<ts>\S+) id=(?P<id>\S+) kind=(?P<kind>\S+) verified=(?P<verified>\S+)",
        record_kind="outcome",
        defaults={"project": "demo"},
    )
    assert [rec.id for rec in regex_ad.ingest(log_file).records] == ["out-1"]

    csv_file = tmp_path / "rows.csv"
    csv_file.write_text(
        "id,ts,kind,verified\n"
        "c-1,2027-01-01T12:00:00Z,release,true\n"
        "c-2,2027-01-01T12:00:00Z,release,true",
        encoding="utf-8",
    )
    csv_ad = CsvIngestAdapter(record_kind="outcome", defaults={"project": "demo"})
    assert [rec.id for rec in csv_ad.ingest(csv_file).records] == ["c-1"]

    mapped = tmp_path / "mapped.jsonl"
    mapped.write_text(
        json.dumps(_outcome("m-1")) + "\n" + json.dumps(_outcome("m-2")),
        encoding="utf-8",
    )
    map_ad = JsonlFieldMapIngestAdapter(record_kind="outcome", defaults={"project": "demo"})
    assert [rec.id for rec in map_ad.ingest(mapped).records] == ["m-1"]


@pytest.mark.parametrize("value", [None, "false", "true", 1, 0])
def test_outcome_verified_rejects_non_boolean(value: object) -> None:
    payload = _outcome("v-1")
    payload["verified"] = value
    with pytest.raises(SchemaValidationError):
        OutcomeRecord.from_dict(payload)


def test_outcome_verified_missing_is_rejected() -> None:
    payload = _outcome("v-2")
    del payload["verified"]
    with pytest.raises(SchemaValidationError):
        OutcomeRecord.from_dict(payload)


@pytest.mark.parametrize("value", [True, False])
def test_outcome_verified_accepts_booleans(value: bool) -> None:
    payload = _outcome("v-3")
    payload["verified"] = value
    assert OutcomeRecord.from_dict(payload).verified is value
