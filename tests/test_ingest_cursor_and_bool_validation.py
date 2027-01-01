"""regression tests for ingest cursor isolation and strict boolean fields."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    path.write_bytes((complete + partial[:-3]).encode("utf-8"))
    ingester = JsonlIngestAdapter(record_kind="outcome")
    first = ingester.ingest(path)
    assert [rec.id for rec in first.records] == ["p-1"]
    assert first.cursor["offset"] == len(complete.encode("utf-8"))
    with path.open("ab") as fh:
        fh.write(partial[-3:].encode("utf-8"))
    second = ingester.ingest(path, cursor=first.cursor)
    assert [rec.id for rec in second.records] == ["p-2"]
    assert second.cursor["offset"] == path.stat().st_size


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


def _eof_case(kind: str) -> tuple[Any, str, Any, str, str]:
    if kind == "jsonl":
        adapter = JsonlIngestAdapter(record_kind="outcome")
        encode = lambda oid: json.dumps(_outcome(oid), ensure_ascii=False)
        return adapter, "", encode, '{"id":"second","ts":', '"2027-01-01T12:00:00Z","project":"demo","kind":"release","verified":true}'
    if kind == "jsonl_map":
        adapter = JsonlFieldMapIngestAdapter(
            record_kind="outcome",
            field_map={"id": "meta.id", "ts": "ts", "kind": "kind", "verified": "verified"},
            defaults={"project": "demo"},
        )
        encode = lambda oid: json.dumps(
            {"meta": {"id": oid}, "ts": "2027-01-01T12:00:00Z", "kind": "release", "verified": True},
            ensure_ascii=False,
        )
        return adapter, "", encode, '{"meta":{"id":"second"},"ts":', '"2027-01-01T12:00:00Z","kind":"release","verified":true}'
    if kind == "csv":
        adapter = CsvIngestAdapter(record_kind="outcome", defaults={"project": "demo"})
        encode = lambda oid: f"{oid},2027-01-01T12:00:00Z,release,true"
        return adapter, "id,ts,kind,verified\n", encode, 'second,2027-01-01T12:00:00Z,rel', 'ease,"true"'
    adapter = RegexLogIngestAdapter(
        pattern=r"(?P<ts>\S+) id=(?P<id>\S+) kind=(?P<kind>\S+) verified=(?P<verified>\S+)",
        record_kind="outcome",
        defaults={"project": "demo"},
    )
    encode = lambda oid: f"2027-01-01T12:00:00Z id={oid} kind=release verified=true"
    return adapter, "", encode, "2027-01-01T12:00:00Z id=second kind=release", " verified=true"


@pytest.mark.parametrize("kind", ["jsonl", "jsonl_map", "csv", "regex"])
@pytest.mark.parametrize("with_previous", [False, True])
def test_valid_final_record_without_newline_is_ingested(tmp_path: Path, kind: str, with_previous: bool) -> None:
    adapter, header, encode, _, _ = _eof_case(kind)
    path = tmp_path / "input.txt"
    previous = encode("first") + "\n" if with_previous else ""
    path.write_bytes((header + previous + encode("second")).encode("utf-8"))

    first = adapter.ingest(path)
    assert [rec.id for rec in first.records] == (["first", "second"] if with_previous else ["second"])
    assert first.parse_errors == 0
    if kind == "jsonl":
        assert first.cursor["offset"] == path.stat().st_size

    repeated = adapter.ingest(path, cursor=first.cursor)
    assert repeated.records == []

    # a later newline and another record must not duplicate or lose records.
    with path.open("ab") as fh:
        fh.write(("\n" + encode("third")).encode("utf-8"))
    third = adapter.ingest(path, cursor=repeated.cursor)
    assert [rec.id for rec in third.records] == ["third"]
    assert third.parse_errors == 0


@pytest.mark.parametrize("kind", ["jsonl", "jsonl_map", "csv", "regex"])
@pytest.mark.parametrize("newline", [b"", b"\n"])
def test_truncated_final_record_is_ingested_after_completion(tmp_path: Path, kind: str, newline: bytes) -> None:
    adapter, header, encode, truncated, remainder = _eof_case(kind)
    path = tmp_path / "input.txt"
    prefix = (header + encode("first") + "\n").encode("utf-8")
    path.write_bytes(prefix + truncated.encode("utf-8"))

    first = adapter.ingest(path)
    assert [rec.id for rec in first.records] == ["first"]
    assert first.parse_errors == 0
    if kind == "jsonl":
        assert first.cursor["offset"] == len(prefix)

    repeated = adapter.ingest(path, cursor=first.cursor)
    assert repeated.records == []
    assert repeated.parse_errors == 0

    with path.open("ab") as fh:
        fh.write(remainder.encode("utf-8") + newline)
    completed = adapter.ingest(path, cursor=repeated.cursor)
    assert [rec.id for rec in completed.records] == ["second"]
    assert completed.parse_errors == 0
    if kind == "jsonl":
        assert completed.cursor["offset"] == path.stat().st_size


@pytest.mark.parametrize("kind", ["jsonl", "jsonl_map"])
def test_final_unicode_record_without_newline(tmp_path: Path, kind: str) -> None:
    if kind == "jsonl":
        adapter: Any = JsonlIngestAdapter(record_kind="outcome")
    else:
        adapter = JsonlFieldMapIngestAdapter(record_kind="outcome")
    path = tmp_path / "unicode.jsonl"
    row = _outcome("caf\u00e9")
    data = json.dumps(row, ensure_ascii=False).encode("utf-8")
    cut = data.index("\u00e9".encode("utf-8")) + 1
    path.write_bytes(data[:cut])
    first = adapter.ingest(path)
    assert first.records == []
    assert first.parse_errors == 0
    with path.open("ab") as fh:
        fh.write(data[cut:])
    second = adapter.ingest(path, cursor=first.cursor)
    assert [rec.id for rec in second.records] == ["caf\u00e9"]
    if kind == "jsonl":
        assert second.cursor["offset"] == len(data)


@pytest.mark.parametrize(
    "tail",
    [
        'second,2027-01-01T12:00:00Z,release,"true',
        'second,2027-01-01T12:00:00Z,"release\ncontinued,true',
        'second,2027-01-01T12:00:00Z,release,true,extra',
    ],
)
def test_csv_holds_incomplete_final_quoted_or_mismatched_row(tmp_path: Path, tail: str) -> None:
    path = tmp_path / "quoted.csv"
    header = "id,ts,kind,verified\n"
    first_row = "first,2027-01-01T12:00:00Z,release,true\n"
    path.write_bytes((header + first_row + tail).encode("utf-8"))
    adapter = CsvIngestAdapter(record_kind="outcome", defaults={"project": "demo"})
    first = adapter.ingest(path)
    assert [rec.id for rec in first.records] == ["first"]
    assert first.parse_errors == 0


@pytest.mark.parametrize("value", ["release, one", "release\none", 'release "one"'])
def test_csv_ingests_complete_quoted_final_row_without_newline(tmp_path: Path, value: str) -> None:
    import csv
    import io

    path = tmp_path / "quoted.csv"
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "ts", "kind", "verified"])
    writer.writerow(["first", "2027-01-01T12:00:00Z", "release", "true"])
    writer.writerow(["second", "2027-01-01T12:00:00Z", value, "true"])
    path.write_bytes(buf.getvalue().removesuffix("\n").encode("utf-8"))
    adapter = CsvIngestAdapter(record_kind="outcome", defaults={"project": "demo"})
    result = adapter.ingest(path)
    assert [rec.id for rec in result.records] == ["first", "second"]
    assert result.records[-1].kind == value
    assert result.parse_errors == 0


@pytest.mark.parametrize("field_name", ["verified", "reopened_or_reverted"])
@pytest.mark.parametrize("value", [1, 0, 1.0, 0.0])
@pytest.mark.parametrize("mapped", [False, True])
def test_jsonl_map_rejects_numeric_boolean_fields(
    tmp_path: Path, field_name: str, value: object, mapped: bool
) -> None:
    path = tmp_path / "bool.jsonl"
    invalid = _outcome("invalid")
    valid = _outcome("valid")
    if mapped:
        invalid["flag"] = invalid.pop(field_name, False)
        valid["flag"] = valid.get(field_name, False)
        invalid["flag"] = value
        field_map = {
            "id": "id",
            "ts": "ts",
            "kind": "kind",
            "verified": "flag" if field_name == "verified" else "verified",
            field_name: "flag",
        }
    else:
        invalid[field_name] = value
        field_map = {}
    path.write_bytes((json.dumps(invalid) + "\n" + json.dumps(valid) + "\n").encode("utf-8"))
    adapter = JsonlFieldMapIngestAdapter(
        record_kind="outcome", field_map=field_map, defaults={"project": "demo"}
    )
    result = adapter.ingest(path)
    assert [rec.id for rec in result.records] == ["valid"]
    assert result.parse_errors == 1
    assert field_name in result.warnings[0]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, True), (False, False), ("true", True), ("false", False)],
)
def test_jsonl_map_accepts_boolean_values(tmp_path: Path, value: object, expected: bool) -> None:
    path = tmp_path / "bool.jsonl"
    row = _outcome("ok")
    row["verified"] = value
    path.write_bytes(json.dumps(row).encode("utf-8"))
    result = JsonlFieldMapIngestAdapter(record_kind="outcome").ingest(path)
    assert len(result.records) == 1
    assert result.records[0].verified is expected
    assert result.parse_errors == 0


@pytest.mark.parametrize(("kind", "field_name"), [("ci_run", "reused_or_skipped"), ("transcript_turn", "ok"), ("transcript_turn", "compaction_event")])
@pytest.mark.parametrize("value", [0, 1])
def test_jsonl_map_rejects_other_numeric_boolean_fields(tmp_path: Path, kind: str, field_name: str, value: int) -> None:
    path = tmp_path / "bool.jsonl"
    path.write_bytes((json.dumps({field_name: value}) + "\n").encode("utf-8"))
    result = JsonlFieldMapIngestAdapter(record_kind=kind).ingest(path)
    assert result.records == []
    assert result.parse_errors == 1
    assert f"field must be a boolean: {field_name}" in result.warnings[0]


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False)])
def test_text_adapters_accept_boolean_strings(tmp_path: Path, value: str, expected: bool) -> None:
    csv_path = tmp_path / "text.csv"
    csv_path.write_text(f"id,ts,kind,verified\nc-1,2027-01-01T12:00:00Z,release,{value}\n", encoding="utf-8")
    log_path = tmp_path / "text.log"
    log_path.write_text(f"2027-01-01T12:00:00Z id=r-1 kind=release verified={value}\n", encoding="utf-8")
    regex, _, _, _, _ = _eof_case("regex")
    adapters = [
        (CsvIngestAdapter(record_kind="outcome", defaults={"project": "demo"}), csv_path),
        (regex, log_path),
    ]
    for adapter, path in adapters:
        result = adapter.ingest(path)
        assert len(result.records) == 1
        assert result.records[0].verified is expected
