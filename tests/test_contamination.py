from dataclasses import asdict

import pytest

from src.contamination import apply_whitespace_policy, whitespace_key
from src.contracts import canonical_digest
from src.data import DevelopmentRecord, InputRecord, sample_id
from src.labels import simplify_label


def record(ordinal, text, label="Positive", reason=None):
    simple, index = simplify_label(label)
    return DevelopmentRecord(sample_id("a"*64, "development", ordinal), ordinal, text, label, simple, index, reason)


def external(ordinal, text):
    return InputRecord(sample_id("b"*64, "external", ordinal), text)


def test_agreeing_normalized_group_keeps_minimum_original_ordinal():
    rows = [record(3, "Alpha\n Beta", "Extremely Positive"), record(1, "Alpha Beta"), record(2, "Alpha\u00a0Beta")]
    result = apply_whitespace_policy(rows, [])
    assert [r.row_ordinal for r in result.eligible] == [1]
    assert result.diagnostics["duplicate_excess_rows"] == 2
    assert result.groups[0]["original_labels"] == ["Extremely Positive", "Positive"]
    assert all(r["retained_representative_id"] == rows[1].sample_id for r in result.exclusions)


def test_conflict_quarantines_whole_group_before_external_or_duplicates():
    rows = [record(1, "same text", "Negative"), record(2, "same\ttext", "Positive"), record(3, "same text", "Positive")]
    result = apply_whitespace_policy(rows, [external(1, "same\ntext")])
    assert not result.eligible
    assert {r["primary_reason"] for r in result.exclusions} == {"label_conflict"}
    assert all("external_overlap" in r["secondary_flags"] for r in result.exclusions)
    assert result.diagnostics["conflicting_groups"] == 1


def test_external_overlap_excludes_all_group_members_and_preserves_external():
    rows = [record(1, "same text"), record(2, "same\ttext"), record(3, "unique")]
    ext = [external(1, "same text"), external(2, None), external(3, " ")]
    original = list(ext)
    result = apply_whitespace_policy(rows, ext)
    assert [r.row_ordinal for r in result.eligible] == [3]
    assert [r["primary_reason"] for r in result.exclusions] == ["external_overlap"]*2
    assert result.diagnostics["external_rows"] == 3 and ext == original
    assert result.diagnostics["external_input_status"] == {"ready": 1, "missing_text": 1, "empty_text": 1}


def test_case_and_punctuation_preserved():
    result = apply_whitespace_policy([record(1, "Text!"), record(2, "text!"), record(3, "Text")], [])
    assert len(result.eligible) == 3
    assert whitespace_key(" a\u2003b\r\n") == "a b"


def test_shuffle_does_not_change_manifest_or_identity():
    rows = [record(1, "one two"), record(2, "one\ttwo"), record(3, "separate")]
    first = apply_whitespace_policy(rows, [external(1, "other")])
    second = apply_whitespace_policy(list(reversed(rows)), [external(1, "other")])
    assert canonical_digest(asdict(first)) == canonical_digest(asdict(second))


def test_external_label_interface_rejected():
    with pytest.raises(TypeError):
        apply_whitespace_policy([record(1, "text")], [{"sample_id": "x", "raw_text": "text", "label": "Negative"}])


def test_duplicate_ids_fail():
    row = record(1, "text")
    with pytest.raises(ValueError, match="unique"):
        apply_whitespace_policy([row, row], [])


def test_fingerprint_collision_fails(monkeypatch):
    monkeypatch.setattr("src.contamination.fingerprint", lambda _: "fixed")
    with pytest.raises(ValueError, match="collision"):
        apply_whitespace_policy([record(1, "different")], [external(1, "another")])
