from pathlib import Path

import pytest

from scripts.audit_data import jsonl_bytes, read_jsonl, write_verified
from src.eda import length_statistics


def test_independent_length_statistics():
    result = length_statistics(["a b", "longer"])
    assert result["characters"]["mean"] == 4.5
    assert result["characters"]["median"] == 4.5
    assert result["characters"]["std_sample"] == pytest.approx(2.12132034356)
    assert result["whitespace_words"]["mean"] == 1.5
    assert length_statistics([])["characters"]["count"] == 0


def test_audit_missing_and_whitespace_empty_are_distinct():
    import pandas as pd
    from src.data import COLUMNS, RawDataset
    from src.eda import source_audit
    frame = pd.DataFrame([[1, 2, None, "date", text, "Neutral"] for text in (None, "  ", "valid")],
                         columns=COLUMNS).astype("string")
    audit = source_audit(RawDataset(frame, "development", "a"*64, 0))
    assert audit["missing_selected_rows"] == 1
    assert audit["empty_text_rows"] == 1


def test_manifests_are_utf8_lf_deterministic_and_refuse_conflicts(tmp_path):
    payload = jsonl_bytes([{"z": "caf\u00e9", "a": 1}])
    assert payload == '{"a":1,"z":"caf\u00e9"}\n'.encode("utf-8")
    path = tmp_path / "private.jsonl"
    write_verified(path, payload)
    write_verified(path, payload)
    with pytest.raises(ValueError, match="Conflicting"):
        write_verified(path, b"changed")
    assert path.read_bytes() == payload


def test_jsonl_unicode_separators_are_not_record_boundaries(tmp_path):
    record = {"raw_text": "one\u0085two\u2028three\nquoted newline"}
    path = tmp_path / "unicode.jsonl"
    write_verified(path, jsonl_bytes([record]))
    assert list(read_jsonl(path)) == [record]


def test_pipeline_private_lineage_external_completeness_and_rerun(tmp_path, monkeypatch):
    import hashlib
    import json
    import pandas as pd
    from scripts.audit_data import run_pipeline
    from src.contracts import canonical_digest
    from src.data import COLUMNS, RawDataset
    dev = RawDataset(pd.DataFrame([
        [1, 2, None, "date", "alpha beta", "Positive"],
        [1, 2, None, "date", "alpha\tbeta", "Extremely Positive"],
        [1, 2, None, "date", "overlap", "Neutral"],
        [1, 2, None, "date", None, "Negative"],
    ], columns=COLUMNS).astype("string"), "development", "a"*64, 123)
    ext = RawDataset(pd.DataFrame([
        [1, 2, None, "date", "overlap", "unread external label"],
        [1, 2, None, "date", None, None],
    ], columns=COLUMNS).astype("string"), "external", "b"*64, 123)
    monkeypatch.setattr("scripts.audit_data.verify_originals", lambda _: None)
    monkeypatch.setattr("scripts.audit_data.load_originals", lambda _: (dev, ext))
    first = run_pipeline(tmp_path, figures=False)
    private = tmp_path / "data/processed" / first["dataset_id"]
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in private.iterdir()}
    second = run_pipeline(tmp_path, figures=False)
    assert first["manifest"] == second["manifest"]
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in private.iterdir()}
    rows = [json.loads(line) for line in (private / "external_inputs.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[1]["input_status"] == "missing_text"
    assert all(set(row) == {"sample_id", "raw_text", "input_status"} for row in rows)
    eligible = json.loads((private / "eligible.jsonl").read_text())
    assert eligible["row_ordinal"] == 1 and eligible["raw_text"] == "alpha beta"
    assert first["statistics"]["policy"]["primary_reasons"] == {"duplicate_excess": 1, "external_overlap": 1, "missing_text": 1}
    payload = dict(first["manifest"])
    checksum = payload.pop("payload_sha256")
    assert canonical_digest(payload) == checksum
