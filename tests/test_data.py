import csv
import hashlib

import pandas as pd
import pytest

from src.data import COLUMNS, RawDataset, load_dataset, prepare_development, sample_id


def source(tmp_path, rows, header=COLUMNS):
    path = tmp_path / "synthetic.csv"
    with path.open("w", encoding="ISO-8859-1", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    data = path.read_bytes()
    return path, (len(data), hashlib.sha256(data).hexdigest())


def raw(rows):
    return RawDataset(pd.DataFrame(rows, columns=COLUMNS).astype("string"), "development", "a" * 64, 0)


def test_multiline_latin1_and_selected_missingness(tmp_path):
    path, expected = source(tmp_path, [[1, 2, "", "date", "caf\u00e9\nsecond line, quoted", "Negative"]])
    loaded = load_dataset(path, "development", expected)
    assert loaded.frame.shape == (1, 6)
    assert loaded.frame.OriginalTweet.iloc[0] == "caf\u00e9\nsecond line, quoted"
    assert loaded.frame.Location.isna().all()
    assert list(loaded.model_frame()) == ["Text", "Label"]
    assert prepare_development(loaded)[0].invalid_reason is None


@pytest.mark.parametrize("header", [COLUMNS[:-1], COLUMNS + ("extra",), COLUMNS[:-1] + ("OriginalTweet",), tuple(reversed(COLUMNS))])
def test_schema_drift_rejected(tmp_path, header):
    path, expected = source(tmp_path, [], header)
    with pytest.raises(ValueError, match="schema"):
        load_dataset(path, "development", expected)


@pytest.mark.parametrize("row", [[1, 2], [1, 2, 3, 4, 5, 6, 7]])
def test_bad_record_width_rejected(tmp_path, row):
    path, expected = source(tmp_path, [row])
    with pytest.raises(ValueError, match="Malformed"):
        load_dataset(path, "development", expected)


def test_unclosed_quote_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    data = (",".join(COLUMNS) + '\n1,2,place,date,"unclosed,Negative\n').encode("ISO-8859-1")
    path.write_bytes(data)
    with pytest.raises(csv.Error):
        load_dataset(path, "development", (len(data), hashlib.sha256(data).hexdigest()))


def test_digest_gate_precedes_parsing(tmp_path):
    path, expected = source(tmp_path, [])
    with pytest.raises(ValueError, match="integrity"):
        load_dataset(path, "development", (expected[0], "0" * 64))


def test_literal_na_text_is_preserved(tmp_path):
    path, expected = source(tmp_path, [[1, 2, "", "date", "NA", "Neutral"]])
    assert load_dataset(path, "development", expected).input_records()[0].raw_text == "NA"


@pytest.mark.parametrize("text,label,reason", [(None, "Positive", "missing_text"), ("text", None, "missing_label"),
    (" \t", "Negative", "empty_text"), ("text", "  ", "empty_label"), ("text", "Irrelevant", "irrelevant")])
def test_required_field_exclusion_reasons(text, label, reason):
    records = prepare_development(raw([[1, 2, None, "date", text, label]]))
    assert records[0].invalid_reason == reason


def test_unknown_label_not_hidden_by_missing_text():
    with pytest.raises(ValueError, match="Unexpected"):
        prepare_development(raw([[1, 2, None, "date", None, "Surprise"]]))


def test_external_cannot_be_prepared_for_development():
    dataset = raw([])
    dataset.source_role = "external"
    with pytest.raises(ValueError, match="External"):
        prepare_development(dataset)


def test_identity_known_encoding_and_sensitivity():
    expected = hashlib.sha256(('["sample-v1","' + "a" * 64 + '","development",1]').encode()).hexdigest()
    assert sample_id("A" * 64, "development", 1) == expected
    assert len({expected, sample_id("b" * 64, "development", 1), sample_id("a" * 64, "external", 1),
                sample_id("a" * 64, "development", 2)}) == 4


@pytest.mark.parametrize("digest,role,ordinal", [("x", "development", 1), ("a"*64, "unknown", 1),
    ("a"*64, "development", 0), ("a"*64, "development", True), ("a"*64, "development", 2**64)])
def test_invalid_identity(digest, role, ordinal):
    with pytest.raises(ValueError):
        sample_id(digest, role, ordinal)
