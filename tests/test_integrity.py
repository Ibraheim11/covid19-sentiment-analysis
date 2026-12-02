import hashlib

import pytest

from src.integrity import discover_dataset, verify_file


def test_integrity_tamper_detection(tmp_path):
    path = tmp_path / "synthetic.txt"
    path.write_bytes(b"synthetic fixture")
    expected = hashlib.sha256(b"synthetic fixture").hexdigest()
    assert verify_file(path, 17, expected) == expected
    path.write_bytes(b"tampered fixture!")
    with pytest.raises(ValueError, match="integrity"):
        verify_file(path, 17, expected)


def test_discovery_never_silently_falls_back(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_dataset("Corona_NLP_train.csv", tmp_path, "raw")
    with pytest.raises(ValueError):
        discover_dataset("../Corona_NLP_train.csv", tmp_path)
    with pytest.raises(ValueError):
        discover_dataset("Corona_NLP_train.csv", tmp_path, "auto")
