"""Strict multiline-aware CSV loading, stable identity and separate model/provenance views."""

import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import pandas as pd

from .contracts import canonical_digest, canonical_json
from .integrity import SOURCE_SPECS, verify_file
from .labels import LABEL_MAPPING, simplify_label

COLUMNS = ("UserName", "ScreenName", "Location", "TweetAt", "OriginalTweet", "Sentiment")
ROLES = ("development", "external")


def sample_id(source_sha256: str, role: str, ordinal: int) -> str:
    if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", source_sha256):
        raise ValueError("Source SHA-256 must contain 64 hexadecimal characters")
    if role not in ROLES or type(ordinal) is not int or not 1 <= ordinal < 2**64:
        raise ValueError("Invalid source role or original one-based ordinal")
    return canonical_digest(["sample-v1", source_sha256.lower(), role, ordinal])


@dataclass(frozen=True)
class InputRecord:
    sample_id: str
    raw_text: str | None


@dataclass(frozen=True)
class DevelopmentRecord:
    sample_id: str
    row_ordinal: int
    raw_text: str | None
    original_label: str | None
    simple_label: str | None
    label_id: int | None
    invalid_reason: str | None


@dataclass
class RawDataset:
    frame: pd.DataFrame
    source_role: str
    source_sha256: str
    source_bytes: int

    def model_frame(self) -> pd.DataFrame:
        # Selection precedes missing-value decisions. Metadata never becomes a feature.
        return self.frame.loc[:, ["OriginalTweet", "Sentiment"]].rename(
            columns={"OriginalTweet": "Text", "Sentiment": "Label"}).copy()

    def input_records(self) -> list[InputRecord]:
        return [InputRecord(sample_id(self.source_sha256, self.source_role, ordinal),
                            None if pd.isna(text) else text)
                for ordinal, text in enumerate(self.frame["OriginalTweet"], 1)]

    def source_metadata(self) -> dict:
        return {"role": self.source_role, "sha256": self.source_sha256, "bytes": self.source_bytes,
                "rows": len(self.frame), "encoding": "ISO-8859-1", "columns": list(COLUMNS)}


def load_dataset(path: Path, role: str, expected: tuple[int, str]) -> RawDataset:
    if role not in ROLES:
        raise ValueError("Unknown source role")
    verify_file(path, *expected)
    count = 0
    strict_digest = hashlib.sha256()
    with path.open("r", encoding="ISO-8859-1", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, [])) != COLUMNS:
            raise ValueError("Source header differs from the exact six-column schema")
        for ordinal, row in enumerate(reader, 1):
            if len(row) != len(COLUMNS):
                raise ValueError(f"Malformed CSV record at original ordinal {ordinal}")
            strict_digest.update((canonical_json(row) + "\n").encode("utf-8"))
            count += 1
    frame = pd.read_csv(path, encoding="ISO-8859-1", dtype="string", na_filter=False,
                        skip_blank_lines=False, on_bad_lines="error")
    if tuple(frame.columns) != COLUMNS or len(frame) != count:
        raise ValueError("Strict CSV and pandas parser disagree")
    pandas_digest = hashlib.sha256()
    for row in frame.itertuples(index=False, name=None):
        pandas_digest.update((canonical_json(list(row)) + "\n").encode("utf-8"))
    if strict_digest.digest() != pandas_digest.digest():
        raise ValueError("Strict CSV and pandas field contents disagree")
    # Empty fields are missing; literal NA-like text remains raw text, not invented nulls.
    frame = frame.replace("", pd.NA)
    verify_file(path, *expected)
    return RawDataset(frame, role, expected[1].lower(), expected[0])


def load_originals(root: Path) -> tuple[RawDataset, RawDataset]:
    return (load_dataset(root / "Corona_NLP_train.csv", "development", SOURCE_SPECS["Corona_NLP_train.csv"]),
            load_dataset(root / "Corona_NLP_test.csv", "external", SOURCE_SPECS["Corona_NLP_test.csv"]))


def prepare_development(dataset: RawDataset) -> list[DevelopmentRecord]:
    if dataset.source_role != "development":
        raise ValueError("External labels cannot enter development preparation")
    result = []
    selected = dataset.model_frame()
    for ordinal, (text, label) in enumerate(selected.itertuples(index=False, name=None), 1):
        text = None if pd.isna(text) else text
        label = None if pd.isna(label) else label
        if label is not None and label.strip() and label not in LABEL_MAPPING and label != "Irrelevant":
            raise ValueError(f"Unexpected development label at original ordinal {ordinal}")
        reason = ("missing_text" if text is None else "missing_label" if label is None else
                  "empty_label" if not label.strip() else "irrelevant" if label == "Irrelevant" else
                  "empty_text" if not text.strip() else None)
        simple, label_id = simplify_label(label) if label in LABEL_MAPPING else (None, None)
        result.append(DevelopmentRecord(sample_id(dataset.source_sha256, "development", ordinal), ordinal,
                                        text, label, simple, label_id, reason))
    return result
