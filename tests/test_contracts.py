import hashlib
import math

import pytest

from src.contracts import LABELS, LABEL_TO_ID, canonical_digest, canonical_json


def test_label_order():
    assert LABELS == ("Negative", "Neutral", "Positive")
    assert dict(LABEL_TO_ID) == {"Negative": 0, "Neutral": 1, "Positive": 2}


def test_canonical_known_bytes():
    expected = '{"a":[1,true,null],"z":"é"}'
    value = {"z": "é", "a": [1, True, None]}
    assert canonical_json(value) == expected
    assert canonical_digest(value) == hashlib.sha256(expected.encode("utf-8")).hexdigest()
    assert canonical_digest(value) == canonical_digest({"a": [1, True, None], "z": "é"})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, {1: "bad"}, (1, 2), b"bytes"])
def test_non_json_rejected(value):
    with pytest.raises((ValueError, TypeError)):
        canonical_json(value)
