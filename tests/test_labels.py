import pytest

from src.labels import simplify_label


@pytest.mark.parametrize("original,simple,index", [("Extremely Negative", "Negative", 0), ("Negative", "Negative", 0),
    ("Neutral", "Neutral", 1), ("Positive", "Positive", 2), ("Extremely Positive", "Positive", 2)])
def test_explicit_mapping(original, simple, index):
    assert simplify_label(original) == (simple, index)


@pytest.mark.parametrize("label", [None, "Irrelevant", "Unknown", "negative", " Negative "])
def test_no_fallback_labels(label):
    with pytest.raises(ValueError):
        simplify_label(label)
