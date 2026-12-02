"""Declared label simplification; unknown labels never become fallback classes."""

from types import MappingProxyType

from .contracts import LABEL_TO_ID

LABEL_MAPPING = MappingProxyType({
    "Extremely Negative": "Negative", "Negative": "Negative", "Neutral": "Neutral",
    "Positive": "Positive", "Extremely Positive": "Positive",
})
ORIGINAL_LABELS = tuple(LABEL_MAPPING)


def simplify_label(value: str) -> tuple[str, int]:
    if not isinstance(value, str) or value not in LABEL_MAPPING:
        raise ValueError("Unexpected sentiment label")
    simple = LABEL_MAPPING[value]
    return simple, LABEL_TO_ID[simple]
