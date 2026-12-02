"""Framework-independent canonical identities and label constants."""

import hashlib
import json
from types import MappingProxyType

LABELS = ("Negative", "Neutral", "Positive")
LABEL_TO_ID = MappingProxyType({label: index for index, label in enumerate(LABELS)})
SCHEMA_VERSION = 1


def canonical_json(value: object) -> str:
    """Reject nonfinite numbers and non-JSON records; preserve Unicode explicitly."""
    def validate(item: object) -> None:
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise ValueError("Canonical JSON keys must be strings")
            for child in item.values():
                validate(child)
        elif isinstance(item, list):
            for child in item:
                validate(child)
        elif item is not None and type(item) not in (str, int, float, bool):
            raise ValueError("Canonical JSON requires JSON-compatible values")
    validate(value)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def canonical_digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
