"""Strict, immutable configuration and repository-relative paths; no framework imports."""

from dataclasses import dataclass
import json
from pathlib import Path, PureWindowsPath
from types import MappingProxyType
from typing import Mapping

from .contracts import LABELS, SCHEMA_VERSION, canonical_digest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = frozenset({"raw_data", "processed_data", "nltk_data", "saved_models", "reports", "runtime"})


def resolve_project_path(relative: str, root: Path = PROJECT_ROOT) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("Path must be a nonempty project-relative string")
    windows = PureWindowsPath(relative)
    if Path(relative).is_absolute() or windows.drive or windows.root or ".." in windows.parts:
        raise ValueError("Absolute paths and traversal are forbidden")
    base = root.resolve()
    result = base.joinpath(*windows.parts).resolve()
    if not result.is_relative_to(base):
        raise ValueError("Path escapes the project root")
    return result


@dataclass(frozen=True)
class RunConfig:
    schema_version: int
    seed: int
    labels: tuple[str, ...]
    paths: Mapping[str, str]
    max_input_characters: int
    max_input_bytes: int

    def as_dict(self) -> dict:
        return {"schema_version": self.schema_version, "seed": self.seed,
                "labels": list(self.labels), "paths": dict(self.paths),
                "max_input_characters": self.max_input_characters,
                "max_input_bytes": self.max_input_bytes}

    @property
    def digest(self) -> str:
        return canonical_digest(self.as_dict())

    def path(self, name: str, root: Path = PROJECT_ROOT) -> Path:
        return resolve_project_path(self.paths[name], root)


def load_config(path: Path | None = None) -> RunConfig:
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate configuration key: {key}")
            result[key] = value
        return result

    data = json.loads((path or PROJECT_ROOT / "configs/base.json").read_text(encoding="utf-8"),
                      object_pairs_hook=unique_pairs)
    keys = {"schema_version", "seed", "labels", "paths", "max_input_characters", "max_input_bytes"}
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError("Missing or unknown configuration keys")
    if type(data["schema_version"]) is not int or data["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported schema version")
    if type(data["seed"]) is not int or data["seed"] != 42:
        raise ValueError("The accepted project seed is 42")
    if data["labels"] != list(LABELS):
        raise ValueError("Canonical label order is required")
    if type(data["max_input_characters"]) is not int or data["max_input_characters"] != 10000:
        raise ValueError("The accepted input bound is 10000 characters")
    if type(data["max_input_bytes"]) is not int or data["max_input_bytes"] != 40000:
        raise ValueError("The accepted UTF-8 input bound is 40000 bytes")
    paths = data["paths"]
    if not isinstance(paths, dict) or set(paths) != PATH_KEYS:
        raise ValueError("Missing or unknown path keys")
    for value in paths.values():
        resolve_project_path(value)
    return RunConfig(data["schema_version"], data["seed"], tuple(data["labels"]),
                     MappingProxyType(dict(paths)), data["max_input_characters"], data["max_input_bytes"])
