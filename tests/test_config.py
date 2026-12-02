import json
from pathlib import Path

import pytest

from src.config import PROJECT_ROOT, load_config, resolve_project_path


def test_project_paths_ignore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config.path("raw_data") == PROJECT_ROOT / "data/raw"
    assert config.seed == 42
    with pytest.raises(TypeError):
        config.paths["raw_data"] = "other"


@pytest.mark.parametrize("path", ["", "../outside", "a/../../outside", "C:\\outside", "/outside", "\\\\server\\share", 42])
def test_unsafe_paths(path):
    with pytest.raises(ValueError):
        resolve_project_path(path)


@pytest.mark.parametrize("field,value", [
    ("seed", True), ("seed", 43), ("schema_version", 2), ("schema_version", True),
    ("labels", ["Positive", "Neutral", "Negative"]), ("max_input_characters", -1),
    ("max_input_bytes", True),
    ("unknown", 1), ("paths", {"raw_data": "data/raw"}),
])
def test_invalid_config(tmp_path, field, value):
    data = load_config().as_dict()
    data[field] = value
    target = tmp_path / "bad.json"
    target.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(target)


def test_missing_and_duplicate_keys(tmp_path):
    target = tmp_path / "bad.json"
    target.write_text('{}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(target)
    target.write_text('{"seed":42,"seed":43}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_config(target)


def test_path_symlink_escape(tmp_path):
    link = tmp_path / "escape"
    try:
        link.symlink_to(tmp_path.parent, target_is_directory=True)
    except OSError:
        # Windows often requires a privilege for creating symlinks; use a real path test there.
        with pytest.raises(ValueError):
            resolve_project_path("../outside", tmp_path)
    else:
        with pytest.raises(ValueError):
            resolve_project_path("escape/outside", tmp_path)
