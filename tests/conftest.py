"""Keep disposable test files inside the verified project runtime directory."""

import os

from src.config import PROJECT_ROOT


def pytest_configure(config):
    root = (PROJECT_ROOT / ".runtime/pytest-tmp").resolve()
    if not root.is_relative_to(PROJECT_ROOT):
        raise ValueError("Test temporary directory must remain inside the project")
    root.mkdir(parents=True, exist_ok=True)
    os.environ["PYTEST_DEBUG_TEMPROOT"] = str(root)
