"""Lightweight documentation/tracking checks; private source checks are explicit."""

import argparse
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

from src.config import PROJECT_ROOT, load_config
from src.integrity import SOURCE_SPECS, verify_originals


def check_project(sources: bool = False) -> None:
    root = PROJECT_ROOT
    config = load_config()
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    forbidden = set(SOURCE_SPECS) | {"docs/environment_audit.md"}
    assert not forbidden.intersection(tracked), "Private source/audit is tracked"
    for name in forbidden | {".venv/probe", ".env", "saved_models/probe/model.safetensors"}:
        assert subprocess.run(["git", "check-ignore", "-q", "--", name], cwd=root).returncode == 0, name
    files = [root / "README.md", root / "AGENTS.md"] + sorted(
        p for p in (root / "docs").glob("*.md") if p.name != "environment_audit.md")
    links = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "\x00" not in text
        assert len(re.findall(r"^# ", text, re.M)) == 1, path.name
        assert len(re.findall(r"^```", text, re.M)) % 2 == 0, path.name
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
            parsed = urlsplit(target.strip("<>"))
            if parsed.scheme or not parsed.path:
                continue
            dest = (path.parent / unquote(parsed.path)).resolve()
            assert dest.exists(), (path.name, target)
            assert dest.relative_to(root).as_posix() not in forbidden, (path.name, target)
            links += 1
    matrix = (root / "docs/requirements_traceability_matrix.md").read_text(encoding="utf-8")
    rows = [line for line in matrix.splitlines() if re.match(r"\| A-[A-Z0-9]+-\d{3} \|", line)]
    assert len(rows) == len({row.split("|")[1].strip() for row in rows}) == 147
    decisions = (root / "docs/preliminary_decisions.md").read_text(encoding="utf-8")
    assert len(set(re.findall(r"DEC-\d{3}", decisions))) == 25
    if sources:
        verify_originals()
    print(f"PROJECT_PASS {len(files)} Markdown files; {links} links; 147 requirements; 25 decisions; config {config.digest}")
    if sources:
        print("SOURCE_PASS 3/3 original sizes and SHA-256 match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true", help="Require and hash the private local originals")
    check_project(parser.parse_args().sources)
