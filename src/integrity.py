"""Read-only source discovery and byte verification; no CSV parsing or copying."""

import hashlib
from pathlib import Path
from types import MappingProxyType

from .config import PROJECT_ROOT

SOURCE_SPECS = MappingProxyType({
    "NLP Assignment.pdf": (71562, "e2b081c7c0098637d687f35a7878936b34bf81e15819bc27829334258fc2c1d0"),
    "Corona_NLP_train.csv": (10500262, "684ff5f7382c7de2a3beb06fdc8d15520ab982f08b8124254b0c62586d146915"),
    "Corona_NLP_test.csv": (1002494, "73ae36853128f9013c1c44b219ffe61aa7c6b8bc643b1566f97564a454a42dd2"),
})


def verify_file(path: Path, size: int, sha256: str) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if path.stat().st_size != size or actual != sha256:
        raise ValueError(f"Source integrity mismatch: {path.name}")
    return actual


def discover_dataset(name: str, root: Path = PROJECT_ROOT, location: str = "root") -> Path:
    if name not in SOURCE_SPECS or not name.endswith(".csv"):
        raise ValueError("Unknown dataset name")
    if location not in ("root", "raw"):
        raise ValueError("Choose root or raw explicitly; no implicit fallback")
    path = root / name if location == "root" else root / "data/raw" / name
    verify_file(path, *SOURCE_SPECS[name])
    return path


def verify_originals(root: Path = PROJECT_ROOT) -> dict[str, str]:
    return {name: verify_file(root / name, *spec) for name, spec in SOURCE_SPECS.items()}
