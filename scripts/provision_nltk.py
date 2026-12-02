"""Explicit resource setup; never invoked from inference or imports."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

from src.config import PROJECT_ROOT, load_config

RESOURCE_IDS = ("stopwords", "wordnet", "averaged_perceptron_tagger_eng")
MANIFEST = PROJECT_ROOT / "reports/manifests/environment/resource_manifest.json"


def file_inventory(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def verify_resources() -> dict:
    import nltk
    from nltk.corpus import stopwords, wordnet
    root = load_config().path("nltk_data")
    if not MANIFEST.is_file():
        raise FileNotFoundError("Run python -m scripts.provision_nltk explicitly first")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["nltk_version"] != importlib.metadata.version("nltk"):
        raise ValueError("NLTK version differs from resource manifest")
    if manifest["files"] != file_inventory(root):
        raise ValueError("NLTK resource inventory/hash mismatch; explicit setup review required")
    nltk.data.path[:] = [str(root)]
    assert "the" in stopwords.words("english")
    assert wordnet.morphy("dogs") == "dog"
    assert nltk.pos_tag(["dogs"])[0][1]
    return manifest


def provision() -> dict:
    import nltk
    root = load_config().path("nltk_data")
    locked = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else None
    if locked and file_inventory(root):
        return verify_resources()
    root.mkdir(parents=True, exist_ok=True)
    downloader = nltk.downloader.Downloader(download_dir=str(root))
    packages = []
    for name in RESOURCE_IDS:
        info = downloader.info(name)
        if not info.url.startswith("https://raw.githubusercontent.com/nltk/nltk_data/"):
            raise ValueError("Resource URL is outside the approved official NLTK data source")
        if not downloader.download(name, quiet=True, raise_on_error=True):
            raise RuntimeError(f"Resource setup failed: {name}")
        packages.append({"id": name, "url": info.url,
                         "license": getattr(info, "license", "See resource README/license"),
                         "subdir": info.subdir})
    manifest = {"schema_version": 1, "nltk_version": importlib.metadata.version("nltk"),
                "resources": packages, "files": file_inventory(root)}
    if locked:
        if manifest["files"] != locked["files"] or manifest["nltk_version"] != locked["nltk_version"]:
            raise ValueError("Downloaded resources differ from committed manifest; review required")
    else:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    verify_resources()
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify offline; never download")
    args = parser.parse_args()
    result = verify_resources() if args.check else provision()
    print(f"NLTK_PASS {len(result['resources'])} resources; {len(result['files'])} hashed files")
