"""M2 orchestration: immutable sources -> provisional whitespace audit and development EDA."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from src.config import PROJECT_ROOT
from src.contamination import POLICY_VERSION, apply_whitespace_policy
from src.contracts import canonical_digest, canonical_json
from src.data import load_originals, prepare_development
from src.eda import aggregate_statistics, create_figures
from src.integrity import verify_originals
from src.labels import LABEL_MAPPING


def jsonl_bytes(records) -> bytes:
    return "".join(canonical_json(record) + "\n" for record in records).encode("utf-8")


def read_jsonl(path: Path):
    """Read physical UTF-8 JSONL lines; Unicode text separators remain inside strings."""
    with path.open(encoding="utf-8", newline="") as stream:
        for line in stream:
            yield json.loads(line)


def write_verified(path: Path, content: bytes, allow_update: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != content and not allow_update:
        raise ValueError(f"Conflicting derived output: {path.name}; investigate before overwrite")
    if not path.exists() or allow_update:
        path.write_bytes(content)


def run_pipeline(root: Path = PROJECT_ROOT, figures: bool = True) -> dict:
    verify_originals(root)
    development, external = load_originals(root)
    prepared = prepare_development(development)
    external_inputs = external.input_records()
    result = apply_whitespace_policy(prepared, external_inputs)
    group_by_member = {m["sample_id"]: group["group_id"] for group in result.groups for m in group["members"]}
    identity = {"schema_version": 1, "stage": "whitespace", "policy_version": POLICY_VERSION,
                "sources": [development.source_metadata(), external.source_metadata()],
                "label_mapping": dict(LABEL_MAPPING), "normalizer": 'case-preserving " ".join(raw_text.split())',
                "eligible": [{"sample_id": r.sample_id, "label_id": r.label_id, "group_id": group_by_member[r.sample_id]}
                             for r in sorted(result.eligible, key=lambda r: r.sample_id)]}
    dataset_id = canonical_digest(identity)
    private = root / "data/processed" / dataset_id
    public = root / "reports/manifests" / dataset_id
    payloads = {
        "identity.json": (canonical_json(identity) + "\n").encode("utf-8"),
        "raw_development.jsonl": jsonl_bytes(asdict(r) for r in prepared),
        "eligible.jsonl": jsonl_bytes(dict(asdict(r), group_id=group_by_member[r.sample_id],
                                            whitespace_fingerprint=hashlib.sha256(" ".join(r.raw_text.split()).encode("utf-8")).hexdigest())
                                       for r in result.eligible),
        "external_inputs.jsonl": jsonl_bytes(dict(asdict(r), input_status="missing_text" if r.raw_text is None else
                                               "empty_text" if not r.raw_text.strip() else "ready") for r in external_inputs),
        "exclusions.jsonl": jsonl_bytes(dict(row, source_role="development", source_sha256=development.source_sha256)
                                         for row in result.exclusions),
        "groups.jsonl": jsonl_bytes(result.groups),
    }
    for name, payload in payloads.items():
        write_verified(private / name, payload)
    stats = aggregate_statistics(development, external, prepared, result)
    statistics_bytes = (canonical_json(stats) + "\n").encode("utf-8")
    write_verified(public / "aggregate_statistics.json", statistics_bytes)
    figure_paths = create_figures(stats, development.frame.OriginalTweet.dropna().tolist(),
                                  [r.raw_text for r in result.eligible], root / "reports/figures" / dataset_id) if figures else []
    manifest_path = public / "dataset_manifest.json"
    created = json.loads(manifest_path.read_text(encoding="utf-8"))["created_utc"] if manifest_path.exists() else datetime.now(timezone.utc).isoformat()
    manifest = {"schema_version": 1, "stage": "whitespace", "dataset_id": dataset_id, "training_ready": False,
                "sources": identity["sources"], "label_mapping": dict(LABEL_MAPPING), "policy_version": POLICY_VERSION,
                "created_utc": created, "stage_counts": result.diagnostics,
                "original_class_counts": stats["development"]["original_class_counts"],
                "simple_class_counts": stats["simplified_before_exclusions"], "eligible_class_counts": stats["eligible_class_counts"],
                "eligible_count": len(result.eligible), "eligible_id_hash": canonical_digest([r.sample_id for r in result.eligible]),
                "external_input_id_hash": canonical_digest([r.sample_id for r in external_inputs]),
                "external_rows_preserved": len(external_inputs),
                "private_outputs": {name: {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                                    for name, payload in payloads.items()},
                "exclusion_manifest_hash": hashlib.sha256(payloads["exclusions.jsonl"]).hexdigest(),
                "group_lineage_hash": hashlib.sha256(payloads["groups.jsonl"]).hexdigest(),
                "aggregate_statistics_sha256": hashlib.sha256(statistics_bytes).hexdigest(),
                "figures": {p.name: {"relative_path": p.relative_to(root).as_posix(), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                            for p in figure_paths},
                "external_labels_used_for_selection": False,
                "next_gate": "M3 cleaned-empty/collision/near-duplicate audit and frozen common group-isolated manifests"}
    manifest["payload_sha256"] = canonical_digest(manifest)
    # Aggregate figure metadata may evolve during review; private source-derived payloads cannot.
    write_verified(manifest_path, (canonical_json(manifest) + "\n").encode("utf-8"), allow_update=True)
    verify_originals(root)
    return {"dataset_id": dataset_id, "statistics": stats, "manifest": manifest,
            "manifest_path": manifest_path.relative_to(root).as_posix(),
            "figures": [p.relative_to(root).as_posix() for p in figure_paths]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = run_pipeline()
    print(json.dumps({"dataset_id": output["dataset_id"], "counts": output["statistics"]["policy"],
                      "classes": output["statistics"]["eligible_class_counts"], "figures": output["figures"]}, indent=2))
