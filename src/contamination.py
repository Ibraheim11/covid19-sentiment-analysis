"""Whitespace-stage group isolation. External interfaces accept inputs only."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib

from .contracts import canonical_digest
from .data import DevelopmentRecord, InputRecord

POLICY_VERSION = "whitespace-v1"


def whitespace_key(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Whitespace normalization requires raw text")
    return " ".join(text.split())


def fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass
class WhitespaceResult:
    eligible: list[DevelopmentRecord]
    exclusions: list[dict]
    groups: list[dict]
    diagnostics: dict


def apply_whitespace_policy(records: list[DevelopmentRecord], external: list[InputRecord]) -> WhitespaceResult:
    if any(type(record) is not InputRecord for record in external):
        raise TypeError("External overlap interface accepts InputRecord only, never labels")
    ids = [record.sample_id for record in records]
    external_ids = [record.sample_id for record in external]
    if len(ids) != len(set(ids)) or len(external_ids) != len(set(external_ids)) or set(ids) & set(external_ids):
        raise ValueError("Source IDs must be unique and role-separated")
    # Compare full keys as well as fingerprints, including across source roles.
    known_keys = {}
    def checked_key(text):
        key = whitespace_key(text)
        digest = fingerprint(key)
        if digest in known_keys and known_keys[digest] != key:
            raise ValueError("Whitespace fingerprint collision")
        known_keys[digest] = key
        return key
    external_keys = set()
    external_status = Counter()
    for row in external:
        status = "missing_text" if row.raw_text is None else "empty_text" if not row.raw_text.strip() else "ready"
        external_status[status] += 1
        if status == "ready":
            external_keys.add(checked_key(row.raw_text))
    buckets = defaultdict(list)
    exclusions = []
    for row in records:
        if row.invalid_reason:
            exclusions.append({"schema_version": 1, "sample_id": row.sample_id, "row_ordinal": row.row_ordinal,
                               "stage": "whitespace", "primary_reason": row.invalid_reason,
                               "group_id": None, "whitespace_fingerprint": None,
                               "original_label": row.original_label, "simple_label": row.simple_label,
                               "secondary_flags": [], "retained_representative_id": None})
        else:
            if row.simple_label is None or row.raw_text is None:
                raise ValueError("Invalid prepared development record")
            buckets[checked_key(row.raw_text)].append(row)
    eligible, groups = [], []
    duplicate_groups = duplicate_excess = conflicts = overlap_groups = 0
    for key, members in sorted(buckets.items(), key=lambda item: min(r.row_ordinal for r in item[1])):
        members.sort(key=lambda row: row.row_ordinal)
        labels = sorted({row.simple_label for row in members})
        conflict, overlap, duplicate = len(labels) > 1, key in external_keys, len(members) > 1
        duplicate_groups += int(duplicate)
        duplicate_excess += len(members) - 1
        conflicts += int(conflict)
        overlap_groups += int(overlap)
        gid = canonical_digest(["group-v1", sorted(row.sample_id for row in members)])
        retained = members[0] if not conflict and not overlap else None
        flags = [flag for flag, exists in (("label_conflict", conflict), ("external_overlap", overlap),
                                           ("duplicate_group", duplicate)) if exists]
        groups.append({"schema_version": 1, "group_id": gid, "whitespace_fingerprint": fingerprint(key),
                       "members": [{"sample_id": r.sample_id, "row_ordinal": r.row_ordinal} for r in members],
                       "original_labels": sorted({r.original_label for r in members}), "simple_labels": labels,
                       "flags": flags, "retained_representative_id": retained.sample_id if retained else None})
        for row in members:
            if row is retained:
                eligible.append(row)
                continue
            reason = "label_conflict" if conflict else "external_overlap" if overlap else "duplicate_excess"
            exclusions.append({"schema_version": 1, "sample_id": row.sample_id, "row_ordinal": row.row_ordinal,
                               "stage": "whitespace", "group_id": gid, "whitespace_fingerprint": fingerprint(key),
                               "original_label": row.original_label, "simple_label": row.simple_label,
                               "primary_reason": reason, "secondary_flags": flags,
                               "retained_representative_id": retained.sample_id if retained else None})
    eligible.sort(key=lambda row: row.row_ordinal)
    exclusions.sort(key=lambda row: row["row_ordinal"])
    if len(eligible) + len(exclusions) != len(records):
        raise ValueError("Exclusion accounting failed")
    return WhitespaceResult(eligible, exclusions, groups, {
        "development_rows": len(records), "eligible_rows": len(eligible), "excluded_rows": len(exclusions),
        "duplicate_groups": duplicate_groups, "duplicate_excess_rows": duplicate_excess,
        "conflicting_groups": conflicts, "external_overlap_groups": overlap_groups,
        "primary_reasons": dict(sorted(Counter(row["primary_reason"] for row in exclusions).items())),
        "external_rows": len(external), "external_input_status": dict(sorted(external_status.items())),
    })
