"""M3 exact-equivalence audit with complete M2 lineage and label-free external view."""

from collections import Counter, defaultdict
from .contamination import fingerprint, whitespace_key
from .contracts import canonical_digest
from .data import InputRecord


def cleaned_policy(records, external, clean, previous):
    if any(type(r) is not InputRecord for r in external):
        raise TypeError('External inputs must be label-free InputRecord')
    active_ids = {x.sample_id for x in previous.eligible}
    active = {r.sample_id: r for r in records if r.sample_id in active_ids}
    ext_white = {whitespace_key(r.raw_text) for r in external}
    ext_clean = {clean[r.sample_id].cleaned_text for r in external} - {''}
    buckets = defaultdict(list)
    for row in active.values():
        buckets[clean[row.sample_id].cleaned_text].append(row)
    old_groups = {m['sample_id']: g for g in previous.groups for m in g['members']}
    eligible, excluded, groups = [], [], []
    conflicts = overlaps = collisions = 0
    for key, members in sorted(buckets.items(), key=lambda x: min(r.row_ordinal for r in x[1])):
        # Empty outputs are exclusions, not evidence of semantic equivalence.
        components = [[r] for r in members] if not key else [members]
        for component in components:
            component.sort(key=lambda r: r.row_ordinal)
            lineage = sorted({m['sample_id']: m for r in component for m in old_groups[r.sample_id]['members']}.values(), key=lambda m: m['sample_id'])
            gid = canonical_digest(['group-v1', [m['sample_id'] for m in lineage]])
            conflict = len({r.label_id for r in component}) > 1
            overlap = bool(key) and (key in ext_clean or any(whitespace_key(r.raw_text) in ext_white for r in component))
            conflicts += int(conflict)
            overlaps += int(overlap)
            collisions += int(len(component) > 1)
            reason = 'cleaned_empty' if not key else 'label_conflict' if conflict else 'external_overlap' if overlap else None
            retained = component[0] if reason is None else None
            flags = [s for s, yes in [('label_conflict', conflict), ('external_overlap', overlap), ('cleaned_collision', len(component)>1)] if yes]
            groups.append(dict(group_id=gid, members=lineage, cleaned_fingerprint=fingerprint(key), flags=flags,
                               retained_representative_id=retained.sample_id if retained else None))
            for row in component:
                if row is retained:
                    eligible.append(dict(sample_id=row.sample_id, row_ordinal=row.row_ordinal, raw_text=row.raw_text,
                                         recurrent_text=key, label_id=row.label_id, simple_label=row.simple_label,
                                         group_id=gid, whitespace_fingerprint=fingerprint(whitespace_key(row.raw_text)),
                                         cleaned_fingerprint=fingerprint(key)))
                else:
                    excluded.append(dict(sample_id=row.sample_id, row_ordinal=row.row_ordinal, stage='cleaned',
                                         primary_reason=reason or 'duplicate_excess', secondary_flags=flags,
                                         group_id=gid, cleaned_fingerprint=fingerprint(key),
                                         whitespace_fingerprint=fingerprint(whitespace_key(row.raw_text)),
                                         original_label=row.original_label, simple_label=row.simple_label,
                                         retained_representative_id=retained.sample_id if retained else None))
    # Detect external cleaned edges hidden by earlier collapse; apply them to the retained representative.
    # All whitespace-equivalent prior members have identical deterministic cleaned text.
    external_fingerprints = {fingerprint(k) for k in ext_white}
    assert all(r['recurrent_text'] not in ext_clean and r['whitespace_fingerprint'] not in
               external_fingerprints for r in eligible)
    assert len(eligible) + len(excluded) == len(active)
    return sorted(eligible, key=lambda r:r['sample_id']), sorted(excluded, key=lambda r:r['row_ordinal']), groups, dict(
        initial_count=len(active), eligible_count=len(eligible), primary_reasons=dict(sorted(Counter(r['primary_reason'] for r in excluded).items())),
        cleaned_collision_groups=collisions, conflicting_groups=conflicts, external_overlap_groups=overlaps)


def near_duplicate_audit(development, external, max_bucket=40, max_candidates=200000):
    """Bounded deterministic character 5-gram index; audit only, never adds edges."""
    index = defaultdict(list)
    candidates = compared = matches = saturated = 0
    examples = []
    # External indexed first, then development. Never inspect labels.
    rows = [(r.sample_id, r.raw_text, 'external') for r in external] + [(r['sample_id'], r['raw_text'], 'development') for r in development]
    for sid, text, role in rows:
        text = whitespace_key(text).casefold()
        grams = {text[i:i+5] for i in range(max(0, len(text)-4))}
        anchors = sorted(grams, key=lambda g: fingerprint(g))[:4]
        pool = {p[0]: p for a in anchors for p in index[a]}
        if role == 'development':
            for other, othergrams, otherrole in sorted(pool.values(), key=lambda p:p[0]):
                candidates += 1
                if compared >= max_candidates:
                    continue
                compared += 1
                score = len(grams & othergrams) / len(grams | othergrams) if grams | othergrams else 0
                if score >= .90:
                    matches += 1
                    if len(examples) < 100:
                        examples.append(dict(left=sid, right=other, right_role=otherrole, jaccard=score))
        for a in anchors:
            if len(index[a]) < max_bucket:
                index[a].append((sid, grams, role))
            else:
                saturated += 1
    return dict(version='char5-four-minhash-anchors-v1', threshold=.90, max_bucket=max_bucket,
                max_comparisons=max_candidates, candidates=candidates, compared=compared, matches=matches,
                saturated_insertions=saturated, exhaustive=False, policy='audit_only', private_examples=examples)
