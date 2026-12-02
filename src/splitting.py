"""One reproducible, group-isolated development partition for all model families."""

from collections import Counter
from .contracts import canonical_digest


def split_records(records):
    import sklearn
    from sklearn.model_selection import StratifiedGroupKFold
    rows = sorted(records, key=lambda r: r['sample_id'])
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate sample IDs')
    for label in range(3):
        if len({r['group_id'] for r in rows if r['label_id'] == label}) < 10:
            raise ValueError('Require ten independent groups per class')
    assignments = []
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    for fold, (_, held) in enumerate(splitter.split(rows, [r['label_id'] for r in rows], [r['group_id'] for r in rows])):
        partition = 'train' if fold < 8 else 'validation' if fold == 8 else 'internal_test'
        assignments.extend(dict(sample_id=rows[i]['sample_id'], group_id=rows[i]['group_id'],
                                label_id=rows[i]['label_id'], partition=partition, fold=fold) for i in held)
    assignments.sort(key=lambda r: r['sample_id'])
    partitions = ('train', 'validation', 'internal_test')
    ids, groups = {}, {}
    counts = {}
    for part in partitions:
        subset = [r for r in assignments if r['partition'] == part]
        ids[part] = {r['sample_id'] for r in subset}
        groups[part] = {r['group_id'] for r in subset}
        counts[part] = dict(sorted(Counter(str(r['label_id']) for r in subset).items()))
        if set(counts[part]) != {'0', '1', '2'}:
            raise ValueError('Missing partition class')
    for i, a in enumerate(partitions):
        for b in partitions[i+1:]:
            if ids[a] & ids[b] or groups[a] & groups[b]:
                raise ValueError('Partition leakage')
    if set.union(*ids.values()) != {r['sample_id'] for r in rows} or len(assignments) != len(rows):
        raise ValueError('Incomplete split accounting')
    ratios = {p: len(ids[p]) / len(rows) for p in partitions}
    overall = Counter(str(r['label_id']) for r in rows)
    warnings = [p for p in partitions if abs(ratios[p] - (.8 if p == 'train' else .1)) > .02 or
                any(abs(counts[p][c] / len(ids[p]) - overall[c] / len(rows)) > .02 for c in overall)]
    result = dict(schema_version=1, algorithm='StratifiedGroupKFold', sklearn_version=sklearn.__version__,
                  seed=42, fold_rule='0-7 train; 8 validation; 9 internal_test', assignments=assignments,
                  counts_by_partition_class=counts, achieved_ratios=ratios, review_warnings=warnings)
    result['payload_sha256'] = canonical_digest(result)
    return result
