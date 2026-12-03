"""Shared frozen-evaluation contracts; no fitting, framework imports or I/O."""
from collections import Counter
import numpy as np
from .contracts import canonical_digest

LABELS = ['Negative', 'Neutral', 'Positive']


def probabilities(values):
    p = np.asarray(values, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Expected finite three-class probabilities')
    if (np.abs(p.sum(axis=1)-1) > 1e-5).any():
        raise ValueError('Probability sum outside absolute tolerance')
    return p


def softmax(logits):
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError('Invalid logits')
    e = np.exp(x-x.max(axis=1, keepdims=True))
    return probabilities(e/e.sum(axis=1, keepdims=True))


def align(expected_ids, actual_ids):
    if len(set(expected_ids)) != len(expected_ids) or list(expected_ids) != list(actual_ids):
        raise ValueError('Sample-ID alignment or uniqueness failure')


def coverage(ids, records):
    align(ids, [r['sample_id'] for r in records])
    counts = Counter(r['status'] for r in records)
    if set(counts)-{'ok', 'cleaned_empty', 'prediction_error'}:
        raise ValueError('Unknown prediction status')
    for r in records:
        if r['status'] == 'ok':
            probabilities([r['probabilities']])
        elif r.get('probabilities') is not None or r.get('prediction') is not None:
            raise ValueError('Failure cannot carry an invented prediction')
    return dict(n_total=len(ids), n_predicted=counts['ok'], failures={k:v for k,v in counts.items() if k!='ok'},
                coverage=counts['ok']/len(ids) if ids else 0.,
                benchmark_status='complete' if counts['ok']==len(ids) and ids else 'incomplete',
                metric_scope='full_benchmark' if counts['ok']==len(ids) and ids else 'conditional_on_success')


def compute_metrics(labels, values):
    from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
    p = probabilities(values)
    y = np.asarray(labels)
    if not len(y) or y.shape != (len(p),) or not np.issubdtype(y.dtype, np.integer) or not np.isin(y,[0,1,2]).all():
        raise ValueError('Invalid labels or alignment')
    pred = p.argmax(axis=1)  # NumPy selects the lowest index for exact ties.
    pr,re,f1,support = precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
    return dict(accuracy=float((y==pred).mean()),macro_precision=float(pr.mean()),macro_recall=float(re.mean()),
                macro_f1=float(f1.mean()),weighted_f1=float(np.average(f1,weights=support)),
                per_class=[dict(label_id=i,label=LABELS[i],precision=float(pr[i]),recall=float(re[i]),
                                f1=float(f1[i]),support=int(support[i])) for i in range(3)],
                classification_report=classification_report(y,pred,labels=[0,1,2],target_names=LABELS,zero_division=0),
                confusion_matrix=confusion_matrix(y,pred,labels=[0,1,2]).tolist())


def freeze_document(payload, timestamp):
    return dict(payload=payload, payload_sha256=canonical_digest(payload), frozen_at_utc=timestamp)


def verify_freeze(document):
    if document['payload_sha256'] != canonical_digest(document['payload']):
        raise ValueError('Freeze integrity failure')
    return document['payload']
