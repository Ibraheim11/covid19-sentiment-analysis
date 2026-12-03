"""Independent known-answer tests; no private data, weights or network."""
import copy
import numpy as np
import pytest
from src.evaluation import align, coverage, compute_metrics, probabilities, softmax, freeze_document, verify_freeze


def test_known_answer():
    m=compute_metrics([0,1,2,2],np.eye(3)[[0,0,2,1]])
    assert m['accuracy']==.5
    assert m['macro_precision']==m['macro_recall']==.5
    assert m['macro_f1']==pytest.approx(4/9)
    assert m['weighted_f1']==.5
    assert m['confusion_matrix']==[[1,0,0],[1,0,0],[0,1,1]]
    assert [r['support'] for r in m['per_class']]==[1,1,2]


def test_missing_classes_and_ties():
    m=compute_metrics([0],[[.5,.5,0.]])
    assert m['accuracy']==1 and m['macro_f1']==pytest.approx(1/3)
    assert m['confusion_matrix']==[[1,0,0],[0,0,0],[0,0,0]]
    assert 'Neutral' in m['classification_report']


@pytest.mark.parametrize('p', [[[1,0]],[[float('nan'),0,1]],[[1.000001,0,0]],[[.4,.4,.20002]],[[0,0,0]]])
def test_bad_probabilities(p):
    with pytest.raises(ValueError): probabilities(p)


def test_stable_single_softmax():
    np.testing.assert_allclose(softmax([[1000,1000,1000]]),[[1/3]*3])
    p=np.array([[.1,.2,.7]])
    np.testing.assert_array_equal(probabilities(p),p)
    with pytest.raises(ValueError): softmax([[float('inf'),0,0]])


@pytest.mark.parametrize('y,p', [([],np.empty((0,3))),([3],[[1,0,0]]),([.5],[[1,0,0]]),([0,1],[[1,0,0]])])
def test_bad_metrics(y,p):
    with pytest.raises(ValueError): compute_metrics(y,p)


def test_alignment_and_failure_coverage():
    records=[dict(sample_id='a',status='ok',probabilities=[1,0,0]),dict(sample_id='b',status='cleaned_empty',probabilities=None)]
    c=coverage(['a','b'],records)
    assert c['n_total']==2 and c['n_predicted']==1 and c['benchmark_status']=='incomplete'
    assert c['failures']=={'cleaned_empty':1}
    with pytest.raises(ValueError): coverage(['b','a'],records)
    with pytest.raises(ValueError): align(['a','a'],['a','a'])
    records[1]['prediction']=1
    with pytest.raises(ValueError): coverage(['a','b'],records)


def test_non_circular_freeze():
    d=freeze_document(dict(files={'model':'trusted'},selection='validation'), 'before-exposure')
    assert verify_freeze(d)['selection']=='validation'
    changed=copy.deepcopy(d);changed['payload']['selection']='test'
    with pytest.raises(ValueError): verify_freeze(changed)
    d['frozen_at_utc']='timestamp-is-separate'
    verify_freeze(d)


def test_frozen_payload_tamper_and_first_evidence(tmp_path,monkeypatch):
    from scripts import evaluate_models as ev
    from src.training.inputs import sha256
    from src import integrity
    monkeypatch.setattr(ev,'ROOT',tmp_path)
    monkeypatch.setattr(ev,'OUT',tmp_path/'out')
    monkeypatch.setattr(integrity,'verify_originals',lambda root:{'source':'trusted'})
    component=tmp_path/'component';component.write_bytes(b'accepted')
    payload=dict(files={'component':dict(sha256=sha256(component))},frozen_data_hashes={},source_hashes={'source':'trusted'})
    ev.once(ev.OUT/'freeze_manifest.json',freeze_document(payload,'before-labels'))
    ev.check_frozen()
    component.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Frozen component'): ev.check_frozen()
    result=ev.OUT/'first.json'
    ev.once(result,dict(score=.2));ev.once(result,dict(score=.2))
    with pytest.raises(ValueError,match='first evidence'): ev.once(result,dict(score=.3))
