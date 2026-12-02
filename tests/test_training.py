"""Synthetic framework-free metrics, epoch protocol, coverage and boundary tests."""

import json
import numpy as np
import pytest
from src.training.protocol import SelectionState,batch_indices,validation_metrics,validate_probabilities
from src.training.inputs import load_inputs


def test_metrics_fixed_order_and_missing_prediction_class():
    result=validation_metrics(np.array([0,1,2]),np.array([[.8,.1,.1],[.7,.2,.1],[.1,.1,.8]]))
    assert result['accuracy']==pytest.approx(2/3)
    assert result['macro_f1']==pytest.approx((2/3+0+1)/3)
    assert [r['support'] for r in result['per_class']]==[1,1,1]
    assert result['confusion_matrix']==[[1,0,0],[1,0,0],[0,0,1]]


@pytest.mark.parametrize('bad',[[[.1,.2,.3]],[[float('nan'),0,1]],[[1,-.1,.1]],[[.5,.5]]])
def test_probability_rejection(bad):
    with pytest.raises(ValueError):
        validate_probabilities(bad)


def test_minimum_epoch_gate_and_earliest_tie():
    state=SelectionState()
    for epoch in range(1,6):
        improved,stop=state.observe(epoch,.5)
        assert improved==(epoch==1)
        assert stop==(epoch==5)
    assert state.selected_epoch==1 and state.completed_epochs==5


def test_improvement_reset_and_maximum_epoch():
    state=SelectionState()
    for epoch in range(1,11):
        _,stop=state.observe(epoch,epoch/10)
        assert stop==(epoch==10)
    assert state.selected_epoch==10
    with pytest.raises(ValueError):
        SelectionState().observe(2,.1)
    with pytest.raises(ValueError):
        SelectionState().observe(1,float('nan'))


@pytest.mark.parametrize('size,batch',[(32687,64),(65,64),(32687,32)])
def test_no_drop_complete_deterministic_epoch_coverage(size,batch):
    chunks=batch_indices(size,batch,1)
    order=np.concatenate(chunks)
    assert sorted(order.tolist())==list(range(size))
    assert len(chunks[-1])==size%batch
    assert np.array_equal(order,np.concatenate(batch_indices(size,batch,1)))
    assert not np.array_equal(order,np.concatenate(batch_indices(size,batch,2)))


def test_training_interface_rejects_test_files(tmp_path):
    from src.contracts import canonical_json
    from src.training.inputs import DATASET_ID,M3_MANIFEST_SHA256,sha256
    manifest=dict(dataset_id=DATASET_ID,m3_manifest_sha256=M3_MANIFEST_SHA256,test_data_included=False,
                  files={'internal_test_y.npy':{}},ids={'train':[],'validation':[]})
    path=tmp_path/'training_inputs.json';path.write_text(canonical_json(manifest),encoding='utf-8')
    with pytest.raises(ValueError,match='train/validation only'):
        load_inputs(tmp_path,sha256(path))


def test_training_input_hash_before_array_load(tmp_path):
    path=tmp_path/'training_inputs.json';path.write_text('{}')
    with pytest.raises(ValueError,match='integrity'):
        load_inputs(tmp_path,'0'*64)
