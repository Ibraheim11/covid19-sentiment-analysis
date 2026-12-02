"""Real TensorFlow synthetic tests; opt-in locally and in the dedicated CPU CI job."""

import os
import numpy as np
import pytest

pytestmark=[pytest.mark.compatibility,pytest.mark.skipif(os.environ.get('RUN_RNN_TESTS')!='1',reason='Set RUN_RNN_TESTS=1 for TensorFlow synthetic tests')]


def test_rnn_architecture_mask_gradient_and_serialization(tmp_path):
    import tensorflow as tf
    from src.models.rnn import build_simple_rnn
    from src.training.recurrent import make_train_step,predict_batches
    from src.training.inputs import sha256
    model=build_simple_rnn()
    assert model.input_shape==(None,28) and model.output_shape==(None,3)
    assert model.count_params()==2576707
    embedding,rnn,dense,dropout,output=model.layers
    assert embedding.input_dim==20000 and embedding.output_dim==128 and embedding.mask_zero
    assert rnn.units==64 and dense.units==64 and dropout.rate==.3 and output.units==3
    assert dense.activation.__name__=='relu' and output.activation.__name__=='softmax'
    x=np.zeros((3,28),dtype='int32');x[:,:3]=[1,2,3]
    assert embedding.compute_mask(x).numpy()[0,:4].tolist()==[True,True,True,False]
    # Padding positions do not alter the encoded semantic sequence.
    left=np.zeros_like(x);left[:,-3:]=[1,2,3]
    np.testing.assert_allclose(model(x,training=False),model(left,training=False),atol=1e-6)
    loss,accuracy=make_train_step(model)(x,np.array([0,1,2],dtype='int64'))
    assert np.isfinite(float(loss)) and 0<=float(accuracy)<=1
    expected=predict_batches(model,x,64)
    path=tmp_path/'trusted.keras';model.save(path)
    digest=sha256(path)
    assert sha256(path)==digest
    restored=tf.keras.models.load_model(path,safe_mode=True)
    assert int(restored.optimizer.iterations.numpy())==1
    np.testing.assert_allclose(expected,predict_batches(restored,x,64),atol=1e-6)


def test_checkpoint_interruption_and_resume_equivalence(tmp_path,monkeypatch):
    from scripts.train_rnn import synthetic_inputs
    from src.training import recurrent
    inputs=synthetic_inputs()
    original=recurrent.save_checkpoint
    def interrupt_after_two(run_dir,model,state,history,identity):
        original(run_dir,model,state,history,identity)
        if state.completed_epochs==2:
            raise KeyboardInterrupt()
    monkeypatch.setattr(recurrent,'save_checkpoint',interrupt_after_two)
    with pytest.raises(KeyboardInterrupt):
        recurrent.fit_recurrent(inputs,tmp_path/'resumed',evidence_mode='smoke',runtime='local_cpu',maximum_epochs=5)
    monkeypatch.setattr(recurrent,'save_checkpoint',original)
    resumed=recurrent.fit_recurrent(inputs,tmp_path/'resumed',evidence_mode='smoke',runtime='local_cpu',maximum_epochs=5,resume=True)
    uninterrupted=recurrent.fit_recurrent(inputs,tmp_path/'reference',evidence_mode='smoke',runtime='local_cpu',maximum_epochs=5)
    assert resumed['completed_epochs']==uninterrupted['completed_epochs']==5
    assert resumed['selected_epoch']==uninterrupted['selected_epoch']
    np.testing.assert_allclose(resumed['cpu_export_equivalence']['probabilities'],uninterrupted['cpu_export_equivalence']['probabilities'],atol=1e-6)


def test_final_runner_rejects_smoke_coverage(tmp_path):
    from scripts.train_rnn import synthetic_inputs
    from src.training.recurrent import fit_recurrent
    with pytest.raises(ValueError,match='all frozen'):
        fit_recurrent(synthetic_inputs(),tmp_path,evidence_mode='final_training',runtime='local_cpu')


def test_smoke_not_promoted(tmp_path):
    from scripts.train_rnn import accept_full_run
    from src.training.inputs import sha256
    from src.training.recurrent import atomic_json
    atomic_json(tmp_path/'artifact_manifest.json',dict(evidence_mode='smoke',complete=True))
    with pytest.raises(ValueError,match='Smoke'):
        accept_full_run(tmp_path,tmp_path,sha256(tmp_path/'artifact_manifest.json'))
