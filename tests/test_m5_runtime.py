"""Synthetic BiLSTM runtime tests; real frozen data never enters CI."""

import os
import numpy as np
import pytest

pytestmark=[pytest.mark.compatibility,pytest.mark.skipif(os.environ.get('RUN_RNN_TESTS')!='1',reason='Set RUN_RNN_TESTS=1 for recurrent CPU tests')]


def test_bilstm_architecture_mask_gradients_probabilities_and_reload(tmp_path):
    import tensorflow as tf
    from src.models.bilstm import build_bilstm
    from src.training.recurrent import make_train_step,predict_batches,rng_state,restore_rng
    model=build_bilstm()
    assert model.count_params()==2667267
    assert model.input_shape==(None,28) and model.output_shape==(None,3)
    embedding,bidirectional,drop1,dense,drop2,output=model.layers
    assert embedding.input_dim==20000 and embedding.output_dim==128 and embedding.mask_zero
    assert isinstance(bidirectional,tf.keras.layers.Bidirectional) and bidirectional.merge_mode=='concat'
    assert bidirectional.forward_layer.units==bidirectional.backward_layer.units==64
    assert not bidirectional.forward_layer.return_sequences and not bidirectional.backward_layer.return_sequences
    assert bidirectional.forward_layer.recurrent_dropout==bidirectional.backward_layer.recurrent_dropout==0
    assert drop1.rate==drop2.rate==.3 and dense.units==64 and output.units==3
    assert dense.activation.__name__=='relu' and output.activation.__name__=='softmax'
    x=np.zeros((3,28),dtype='int32');x[:,:3]=[1,2,3]
    assert embedding.compute_mask(x).numpy()[0,:4].tolist()==[True,True,True,False]
    left=np.zeros_like(x);left[:,-3:]=[1,2,3]
    np.testing.assert_allclose(model(x,training=False),model(left,training=False),atol=1e-6)
    loss,accuracy=make_train_step(model)(x,np.array([0,1,2],dtype='int64'))
    assert np.isfinite(float(loss)) and 0<=float(accuracy)<=1
    state=rng_state(model)
    assert set(state)=={'recurrent_dropout','hidden_dropout'}
    path=tmp_path/'trusted.keras';model.save(path)
    restored=tf.keras.models.load_model(path,safe_mode=True)
    restore_rng(restored,state)
    assert rng_state(restored)==state and int(restored.optimizer.iterations.numpy())==1
    np.testing.assert_allclose(predict_batches(model,x,64),predict_batches(restored,x,64),atol=1e-6)


def test_bilstm_interruption_recovery_and_full_sample_coverage(tmp_path,monkeypatch):
    import json
    from scripts.train_rnn import synthetic_inputs
    from src.training import recurrent
    inputs=synthetic_inputs();original=recurrent.save_checkpoint
    def interrupt(run_dir,model,state,history,identity):
        original(run_dir,model,state,history,identity)
        if state.completed_epochs==2:
            raise KeyboardInterrupt()
    monkeypatch.setattr(recurrent,'save_checkpoint',interrupt)
    with pytest.raises(KeyboardInterrupt):
        recurrent.fit_recurrent(inputs,tmp_path/'resume',model_id='bilstm',evidence_mode='smoke',runtime='local_cpu',maximum_epochs=5)
    monkeypatch.setattr(recurrent,'save_checkpoint',original)
    resumed=recurrent.fit_recurrent(inputs,tmp_path/'resume',model_id='bilstm',evidence_mode='smoke',runtime='local_cpu',maximum_epochs=5,resume=True)
    reference=recurrent.fit_recurrent(inputs,tmp_path/'reference',model_id='bilstm',evidence_mode='smoke',runtime='local_cpu',maximum_epochs=5)
    assert resumed['completed_epochs']==reference['completed_epochs']==5
    assert resumed['selected_epoch']==reference['selected_epoch']
    np.testing.assert_allclose(resumed['cpu_export_equivalence']['probabilities'],reference['cpu_export_equivalence']['probabilities'],atol=1e-6)
    history=json.loads((tmp_path/'resume/history.json').read_text())
    assert all(h['sample_count']==65 and h['last_batch_size']==1 and h['validation_sample_count']==33 for h in history)
    assert (tmp_path/'resume/lstm_model.keras').is_file()
    assert not (tmp_path/'resume/rnn_model.keras').exists()


def test_bilstm_rejects_incomplete_final_data(tmp_path):
    from scripts.train_rnn import synthetic_inputs
    from src.training.recurrent import fit_recurrent
    with pytest.raises(ValueError,match='all frozen'):
        fit_recurrent(synthetic_inputs(),tmp_path,model_id='bilstm',evidence_mode='final_training',runtime='local_cpu')
