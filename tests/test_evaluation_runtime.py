"""Offline adapter integration with tiny local models; never accepted weights."""
import os
import numpy as np
import pytest


@pytest.mark.compatibility
@pytest.mark.skipif(os.environ.get('RUN_TRANSFORMER_TESTS')!='1',reason='Opt-in offline tiny transformer')
def test_offline_transformer_adapter(tmp_path,monkeypatch):
    import socket
    import torch
    from src.models.distilbert import tiny,encode
    from scripts import evaluate_models as ev
    model,tok=tiny(tmp_path/'tiny')
    folder=tmp_path/'saved_models/bert_sentiment_model'
    model.save_pretrained(folder,safe_serialization=True);tok.save_pretrained(folder)
    monkeypatch.setattr(ev,'ROOT',tmp_path)
    monkeypatch.setattr(torch,'set_num_interop_threads',lambda n:None)
    def denied(*args,**kwargs): raise AssertionError('Network prohibited')
    monkeypatch.setattr(socket.socket,'connect',denied)
    adapter=ev.Adapter('distilbert')
    raw='  This is NOT good.\n'
    assert encode(adapter.tokenizer,[raw],tensors=None)==encode(tok,[raw],tensors=None)
    p=adapter.predict([raw,'the shop opens today'])
    assert p.shape==(2,3) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-7)
    assert not adapter.model.training


def test_recurrent_adapter_preserves_softmax_and_raw_input():
    from scripts.evaluate_models import Adapter
    adapter=Adapter.__new__(Adapter);adapter.model_id='rnn'
    observed=[]
    def encode(texts): observed.extend(texts);return np.zeros((1,28),dtype='int32')
    class Output:
        def numpy(self): return np.array([[.1,.2,.7]])
    class Model:
        def __call__(self,x,training):
            assert training is False and x.shape==(1,28)
            return Output()
    adapter.recurrent_encode=encode;adapter.model=Model()
    np.testing.assert_array_equal(adapter.predict([' Raw ']),[[.1,.2,.7]])
    assert observed==[' Raw ']
