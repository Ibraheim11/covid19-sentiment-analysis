"""Real spawned lifecycle/IPC tests with a synthetic child, never trained weights."""
import time
from concurrent.futures import ThreadPoolExecutor
import pytest
from src.inference import ModelManager,InferenceError,wire_encode,wire_decode,MAX_REQUEST,MAX_RESPONSE


def fixture_worker(pipe,root,model_id):
    if root.endswith('load-hang'):
        time.sleep(10);return
    pipe.send_bytes(wire_encode(dict(type='ready',model_id=model_id,bundle_id='fixture',load_ms=1.),MAX_RESPONSE))
    while True:
        try:request=wire_decode(pipe.recv_bytes(MAX_REQUEST),MAX_REQUEST)
        except (EOFError,OSError):return
        if request['text']=='hang':time.sleep(10)
        if request['text']=='crash':return
        if request['text']=='oversized':
            pipe.send_bytes(b'x'*(MAX_RESPONSE+1));continue
        if request['text']=='badid':identifier='wrong'
        else:identifier=request['request_id']
        if request['text']=='cleaned_empty':
            pipe.send_bytes(wire_encode(dict(type='error',error_code='cleaned_empty'),MAX_RESPONSE));continue
        time.sleep(.02)
        pipe.send_bytes(wire_encode(dict(type='result',request_id=identifier,model_id=model_id,bundle_id='fixture',
            probabilities=[.2,.4,.4],inference_ms=2.,peak_rss_mib=25.),MAX_RESPONSE))


def manager(tmp_path,**kwargs):
    return ModelManager(tmp_path,profiles={m:dict(peak_rss_mib=1) for m in ['rnn','bilstm','distilbert']},
                        available=lambda:10**12,worker_target=fixture_worker,load_timeout=10,**kwargs)


def test_reuse_switch_serialization_and_cleanup(tmp_path):
    m=manager(tmp_path)
    try:
        r=m.predict('hello','rnn');first=m.worker_pid
        assert r.predicted_class=='Neutral' and r.confidence==.4
        assert m.predict('again','rnn').load_ms==0 and m.worker_pid==first
        with ThreadPoolExecutor(max_workers=3) as pool:
            results=list(pool.map(lambda _:m.predict('concurrent','rnn'),range(3)))
        assert len(results)==3 and m.worker_pid==first
        m.predict('switch','bilstm')
        assert m.last_cleanup['pid']==first and m.last_cleanup['reaped'] and m.worker_pid!=first
        with pytest.raises(InferenceError) as e:m.predict('cleaned_empty','bilstm')
        assert e.value.error_code=='cleaned_empty' and m.worker_pid is not None
    finally:m.close()
    assert m.worker_pid is None and m.last_cleanup['reaped']


@pytest.mark.parametrize('text,code',[('hang','worker_timeout'),('crash','worker_failed'),('oversized','ipc_error'),('badid','ipc_error')])
def test_worker_failure_cleanup_and_retry(tmp_path,text,code):
    m=manager(tmp_path,predict_timeout=.15)
    try:
        with pytest.raises(InferenceError) as e:m.predict(text,'rnn')
        assert e.value.error_code==code and m.worker_pid is None and m.last_cleanup['reaped']
        assert m.predict('explicit retry','rnn').predicted_class=='Neutral'
    finally:m.close()


def test_loading_timeout_is_reaped(tmp_path):
    m=ModelManager(tmp_path/'load-hang',profiles={'rnn':dict(peak_rss_mib=1)},available=lambda:10**12,
                   worker_target=fixture_worker,load_timeout=.15)
    with pytest.raises(InferenceError) as e:m.predict('hello','rnn')
    assert e.value.error_code=='worker_timeout' and m.worker_pid is None and m.last_cleanup['reaped']
