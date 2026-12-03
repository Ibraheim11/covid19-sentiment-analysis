"""Actual trained-model worker acceptance on public synthetic text only."""
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request
import psutil
from src.config import PROJECT_ROOT as ROOT
from src.inference import ModelManager,InferenceError,MODELS,accepted_freeze,file_digest,load_profiles,runtime_identity
from src.app_data import EXAMPLES
from src.contracts import canonical_json


def run():
    path=ROOT/'reports/manifests/m8/runtime_acceptance.json'
    if path.exists():raise ValueError('Preserve existing acceptance evidence; review any new version explicitly')
    assert 'tensorflow' not in sys.modules and 'torch' not in sys.modules
    manager=ModelManager();results=[];switches=[];ready=[];failures=[]
    try:
        for model in ['distilbert','rnn','bilstm']:
            previous=manager.worker_pid
            for tone,text in EXAMPLES.items():
                r=manager.predict(text,model)
                results.append(dict(intended_tone=tone,text=text,worker_pid=manager.worker_pid,**r.as_dict()))
                assert abs(sum(r.probabilities.values())-1)<1e-5
            ready.append(dict(manager.last_load))
            if previous:
                assert manager.last_cleanup['pid']==previous and manager.last_cleanup['reaped'] and not psutil.pid_exists(previous)
                switches.append(manager.last_cleanup)
            before=manager.worker_pid
            repeated=manager.predict(EXAMPLES['Neutral'],model)
            assert manager.worker_pid==before and repeated.load_ms==0
            assert repeated.probabilities==results[-1]['probabilities']
            if model!='distilbert':
                try:manager.predict('the and 123 https://example.invalid @person',model)
                except InferenceError as exc:
                    assert exc.error_code=='cleaned_empty'
                    failures.append(dict(model_id=model,error_code=exc.error_code,worker_reused=manager.worker_pid==before))
                else:raise AssertionError('Expected recurrent rejection')
    finally:
        manager.close()
    assert manager.last_cleanup['reaped'] and not psutil.pid_exists(manager.last_cleanup['pid'])
    for text,model,code in [('', 'rnn','empty_input'),(' \t\n','rnn','empty_input'),('x'*10001,'rnn','input_too_large'),
                            ('bad\0','distilbert','invalid_characters'),(None,'distilbert','invalid_type'),('valid','unknown','unsupported_model')]:
        try:manager.predict(text,model)
        except InferenceError as exc:assert exc.error_code==code;failures.append(dict(error_code=code,no_worker=manager.worker_pid is None))
        else:raise AssertionError('Invalid input accepted')
    low=ModelManager(profiles=load_profiles(),available=lambda:0)
    try:low.predict('safe text','distilbert')
    except InferenceError as exc:assert exc.error_code=='insufficient_memory';failures.append(dict(error_code=exc.error_code,no_worker=low.worker_pid is None))
    else:raise AssertionError('Memory guard failed')
    # Isolated fixtures reuse only small trusted shared files; accepted weights are untouched.
    frozen=accepted_freeze();selected=['saved_models/keras_tokenizer.pkl','saved_models/label_encoder.pkl','saved_models/sequence_config.json',
        'src/preprocessing.py','src/tokenization.py','reports/manifests/environment/resource_manifest.json','saved_models/model_metadata.json']
    for kind in ['missing','corrupt']:
        fixture=ROOT/'.runtime/m8-artifact-fixtures'/kind
        for name in selected+['reports/evaluation/m7/freeze_manifest.json']:
            target=fixture/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
        if kind=='corrupt':(fixture/'saved_models/rnn_model.keras').write_bytes(b'isolated corrupt fixture; not a model')
        m=ModelManager(fixture,profiles=load_profiles())
        try:
            try:m.predict('safe synthetic text','rnn')
            except InferenceError as exc:
                assert exc.error_code==('artifact_missing' if kind=='missing' else 'artifact_corrupt')
                assert m.worker_pid is None and m.last_cleanup['reaped']
                failures.append(dict(fixture=kind,error_code=exc.error_code,reaped=True))
            else:raise AssertionError('Artifact fixture accepted')
        finally:m.close()
    timed=ModelManager(predict_timeout=.000001)
    try:
        try:timed.predict(EXAMPLES['Positive'],'distilbert')
        except InferenceError as exc:
            assert exc.error_code=='worker_timeout' and timed.worker_pid is None and timed.last_cleanup['reaped']
            assert not psutil.pid_exists(timed.last_cleanup['pid'])
            failures.append(dict(error_code=exc.error_code,actual_model=True,reaped=True))
        else:raise AssertionError('Forced timeout did not trigger')
    finally:timed.close()
    assert 'tensorflow' not in sys.modules and 'torch' not in sys.modules
    record=dict(schema_version=1,status='PASS',freeze_sha256=frozen['payload_sha256'],runtime=runtime_identity(),
        public_synthetic_predictions=results,worker_ready=ready,switch_cleanup=switches,shutdown_cleanup=manager.last_cleanup,
        error_cases=failures,parent_frameworks_absent=True,repeated_predictions_identical=True,
        server_health=dict(url='http://127.0.0.1:8501/_stcore/health',status=urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health').status),
        no_private_dataset_access=True,network='worker outbound socket connections disabled; HF local_files_only/offline; no download functions invoked')
    path.write_bytes((canonical_json(record)+'\n').encode())
    print('ACTUAL_WORKER_ACCEPTANCE_PASS',flush=True)
    for r in results:print(r['model_id'],r['intended_tone'],r['predicted_class'],round(r['confidence'],6),flush=True)


if __name__=='__main__':run()
