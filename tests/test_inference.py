"""Inference contracts and trusted fixture failures, without model weights."""
import json
import subprocess
import sys
import pytest
from src.inference import (InferenceError,validate_input,validate_vector,wire_encode,wire_decode,
                           trusted_json,verify_model_files,MAX_REQUEST,MAX_RESPONSE,ModelManager)
from src.app_data import input_fingerprint


@pytest.mark.parametrize('text,code',[(None,'invalid_type'),(12,'invalid_type'),('','empty_input'),(' \n\t','empty_input'),
    ('x'*10001,'input_too_large'),('\0bad','invalid_characters'),('bad\x01','invalid_characters'),('\ud800','invalid_characters')])
def test_input_rejection(text,code):
    with pytest.raises(InferenceError) as e:validate_input(text,'rnn')
    assert e.value.error_code==code and 'Traceback' not in str(e.value)


def test_valid_raw_boundary_and_model():
    text='  Not stripped!\n'
    assert validate_input(text,'distilbert')==text
    assert validate_input('😀'*10000,'distilbert')=='😀'*10000
    with pytest.raises(InferenceError) as e:validate_input('valid','../../other')
    assert e.value.error_code=='unsupported_model'
    assert input_fingerprint('a','rnn')!=input_fingerprint('b','rnn')
    assert input_fingerprint('a','rnn')!=input_fingerprint('a','bilstm')


@pytest.mark.parametrize('v',[[0,1],[float('nan'),0,1],[float('inf'),0,0],[-.1,.1,1],[.4,.4,.20002],[True,0,0],None])
def test_invalid_probabilities(v):
    with pytest.raises(InferenceError):validate_vector(v)


def test_ipc_bounds_and_schema():
    value=dict(text='😀'*10000)
    assert wire_decode(wire_encode(value,MAX_REQUEST),MAX_REQUEST)==value
    for raw in [b'[]',b'{"x":1,"x":2}',b'{"x":NaN}',b'\xff',b'x'*(MAX_RESPONSE+1)]:
        with pytest.raises(InferenceError):wire_decode(raw,MAX_RESPONSE)
    with pytest.raises(InferenceError):wire_encode(dict(x='a'*MAX_REQUEST),MAX_REQUEST)


def test_trusted_missing_and_corrupt_fixture(tmp_path):
    p=tmp_path/'file.json'
    with pytest.raises(InferenceError) as e:trusted_json(p,'wrong')
    assert e.value.error_code=='artifact_missing'
    p.write_text('{}')
    with pytest.raises(InferenceError) as e:trusted_json(p,'wrong')
    assert e.value.error_code=='artifact_corrupt'
    assert str(tmp_path) not in str(e.value)


def test_memory_blocks_before_spawn():
    manager=ModelManager(profiles={'rnn':dict(peak_rss_mib=100)},available=lambda:1)
    with pytest.raises(InferenceError) as e:manager.predict('not bad','rnn')
    assert e.value.error_code=='insufficient_memory' and manager.worker_pid is None
    unknown=ModelManager(profiles={})
    with pytest.raises(InferenceError) as e:unknown.predict('text','rnn')
    assert e.value.error_code=='memory_profile' and unknown.worker_pid is None


def test_import_is_framework_lightweight():
    result=subprocess.run([sys.executable,'-c',"import sys;import src.inference;assert 'tensorflow' not in sys.modules and 'torch' not in sys.modules"],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_selected_artifact_fixture_checks_before_deserialization(tmp_path,monkeypatch):
    from src import inference
    names=['saved_models/keras_tokenizer.pkl','saved_models/label_encoder.pkl','saved_models/sequence_config.json',
           'src/preprocessing.py','src/tokenization.py','reports/manifests/environment/resource_manifest.json',
           'saved_models/rnn_model.keras','saved_models/model_metadata.json']
    records={}
    for name in names:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'synthetic, never loaded')
        records[name]=dict(bytes=p.stat().st_size,sha256=inference.file_digest(p))
    monkeypatch.setattr(inference,'accepted_freeze',lambda root:dict(payload={'files':records}))
    inference.verify_model_files('rnn',tmp_path)
    p=tmp_path/'saved_models/rnn_model.keras';p.write_bytes(b'corrupt')
    with pytest.raises(InferenceError) as e:inference.verify_model_files('rnn',tmp_path)
    assert e.value.error_code=='artifact_corrupt'
    p.unlink()
    with pytest.raises(InferenceError) as e:inference.verify_model_files('rnn',tmp_path)
    assert e.value.error_code=='artifact_missing'


def test_labels_and_dependency_mismatch_are_safe(monkeypatch):
    from src import inference
    monkeypatch.setattr(inference.importlib.metadata,'version',lambda name:'wrong-version')
    with pytest.raises(InferenceError) as e:inference.verify_dependencies('rnn')
    assert e.value.error_code=='artifact_config'


def test_public_csv_allows_only_pinned_checkout_bytes(tmp_path,monkeypatch):
    import hashlib
    import json
    from src import app_data
    name='reports/comparison.csv'
    lf=b'a,b\n1,2\n';crlf=lf.replace(b'\n',b'\r\n')
    index={name:[hashlib.sha256(raw).hexdigest() for raw in [lf,crlf]]}
    config=tmp_path/'configs/app_evidence.json';config.parent.mkdir();config.write_text(json.dumps(index))
    monkeypatch.setattr(app_data,'ASSETS_SHA256',hashlib.sha256(config.read_bytes()).hexdigest())
    target=tmp_path/name;target.parent.mkdir();
    for raw in [lf,crlf]:
        target.write_bytes(raw)
        assert app_data.verified_asset(name,tmp_path)==target
    target.write_bytes(b'a,b\n1,3\n')
    with pytest.raises(InferenceError):app_data.verified_asset(name,tmp_path)
