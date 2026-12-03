"""Lightweight, thread-safe single-worker offline inference API.

This module deliberately imports no numerical or model framework. User input
and child messages cross a bounded JSON-only pipe, never an object pickle.
"""
import atexit
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
from pathlib import Path
import platform
import threading
import time
import uuid
from .config import PROJECT_ROOT
from .contracts import canonical_digest

MODELS = ('rnn', 'bilstm', 'distilbert')
LABELS = ('Negative', 'Neutral', 'Positive')
MIB = 1024**2
MAX_REQUEST = 65536
MAX_RESPONSE = 16384
FREEZE_SHA256 = '273d9bad5bbe52505e393af24cd6c9a4a16ca92f9445b2940d140bb4576b0437'
SUMMARY_SHA256 = '6ab3f52677fdbcdc6e790841355faabb0fd248455d5786d5c97e95e15dcd21f7'

MESSAGES = {
    'invalid_type': 'Enter English text as a string.',
    'empty_input': 'Enter some text before predicting.',
    'input_too_large': 'Use at most 10,000 characters and 40,000 UTF-8 bytes.',
    'invalid_characters': 'Remove NUL, unsupported control characters or invalid Unicode.',
    'unsupported_model': 'Choose Simple RNN, BiLSTM or DistilBERT.',
    'cleaned_empty': 'This text contains no usable words after recurrent preprocessing. Add meaningful English text or choose DistilBERT.',
    'artifact_missing': 'A required offline artifact is missing. Restore the trusted project bundle described in README.',
    'artifact_corrupt': 'Artifact integrity verification failed. Restore the original trusted bundle; do not download arbitrary model files.',
    'artifact_config': 'The artifact labels, configuration or runtime dependencies do not match the accepted bundle.',
    'resource_error': 'The verified offline preprocessing resources are unavailable. Follow the explicit resource setup in README.',
    'memory_profile': 'This runtime needs a controlled memory calibration before model loading. See README.',
    'insufficient_memory': 'There is not enough free memory to safely load this model. Close unused applications and retry.',
    'model_loading': 'The selected model could not be loaded on CPU. Check the trusted bundle and pinned environment.',
    'prediction_failed': 'Prediction failed. No sentiment was produced. Retry explicitly after checking the environment.',
    'invalid_probabilities': 'The model returned invalid probabilities. No sentiment was produced.',
    'worker_timeout': 'The model worker exceeded its deadline and was stopped. Retry explicitly.',
    'worker_failed': 'The model worker stopped unexpectedly and was cleaned up. Retry explicitly.',
    'ipc_error': 'The model worker returned an invalid or oversized message and was stopped.',
}


class InferenceError(Exception):
    def __init__(self, code):
        self.error_code = code if code in MESSAGES else 'prediction_failed'
        self.message = MESSAGES[self.error_code]
        super().__init__(self.message)


@dataclass(frozen=True)
class PredictionResult:
    schema_version: int
    model_id: str
    bundle_id: str
    predicted_class: str
    confidence: float
    probabilities: dict
    inference_ms: float
    request_ms: float
    load_ms: float
    worker_peak_rss_mib: float
    warning_codes: tuple = ('uncalibrated_confidence',)

    def as_dict(self):
        result=asdict(self)
        result['warning_codes']=list(self.warning_codes)
        return result


def validate_input(text, model_id):
    if model_id not in MODELS:
        raise InferenceError('unsupported_model')
    if not isinstance(text, str):
        raise InferenceError('invalid_type')
    try:
        n_bytes = len(text.encode('utf-8', errors='strict'))
    except UnicodeError:
        raise InferenceError('invalid_characters') from None
    if len(text) > 10000 or n_bytes > 40000:
        raise InferenceError('input_too_large')
    if any(ord(c) < 32 and c not in '\t\n\r\v\f' for c in text):
        raise InferenceError('invalid_characters')
    if not text.strip():
        raise InferenceError('empty_input')
    return text  # Never strip or clean transformer raw text.


def validate_vector(values):
    if not isinstance(values, list) or len(values) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise InferenceError('invalid_probabilities')
    if abs(sum(values)-1) > 1e-5:
        raise InferenceError('invalid_probabilities')
    return [float(x) for x in values]


def wire_encode(value, maximum):
    try:
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    except (ValueError, TypeError, UnicodeError):
        raise InferenceError('ipc_error') from None
    if len(raw) > maximum:
        raise InferenceError('ipc_error')
    return raw


def wire_decode(raw, maximum):
    if not isinstance(raw, bytes) or len(raw) > maximum:
        raise InferenceError('ipc_error')
    try:
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError('duplicate key')
                result[key] = value
            return result
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs,
                           parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite')))
        if not isinstance(value, dict):
            raise ValueError('object required')
        return value
    except (ValueError, UnicodeError, RecursionError):
        raise InferenceError('ipc_error') from None


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def trusted_json(path, digest, maximum=2*1024*1024):
    try:
        path = Path(path)
        if path.is_symlink() or path.stat().st_size > maximum or file_digest(path) != digest:
            raise InferenceError('artifact_corrupt')
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise InferenceError('artifact_missing') from None
    except (OSError, ValueError, KeyError):
        raise InferenceError('artifact_corrupt') from None


def accepted_freeze(root=PROJECT_ROOT):
    doc = trusted_json(Path(root)/'reports/evaluation/m7/freeze_manifest.json', FREEZE_SHA256)
    if doc.get('payload_sha256') != canonical_digest(doc.get('payload')):
        raise InferenceError('artifact_corrupt')
    p = doc['payload']
    if p.get('label_order') != list(LABELS) or p.get('deployment_default') != 'distilbert':
        raise InferenceError('artifact_config')
    return doc


def verify_model_files(model_id, root=PROJECT_ROOT):
    if model_id not in MODELS:
        raise InferenceError('unsupported_model')
    root = Path(root);doc = accepted_freeze(root)
    shared = ['saved_models/keras_tokenizer.pkl','saved_models/label_encoder.pkl','saved_models/sequence_config.json',
              'src/preprocessing.py','src/tokenization.py','reports/manifests/environment/resource_manifest.json']
    own = ['saved_models/rnn_model.keras','saved_models/model_metadata.json'] if model_id=='rnn' else ['saved_models/lstm_model.keras','saved_models/lstm_metadata.json']
    names = [n for n in doc['payload']['files'] if n.startswith('saved_models/bert_sentiment_model/')] if model_id=='distilbert' else shared+own
    for name in names:
        try:
            record = doc['payload']['files'][name];path = root/name
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or path.stat().st_size != record['bytes'] or file_digest(path) != record['sha256']:
                raise InferenceError('artifact_corrupt')
        except FileNotFoundError:
            raise InferenceError('artifact_missing') from None
        except (OSError, KeyError):
            raise InferenceError('artifact_corrupt') from None
    return doc


def verify_dependencies(model_id):
    expected = {'numpy':'2.2.6'}
    expected.update({'torch':'2.9.1+cpu','transformers':'4.57.6','tokenizers':'0.22.2'} if model_id=='distilbert' else
                    {'tensorflow':'2.20.0','keras':'3.15.1','nltk':'3.10.4','emoji':'2.16.0','contractions':'0.1.73'})
    for name,version in expected.items():
        try:
            if importlib.metadata.version(name)!=version:
                raise InferenceError('artifact_config')
        except importlib.metadata.PackageNotFoundError:
            raise InferenceError('artifact_config') from None


def runtime_identity():
    packages = ['numpy','tensorflow','keras','torch','transformers','tokenizers','nltk','emoji','contractions']
    versions = {}
    for name in packages:
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    return dict(python=platform.python_version(),system=platform.system(),machine=platform.machine(),packages=versions,threads=1)


def memory_available():
    import psutil
    return psutil.virtual_memory().available


def load_profiles(root=PROJECT_ROOT):
    try:
        config = json.loads((Path(root)/'configs/inference_runtime.json').read_text(encoding='utf-8'))
        profiles = trusted_json(Path(root)/'reports/manifests/m8/memory_profiles.json', config['profiles_sha256'])
        if profiles['runtime'] != runtime_identity() or profiles['freeze_sha256'] != accepted_freeze(root)['payload_sha256']:
            raise InferenceError('memory_profile')
        return profiles['models']
    except (OSError, KeyError, ValueError, InferenceError):
        raise InferenceError('memory_profile') from None


class ModelManager:
    """One serialized child for the entire Streamlit process, across sessions."""
    def __init__(self, root=PROJECT_ROOT, *, load_timeout=120., predict_timeout=30., profiles=None,
                 available=memory_available, worker_target=None):
        self.root = Path(root);self.load_timeout = load_timeout;self.predict_timeout = predict_timeout
        self._profiles = profiles;self._available = available;self._worker_target = worker_target
        self._lock = threading.RLock();self._process = None;self._pipe = None
        self.active_model = None;self.bundle_id = None;self.last_cleanup = None;self.last_load = None
        atexit.register(self.close)

    @property
    def worker_pid(self):
        return self._process.pid if self._process else None

    def _stop(self):
        process = self._process;pid = process.pid if process else None
        if self._pipe:
            self._pipe.close()
        if process:
            if pid is not None:
                if process.is_alive(): process.terminate()
                process.join(timeout=5)
                if process.is_alive(): process.kill();process.join(timeout=5)
            reaped = pid is None or not process.is_alive()
            if not reaped:
                raise InferenceError('worker_failed')
            self.last_cleanup = dict(pid=pid,reaped=True,exitcode=process.exitcode if pid else None)
            process.close()
        self._process = self._pipe = None;self.active_model = self.bundle_id = None

    def close(self):
        with self._lock:
            self._stop()

    def _receive(self, timeout):
        try:
            if not self._pipe.poll(timeout):
                raise InferenceError('worker_timeout')
            message = wire_decode(self._pipe.recv_bytes(MAX_RESPONSE), MAX_RESPONSE)
            if message.get('type') == 'error':
                raise InferenceError(message.get('error_code'))
            return message
        except OSError as exc:
            if 'bad message length' in str(exc):
                raise InferenceError('ipc_error') from None
            raise InferenceError('worker_failed') from None
        except EOFError:
            raise InferenceError('worker_failed') from None

    def _start(self, model_id, calibration=False):
        # Reap the previous child before any new framework can be imported.
        self._stop()
        if calibration:
            required = 1024*MIB
        else:
            profiles = self._profiles if self._profiles is not None else load_profiles(self.root)
            profile = profiles.get(model_id)
            if not profile or not math.isfinite(profile.get('peak_rss_mib', float('nan'))) or profile['peak_rss_mib'] <= 0:
                raise InferenceError('memory_profile')
            required = (profile['peak_rss_mib']*1.25+256)*MIB
        if self._available() < required:
            raise InferenceError('insufficient_memory')
        if self._worker_target is None:
            from .worker import worker_main
            target = worker_main
        else:
            target = self._worker_target
        context = multiprocessing.get_context('spawn')
        parent,child = context.Pipe(duplex=True)
        process = context.Process(target=target,args=(child,str(self.root),model_id),name='sentiment-'+model_id,daemon=True)
        self._pipe,self._process = parent,process
        try:
            process.start();child.close()
            ready = self._receive(self.load_timeout)
            if ready.get('type') != 'ready' or ready.get('model_id') != model_id or not isinstance(ready.get('bundle_id'),str):
                raise InferenceError('ipc_error')
            if not isinstance(ready.get('load_ms'),(float,int)) or not math.isfinite(ready['load_ms']) or ready['load_ms'] < 0:
                raise InferenceError('ipc_error')
            self.active_model,self.bundle_id = model_id,ready['bundle_id'];self.last_load = ready
        except Exception as exc:
            child.close();self._stop()
            if isinstance(exc, InferenceError): raise
            raise InferenceError('model_loading') from None

    def _predict(self, text, model_id, calibration=False):
        validate_input(text, model_id)
        with self._lock:
            started = time.perf_counter();cold = self.active_model != model_id or self._process is None or not self._process.is_alive()
            if not cold and self._worker_target is None:
                try: cold = accepted_freeze(self.root)['payload_sha256'] != self.bundle_id
                except InferenceError:
                    self._stop();raise
            if cold: self._start(model_id,calibration=calibration)
            request_id = uuid.uuid4().hex
            try:
                self._pipe.send_bytes(wire_encode(dict(type='predict',request_id=request_id,text=text),MAX_REQUEST))
                response = self._receive(self.predict_timeout)
                if response.get('type') != 'result' or response.get('request_id') != request_id or response.get('model_id') != model_id or response.get('bundle_id') != self.bundle_id:
                    raise InferenceError('ipc_error')
                vector = validate_vector(response.get('probabilities'))
                for key in ['inference_ms','peak_rss_mib']:
                    value=response.get(key)
                    if type(value) not in (int,float) or not math.isfinite(value) or value < 0: raise InferenceError('ipc_error')
                index = max(range(3),key=vector.__getitem__)
                return PredictionResult(1,model_id,self.bundle_id,LABELS[index],vector[index],dict(zip(LABELS,vector)),
                    response['inference_ms'],(time.perf_counter()-started)*1000,self.last_load['load_ms'] if cold else 0.,response['peak_rss_mib'])
            except Exception as exc:
                # Input-only rejection is safe to reuse; structural failures require explicit retry.
                if not isinstance(exc,InferenceError) or exc.error_code not in ['cleaned_empty','empty_input','invalid_characters','input_too_large','invalid_type']:
                    self._stop()
                if isinstance(exc,InferenceError): raise
                raise InferenceError('worker_failed') from None

    def predict(self, text, model_id='distilbert'):
        return self._predict(text,model_id)

    def calibrate(self, model_id, texts):
        """Explicit controlled setup only; never exposed as an application control."""
        with self._lock:
            self._stop()
            try:
                return [self._predict(text,model_id,calibration=True) for text in texts]
            finally:
                self._stop()


_GLOBAL_MANAGER = None
_GLOBAL_LOCK = threading.Lock()


def get_manager():
    global _GLOBAL_MANAGER
    with _GLOBAL_LOCK:
        if _GLOBAL_MANAGER is None:
            _GLOBAL_MANAGER = ModelManager()
        return _GLOBAL_MANAGER


def predict(text, model_id='distilbert'):
    return get_manager().predict(text,model_id)
