"""Spawned selected-family worker. All model frameworks stay in this process."""
import os
from pathlib import Path
import threading
import time
import sys
from .inference import (InferenceError, LABELS, MAX_REQUEST, MAX_RESPONSE, validate_input,
                        validate_vector, verify_model_files, verify_dependencies, wire_decode, wire_encode)
from .contracts import canonical_digest


def block_network():
    import socket
    def denied(*args,**kwargs):
        raise OSError('Offline model worker: outbound networking disabled')
    socket.socket.connect = denied
    socket.socket.connect_ex = denied
    socket.create_connection = denied


class PeakMemory:
    def __init__(self):
        import psutil
        self.process=psutil.Process();self.peak=0.;self.stop=threading.Event()
        self.thread=threading.Thread(target=self._sample,daemon=True)
        self.thread.start()

    def sample(self):
        info=self.process.memory_info()
        self.peak=max(self.peak,info.rss,getattr(info,'peak_wset',0))
        return self.peak/1024**2

    def _sample(self):
        while not self.stop.wait(.02):
            self.sample()


class Engine:
    def __init__(self, root, model_id):
        self.root=Path(root);self.model_id=model_id
        doc=verify_model_files(model_id,self.root);self.bundle_id=doc['payload_sha256']
        verify_dependencies(model_id)
        self.memory=PeakMemory()
        if model_id=='distilbert':
            import torch
            from .models.distilbert import offline
            torch.set_num_threads(1);torch.set_num_interop_threads(1)
            self.model,self.tokenizer=offline(self.root/'saved_models/bert_sentiment_model')
        else:
            import json
            import tensorflow as tf
            from .tokenization import trusted_load
            from .preprocessing import preprocessing_spec, ResourceError
            records=doc['payload']['files']
            self.sequence=json.loads((self.root/'saved_models/sequence_config.json').read_text())
            self.tokenizer=trusted_load(self.root/'saved_models/keras_tokenizer.pkl',records['saved_models/keras_tokenizer.pkl']['sha256'])
            encoder=trusted_load(self.root/'saved_models/label_encoder.pkl',records['saved_models/label_encoder.pkl']['sha256'])
            try: spec=preprocessing_spec()
            except ResourceError: raise InferenceError('resource_error') from None
            if list(encoder.classes_)!=list(LABELS) or encoder.transform(list(LABELS)).tolist()!=[0,1,2] or self.sequence['label_order']!=list(LABELS):
                raise InferenceError('artifact_config')
            if self.sequence['resource_sha256']!=spec['resource_sha256'] or self.sequence['preprocessing_sha256']!=canonical_digest(spec):
                raise InferenceError('artifact_config')
            if (self.sequence['max_len'],self.sequence['num_words'],self.sequence['padding'],self.sequence['truncating'])!=(28,20000,'post','post'):
                raise InferenceError('artifact_config')
            self.model=tf.keras.models.load_model(self.root/'saved_models'/('rnn_model.keras' if model_id=='rnn' else 'lstm_model.keras'),compile=False,safe_mode=True)
            if self.model.input_shape!=(None,28) or self.model.output_shape!=(None,3) or not self.model.layers[0].mask_zero or self.model.layers[0].input_dim!=20000:
                raise InferenceError('artifact_config')

    def infer(self, text):
        if self.model_id=='distilbert':
            import torch
            from .models.distilbert import encode
            from .evaluation import softmax
            inputs=encode(self.tokenizer,[text])
            with torch.inference_mode(): logits=self.model(**inputs).logits.cpu().numpy()
            vector=softmax(logits)[0].tolist()
        else:
            from .preprocessing import preprocess_recurrent,ResourceError
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            try: clean=preprocess_recurrent(text)
            except ResourceError: raise InferenceError('resource_error') from None
            if clean.status!='ok': raise InferenceError('cleaned_empty')
            ids=self.tokenizer.texts_to_sequences([clean.cleaned_text])
            if not ids[0]: raise InferenceError('cleaned_empty')
            inputs=pad_sequences(ids,maxlen=self.sequence['max_len'],padding='post',truncating='post')
            vector=self.model(inputs,training=False).numpy()[0].tolist()
        return validate_vector(vector)


def worker_main(pipe, root, model_id):
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',
                      TF_CPP_MIN_LOG_LEVEL='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
    block_network();engine=None
    def send(value): pipe.send_bytes(wire_encode(value,MAX_RESPONSE))
    try:
        start=time.perf_counter()
        try:
            engine=Engine(root,model_id)
            send(dict(type='ready',model_id=model_id,bundle_id=engine.bundle_id,load_ms=(time.perf_counter()-start)*1000,
                      peak_rss_mib=engine.memory.sample(),network_disabled=True,
                      imported_frameworks={name:name in sys.modules for name in ['tensorflow','torch','streamlit']}))
        except InferenceError as exc:
            send(dict(type='error',error_code=exc.error_code));return
        except MemoryError:
            send(dict(type='error',error_code='insufficient_memory'));return
        except Exception:
            send(dict(type='error',error_code='model_loading'));return
        while True:
            request=wire_decode(pipe.recv_bytes(MAX_REQUEST),MAX_REQUEST)
            if set(request)!={'type','request_id','text'} or request['type']!='predict' or not isinstance(request['request_id'],str) or len(request['request_id'])!=32:
                raise InferenceError('ipc_error')
            try:
                text=validate_input(request['text'],model_id)
                start=time.perf_counter();vector=engine.infer(text);elapsed=(time.perf_counter()-start)*1000
                send(dict(type='result',request_id=request['request_id'],model_id=model_id,bundle_id=engine.bundle_id,
                          probabilities=vector,inference_ms=elapsed,peak_rss_mib=engine.memory.sample()))
            except InferenceError as exc:
                send(dict(type='error',error_code=exc.error_code))
            except MemoryError:
                send(dict(type='error',error_code='insufficient_memory'));return
            except Exception:
                send(dict(type='error',error_code='prediction_failed'));return
    except (EOFError,BrokenPipeError,OSError,InferenceError):
        pass
    finally:
        if engine: engine.memory.stop.set()
        pipe.close()
