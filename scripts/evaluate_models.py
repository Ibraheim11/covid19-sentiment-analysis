"""M7 write-once freeze, isolated CPU inference and first-result evaluation.

Run freeze, then evaluate each model in a separate process, then summarize.
Private prediction files are immutable and resumable at partition boundaries.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import numpy as np
from src.config import PROJECT_ROOT as ROOT
from src.contracts import canonical_digest, canonical_json
from src.evaluation import LABELS, align, coverage, compute_metrics, probabilities, softmax, freeze_document, verify_freeze
from src.training.inputs import DATASET_ID, verify_frozen_integrity, sha256

OUT=ROOT/'reports/evaluation/m7'
PRIVATE=ROOT/'data/processed'/DATASET_ID/'m7_evaluation'
M6_HEAD='5f8355f4cff5eef87bf8679ebf91ae0b5b98969f'
MODELS=['rnn','bilstm','distilbert']


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def once(path, value):
    """Exclusive creation preserves the first complete record on every restart."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    content=(canonical_json(value)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=content:
            raise ValueError('Refuse to replace first evidence: '+path.name)
    else:
        with path.open('xb') as stream:
            stream.write(content)


def jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def accepted_inventory():
    relative='saved_models/artifact_manifest.json'
    trusted=subprocess.check_output(['git','show',M6_HEAD+':'+relative],cwd=ROOT)
    if (ROOT/relative).read_bytes().replace(b'\r\n',b'\n')!=trusted.replace(b'\r\n',b'\n'):
        raise ValueError('Accepted M6 inventory changed')
    m=read(ROOT/relative)
    for r in m['files']:
        name=Path(r['relative_path']);p=ROOT/'saved_models'/name
        if name.is_absolute() or '..' in name.parts or p.is_symlink() or p.stat().st_size!=r['bytes'] or sha256(p)!=r['sha256']:
            raise ValueError('Accepted artifact integrity failure: '+str(name))
    return m


def preservation():
    from scripts.train_distilbert import integrity
    old=integrity()
    m=accepted_inventory()
    return dict(previous_m3_m4_m5=old, frozen_m3=verify_frozen_integrity(ROOT),
                accepted_files={r['relative_path']:r['sha256'] for r in m['files']})


def freeze():
    if (OUT/'freeze_manifest.json').exists():
        check_frozen();print('REUSED_FREEZE');return
    preserved=preservation()
    from scripts.provision_nltk import verify_resources, MANIFEST
    verify_resources()
    from src.preprocessing import preprocess_recurrent, preprocessing_spec
    probes=['the and 123','https://example.invalid/ @someone','not bad']
    states=[preprocess_recurrent(t).status for t in probes]
    if states!=['cleaned_empty','cleaned_empty','ok']:
        raise ValueError('Rejection policy synthetic check failed')
    m=accepted_inventory()
    base=ROOT/'data/processed'/DATASET_ID
    # This file contains inputs/statuses only, never external labels.
    external=jsonl(base/'external_inputs.jsonl')
    if len(external)!=3798 or Counter(r['recurrent_status'] for r in external)!=Counter(ok=3796,cleaned_empty=2):
        raise ValueError('Unexpected external input-only coverage')
    selections={}
    for model,milestone in zip(MODELS,['m4','m5','m6']):
        a=read(ROOT/f'reports/manifests/{milestone}/acceptance.json')
        selections[model]=dict(validation_metrics=a['validation_metrics'],selected_epoch=a['selected_epoch'],
                               completed_epochs=a['completed_epochs'],acceptance_sha256=sha256(ROOT/f'reports/manifests/{milestone}/acceptance.json'))
    selected=max(MODELS,key=lambda k:selections[k]['validation_metrics']['macro_f1'])
    files={('saved_models/'+r['relative_path']):dict(bytes=r['bytes'],sha256=r['sha256']) for r in m['files'] if r['relative_path'] not in ['m4_artifact_manifest.json','m5_artifact_manifest.json']}
    for name in ['src/evaluation.py','scripts/evaluate_models.py','src/preprocessing.py','src/tokenization.py',
                 'src/models/distilbert.py','docs/evaluation_protocol.md','docs/inference_streamlit_design.md',
                 'docs/model_artifact_contract.md',MANIFEST.relative_to(ROOT).as_posix()]:
        files[name]=dict(bytes=(ROOT/name).stat().st_size,sha256=sha256(ROOT/name))
    payload=dict(schema_version=1,evidence_mode='artifact_evaluation',dataset_id=DATASET_ID,
                 split_sha256=m['split_sha256'],source_hashes=preserved['frozen_m3']['source_hashes'],
                 frozen_data_hashes=preserved['frozen_m3']['frozen_files'],files=files,
                 preprocessing_sha256=canonical_digest(preprocessing_spec()),label_order=LABELS,
                 model_selection=selections,deployment_default=selected,selection_rule='highest validation macro F1; ties rnn,bilstm,distilbert',
                 evaluation_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                 external_policy=dict(status='human_confirmed_before_test_exposure',rule='reject cleaned_empty for recurrent models; no zero sequences or invented predictions',
                    recurrent_expected_predictions=3796,external_total=3798,metric_scope='conditional_on_success; full recurrent benchmark incomplete',
                    synthetic_statuses=states),
                 protocol=dict(recurrent_batch=32,transformer_batch=8,max_length=128,threads=1,
                    latency_count=100,latency_warmup=10,latency_batch=1,latency_order='first validation sample_ids sorted ascending',
                    probability_absolute_tolerance=1e-5,post_exposure='preserve first records; reviewed structural fixes only'))
    once(OUT/'preservation_before.json',preserved)
    once(OUT/'freeze_manifest.json',freeze_document(payload,now()))
    print('FROZEN '+read(OUT/'freeze_manifest.json')['payload_sha256'],flush=True)


def check_frozen():
    d=read(OUT/'freeze_manifest.json');p=verify_freeze(d)
    for name,r in p['files'].items():
        if sha256(ROOT/name)!=r['sha256']:
            raise ValueError('Frozen component changed: '+name)
    for name,digest in p['frozen_data_hashes'].items():
        if sha256(ROOT/name)!=digest:
            raise ValueError('Frozen data changed: '+name)
    from src.integrity import verify_originals
    if verify_originals(ROOT)!=p['source_hashes']:
        raise ValueError('Source mismatch')
    return d


class Adapter:
    """Only one family loaded in each CLI process; trusted hashes checked first."""
    def __init__(self, model_id):
        self.model_id=model_id
        before=time.perf_counter()
        if model_id=='distilbert':
            import torch
            torch.set_num_threads(1);torch.set_num_interop_threads(1)
            from src.models.distilbert import offline
            self.model,self.tokenizer=offline(ROOT/'saved_models/bert_sentiment_model')
            self.encode=None
        else:
            import tensorflow as tf
            from src.tokenization import trusted_load
            m=accepted_inventory()
            digests={r['relative_path']:r['sha256'] for r in m['files']}
            self.tokenizer=trusted_load(ROOT/'saved_models/keras_tokenizer.pkl',digests['keras_tokenizer.pkl'])
            self.sequence=read(ROOT/'saved_models/sequence_config.json')
            self.model=tf.keras.models.load_model(ROOT/'saved_models'/('rnn_model.keras' if model_id=='rnn' else 'lstm_model.keras'),safe_mode=True,compile=False)
        self.load_seconds=time.perf_counter()-before

    def recurrent_encode(self, texts):
        from src.preprocessing import preprocess_recurrent
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        cleaned=[preprocess_recurrent(t) for t in texts]
        if any(r.status!='ok' for r in cleaned):
            raise ValueError('cleaned_empty')
        return pad_sequences(self.tokenizer.texts_to_sequences([r.cleaned_text for r in cleaned]),maxlen=self.sequence['max_len'],padding='post',truncating='post')

    def predict(self, texts):
        if self.model_id=='distilbert':
            import torch
            from src.models.distilbert import encode
            x=encode(self.tokenizer,texts)
            with torch.no_grad():
                logits=self.model(**x).logits.cpu().numpy()
            return softmax(logits)
        return probabilities(self.model(self.recurrent_encode(texts),training=False).numpy())


def input_partitions():
    base=ROOT/'data/processed'/DATASET_ID
    # Access is called only after a successfully validated freeze.
    rows=jsonl(base/'eligible.jsonl');splits=read(base/'split_manifest.json')
    assignments={r['sample_id']:r['partition'] for r in splits['assignments']}
    internal=sorted((r for r in rows if assignments[r['sample_id']]=='internal_test'),key=lambda r:r['sample_id'])
    validation=sorted((r for r in rows if assignments[r['sample_id']]=='validation'),key=lambda r:r['sample_id'])[:100]
    external=sorted(jsonl(base/'external_inputs.jsonl'),key=lambda r:r['sample_id'])
    if (len(internal),len(external),len(validation))!=(4085,3798,100):
        raise ValueError('Partition counts changed')
    manifest=read(ROOT/'reports/manifests'/DATASET_ID/'dataset_manifest.json')
    if canonical_digest([r['sample_id'] for r in internal])!=manifest['sequence_shapes']['internal_test']['id_order_hash']:
        raise ValueError('Internal ID alignment failure')
    return dict(internal_test=internal,external_test=external),validation


def external_labels():
    from src.data import load_dataset
    from src.integrity import SOURCE_SPECS
    from src.labels import simplify_label
    dataset=load_dataset(ROOT/'Corona_NLP_test.csv','external',SOURCE_SPECS['Corona_NLP_test.csv'])
    return {r.sample_id:simplify_label(label)[1] for r,label in zip(dataset.input_records(),dataset.frame['Sentiment'])}


def evaluate(model_id):
    frozen=check_frozen();digest=frozen['payload_sha256']
    exposure=OUT/'test_exposure.json'
    if not exposure.exists():
        once(exposure,dict(first_label_access_at_utc=now(),freeze_sha256=digest))
    partitions,validation=input_partitions()
    adapter=Adapter(model_id)
    # Confirm real checkpoint outputs on public synthetic reference probes before test inference.
    if model_id=='distilbert':
        meta=read(ROOT/'saved_models/distilbert_metadata.json')
        golden=meta['cpu_equivalence']
        actual=adapter.predict(golden['texts'])
    else:
        meta=read(ROOT/'saved_models'/('model_metadata.json' if model_id=='rnn' else 'lstm_metadata.json'))['models'][model_id]
        golden=meta['cpu_export_equivalence']
        actual=probabilities(adapter.model(np.asarray(golden['synthetic_encoded_probes'],dtype='int32'),training=False).numpy())
    np.testing.assert_allclose(actual,golden['probabilities'],atol=1e-5,rtol=1e-4)
    once(OUT/(model_id+'_offline.json'),dict(status='PASS',offline=True,reference_max_abs_difference=float(np.max(np.abs(actual-np.array(golden['probabilities'])))),freeze_sha256=digest))
    bench_path=OUT/(model_id+'_benchmark.json')
    if not bench_path.exists():
        for r in validation[:10]: adapter.predict([r['raw_text']])
        elapsed=[]
        for r in validation:
            start=time.perf_counter();adapter.predict([r['raw_text']]);elapsed.append((time.perf_counter()-start)*1000)
        import psutil
        deps={name:importlib.metadata.version(name) for name in ['numpy','tensorflow','keras','torch','transformers','tokenizers','scikit-learn','nltk']}
        once(bench_path,dict(model_id=model_id,freeze_sha256=digest,validation_id_sha256=canonical_digest([r['sample_id'] for r in validation]),
            median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),individual_ms=elapsed,
            load_seconds=adapter.load_seconds,load_boundary='framework import + tokenizer/model loading; resource preparation timed in calls',
            n=100,warmup=10,batch_size=1,threads=1,hardware=dict(os=platform.platform(),processor=platform.processor(),
            logical_cpus=psutil.cpu_count(),total_ram_mib=psutil.virtual_memory().total/2**20,available_ram_mib=psutil.virtual_memory().available/2**20,
            process_rss_mib=psutil.Process().memory_info().rss/2**20,cpu_percent=psutil.cpu_percent(interval=.2)),dependencies=deps,
            timing_boundary='shared preprocessing/tokenization + CPU forward + probability validation/conversion; excludes artifact loading and UI',
            contention='shared interactive Windows host; single sequential pass, no isolation guarantee'))
    for partition,rows in partitions.items():
        path=PRIVATE/(model_id+'_'+partition+'_predictions.json')
        if path.exists():
            record=read(path)
            if record['freeze_sha256']!=digest: raise ValueError('Prediction freeze mismatch')
            predictions=record['records']
        else:
            once(OUT/(model_id+'_'+partition+'_started.json'),dict(started_at_utc=now(),freeze_sha256=digest))
            predictions=[];batch=8 if model_id=='distilbert' else 32
            for start in range(0,len(rows),batch):
                block=rows[start:start+batch]
                valid=[r for r in block if model_id=='distilbert' or r.get('recurrent_status','ok')=='ok']
                p=adapter.predict([r['raw_text'] for r in valid]) if valid else np.empty((0,3))
                by_id={r['sample_id']:v.tolist() for r,v in zip(valid,p)}
                for r in block:
                    value=by_id.get(r['sample_id'])
                    predictions.append(dict(sample_id=r['sample_id'],status='ok' if value is not None else 'cleaned_empty',
                                            probabilities=value,prediction=int(np.argmax(value)) if value is not None else None))
                if start%512==0: print(f'{model_id} {partition} {start}/{len(rows)}',flush=True)
            once(path,dict(freeze_sha256=digest,completed_at_utc=now(),records=predictions))
        account=coverage([r['sample_id'] for r in rows],predictions)
        if partition=='internal_test' and account['n_predicted']!=4085: raise ValueError('Internal coverage failure')
        result_path=OUT/(model_id+'_'+partition+'.json')
        if result_path.exists():
            if read(result_path)['private_predictions_sha256']!=sha256(path): raise ValueError('First prediction evidence changed')
            continue
        # Persist exposure marker before opening external labels. No fitting interface imports these labels.
        exposure=OUT/'test_exposure.json'
        if not exposure.exists(): once(exposure,dict(first_metric_exposure_at_utc=now(),freeze_sha256=digest))
        labels=external_labels() if partition=='external_test' else {r['sample_id']:r['label_id'] for r in rows}
        successful=[r for r in predictions if r['status']=='ok']
        metrics=compute_metrics([labels[r['sample_id']] for r in successful],[r['probabilities'] for r in successful])
        # Aggregate error accounting, without publishing tweet text or sample IDs.
        error_lengths=[];correct_lengths=[];confident_wrong=0
        texts={r['sample_id']:r['raw_text'] for r in rows}
        for r in successful:
            correct=labels[r['sample_id']]==r['prediction']
            (correct_lengths if correct else error_lengths).append(len(texts[r['sample_id']].split()))
            confident_wrong+=int(not correct and max(r['probabilities'])>=.9)
        result=dict(schema_version=1,model_id=model_id,partition=partition,evidence_mode='artifact_evaluation',
                    run_id='m7-'+digest[:12],freeze_sha256=digest,completed_at_utc=now(),**account,**metrics,
                    private_predictions_sha256=sha256(path),sample_id_sha256=canonical_digest([r['sample_id'] for r in rows]),
                    error_analysis=dict(wrong_count=len(error_lengths),confidence_ge_09_wrong=confident_wrong,
                        mean_raw_words_wrong=float(np.mean(error_lengths)) if error_lengths else None,
                        mean_raw_words_correct=float(np.mean(correct_lengths)) if correct_lengths else None),
                    artifact_sha256=meta.get('model_sha256',frozen['payload']['files']['saved_models/bert_sentiment_model/model.safetensors']['sha256']),
                    selection=frozen['payload']['model_selection'][model_id])
        once(result_path,result)
        print('SAVED '+result_path.name+' macro_f1='+str(metrics['macro_f1']),flush=True)


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',
                      TF_CPP_MIN_LOG_LEVEL='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',USE_FLAX='0')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['freeze','evaluate','preservation'])
    parser.add_argument('--model',choices=MODELS)
    args=parser.parse_args()
    if args.command=='freeze': freeze()
    elif args.command=='preservation':
        actual=preservation()
        if actual!=read(OUT/'preservation_before.json'): raise ValueError('Preservation changed')
        once(OUT/'preservation_after.json',dict(status='PASS',accepted_payloads_unchanged=True,checked_at_utc=now(),preservation_sha256=canonical_digest(actual)))
    else:
        if not args.model: parser.error('--model is required')
        evaluate(args.model)


if __name__=='__main__': main()
