"""Run fixed M3 preprocessing, splitting and encoding; never train sentiment models."""

from collections import Counter
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle

from src.config import PROJECT_ROOT
from src.contracts import canonical_digest, canonical_json
from src.contamination import apply_whitespace_policy
from src.data import load_originals, prepare_development
from src.eligibility import cleaned_policy, near_duplicate_audit
from src.integrity import verify_originals
from src.preprocessing import preprocess_recurrent, preprocessing_spec
from src.splitting import split_records
from src.tokenization import encode_rows, fit_encoding, trusted_load
from scripts.audit_data import jsonl_bytes, write_verified


def run(root=PROJECT_ROOT, fresh=False):
    for key, value in dict(CUDA_VISIBLE_DEVICES='-1', TF_NUM_INTEROP_THREADS='1', TF_NUM_INTRAOP_THREADS='1',
                           OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1').items():
        os.environ[key] = value
    verify_originals(root)
    dev, ext = load_originals(root)
    records, inputs = prepare_development(dev), ext.input_records()
    previous = apply_whitespace_policy(records, inputs)
    spec = preprocessing_spec()
    spec_hash = canonical_digest(spec)
    cache = root / '.runtime' / ('m3-clean-' + spec_hash + '.jsonl')
    # Cache is only a performance aid; bind every row to raw input hash and full spec.
    from src.preprocessing import CleanResult
    cached = {}
    if cache.exists():
        from scripts.audit_data import read_jsonl
        for r in read_jsonl(cache):
            cached[r['sample_id']] = r
    clean = {}
    cache_rows = []
    valid_cache = not fresh and cache.exists() and cache.with_suffix('.sha256').exists() and hashlib.sha256(cache.read_bytes()).hexdigest() == cache.with_suffix('.sha256').read_text().strip()
    for n, row in enumerate([*records, *inputs]):
        if row.raw_text is None:
            continue
        raw_hash = hashlib.sha256(row.raw_text.encode('utf-8')).hexdigest()
        old = cached.get(row.sample_id)
        # Cache output integrity is pinned in an independently written digest sidecar.
        if valid_cache and old and old['raw_sha256'] == raw_hash:
            result = CleanResult(**dict(old['result'], tokens=tuple(old['result']['tokens'])))
        else:
            result = preprocess_recurrent(row.raw_text)
        clean[row.sample_id] = result
        cache_rows.append(dict(sample_id=row.sample_id, raw_sha256=raw_hash, result=dict(asdict(result),tokens=list(result.tokens))))
        if n % 5000 == 0:
            print(f'PREPROCESS {n}/{len(records)+len(inputs)}', flush=True)
    cache.parent.mkdir(exist_ok=True)
    content = jsonl_bytes(cache_rows)
    cache.write_bytes(content)
    cache.with_suffix('.sha256').write_text(hashlib.sha256(content).hexdigest(), encoding='utf-8')
    eligible, exclusions, groups, audit = cleaned_policy(records, inputs, clean, previous)
    identity = dict(stage='final_eligible', sources=[dev.source_metadata(),ext.source_metadata()],
                    preprocessing=spec, policy='m3-cleaned-v1', eligible=[{k:r[k] for k in ('sample_id','label_id','group_id')} for r in eligible])
    dataset_id = canonical_digest(identity)
    private = root / 'data/processed' / dataset_id
    public = root / 'reports/manifests' / dataset_id
    split = split_records(eligible)
    split.update(dataset_id=dataset_id, preprocessing_sha256=spec_hash, resource_sha256=spec['resource_sha256'])
    split.pop('payload_sha256')
    split['payload_sha256'] = canonical_digest(split)
    near = near_duplicate_audit(eligible, inputs)
    near_examples = near.pop('private_examples')
    encoder, tokenizer, sequence = fit_encoding(eligible, split['assignments'], spec_hash, spec['resource_sha256'])
    saved = root / 'saved_models'
    saved.mkdir(exist_ok=True)
    files = {}
    for name, obj in [('label_encoder.pkl',encoder),('keras_tokenizer.pkl',tokenizer)]:
        payload = pickle.dumps(obj, protocol=4)
        write_verified(saved/name,payload)
        files[name] = dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
    loaded_encoder = trusted_load(saved/'label_encoder.pkl',files['label_encoder.pkl']['sha256'])
    loaded_tokenizer = trusted_load(saved/'keras_tokenizer.pkl',files['keras_tokenizer.pkl']['sha256'])
    assert loaded_encoder.transform(['Negative','Neutral','Positive']).tolist() == [0,1,2]
    assert loaded_tokenizer.to_json() == tokenizer.to_json()
    sequence.update(tokenizer_sha256=files['keras_tokenizer.pkl']['sha256'], dataset_id=dataset_id, split_sha256=split['payload_sha256'])
    payload = (canonical_json(sequence)+'\n').encode()
    write_verified(saved/'sequence_config.json',payload)
    files['sequence_config.json'] = dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
    assignments = {r['sample_id']:r for r in split['assignments']}
    shapes = {}
    import numpy as np
    for partition in ('train','validation','internal_test'):
        subset = [r for r in eligible if assignments[r['sample_id']]['partition'] == partition]
        x,y = encode_rows(subset,tokenizer,encoder,sequence)
        xx, yy = encode_rows(subset,loaded_tokenizer,loaded_encoder,sequence)
        np.testing.assert_array_equal(x,xx)
        np.testing.assert_array_equal(y,yy)
        shapes[partition] = dict(x=list(x.shape),y=list(y.shape),id_order_hash=canonical_digest([r['sample_id'] for r in subset]))
        private.mkdir(parents=True,exist_ok=True)
        for name, array in [('x',x),('y',y)]:
            import io
            stream=io.BytesIO(); np.save(stream,array,allow_pickle=False)
            write_verified(private/f'{partition}_{name}.npy',stream.getvalue())
    external_rows = [dict(sample_id=r.sample_id,raw_text=r.raw_text,recurrent_text=clean[r.sample_id].cleaned_text,
                         recurrent_status=clean[r.sample_id].status) for r in inputs]
    all_exclusions = sorted([*previous.exclusions,*exclusions],key=lambda r:r['row_ordinal'])
    all_exclusions = [dict(r, schema_version=1, source_role='development', source_sha256=dev.source_sha256,
                           cleaned_fingerprint=hashlib.sha256(clean[r['sample_id']].cleaned_text.encode()).hexdigest()
                           if r['sample_id'] in clean else None) for r in all_exclusions]
    source_by_id = {r.sample_id:r for r in records}
    groups = [dict(g, schema_version=1,
                   original_labels=sorted({source_by_id[m['sample_id']].original_label for m in g['members']}),
                   simple_labels=sorted({source_by_id[m['sample_id']].simple_label for m in g['members']})) for g in groups]
    assert len({r['sample_id'] for r in all_exclusions}) == len(all_exclusions)
    assert len(all_exclusions)+len(eligible)==len(records)
    payloads = {'eligible.jsonl':jsonl_bytes(eligible),'external_inputs.jsonl':jsonl_bytes(external_rows),
                'exclusions.jsonl':jsonl_bytes(all_exclusions),'groups.jsonl':jsonl_bytes(groups),
                'm2_groups.jsonl':jsonl_bytes(previous.groups),'near_examples.jsonl':jsonl_bytes(near_examples),
                'split_manifest.json':(canonical_json(split)+'\n').encode(), 'identity.json':(canonical_json(identity)+'\n').encode()}
    for name,payload in payloads.items():
        write_verified(private/name,payload)
    manifest = dict(schema_version=1,stage='final_eligible',dataset_id=dataset_id,training_ready=True,
                    sources=identity['sources'],initial_original_count=len(records),m2=previous.diagnostics,m3=audit,
                    eligible_count=len(eligible),eligible_class_counts=dict(sorted(Counter(r['simple_label'] for r in eligible).items())),
                    original_class_counts=dict(sorted(Counter(r.original_label for r in records).items())),
                    simple_class_counts=dict(sorted(Counter(r.simple_label for r in records).items())),
                    eligible_id_hash=canonical_digest([r['sample_id'] for r in eligible]),
                    exclusion_manifest_hash=hashlib.sha256(payloads['exclusions.jsonl']).hexdigest(),
                    group_lineage_hash=hashlib.sha256(payloads['groups.jsonl']).hexdigest(),
                    total_exclusion_reasons=dict(sorted(Counter(r['primary_reason'] for r in all_exclusions).items())),
                    external_rows_preserved=len(inputs),external_status=dict(Counter(r['recurrent_status'] for r in external_rows)),
                    external_labels_used_for_selection=False, preprocessing=spec, preprocessing_sha256=spec_hash,
                    external_input_view=dict(source_sha256=ext.source_sha256,total_count=len(inputs),
                                             input_id_hash=canonical_digest([r.sample_id for r in inputs]),
                                             raw_text_spec='Unmodified ISO-8859-1 decoded OriginalTweet',
                                             contamination_key_hashes=canonical_digest(sorted({hashlib.sha256(clean[r.sample_id].cleaned_text.encode()).hexdigest() for r in inputs})),
                                             status_count=dict(Counter(r['recurrent_status'] for r in external_rows))),
                    split_sha256=split['payload_sha256'],counts_by_partition_class=split['counts_by_partition_class'],
                    achieved_ratios=split['achieved_ratios'],review_warnings=split['review_warnings'],sequence=sequence,
                    near_duplicates=near,sequence_shapes=shapes,label_mapping={'Negative':0,'Neutral':1,'Positive':2},
                    artifact_files=files,save_load_equivalence=True,
                    dependencies={p:importlib.metadata.version(p) for p in ('numpy','scikit-learn','tensorflow','keras','nltk','emoji','contractions')},
                    transformer_contract=dict(text_field='raw_text',id_field='sample_id',shared_split_sha256=split['payload_sha256'],
                                              max_length=128,truncation=True,padding='dynamic_batch',attention_mask=True,
                                              tokenizer_fitted=False,weights_downloaded=False),
                    private_files={n:dict(bytes=len(p),sha256=hashlib.sha256(p).hexdigest()) for n,p in payloads.items()})
    manifest['payload_sha256']=canonical_digest(manifest)
    write_verified(public/'dataset_manifest.json',(canonical_json(manifest)+'\n').encode())
    write_verified(public/'preprocessing_config.json',(canonical_json(spec)+'\n').encode())
    verify_originals(root)
    print(json.dumps({k:manifest[k] for k in ('dataset_id','m3','eligible_class_counts','external_status','counts_by_partition_class','achieved_ratios','near_duplicates')},indent=2),flush=True)
    return manifest


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fresh', action='store_true', help='Recompute every cleaned row without cache')
    run(fresh=parser.parse_args().fresh)
