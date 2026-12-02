"""Independent saved-data checks; synthetic mask check, no model fitting."""

import hashlib
import json
import os
from pathlib import Path
from src.config import PROJECT_ROOT
from src.contracts import canonical_digest, canonical_json
from src.contamination import whitespace_key
from src.integrity import verify_originals
from src.preprocessing import preprocessing_spec
from src.splitting import split_records
from scripts.audit_data import read_jsonl, write_verified


def verify(root=PROJECT_ROOT):
    spec=preprocessing_spec()
    manifests=[p for p in (root/'reports/manifests').glob('*/dataset_manifest.json')
               if json.loads(p.read_text(encoding='utf-8')).get('preprocessing_sha256')==canonical_digest(spec)]
    assert len(manifests)==1
    path=manifests[0]; manifest=json.loads(path.read_text(encoding='utf-8'))
    payload=dict(manifest); expected=payload.pop('payload_sha256')
    assert canonical_digest(payload)==expected
    private=root/'data/processed'/manifest['dataset_id']
    for name,record in manifest['private_files'].items():
        assert hashlib.sha256((private/name).read_bytes()).hexdigest()==record['sha256']
    rows=list(read_jsonl(private/'eligible.jsonl'))
    external=list(read_jsonl(private/'external_inputs.jsonl'))
    excluded=list(read_jsonl(private/'exclusions.jsonl'))
    assert len(rows)+len(excluded)==manifest['initial_original_count']
    assert len({r['sample_id'] for r in rows+excluded})==manifest['initial_original_count']
    assert len(external)==manifest['external_rows_preserved']==3798
    ext_white={whitespace_key(r['raw_text']) for r in external}
    ext_clean={r['recurrent_text'] for r in external}-{''}
    assert all(whitespace_key(r['raw_text']) not in ext_white and r['recurrent_text'] not in ext_clean for r in rows)
    split=json.loads((private/'split_manifest.json').read_text())
    rerun=split_records(rows)
    assert rerun['assignments']==split['assignments']
    assert rerun['counts_by_partition_class']==split['counts_by_partition_class']
    assignment={r['sample_id']:r['partition'] for r in split['assignments']}
    for key in ('group_id','cleaned_fingerprint','whitespace_fingerprint'):
        seen={}
        for r in rows:
            assert seen.setdefault(r[key],assignment[r['sample_id']])==assignment[r['sample_id']]
    import numpy as np
    tensors={}
    for part in ('train','validation','internal_test'):
        subset=[r for r in rows if assignment[r['sample_id']]==part]
        assert canonical_digest([r['sample_id'] for r in subset])==manifest['sequence_shapes'][part]['id_order_hash']
        x=np.load(private/f'{part}_x.npy',allow_pickle=False)
        y=np.load(private/f'{part}_y.npy',allow_pickle=False)
        assert x.shape==(len(subset),manifest['sequence']['max_len'])
        assert y.tolist()==[r['label_id'] for r in subset]
        assert x.min()>=0 and x.max()<manifest['sequence']['input_dim'] and np.all(x.any(axis=1))
        for suffix in ('x','y'):
            p=private/f'{part}_{suffix}.npy'
            tensors[p.name]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    from src.tokenization import trusted_load
    tokenizer=trusted_load(root/'saved_models/keras_tokenizer.pkl',manifest['artifact_files']['keras_tokenizer.pkl']['sha256'])
    train_ids={r['sample_id'] for r in split['assignments'] if r['partition']=='train'}
    train_words={t for r in rows if r['sample_id'] in train_ids for t in r['recurrent_text'].split()}
    assert set(tokenizer.word_index)-{'<OOV>'}==train_words
    assert canonical_digest(sorted(train_ids))==manifest['sequence']['training_ID_hash']
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1')
    from tensorflow.keras.layers import Embedding
    mask=Embedding(input_dim=manifest['sequence']['input_dim'],output_dim=2,mask_zero=True).compute_mask(np.array([[1,2,0]],dtype='int32'))
    assert mask.numpy().tolist()==[[True,True,False]]
    sources=verify_originals(root)
    result=dict(schema_version=1,dataset_id=manifest['dataset_id'],dataset_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                complete_accounting=True,external_intersection_count=0,split_id_group_and_both_key_disjointness=True,
                deterministic_split_rerun=True,training_only_vocabulary_verified=True,embedding_mask_verified=True,
                tensor_files=tensors,source_hashes=sources,
                implementation_files={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in
                                      ['src/preprocessing.py','src/eligibility.py','src/splitting.py','src/tokenization.py','scripts/prepare_m3.py']})
    write_verified(path.parent/'validation.json',(canonical_json(result)+'\n').encode())
    print('M3_VALIDATION_PASS '+canonical_digest(result),flush=True)
    return result


if __name__=='__main__':
    verify()
