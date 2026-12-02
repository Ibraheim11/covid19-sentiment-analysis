"""Verify frozen M3 inputs, then expose only training/validation tensors to a runner."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from src.contracts import canonical_digest, canonical_json

DATASET_ID = '8cedeef950f6321e6af476df49746cb979ffa9eafbed20105d3f8a810be8d704'
M3_MANIFEST_SHA256 = '4ed32feee3d7670457d4993207d03d421d016652fc8585bfcb96192110c1cd05'
M3_VALIDATION_SHA256 = 'a0592a136c201c387adeb04479f5f2d9efd0351f7178cf7bd4ddec773d977f37'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_verified(path, digest):
    if Path(path).is_symlink() or sha256(path) != digest:
        raise ValueError(f'Frozen artifact integrity failure: {Path(path).name}')
    return json.loads(Path(path).read_text(encoding='utf-8'))


def prepare_inputs(root, destination):
    """Local staging only. No uploads, preprocessing, fitting or test-array access."""
    root, destination = Path(root), Path(destination)
    base = root/'reports/manifests'/DATASET_ID
    m = read_verified(base/'dataset_manifest.json', M3_MANIFEST_SHA256)
    validation = read_verified(base/'validation.json',M3_VALIDATION_SHA256)
    if validation['dataset_manifest_sha256'] != M3_MANIFEST_SHA256:
        raise ValueError('M3 validation provenance differs')
    for name, record in m['artifact_files'].items():
        if sha256(root/'saved_models'/name) != record['sha256']:
            raise ValueError('Shared M3 artifact changed')
    seq = json.loads((root/'saved_models/sequence_config.json').read_text(encoding='utf-8'))
    if (seq['num_words'],seq['max_len'],seq['padding'],seq['truncating'],seq['pad_index'],seq['oov_index']) != (20000,28,'post','post',0,1):
        raise ValueError('Frozen sequence settings changed')
    private = root/'data/processed'/DATASET_ID
    split = read_verified(private/'split_manifest.json',m['private_files']['split_manifest.json']['sha256'])
    if split['payload_sha256'] != m['split_sha256']:
        raise ValueError('Frozen split mismatch')
    destination.mkdir(parents=True,exist_ok=True)
    files, ids = {}, {}
    for part, expected in [('train',32687),('validation',4086)]:
        assignments = sorted((r for r in split['assignments'] if r['partition']==part),key=lambda r:r['sample_id'])
        ids[part] = [r['sample_id'] for r in assignments]
        if len(assignments)!=expected or canonical_digest(ids[part])!=m['sequence_shapes'][part]['id_order_hash']:
            raise ValueError('Training/validation identity coverage mismatch')
        for suffix in ('x','y'):
            name=f'{part}_{suffix}.npy'
            expected_hash=validation['tensor_files'][name]['sha256']
            if sha256(private/name)!=expected_hash:
                raise ValueError('Frozen tensor hash mismatch')
            target=destination/name
            if target.exists() and sha256(target)!=expected_hash:
                raise ValueError('Conflicting training staging file')
            if not target.exists():
                shutil.copyfile(private/name,target)
            files[name]=dict(sha256=expected_hash,bytes=target.stat().st_size)
        if np.load(destination/f'{part}_y.npy',allow_pickle=False).tolist()!=[r['label_id'] for r in assignments]:
            raise ValueError('Frozen label alignment mismatch')
    payload=dict(schema_version=1,dataset_id=DATASET_ID,m3_manifest_sha256=M3_MANIFEST_SHA256,
                 split_sha256=m['split_sha256'],sequence=seq,files=files,ids=ids,
                 shared_artifact_files=m['artifact_files'],test_data_included=False)
    path=destination/'training_inputs.json'
    content=(canonical_json(payload)+'\n').encode()
    if path.exists() and path.read_bytes()!=content:
        raise ValueError('Conflicting training input manifest')
    path.write_bytes(content)
    return path,sha256(path)


def verify_frozen_integrity(root):
    """Byte hashes only for held-out files; no test labels are parsed or evaluated."""
    root=Path(root)
    base=root/'reports/manifests'/DATASET_ID
    m=read_verified(base/'dataset_manifest.json',M3_MANIFEST_SHA256)
    v=read_verified(base/'validation.json',M3_VALIDATION_SHA256)
    checked={}
    for prefix,records in [('data/processed/'+DATASET_ID,m['private_files']),
                           ('data/processed/'+DATASET_ID,v['tensor_files']),('saved_models',m['artifact_files'])]:
        for name,record in records.items():
            relative=prefix+'/'+name
            actual=sha256(root/relative)
            if actual!=record['sha256']:
                raise ValueError('Frozen M3 integrity failure: '+name)
            checked[relative]=actual
    from src.integrity import verify_originals
    return dict(schema_version=1,m3_manifest_sha256=M3_MANIFEST_SHA256,m3_validation_sha256=M3_VALIDATION_SHA256,
                frozen_files=checked,source_hashes=verify_originals(root),test_labels_parsed=False)


@dataclass
class TrainingInputs:
    train_x: np.ndarray
    train_y: np.ndarray
    validation_x: np.ndarray
    validation_y: np.ndarray
    train_ids: list[str]
    validation_ids: list[str]
    provenance: dict


def load_inputs(folder, trusted_sha256):
    folder=Path(folder)
    m=read_verified(folder/'training_inputs.json',trusted_sha256)
    if m['dataset_id']!=DATASET_ID or m['m3_manifest_sha256']!=M3_MANIFEST_SHA256 or m['test_data_included']:
        raise ValueError('Unaccepted training input provenance')
    expected_files={f'{p}_{s}.npy' for p in ('train','validation') for s in ('x','y')}
    if set(m['files'])!=expected_files or set(m['ids'])!={'train','validation'}:
        raise ValueError('Training API accepts train/validation only')
    arrays={}
    for name,record in m['files'].items():
        if (folder/name).is_symlink() or sha256(folder/name)!=record['sha256']:
            raise ValueError('Training input tensor hash mismatch')
        arrays[name]=np.load(folder/name,allow_pickle=False)
    for part in ('train','validation'):
        x,y=arrays[f'{part}_x.npy'],arrays[f'{part}_y.npy']
        if x.shape!=(len(m['ids'][part]),28) or y.shape!=(len(x),) or not np.issubdtype(x.dtype,np.integer) or not np.issubdtype(y.dtype,np.integer):
            raise ValueError('Tensor shape/dtype mismatch')
        if x.min()<0 or x.max()>=20000 or not x.any(axis=1).all() or not np.isin(y,[0,1,2]).all():
            raise ValueError('Tensor values violate frozen contract')
        if len(set(m['ids'][part]))!=len(x):
            raise ValueError('Duplicate training input IDs')
    if set(m['ids']['train'])&set(m['ids']['validation']):
        raise ValueError('Training-validation leakage')
    if (len(m['ids']['train']),len(m['ids']['validation']))!=(32687,4086):
        raise ValueError('Full frozen partitions required')
    return TrainingInputs(arrays['train_x.npy'],arrays['train_y.npy'],arrays['validation_x.npy'],
                          arrays['validation_y.npy'],m['ids']['train'],m['ids']['validation'],
                          dict(m,training_inputs_sha256=trusted_sha256))
