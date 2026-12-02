"""Minimal raw-text train/validation transfer; never expose held-out rows to fitting."""
import json
from pathlib import Path
from src.contracts import canonical_digest, canonical_json
from .inputs import DATASET_ID, M3_MANIFEST_SHA256, read_verified, sha256

SPLIT_SHA256 = '7de3ceba628682be0d467f1eee824e7a103c7ce1fbfea1eee76543f12bc35454'
ID_HASHES = {'train':'07d28b8f81c101187efc3c24d52a2f2574013a1476503ede80d2cb2a7647a14c',
             'validation':'28b2c5a342ebc604110c9c0b7bb32a7ef7ce0f9f84bdf0ca7fbe48ac076ef5f6'}
COUNTS = {'train':32687, 'validation':4086}


def write_once(path, content):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_bytes()!=content:
        raise ValueError('Conflicting transfer payload: '+path.name)
    if not path.exists():
        path.write_bytes(content)


def prepare(root, destination):
    root=Path(root); destination=Path(destination)
    m=read_verified(root/'reports/manifests'/DATASET_ID/'dataset_manifest.json',M3_MANIFEST_SHA256)
    private=root/'data/processed'/DATASET_ID
    split=read_verified(private/'split_manifest.json',m['private_files']['split_manifest.json']['sha256'])
    if split['payload_sha256']!=SPLIT_SHA256:
        raise ValueError('Frozen split changed')
    if sha256(private/'eligible.jsonl')!=m['private_files']['eligible.jsonl']['sha256']:
        raise ValueError('Frozen raw-text payload changed')
    # Read only raw text from eligibility; labels come solely from authorized assignments.
    wanted={r['sample_id'] for r in split['assignments'] if r['partition'] in COUNTS}
    raw={}
    with (private/'eligible.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['sample_id'] in wanted:
                raw[row['sample_id']]=row['raw_text']
    files={}
    for part,count in COUNTS.items():
        assignments=sorted((r for r in split['assignments'] if r['partition']==part),key=lambda r:r['sample_id'])
        ids=[r['sample_id'] for r in assignments]
        if len(ids)!=count or canonical_digest(ids)!=ID_HASHES[part]:
            raise ValueError('Frozen ID identity mismatch')
        rows=[dict(sample_id=r['sample_id'],raw_text=raw[r['sample_id']],label_id=r['label_id']) for r in assignments]
        path=destination/(part+'.jsonl')
        write_once(path,(''.join(canonical_json(r)+'\n' for r in rows)).encode('utf-8'))
        files[path.name]=dict(bytes=path.stat().st_size,sha256=sha256(path),count=count,id_sha256=ID_HASHES[part])
    manifest=dict(schema_version=1,dataset_id=DATASET_ID,split_sha256=SPLIT_SHA256,
                  m3_manifest_sha256=M3_MANIFEST_SHA256,files=files,test_data_included=False,
                  text_contract='unchanged ISO-8859-1 decoded raw_text; no cleaner or vocabulary fitting')
    path=destination/'inputs.json'
    write_once(path,(canonical_json(manifest)+'\n').encode('utf-8'))
    return path,sha256(path)


def load(folder, trusted_digest):
    folder=Path(folder); m=read_verified(folder/'inputs.json',trusted_digest)
    if (m['dataset_id'],m['split_sha256'],m['m3_manifest_sha256'],m['test_data_included'])!=(DATASET_ID,SPLIT_SHA256,M3_MANIFEST_SHA256,False):
        raise ValueError('Unaccepted transformer provenance')
    if set(m['files'])!={'train.jsonl','validation.jsonl'}:
        raise ValueError('Only train/validation inputs are allowed')
    data={}
    for part,count in COUNTS.items():
        name=part+'.jsonl';record=m['files'][name]
        if (folder/name).is_symlink() or sha256(folder/name)!=record['sha256']:
            raise ValueError('Raw-text integrity failure')
        # Unicode NEL/line separators can occur inside raw tweets; JSONL splits only on LF.
        with (folder/name).open(encoding='utf-8') as stream:
            rows=[json.loads(line) for line in stream]
        if any(set(r)!={'sample_id','raw_text','label_id'} or not isinstance(r['raw_text'],str) or r['label_id'] not in [0,1,2] for r in rows):
            raise ValueError('Invalid raw-text row contract')
        ids=[r['sample_id'] for r in rows]
        if len(rows)!=count or len(set(ids))!=count or canonical_digest(ids)!=ID_HASHES[part]:
            raise ValueError('Incomplete or reordered frozen sample coverage')
        data[part]=rows
    if {r['sample_id'] for r in data['train']}&{r['sample_id'] for r in data['validation']}:
        raise ValueError('Train/validation overlap')
    return data,m
