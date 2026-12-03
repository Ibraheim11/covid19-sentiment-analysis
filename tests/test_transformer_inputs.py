"""No private datasets or network required for transformer boundary tests."""
import json
import zipfile
import pytest
from src.contracts import canonical_digest,canonical_json
from src.training import transformer_inputs as inputs
from src.training.inputs import sha256
from src.training.transformer import optimizer_windows,verify_inventory
from scripts.verify_distilbert_artifacts import extract_trusted,validate_export


def test_complete_optimizer_windows_keep_final_partial():
    for batch in [4,8,16]:
        windows=optimizer_windows(32687,batch,1)
        assert len(windows)==2043 and sum(map(len,windows[-1]))==15
        covered=[i for window in windows for micro in window for i in micro]
        assert sorted(covered)==list(range(32687))
        assert windows==optimizer_windows(32687,batch,1)
        assert windows!=optimizer_windows(32687,batch,2)


def fixture_inputs(tmp_path,monkeypatch):
    rows={p:[dict(sample_id=p+'-1',raw_text='  NOT cleaned!\nhttps://example.invalid/ @Person\u0085next\u2028line  ',label_id=1)] for p in ['train','validation']}
    monkeypatch.setattr(inputs,'COUNTS',dict(train=1,validation=1))
    monkeypatch.setattr(inputs,'ID_HASHES',{p:canonical_digest([p+'-1']) for p in rows})
    records={}
    for part,data in rows.items():
        p=tmp_path/(part+'.jsonl');p.write_text(canonical_json(data[0])+'\n',encoding='utf-8')
        records[p.name]=dict(sha256=sha256(p))
    manifest=dict(dataset_id=inputs.DATASET_ID,split_sha256=inputs.SPLIT_SHA256,
                  m3_manifest_sha256=inputs.M3_MANIFEST_SHA256,test_data_included=False,files=records)
    path=tmp_path/'inputs.json';path.write_text(canonical_json(manifest),encoding='utf-8')
    return rows,manifest,path


def test_raw_text_preserved_and_tampering_rejected(tmp_path,monkeypatch):
    rows,m,path=fixture_inputs(tmp_path,monkeypatch)
    actual,_=inputs.load(tmp_path,sha256(path))
    assert actual==rows
    (tmp_path/'train.jsonl').write_text('tampered',encoding='utf-8')
    with pytest.raises(ValueError,match='integrity'):
        inputs.load(tmp_path,sha256(path))


def test_test_data_and_reordered_identity_rejected(tmp_path,monkeypatch):
    rows,m,path=fixture_inputs(tmp_path,monkeypatch)
    m['files']['internal_test.jsonl']={}
    path.write_text(canonical_json(m),encoding='utf-8')
    with pytest.raises(ValueError,match='Only train/validation'):
        inputs.load(tmp_path,sha256(path))
    del m['files']['internal_test.jsonl']
    rows['train'][0]['sample_id']='unexpected-id'
    (tmp_path/'train.jsonl').write_text(canonical_json(rows['train'][0])+'\n',encoding='utf-8')
    m['files']['train.jsonl']['sha256']=sha256(tmp_path/'train.jsonl')
    path.write_text(canonical_json(m),encoding='utf-8')
    with pytest.raises(ValueError,match='frozen sample coverage'):
        inputs.load(tmp_path,sha256(path))


def test_export_integrity_and_archive_traversal(tmp_path):
    payload=tmp_path/'config.json';payload.write_text('{}',encoding='utf-8')
    records={'config.json':dict(bytes=payload.stat().st_size,sha256=sha256(payload))}
    payload.write_text('{"changed":true}',encoding='utf-8')
    with pytest.raises(ValueError,match='integrity/path'):
        verify_inventory(tmp_path,records)
    with zipfile.ZipFile(tmp_path/'bad.zip','w') as z:
        z.writestr('../outside','bad')
    with pytest.raises(ValueError,match='Unsafe archive'):
        extract_trusted(tmp_path/'bad.zip',sha256(tmp_path/'bad.zip'),tmp_path/'out')
    with pytest.raises(ValueError,match='integrity/path'):
        verify_inventory(tmp_path,{'../outside':dict(bytes=3,sha256='bad')})
    path=tmp_path/'export_manifest.json';path.write_text(json.dumps(dict(evidence_mode='synthetic_smoke',complete=True)))
    with pytest.raises(ValueError,match='Synthetic'):
        validate_export(tmp_path,sha256(path),{})
