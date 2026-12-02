from types import SimpleNamespace
import pytest
from src.contamination import apply_whitespace_policy
from src.data import DevelopmentRecord, InputRecord
from src.eligibility import cleaned_policy, near_duplicate_audit
from src.splitting import split_records


def row(i,text,label=0):
    labels=['Negative','Neutral','Positive']
    return DevelopmentRecord(str(i),i,text,labels[label],labels[label],label,None)


def test_cleaned_conflict_contamination_collapse_empty():
    rows=[row(1,'DOGS'),row(2,'dogs',2),row(3,'food!'),row(4,'food'),row(5,'the'),row(6,'water'),row(7,'water!')]
    ext=[InputRecord('external','food?')]
    previous=apply_whitespace_policy(rows,ext)
    outputs=['dog','dog','food','food','','water','water']
    clean={r.sample_id:SimpleNamespace(cleaned_text=t) for r,t in zip(rows,outputs)}
    clean['external']=SimpleNamespace(cleaned_text='food')
    eligible,excluded,groups,audit=cleaned_policy(rows,ext,clean,previous)
    assert [r['sample_id'] for r in eligible]==['6']
    assert audit['primary_reasons']=={'cleaned_empty':1,'duplicate_excess':1,'external_overlap':2,'label_conflict':2}
    assert len(excluded)+len(eligible)==len(rows)
    with pytest.raises(TypeError):
        cleaned_policy(rows,rows,clean,previous)


def test_lineage_survives_prior_collapse():
    rows=[row(1,'food water'),row(2,'food  water'),row(3,'food water!')]
    prev=apply_whitespace_policy(rows,[])
    clean={r.sample_id:SimpleNamespace(cleaned_text='food water') for r in rows}
    eligible,excluded,groups,_=cleaned_policy(rows,[],clean,prev)
    assert len(eligible)==1 and len(excluded)==1
    assert {m['sample_id'] for m in groups[0]['members']}=={'1','2','3'}


def test_split_deterministic_isolated():
    rows=[dict(sample_id=f'{i:04}',group_id=f'g{i//2}',label_id=(i//2)%3) for i in range(600)]
    a=split_records(rows)
    assert a==split_records(list(reversed(rows)))
    assert len(a['assignments'])==600 and not a['review_warnings']
    group_parts={}
    for r in a['assignments']:
        assert group_parts.setdefault(r['group_id'],r['partition'])==r['partition']
    with pytest.raises(ValueError):
        split_records(rows[:12])


def test_near_duplicate_bounded_label_free():
    ext=[InputRecord('external','a long synthetic sentence with food water and supplies')]
    rows=[dict(sample_id=str(i),raw_text=ext[0].raw_text+'!') for i in range(20)]
    result=near_duplicate_audit(rows,ext,max_bucket=2,max_candidates=5)
    assert result['compared']==5 and result['saturated_insertions']>0
    assert result['matches']>0 and not result['exhaustive']
    assert result==near_duplicate_audit(rows,ext,max_bucket=2,max_candidates=5)


@pytest.mark.compatibility
def test_training_only_encoding_padding_and_trusted_reload(tmp_path):
    import hashlib
    import pickle
    import numpy as np
    from src.tokenization import fit_encoding,encode_rows,trusted_load
    rows=[dict(sample_id=str(i),recurrent_text='food '+str(i),simple_label=['Negative','Neutral','Positive'][i],label_id=i) for i in range(3)]
    rows.append(dict(sample_id='held',recurrent_text='heldonly',simple_label='Negative',label_id=0))
    assignments=[dict(sample_id=r['sample_id'],partition='validation' if r['sample_id']=='held' else 'train') for r in rows]
    encoder,tok,config=fit_encoding(rows,assignments,'spec','resource')
    assert 'heldonly' not in tok.word_index and tok.texts_to_sequences(['heldonly'])==[[1]]
    x,y=encode_rows(rows,tok,encoder,config)
    assert x.shape==(4,16) and x[-1,0]==1 and np.all(x[:,2:]==0)
    for obj in (encoder,tok):
        path=tmp_path/'trusted.pkl'; path.write_bytes(pickle.dumps(obj,protocol=4))
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert type(trusted_load(path,digest)) is type(obj)
        with pytest.raises(ValueError):
            trusted_load(path,'0'*64)
