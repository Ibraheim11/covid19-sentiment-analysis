"""Pure synthetic bundle extension and accepted RNN preservation checks."""

import json
from pathlib import Path
import pytest
from src.training.bundles import extend_with_bilstm
from src.training.inputs import sha256
from src.training.recurrent import atomic_json


def fixture_bundle(root):
    saved=root/'saved_models';saved.mkdir()
    old=dict(schema_version=1,bundle_id='m4',dataset_id='frozen',split_sha256='split',freeze_digest=None,
             complete=True,model_ids=['rnn'],scope='M4_rnn_only',label_order=['Negative','Neutral','Positive'],
             producer_run_ids=['rnn-run'],dependency_resource_metadata_refs=['model_metadata.json'],files=[])
    for name in ['rnn_model.keras','model_metadata.json']:
        (saved/name).write_bytes(b'accepted synthetic RNN '+name.encode())
        old['files'].append(dict(relative_path=name,sha256=sha256(saved/name),bytes=(saved/name).stat().st_size,
                                 role='rnn',model_id='rnn',required=True))
    atomic_json(saved/'artifact_manifest.json',old)
    (saved/'m4_artifact_manifest.json').write_bytes((saved/'artifact_manifest.json').read_bytes())
    atomic_json(root/'reports/manifests/m4/acceptance.json',dict(saved_artifact_manifest_sha256=sha256(saved/'m4_artifact_manifest.json')))
    for name in ['lstm_model.keras','lstm_metadata.json','lstm_history.json','lstm_validation_metrics.json']:
        (saved/name).write_bytes(b'synthetic BiLSTM '+name.encode())
    return saved,old


def test_extension_preserves_rnn_entries_and_is_idempotent(tmp_path):
    saved,old=fixture_bundle(tmp_path)
    before={r['relative_path']:sha256(saved/r['relative_path']) for r in old['files']}
    result=extend_with_bilstm(tmp_path,'bilstm-run')
    assert result['files'][:len(old['files'])]==old['files']
    assert result['model_ids']==['rnn','bilstm'] and result['freeze_digest'] is None
    assert before=={name:sha256(saved/name) for name in before}
    assert extend_with_bilstm(tmp_path,'bilstm-run')==result


def test_changed_rnn_payload_blocks_extension(tmp_path):
    saved,_=fixture_bundle(tmp_path)
    (saved/'rnn_model.keras').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='Accepted RNN'):
        extend_with_bilstm(tmp_path,'bilstm-run')
