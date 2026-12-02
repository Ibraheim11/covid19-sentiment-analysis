"""Extend the shared bundle while preserving every accepted RNN payload byte."""

import json
from pathlib import Path
from src.contracts import canonical_digest
from .inputs import sha256,read_verified
from .recurrent import atomic_json


def extend_with_bilstm(root,run_id):
    saved=Path(root)/'saved_models'
    m4_acceptance=json.loads((Path(root)/'reports/manifests/m4/acceptance.json').read_text())
    m4_digest=m4_acceptance['saved_artifact_manifest_sha256']
    old=read_verified(saved/'m4_artifact_manifest.json',m4_digest)
    files=list(old['files'])
    for record in files:
        if sha256(saved/record['relative_path'])!=record['sha256']:
            raise ValueError('Accepted RNN bundle payload changed')
    new_names=['lstm_model.keras','lstm_metadata.json','lstm_history.json','lstm_validation_metrics.json']
    for name in new_names:
        files.append(dict(relative_path=name,role='bilstm',model_id='bilstm',required=True,
                          bytes=(saved/name).stat().st_size,sha256=sha256(saved/name)))
    files.append(dict(relative_path='m4_artifact_manifest.json',role='historical_manifest',model_id='rnn',required=True,
                      bytes=(saved/'m4_artifact_manifest.json').stat().st_size,sha256=m4_digest))
    if len({r['relative_path'] for r in files})!=len(files):
        raise ValueError('Duplicate shared artifact path')
    result=dict(old,bundle_id=canonical_digest({'prior_bundle':old['bundle_id'],'files':files}),
                model_ids=['rnn','bilstm'],scope='M5_recurrent_models_only',files=files,
                producer_run_ids=[*old['producer_run_ids'],run_id],
                metadata_by_model={'rnn':'model_metadata.json','bilstm':'lstm_metadata.json'},
                preserved_m4_manifest_sha256=m4_digest,
                dependency_resource_metadata_refs=[*old['dependency_resource_metadata_refs'],'lstm_metadata.json'])
    current=json.loads((saved/'artifact_manifest.json').read_text())
    if current!=old and current!=result:
        raise ValueError('Unexpected prior shared manifest; refuse replacement')
    atomic_json(saved/'artifact_manifest.json',result)
    return result
