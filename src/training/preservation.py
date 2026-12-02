"""Hash-only preservation of accepted M4 payloads, without loading any RNN model."""

import hashlib
import json
from pathlib import Path
import subprocess
from src.training.inputs import sha256,read_verified,verify_frozen_integrity

M4_HEAD='0efc17dba5b45d525ff8fda1b166cc4ac79729b3'


def preserve_bytes(path,content):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_bytes()!=content:
        raise ValueError('Conflicting preservation snapshot: '+path.name)
    if not path.exists():
        path.write_bytes(content)


def verify_m4(root):
    root=Path(root)
    acceptance_path='reports/manifests/m4/acceptance.json'
    expected=subprocess.check_output(['git','show',M4_HEAD+':'+acceptance_path],cwd=root)
    acceptance=read_verified(root/acceptance_path,hashlib.sha256(expected).hexdigest())
    old_path=root/'saved_models/m4_artifact_manifest.json'
    old_digest=acceptance['saved_artifact_manifest_sha256']
    if not old_path.exists():
        if sha256(root/'saved_models/artifact_manifest.json')!=old_digest:
            raise ValueError('Accepted M4 manifest changed before preservation')
        preserve_bytes(old_path,(root/'saved_models/artifact_manifest.json').read_bytes())
    manifest=read_verified(old_path,old_digest)
    payloads={}
    for record in manifest['files']:
        relative=record['relative_path']
        if Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError('Unsafe M4 artifact path')
        path=root/'saved_models'/relative
        if path.is_symlink() or sha256(path)!=record['sha256']:
            raise ValueError('Accepted RNN artifact changed: '+relative)
        payloads['saved_models/'+relative]=record['sha256']
    run=root/acceptance['run_relative_path']
    run_manifest=read_verified(run/'artifact_manifest.json',acceptance['run_artifact_manifest_sha256'])
    for name,record in run_manifest['files'].items():
        if Path(name).name!=name or sha256(run/name)!=record['sha256']:
            raise ValueError('Accepted RNN run payload changed: '+name)
    for pointer_name in ('best.json','latest.json'):
        pointer=json.loads((run/pointer_name).read_text())
        folder=run/pointer['checkpoint']
        if sha256(folder/'state.json')!=pointer['state_sha256'] or sha256(folder/'model.keras')!=pointer['model_sha256']:
            raise ValueError('Accepted RNN recovery checkpoint changed')
    for folder in (run,root/'reports/manifests/m4',root/'reports/figures/m4'):
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                payloads[path.relative_to(root).as_posix()]=sha256(path)
    for relative in ('docs/m4_acceptance_report.md','src/models/rnn.py','scripts/train_rnn.py'):
        expected_bytes=subprocess.check_output(['git','show',M4_HEAD+':'+relative],cwd=root)
        # Markdown checkout can use CRLF; semantic historical text must remain identical.
        actual=(root/relative).read_bytes()
        if actual.replace(b'\r\n',b'\n')!=expected_bytes.replace(b'\r\n',b'\n'):
            raise ValueError('Accepted M4 source/report changed: '+relative)
    return dict(m4_head=M4_HEAD,m4_manifest_sha256=old_digest,m4_run_manifest_sha256=acceptance['run_artifact_manifest_sha256'],
                m4_payloads=payloads,m3_and_sources=verify_frozen_integrity(root),rnn_models_loaded=False)
