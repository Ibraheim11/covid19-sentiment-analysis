"""Verified public aggregates and UI state helpers; never reads private datasets."""
import hashlib
import json
from pathlib import Path
from .config import PROJECT_ROOT
from .inference import SUMMARY_SHA256, trusted_json, file_digest, InferenceError

MODEL_NAMES={'distilbert':'DistilBERT','bilstm':'BiLSTM','rnn':'Simple RNN'}
DESCRIPTIONS={
    'rnn':'A compact recurrent baseline that reads the cleaned token sequence in order.',
    'bilstm':'A gated recurrent network that combines forward and backward context.',
    'distilbert':'A fine-tuned pretrained transformer that uses bidirectional attention and its original WordPiece tokenizer.',
}
EXAMPLES={
    'Positive':'I am grateful that our community is helping people get food and essential supplies.',
    'Negative':'I am angry and worried about the empty shelves and the rising food prices.',
    'Neutral':'The supermarket opens at nine tomorrow and closes at six.',
}
ASSETS_SHA256='57f8c699271225e02e467cb639773693f2ea17585787c8652659a2ca6399598a'


def input_fingerprint(text,model_id):
    return hashlib.sha256(json.dumps([text,model_id],ensure_ascii=False).encode('utf-8',errors='surrogatepass')).hexdigest()


def aggregate_data(root=PROJECT_ROOT):
    root=Path(root);base=root/'reports/evaluation/m7'
    summary=trusted_json(base/'summary.json',SUMMARY_SHA256)
    records=[]
    for item in summary['records']:
        record=trusted_json(root/item['path'],item['sha256'])
        if record['freeze_sha256']!=summary['freeze_sha256']:
            raise InferenceError('artifact_corrupt')
        records.append(record)
    # These hashes are pinned in the accepted freeze, not discovered from adjacent metadata.
    from .inference import accepted_freeze
    freeze=accepted_freeze(root)
    return dict(summary=summary,records=records,validation=freeze['payload']['model_selection'],
                figures=summary['figures'],default=freeze['payload']['deployment_default'])


def verified_figure(item,root=PROJECT_ROOT):
    root=Path(root);path=root/item['path']
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or not path.exists() or file_digest(path)!=item['sha256']:
        raise InferenceError('artifact_corrupt')
    return path


def verified_asset(name,root=PROJECT_ROOT):
    root=Path(root)
    index=trusted_json(root/'configs/app_evidence.json',ASSETS_SHA256)
    if name not in index:
        raise InferenceError('artifact_corrupt')
    digests=index[name] if isinstance(index[name],list) else [index[name]]
    path=root/name
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or not path.exists() or file_digest(path) not in digests:
        raise InferenceError('artifact_corrupt')
    return path
