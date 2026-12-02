"""Trusted exported DistilBERT acceptance; offline CPU only, no fitting/test access."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
from src.config import PROJECT_ROOT
from src.contracts import canonical_digest
from src.training.inputs import sha256,read_verified
from src.training.recurrent import atomic_json
from src.training.transformer_inputs import DATASET_ID,SPLIT_SHA256,COUNTS,ID_HASHES
from src.training.transformer import verify_inventory,probabilities,inventory
from src.models.distilbert import offline,encode,REVISION,MODEL_ID
from scripts.train_distilbert import integrity


def extract_trusted(archive,digest,destination):
    archive=Path(archive);destination=Path(destination)
    if sha256(archive)!=digest:
        raise ValueError('Trusted archive hash mismatch')
    if destination.exists():
        raise ValueError('Extract into a new staging directory')
    with zipfile.ZipFile(archive) as z:
        names=set();total=0
        for info in z.infolist():
            path=Path(info.filename)
            total+=info.file_size
            if info.filename in names or path.is_absolute() or '..' in path.parts or '\\' in info.filename or ':' in info.filename or (info.external_attr>>16)&0o170000==0o120000 or total>2*2**30:
                raise ValueError('Unsafe archive inventory')
            names.add(info.filename)
        destination.mkdir(parents=True)
        z.extractall(destination)
    return destination


def validate_export(folder,manifest_digest,expected_source):
    folder=Path(folder)
    manifest=read_verified(folder/'export_manifest.json',manifest_digest)
    if manifest['evidence_mode']!='final_training' or not manifest['complete']:
        raise ValueError('Synthetic or incomplete export cannot satisfy final acceptance')
    expected={'metadata.json','history.json','run_config.json','hardware.json'}
    if not expected.issubset(manifest['files']) or any(n not in expected and not n.startswith('bert_sentiment_model/') for n in manifest['files']):
        raise ValueError('Unexpected export payload')
    for name in manifest['files']:
        if Path(name).suffix not in ['.json','.txt','.safetensors']:
            raise ValueError('Unsafe or unsupported export file type')
    verify_inventory(folder,manifest['files'])
    if inventory(folder/'bert_sentiment_model')!={n.split('/',1)[1]:v for n,v in manifest['files'].items() if n.startswith('bert_sentiment_model/')}:
        raise ValueError('Unmanifested model payload')
    metadata=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    config=json.loads((folder/'run_config.json').read_text(encoding='utf-8'))
    history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
    identity=config['identity']
    if metadata['config']!=config or metadata['evidence_mode']!='final_training' or metadata['completed_epochs']!=3 or len(history)!=3:
        raise ValueError('Incomplete final fine-tuning provenance')
    if (identity['dataset_id'],identity['split_sha256'],identity['pretrained_model'],identity['revision'])!=(DATASET_ID,SPLIT_SHA256,MODEL_ID,REVISION) or identity['source_files']!=expected_source:
        raise ValueError('Unaccepted source/data/revision identity')
    if any(config[k]!=v for k,v in dict(epochs=3,learning_rate=2e-5,weight_decay=.01,effective_batch=16,seed=42,max_length=128,precision='fp32').items()):
        raise ValueError('Unapproved training configuration')
    if config['trainable_parameters']!=config['parameter_count'] or config['parameter_count']!=66955779:
        raise ValueError('Full-backbone DistilBERT architecture required')
    for epoch,h in enumerate(history,1):
        if (h['epoch'],h['sample_count'],h['validation_sample_count'],h['optimizer_steps'],h['global_step'],h['last_effective_batch'])!=(epoch,32687,4086,2043,epoch*2043,15):
            raise ValueError('Full epoch coverage/steps mismatch')
        if h['training_id_sha256']!=ID_HASHES['train'] or h['validation_id_sha256']!=ID_HASHES['validation'] or not np.isfinite(h['training_loss']):
            raise ValueError('Training identity/nonfinite loss')
    selected=max(history,key=lambda h:h['validation_macro_f1'])
    if metadata['selected_epoch']!=selected['epoch'] or metadata['validation_metrics']!=selected['validation_metrics']:
        raise ValueError('Validation selection mismatch')
    model,tokenizer=offline(folder/'bert_sentiment_model')
    if (model.config.dim,model.config.n_layers,model.config.n_heads)!=(768,6,12) or getattr(model.config,'pretrained_revision',None)!=REVISION:
        raise ValueError('Export architecture/revision mismatch')
    if sum(p.numel() for p in model.parameters())!=config['parameter_count']:
        raise ValueError('Export parameter count mismatch')
    golden=metadata['cpu_equivalence']
    if encode(tokenizer,golden['texts'],tensors=None)!=golden['encoded']:
        raise ValueError('Offline tokenizer parity failure')
    actual=probabilities(model,tokenizer,golden['texts'],'cpu')
    np.testing.assert_allclose(actual,golden['probabilities'],atol=1e-5,rtol=1e-4)
    return metadata,float(np.max(np.abs(actual-np.asarray(golden['probabilities']))))


def accept(folder,digest,root=PROJECT_ROOT):
    root=Path(root);integrity(root)
    transfer=json.loads((root/'reports/manifests/m6/transfer.json').read_text(encoding='utf-8'))
    metadata,difference=validate_export(folder,digest,transfer['source_files'])
    identity=metadata['config']['identity']
    if identity['transfer_manifest_sha256']!=transfer['transfer_manifest_sha256'] or identity['inputs_sha256']!=transfer['inputs_sha256']:
        raise ValueError('Transfer identity differs from reviewed local bundle')
    saved=root/'saved_models';target=saved/'bert_sentiment_model'
    old=json.loads((saved/'m5_artifact_manifest.json').read_text(encoding='utf-8'))
    if json.loads((saved/'artifact_manifest.json').read_text(encoding='utf-8'))!=old:
        raise ValueError('Unexpected prior aggregate manifest')
    if target.exists():
        raise ValueError('Preserve existing transformer deployment before promotion')
    stage=saved/'bert_sentiment_model.staging'
    if stage.exists():
        raise ValueError('Preserve prior acceptance staging')
    shutil.copytree(Path(folder)/'bert_sentiment_model',stage)
    verify_inventory(stage,inventory(Path(folder)/'bert_sentiment_model'))
    stage.rename(target)
    atomic_json(saved/'distilbert_metadata.json',dict(metadata,status='accepted',local_cpu_acceptance=True,
                cpu_max_abs_difference=difference,calibration_status='uncalibrated_model_estimate'))
    files=list(old['files'])
    records={'bert_sentiment_model/'+n:r for n,r in inventory(target).items()}
    records['distilbert_metadata.json']=dict(bytes=(saved/'distilbert_metadata.json').stat().st_size,sha256=sha256(saved/'distilbert_metadata.json'))
    records['m5_artifact_manifest.json']=dict(bytes=(saved/'m5_artifact_manifest.json').stat().st_size,sha256=sha256(saved/'m5_artifact_manifest.json'))
    for name,r in records.items():
        files.append(dict(relative_path=name,role='transformer' if name.startswith('bert_') else 'metadata',model_id='distilbert',required=True,**r))
    bundle=dict(old,bundle_id=canonical_digest(files),files=files,model_ids=['rnn','bilstm','distilbert'],scope='M6_three_models_validation_only',
                producer_run_ids=[*old['producer_run_ids'],Path(folder).name],
                metadata_by_model={**old['metadata_by_model'],'distilbert':'distilbert_metadata.json'},
                dependency_resource_metadata_refs=[*old['dependency_resource_metadata_refs'],'distilbert_metadata.json'])
    atomic_json(saved/'artifact_manifest.json',bundle);integrity(root)
    result=dict(status='accepted',completed_epochs=3,selected_epoch=metadata['selected_epoch'],validation_metrics=metadata['validation_metrics'],
                export_manifest_sha256=digest,cpu_max_abs_difference=difference,artifact_manifest_sha256=sha256(saved/'artifact_manifest.json'),
                test_evaluation_performed=False)
    atomic_json(root/'reports/manifests/m6/acceptance.json',result)
    # Real curves/comparison are generated only after genuine final training and CPU acceptance.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=root/'reports/figures/m6';figures.mkdir(parents=True,exist_ok=True)
    history=json.loads((Path(folder)/'history.json').read_text(encoding='utf-8'))
    epochs=[h['epoch'] for h in history]
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(epochs,[h['training_loss'] for h in history],label='Training (online batches)')
    ax.plot(epochs,[h['validation_loss'] for h in history],label='Validation (eval mode)')
    ax.axvline(metadata['selected_epoch'],color='gray',linestyle='--',label='Selected checkpoint')
    ax.set(xlabel='Completed epoch',ylabel='Crossentropy loss',title='DistilBERT genuine fine-tuning')
    ax.legend();fig.tight_layout();fig.savefig(figures/'distilbert_loss.png');plt.close(fig)
    comparison={}
    for model,milestone in [('rnn','m4'),('bilstm','m5')]:
        comparison[model]=json.loads((root/f'reports/manifests/{milestone}/acceptance.json').read_text())['validation_metrics']
    comparison['distilbert']=metadata['validation_metrics']
    atomic_json(root/'reports/manifests/m6/validation_comparison.json',comparison)
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(list(comparison),[m['macro_f1'] for m in comparison.values()])
    ax.set(ylim=(0,1),ylabel='Validation macro F1',title='Three-model validation comparison (not test performance)')
    fig.tight_layout();fig.savefig(figures/'validation_comparison.png');plt.close(fig)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True);parser.add_argument('--manifest-sha256',required=True)
    args=parser.parse_args();print(json.dumps(accept(args.folder,args.manifest_sha256),indent=2))
