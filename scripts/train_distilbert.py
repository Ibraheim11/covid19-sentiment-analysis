"""M6 staging, bounded synthetic checks and permission-gated external GPU fitting."""
import argparse
import json
import os
from pathlib import Path
import shutil
import zipfile
from src.config import PROJECT_ROOT
from src.contracts import canonical_json
from src.training.inputs import sha256,read_verified
from src.training.preservation import verify_m4,preserve_bytes
from src.training.recurrent import atomic_json
from src.training import transformer_inputs
from src.models.distilbert import MODEL_ID,REVISION

M5_HEAD='f4621834968b94427b8a20ef2135cd25333539c9'


def integrity(root=PROJECT_ROOT):
    import subprocess
    result=verify_m4(root)
    expected=subprocess.check_output(['git','show',M5_HEAD+':reports/manifests/m5/acceptance.json'],cwd=root)
    import hashlib
    acceptance=read_verified(root/'reports/manifests/m5/acceptance.json',hashlib.sha256(expected).hexdigest())
    manifest=root/'saved_models/m5_artifact_manifest.json'
    if not manifest.exists():
        source=root/'saved_models/artifact_manifest.json'
        if sha256(source)!=acceptance['saved_artifact_manifest_sha256']:
            raise ValueError('Accepted M5 manifest changed')
        preserve_bytes(manifest,source.read_bytes())
    record=read_verified(manifest,acceptance['saved_artifact_manifest_sha256'])
    checked={}
    for item in record['files']:
        p=root/'saved_models'/item['relative_path']
        if p.is_symlink() or sha256(p)!=item['sha256']:
            raise ValueError('Accepted recurrent payload changed')
        checked[p.relative_to(root).as_posix()]=sha256(p)
    run=root/acceptance['run_relative_path']
    rm=read_verified(run/'artifact_manifest.json',acceptance['run_artifact_manifest_sha256'])
    from src.training.transformer import verify_inventory
    verify_inventory(run,rm['files'])
    for folder in [run,root/'reports/manifests/m5',root/'reports/figures/m5']:
        for p in folder.rglob('*'):
            if p.is_file():
                checked[p.relative_to(root).as_posix()]=sha256(p)
    return dict(m3_m4=result,m5_payloads=checked,m5_manifest_sha256=sha256(manifest))


def package(destination=PROJECT_ROOT/'.runtime/m6-transfer-v2'):
    from src.training.transformer import source_identity
    integrity()
    destination=Path(destination)
    path,digest=transformer_inputs.prepare(PROJECT_ROOT,destination/'inputs')
    # Deliberate source allowlist: no tests, raw sources, credentials, recurrent weights or private manifests.
    names=[p.relative_to(PROJECT_ROOT).as_posix() for p in (PROJECT_ROOT/'src').rglob('*.py')]
    names+=['scripts/__init__.py','scripts/train_distilbert.py','requirements-transformer-gpu.txt']
    files={}
    for name in sorted(names):
        transformer_inputs.write_once(destination/name,(PROJECT_ROOT/name).read_bytes())
        files[name]=dict(sha256=sha256(destination/name),bytes=(destination/name).stat().st_size)
    for p in (destination/'inputs').iterdir():
        files[p.relative_to(destination).as_posix()]=dict(sha256=sha256(p),bytes=p.stat().st_size)
    manifest=dict(schema_version=1,files=files,inputs_sha256=digest,source_files=source_identity(PROJECT_ROOT),
                  dataset_id=transformer_inputs.DATASET_ID,split_sha256=transformer_inputs.SPLIT_SHA256,
                  pretrained_model=MODEL_ID,revision=REVISION,test_data_included=False,
                  upload_authorized=False,scope='private train/validation transfer; destination permission required')
    transformer_inputs.write_once(destination/'transfer_manifest.json',(canonical_json(manifest)+'\n').encode())
    archive=destination.with_suffix('.zip')
    if archive.exists():
        raise ValueError('Preserve existing transfer archive; use a new destination')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in [*files,'transfer_manifest.json']:
            z.write(destination/name,name)
    public=dict(status='prepared_not_uploaded',archive_name=archive.name,archive_sha256=sha256(archive),
                archive_bytes=archive.stat().st_size,inputs_sha256=digest,
                transfer_manifest_sha256=sha256(destination/'transfer_manifest.json'),
                source_files=manifest['source_files'],rows=transformer_inputs.COUNTS,
                pretrained_revision=REVISION,upload_authorized=False)
    atomic_json(PROJECT_ROOT/'reports/manifests/m6/transfer.json',public)
    print(json.dumps(public,indent=2))


def synthetic_data():
    return {part:[dict(sample_id=f'{part}-{i:03}',raw_text=['This is not good.','The shop opens today.','We can help each other.'][i%3],label_id=i%3)
                  for i in range(count)] for part,count in [('train',19),('validation',7)]}


def preflight():
    import torch
    from transformers import AutoConfig,AutoModelForSequenceClassification
    from src.models.distilbert import ID2LABEL,LABEL2ID
    from src.training.transformer import resource_record
    # Meta allocation checks actual installed Auto classes without allocating full weights or downloading.
    config=AutoConfig.for_model('distilbert',num_labels=3,id2label=ID2LABEL,label2id=LABEL2ID)
    with torch.device('meta'):
        model=AutoModelForSequenceClassification.from_config(config)
    record=dict(resource_record(),model_id=MODEL_ID,revision=REVISION,revision_source='https://huggingface.co/api/models/distilbert/distilbert-base-uncased',
                parameter_count=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                evidence_mode='meta_architecture_only_no_pretrained_download',full_training_completed=False)
    atomic_json(PROJECT_ROOT/'reports/manifests/m6/preflight.json',record)
    print(json.dumps(record,indent=2))


def export_archive(run):
    from src.training.transformer import inventory
    names=['metadata.json','history.json','run_config.json','hardware.json']
    records={name:dict(sha256=sha256(run/name),bytes=(run/name).stat().st_size) for name in names}
    records.update({'bert_sentiment_model/'+k:v for k,v in inventory(run/'bert_sentiment_model').items()})
    atomic_json(run/'export_manifest.json',dict(schema_version=1,files=records,complete=True,evidence_mode='final_training'))
    archive=run/'distilbert_export.zip'
    if archive.exists():
        receipt=json.loads((run/'export_receipt.json').read_text())
        if sha256(archive)!=receipt['archive_sha256']:
            raise ValueError('Existing export archive integrity mismatch')
        print(json.dumps(receipt));return
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in [*records,'export_manifest.json']:
            z.write(run/name,name)
    atomic_json(run/'export_receipt.json',dict(archive_sha256=sha256(archive),manifest_sha256=sha256(run/'export_manifest.json'),
                                             archive_bytes=archive.stat().st_size))
    print((run/'export_receipt.json').read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('integrity');sub.add_parser('prepare');sub.add_parser('preflight')
    smoke=sub.add_parser('smoke');smoke.add_argument('--run-dir',type=Path,default=PROJECT_ROOT/'.runtime/m6-smoke')
    train=sub.add_parser('train');train.add_argument('--transfer',type=Path,required=True)
    train.add_argument('--manifest-sha256',required=True);train.add_argument('--run-dir',type=Path,required=True)
    train.add_argument('--durable-confirmed',action='store_true');train.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.command=='integrity':
        r=integrity();print('M3_M4_M5_SOURCE_INTEGRITY_PASS');return
    if args.command=='prepare':
        package();return
    if args.command=='preflight':
        preflight();return
    from src.training.transformer import fit,seed,source_identity,verify_inventory,gpu_suitability
    from src.models.distilbert import tiny,pretrained
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');seed()
    if args.command=='smoke':
        import torch
        torch.set_num_threads(1)
        model,tokenizer=tiny(args.run_dir.parent/(args.run_dir.name+'-tokenizer'))
        result=fit(model,tokenizer,synthetic_data(),args.run_dir,dict(kind='tiny_locally_initialized'),
                   mode='synthetic_smoke',device='cpu',batch=4)
        atomic_json(PROJECT_ROOT/'reports/manifests/m6/smoke.json',result);return
    # No full local CPU path. Transfer identity and durable output readback precede downloads/fitting.
    import torch
    if not args.durable_confirmed or not torch.cuda.is_available():
        raise RuntimeError('Authorized external GPU and confirmed durable private output required')
    transfer=read_verified(args.transfer/'transfer_manifest.json',args.manifest_sha256)
    verify_inventory(args.transfer,transfer['files'])
    if source_identity(PROJECT_ROOT)!=transfer['source_files'] or transfer['revision']!=REVISION:
        raise ValueError('Transferred source/revision mismatch')
    data,inputs=transformer_inputs.load(args.transfer/'inputs',transfer['inputs_sha256'])
    if (args.run_dir/'status.json').exists() and json.loads((args.run_dir/'status.json').read_text()).get('status')=='complete':
        completed=json.loads((args.run_dir/'metadata.json').read_text())
        if completed['config']['identity']['transfer_manifest_sha256']!=args.manifest_sha256:
            raise ValueError('Completed run transfer identity mismatch')
        manifest=read_verified(args.run_dir/'artifact_manifest.json',sha256(args.run_dir/'artifact_manifest.json'))
        verify_inventory(args.run_dir,manifest['files'])
        export_archive(args.run_dir);return
    args.run_dir.parent.mkdir(parents=True,exist_ok=True)
    probe=args.run_dir.parent/('write-probe-'+os.urandom(8).hex())
    content=os.urandom(64)
    with probe.open('wb') as f:
        f.write(content);f.flush();os.fsync(f.fileno())
    if probe.read_bytes()!=content:
        raise ValueError('Durable destination readback failure')
    probe.unlink()
    model,tokenizer=pretrained()
    if args.resume:
        existing=json.loads((args.run_dir/'run_config.json').read_text())
        batch=existing['batch'];trials=existing['identity']['suitability']
    else:
        batch,trials=gpu_suitability(model,tokenizer)
    identity=dict(source_files=transfer['source_files'],transfer_manifest_sha256=args.manifest_sha256,
                  inputs_sha256=transfer['inputs_sha256'],dataset_id=inputs['dataset_id'],split_sha256=inputs['split_sha256'],
                  pretrained_model=MODEL_ID,revision=REVISION,suitability=trials)
    fit(model,tokenizer,data,args.run_dir,identity,batch=batch,device='cuda',resume=args.resume)
    export_archive(args.run_dir)


if __name__=='__main__':
    main()
