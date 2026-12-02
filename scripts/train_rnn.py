"""M4 entry point: stage frozen inputs, preflight, synthetic smoke, train, or accept."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys

from src.config import PROJECT_ROOT
from src.contracts import canonical_json
from src.training.inputs import DATASET_ID, TrainingInputs, load_inputs, prepare_inputs, sha256, verify_frozen_integrity


def configure_cpu():
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',
                      OMP_NUM_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')


def synthetic_inputs():
    import numpy as np
    rng=np.random.default_rng(42)
    x=np.zeros((98,28),dtype='int32')
    x[:,:8]=rng.integers(1,40,size=(98,8),dtype='int32')
    y=np.arange(98,dtype='int64')%3
    return TrainingInputs(x[:65],y[:65],x[65:],y[65:],[f'smoke-train-{i}' for i in range(65)],
                          [f'smoke-validation-{i}' for i in range(33)],dict(evidence_mode='synthetic_smoke',seed=42))


def accept_full_run(root,run_dir,trusted_manifest_sha256):
    import numpy as np
    from src.training.inputs import read_verified
    from src.training.protocol import validate_probabilities
    from src.training.recurrent import atomic_json
    manifest=read_verified(run_dir/'artifact_manifest.json',trusted_manifest_sha256)
    if manifest['evidence_mode']!='final_training' or not manifest['complete']:
        raise ValueError('Smoke/incomplete artifacts cannot be promoted')
    for name,record in manifest['files'].items():
        if Path(name).name!=name or (run_dir/name).is_symlink() or sha256(run_dir/name)!=record['sha256']:
            raise ValueError('Run payload integrity/path failure')
    metadata=json.loads((run_dir/'model_metadata.json').read_text())
    config=json.loads((run_dir/'run_config.json').read_text())
    history=json.loads((run_dir/'history.json').read_text())
    shared=config['training_provenance']['shared_artifact_files']
    for name,record in shared.items():
        if sha256(root/'saved_models'/name)!=record['sha256']:
            raise ValueError('Shared M3 artifact changed; no promotion')
    if config['training_provenance']['dataset_id']!=DATASET_ID or config['batch_size'] not in (32,64):
        raise ValueError('Wrong final data/configuration')
    if not 5<=metadata['completed_epochs']<=10 or len(history)!=metadata['completed_epochs'] or metadata['training_sample_count']!=32687 or metadata['validation_sample_count']!=4086:
        raise ValueError('Incomplete final training')
    if any(h['sample_count']!=32687 or h['validation_sample_count']!=4086 for h in history):
        raise ValueError('Partial epoch coverage')
    configure_cpu()
    import tensorflow as tf
    model=tf.keras.models.load_model(run_dir/'rnn_model.keras',safe_mode=True,compile=False)
    if model.input_shape!=(None,28) or model.output_shape!=(None,3) or model.count_params()!=2576707:
        raise ValueError('Exported model architecture mismatch')
    golden=metadata['cpu_export_equivalence']
    actual=validate_probabilities(model(np.asarray(golden['synthetic_encoded_probes'],dtype='int32'),training=False).numpy())
    np.testing.assert_allclose(actual,golden['probabilities'],atol=1e-5,rtol=1e-4)
    target=root/'saved_models/rnn_model.keras'
    if target.exists() and sha256(target)!=metadata['model_sha256']:
        raise ValueError('Previously exported model exists; preserve it before explicit replacement')
    if not target.exists():
        shutil.copyfile(run_dir/'rnn_model.keras',target)
    from src.contracts import canonical_digest
    bundle_id=canonical_digest(dict(model_sha256=metadata['model_sha256'],config_sha256=metadata['config_sha256'],shared=shared))
    accepted=dict(metadata,status='accepted',local_cpu_acceptance=True,label_order=['Negative','Neutral','Positive'],
                  dataset_id=DATASET_ID,split_sha256=config['training_provenance']['split_sha256'],
                  run_id=run_dir.name,model_kind='simple_rnn',source_version=config['source_git_commit'],
                  seed=config['seed'],dependencies=config['dependencies'],configuration=config,
                  hardware=json.loads((run_dir/'hardware.json').read_text()),
                  input_shape=[None,28],output_shape=[None,3],calibration_status='uncalibrated_model_estimate',
                  resource_sha256=config['training_provenance']['sequence']['resource_sha256'])
    atomic_json(root/'saved_models/model_metadata.json',dict(schema_version=1,bundle_id=bundle_id,models={'rnn':accepted}))
    for source,target_name in [('history.json','rnn_history.json'),('validation_metrics.json','rnn_validation_metrics.json')]:
        shutil.copyfile(run_dir/source,root/'saved_models'/target_name)
    files=[dict(relative_path=name,role='shared' if name in shared else 'rnn',model_id=None if name in shared else 'rnn',
                required=True,bytes=(root/'saved_models'/name).stat().st_size,sha256=sha256(root/'saved_models'/name))
           for name in [*shared,'rnn_model.keras','model_metadata.json','rnn_history.json','rnn_validation_metrics.json']]
    atomic_json(root/'saved_models/artifact_manifest.json',dict(schema_version=1,bundle_id=bundle_id,model_ids=['rnn'],
                complete=True,scope='M4_rnn_only',freeze_digest=None,dataset_id=DATASET_ID,
                split_sha256=config['training_provenance']['split_sha256'],producer_run_ids=[run_dir.name],
                label_order=['Negative','Neutral','Positive'],files=files,
                dependency_resource_metadata_refs=['model_metadata.json','sequence_config.json']))
    return accepted


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    stage=sub.add_parser('prepare');stage.add_argument('--destination',type=Path,default=PROJECT_ROOT/'data/processed'/DATASET_ID/'m4_training_inputs')
    sub.add_parser('preflight')
    sub.add_parser('integrity')
    smoke=sub.add_parser('smoke');smoke.add_argument('--run-dir',type=Path,default=PROJECT_ROOT/'.runtime/m4-smoke')
    train=sub.add_parser('train')
    train.add_argument('--inputs',type=Path,required=True);train.add_argument('--inputs-sha256',required=True)
    train.add_argument('--run-dir',type=Path,required=True);train.add_argument('--resume',action='store_true')
    train.add_argument('--runtime',choices=['local_cpu','external_gpu'],default='external_gpu')
    train.add_argument('--authorize-local-cpu',action='store_true')
    train.add_argument('--acknowledge-transfer-permission',action='store_true')
    train.add_argument('--acknowledge-durable-storage',action='store_true')
    train.add_argument('--batch-size',type=int,choices=[32,64],default=64);train.add_argument('--fallback-reason')
    accept=sub.add_parser('accept');accept.add_argument('--run-dir',type=Path,required=True);accept.add_argument('--manifest-sha256',required=True)
    args=parser.parse_args()
    if args.command=='integrity':
        from src.training.recurrent import atomic_json
        record=verify_frozen_integrity(PROJECT_ROOT)
        atomic_json(PROJECT_ROOT/'reports/manifests/m4/frozen_integrity.json',record)
        print('FROZEN_M3_AND_SOURCE_INTEGRITY_PASS '+str(len(record['frozen_files']))+' files');return
    if args.command=='prepare':
        path,digest=prepare_inputs(PROJECT_ROOT,args.destination)
        print(json.dumps(dict(training_manifest=str(path),sha256=digest,test_data_included=False),indent=2));return
    if args.command in ('preflight','smoke','accept') or getattr(args,'runtime',None)=='local_cpu':
        configure_cpu()
    from src.training.recurrent import atomic_json,fit_recurrent,hardware_record
    if args.command=='preflight':
        import tensorflow as tf
        import psutil
        hardware=hardware_record()
        hardware.update(disk_free_gib=round(shutil.disk_usage(PROJECT_ROOT).free/2**30,1),
                        cpu_tensor_operation=float(tf.reduce_sum(tf.constant([1.,2.])).numpy()))
        atomic_json(PROJECT_ROOT/'reports/manifests/m4/preflight.json',hardware)
        print(json.dumps(hardware,indent=2));return
    if args.command=='smoke':
        result=fit_recurrent(synthetic_inputs(),args.run_dir,evidence_mode='smoke',runtime='local_cpu',maximum_epochs=5)
        atomic_json(PROJECT_ROOT/'reports/manifests/m4/smoke.json',result)
        print('SMOKE_PASS '+json.dumps(result));return
    if args.command=='accept':
        print(json.dumps(accept_full_run(PROJECT_ROOT,args.run_dir,args.manifest_sha256),indent=2));return
    if not args.acknowledge_durable_storage:
        parser.error('Full training requires an approved persistent --run-dir and --acknowledge-durable-storage')
    if args.runtime=='local_cpu' and not args.authorize_local_cpu:
        parser.error('Local full training route needs explicit user approval, then --authorize-local-cpu')
    if args.runtime=='external_gpu' and not args.acknowledge_transfer_permission:
        parser.error('Verify Colab/Kaggle destination/data-use permission before --acknowledge-transfer-permission')
    inputs=load_inputs(args.inputs,args.inputs_sha256)
    result=fit_recurrent(inputs,args.run_dir,runtime=args.runtime,batch_size=args.batch_size,
                         fallback_reason=args.fallback_reason,resume=args.resume)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
