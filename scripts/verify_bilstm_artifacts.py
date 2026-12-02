"""Trusted local BiLSTM CPU acceptance, bundle extension and validation evidence."""

import json
import os
from pathlib import Path
import shutil
import uuid
import numpy as np
from src.config import PROJECT_ROOT
from src.contracts import canonical_digest
from src.training.inputs import DATASET_ID,read_verified,sha256
from src.training.recurrent import atomic_json
from src.training.protocol import validate_probabilities
from src.training.bundles import extend_with_bilstm
from scripts.train_bilstm import integrity
from scripts.train_rnn import configure_cpu
from scripts.plot_rnn_history import create_curves


def accept_full_bilstm(root,run,trusted_manifest_sha256):
    manifest=read_verified(run/'artifact_manifest.json',trusted_manifest_sha256)
    if manifest['evidence_mode']!='final_training' or manifest['model_id']!='bilstm' or not manifest['complete']:
        raise ValueError('Only complete final BiLSTM training can be accepted')
    for name,record in manifest['files'].items():
        if Path(name).name!=name or (run/name).is_symlink() or sha256(run/name)!=record['sha256']:
            raise ValueError('BiLSTM payload integrity/path failure')
    metadata=json.loads((run/'model_metadata.json').read_text())
    config=json.loads((run/'run_config.json').read_text())
    history=json.loads((run/'history.json').read_text())
    if config['model_id']!='bilstm' or config['training_provenance']['dataset_id']!=DATASET_ID:
        raise ValueError('Unaccepted BiLSTM data/configuration')
    if (metadata['training_sample_count'],metadata['validation_sample_count'])!=(32687,4086) or not 5<=metadata['completed_epochs']<=10:
        raise ValueError('Incomplete BiLSTM final fitting')
    if len(history)!=metadata['completed_epochs'] or any(h['sample_count']!=32687 or h['validation_sample_count']!=4086 or
            h['training_coverage_sha256']!=config['training_id_hash'] for h in history):
        raise ValueError('BiLSTM full-ID epoch coverage mismatch')
    selected=max(history,key=lambda h:h['validation_macro_f1'])
    if metadata['selected_epoch']!=selected['epoch']:
        raise ValueError('Selected BiLSTM checkpoint violates earliest-tie protocol')
    integrity(root)
    configure_cpu()
    import tensorflow as tf
    model=tf.keras.models.load_model(run/'lstm_model.keras',safe_mode=True,compile=False)
    if model.input_shape!=(None,28) or model.output_shape!=(None,3) or model.count_params()!=2667267 or not model.layers[0].mask_zero:
        raise ValueError('BiLSTM export architecture mismatch')
    if not isinstance(model.layers[1],tf.keras.layers.Bidirectional):
        raise ValueError('Expected a bidirectional LSTM')
    golden=metadata['cpu_export_equivalence']
    actual=validate_probabilities(model(np.asarray(golden['synthetic_encoded_probes'],dtype='int32'),training=False).numpy())
    np.testing.assert_allclose(actual,golden['probabilities'],atol=1e-5,rtol=1e-4)
    expected=metadata['model_sha256']
    target=root/'saved_models/lstm_model.keras'
    if target.exists() and sha256(target)!=expected:
        raise ValueError('Preserve previous BiLSTM artifact before replacement')
    if not target.exists():
        temp=target.with_name('staging-bilstm-'+uuid.uuid4().hex+'.keras')
        shutil.copyfile(run/'lstm_model.keras',temp)
        if sha256(temp)!=expected:
            raise ValueError('BiLSTM staging copy hash mismatch')
        os.replace(temp,target)
    accepted=dict(metadata,status='accepted',local_cpu_acceptance=True,run_id=run.name,model_kind='bilstm',
                  label_order=['Negative','Neutral','Positive'],dataset_id=DATASET_ID,
                  split_sha256=config['training_provenance']['split_sha256'],source_version=config['source_git_commit'],
                  configuration=config,hardware=json.loads((run/'hardware.json').read_text()),
                  input_shape=[None,28],output_shape=[None,3],calibration_status='uncalibrated_model_estimate')
    bundle_id=canonical_digest({'model_sha256':expected,'config_sha256':metadata['config_sha256']})
    atomic_json(root/'saved_models/lstm_metadata.json',dict(schema_version=1,bundle_id=bundle_id,models={'bilstm':accepted}))
    for source,name in [('history.json','lstm_history.json'),('validation_metrics.json','lstm_validation_metrics.json')]:
        (root/'saved_models'/name).write_bytes((run/source).read_bytes())
    extend_with_bilstm(root,run.name)
    integrity(root)
    return accepted


def verify(root=PROJECT_ROOT):
    configure_cpu()
    run=root/'reports/runs/bilstm-m5-cpu-seed42'
    run_hash=sha256(run/'artifact_manifest.json')
    accepted=accept_full_bilstm(root,run,run_hash)
    paths=create_curves(run,root/'reports/figures/m5',model_name='BiLSTM',prefix='bilstm')
    rnn=json.loads((root/'reports/manifests/m4/acceptance.json').read_text())
    comparison={key:{'rnn':rnn['validation_metrics'][key],'bilstm':accepted['validation_metrics'][key],
                      'bilstm_minus_rnn':accepted['validation_metrics'][key]-rnn['validation_metrics'][key]}
                for key in ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','loss']}
    record=dict(schema_version=1,status='accepted',evidence_mode='final_training',model_id='bilstm',
                run_relative_path=run.relative_to(root).as_posix(),run_artifact_manifest_sha256=run_hash,
                saved_artifact_manifest_sha256=sha256(root/'saved_models/artifact_manifest.json'),
                model_sha256=accepted['model_sha256'],parameter_count=accepted['parameter_count'],
                completed_epochs=accepted['completed_epochs'],selected_epoch=accepted['selected_epoch'],
                training_sample_count=accepted['training_sample_count'],validation_sample_count=accepted['validation_sample_count'],
                validation_metrics=accepted['validation_metrics'],validation_comparison=comparison,
                training_seconds=accepted['training_seconds_cumulative'],session_total_seconds=accepted['duration_seconds_this_session'],
                sampled_peak_process_rss_mib=accepted['sampled_peak_process_rss_mib'],
                cpu_export_max_abs_difference=accepted['cpu_export_equivalence']['max_abs_difference'],
                original_m3_and_m4_integrity_unchanged=True,test_evaluation_performed=False,
                curves=[dict(path=p.relative_to(root).as_posix(),sha256=sha256(p)) for p in paths])
    atomic_json(root/'reports/manifests/m5/acceptance.json',record)
    print(json.dumps(record,indent=2));return record


if __name__=='__main__':
    verify()
