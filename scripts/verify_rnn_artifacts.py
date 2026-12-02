"""Accept the trusted local full RNN run, inspect curves, bind final evidence."""

import json
from pathlib import Path
from src.config import PROJECT_ROOT
from src.training.inputs import sha256,verify_frozen_integrity
from src.training.recurrent import atomic_json
from scripts.train_rnn import accept_full_run,configure_cpu
from scripts.plot_rnn_history import create_curves


def verify(root=PROJECT_ROOT):
    configure_cpu()
    run=root/'reports/runs/rnn-m4-cpu-seed42'
    # This is the known local project-produced run, not an uploaded artifact path.
    manifest_hash=sha256(run/'artifact_manifest.json')
    result=accept_full_run(root,run,manifest_hash)
    paths=create_curves(run,root/'reports/figures/m4')
    integrity=verify_frozen_integrity(root)
    before=json.loads((root/'reports/manifests/m4/frozen_integrity.json').read_text())
    if integrity!=before:
        raise ValueError('Source or M3 payload changed during M4')
    record=dict(schema_version=1,status='accepted',evidence_mode='final_training',
                run_relative_path=run.relative_to(root).as_posix(),run_artifact_manifest_sha256=manifest_hash,
                saved_artifact_manifest_sha256=sha256(root/'saved_models/artifact_manifest.json'),
                model_sha256=result['model_sha256'],completed_epochs=result['completed_epochs'],selected_epoch=result['selected_epoch'],
                parameter_count=result['parameter_count'],validation_metrics=result['validation_metrics'],
                full_training_sample_count=result['training_sample_count'],full_validation_sample_count=result['validation_sample_count'],
                training_seconds=result['training_seconds_cumulative'],sampled_peak_process_rss_mib=result['sampled_peak_process_rss_mib'],
                cpu_export_max_abs_difference=result['cpu_export_equivalence']['max_abs_difference'],
                source_and_m3_integrity_unchanged=True,test_evaluation_performed=False,
                curves=[dict(path=p.relative_to(root).as_posix(),sha256=sha256(p)) for p in paths])
    atomic_json(root/'reports/manifests/m4/acceptance.json',record)
    print(json.dumps(record,indent=2))
    return record


if __name__=='__main__':
    verify()
