"""Reusable explicit recurrent training loop with validation-only selection and recovery."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import uuid
import numpy as np

from src.contracts import LABELS, canonical_digest, canonical_json
from src.models.rnn import build_simple_rnn
from .inputs import sha256
from .protocol import SelectionState, batch_indices, validate_probabilities, validation_metrics


def atomic_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    with temp.open('wb') as stream:
        stream.write((canonical_json(value)+'\n').encode())
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp,path)


def make_train_step(model):
    import tensorflow as tf
    loss_fn=tf.keras.losses.SparseCategoricalCrossentropy()
    @tf.function(reduce_retracing=True)
    def step(x,y):
        with tf.GradientTape() as tape:
            probabilities=model(x,training=True)
            loss=loss_fn(y,probabilities)
        gradients=tape.gradient(loss,model.trainable_variables)
        tf.debugging.assert_all_finite(loss,'Nonfinite training loss')
        for grad in gradients:
            if grad is None:
                raise ValueError('Disconnected trainable variable')
            tf.debugging.assert_all_finite(grad.values if isinstance(grad,tf.IndexedSlices) else grad,'Nonfinite gradient')
        model.optimizer.apply_gradients(zip(gradients,model.trainable_variables))
        accuracy=tf.reduce_mean(tf.cast(tf.equal(tf.argmax(probabilities,axis=1,output_type=tf.int64),tf.cast(y,tf.int64)),tf.float32))
        return loss,accuracy
    return step


def predict_batches(model,x,batch_size):
    return validate_probabilities(np.concatenate([model(x[i:i+batch_size],training=False).numpy()
                                                 for i in range(0,len(x),batch_size)]))


def rng_state(model):
    # Explicitly persist Keras dropout RNG, beyond optimizer/model serialization.
    return {layer.name:layer.seed_generator.state.numpy().tolist() for layer in model.layers if hasattr(layer,'seed_generator')}


def restore_rng(model,state):
    for layer in model.layers:
        if layer.name in state:
            layer.seed_generator.state.assign(state[layer.name])


def hardware_record():
    import psutil
    import tensorflow as tf
    return dict(os=platform.system(),machine=platform.machine(),physical_cores=psutil.cpu_count(logical=False),
                logical_cores=psutil.cpu_count(),ram_total_mib=round(psutil.virtual_memory().total/2**20,1),
                available_ram_mib=round(psutil.virtual_memory().available/2**20,1),
                tensorflow=importlib.metadata.version('tensorflow'),keras=importlib.metadata.version('keras'),
                numpy=np.__version__,python=platform.python_version(),
                gpu_devices=[dict(name=d.name,details={k:str(v) for k,v in tf.config.experimental.get_device_details(d).items()})
                             for d in tf.config.list_physical_devices('GPU')])


def save_checkpoint(run_dir,model,state,history,identity):
    folder=run_dir/'checkpoints'/f'epoch-{state.completed_epochs:02d}'
    if folder.exists():
        raise ValueError('Completed checkpoint already exists; resume from its committed state')
    staging=folder.with_name(folder.name+'.staging-'+uuid.uuid4().hex)
    staging.mkdir(parents=True)
    model.save(staging/'model.keras')
    payload=dict(schema_version=1,identity_sha256=canonical_digest(identity),selection=state.to_dict(),history=history,
                 rng=rng_state(model),optimizer_iterations=int(model.optimizer.iterations.numpy()),model_sha256=sha256(staging/'model.keras'))
    atomic_json(staging/'state.json',payload)
    folder.parent.mkdir(parents=True,exist_ok=True)
    os.replace(staging,folder)
    pointer=dict(epoch=state.completed_epochs,checkpoint=folder.relative_to(run_dir).as_posix(),
                 state_sha256=sha256(folder/'state.json'),model_sha256=payload['model_sha256'])
    if state.selected_epoch==state.completed_epochs:
        atomic_json(run_dir/'best.json',pointer)
    atomic_json(run_dir/'history.json',history)
    # Latest is the commit marker; state/history are also inside the immutable epoch.
    atomic_json(run_dir/'latest.json',pointer)


def load_checkpoint(run_dir,identity):
    import tensorflow as tf
    pointer=json.loads((run_dir/'latest.json').read_text())
    relative=Path(pointer['checkpoint'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe checkpoint path')
    folder=run_dir/relative
    if folder.is_symlink() or sha256(folder/'state.json')!=pointer['state_sha256']:
        raise ValueError('Checkpoint state integrity failure')
    record=json.loads((folder/'state.json').read_text())
    if record['identity_sha256']!=canonical_digest(identity) or sha256(folder/'model.keras')!=record['model_sha256'] or pointer['model_sha256']!=record['model_sha256']:
        raise ValueError('Checkpoint provenance/model integrity failure')
    model=tf.keras.models.load_model(folder/'model.keras',safe_mode=True)
    if int(model.optimizer.iterations.numpy())!=record['optimizer_iterations']:
        raise ValueError('Optimizer state did not restore')
    restore_rng(model,record['rng'])
    return model,SelectionState(**record['selection']),record['history']


def fit_recurrent(inputs,run_dir,*,evidence_mode='final_training',runtime='external_gpu',batch_size=64,
                  fallback_reason=None,resume=False,maximum_epochs=10,model_id='rnn'):
    """No test tensors/labels are accepted. Final data coverage cannot be reduced."""
    import tensorflow as tf
    import psutil
    if model_id not in ('rnn','bilstm'):
        raise ValueError('Unknown recurrent model')
    factory=build_simple_rnn
    export_name='rnn_model.keras'
    if model_id=='bilstm':
        from src.models.bilstm import build_bilstm
        factory=build_bilstm
        export_name='lstm_model.keras'
    if evidence_mode not in ('smoke','final_training') or runtime not in ('local_cpu','external_gpu'):
        raise ValueError('Unknown evidence mode/runtime')
    if batch_size not in (32,64) or (batch_size==32 and not fallback_reason):
        raise ValueError('Batch32 requires recorded resource fallback evidence')
    if not 5<=maximum_epochs<=10:
        raise ValueError('Minimum five and maximum ten epochs required')
    if evidence_mode=='final_training' and (len(inputs.train_x),len(inputs.validation_x))!=(32687,4086):
        raise ValueError('Final training requires all frozen train/validation rows')
    if set(inputs.train_ids)&set(inputs.validation_ids):
        raise ValueError('Training-validation ID overlap')
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    hardware=hardware_record()
    if runtime=='external_gpu' and not hardware['gpu_devices']:
        raise RuntimeError('External GPU runtime unavailable; no CPU substitution authorized')
    run_dir=Path(run_dir)
    code_root=Path(__file__).resolve().parents[2]
    identity=dict(schema_version=1,model_id=model_id,evidence_mode=evidence_mode,runtime=runtime,seed=42,
                  batch_size=batch_size,fallback_reason=fallback_reason,maximum_epochs=maximum_epochs,minimum_epochs=5,
                  patience=2,selection='full_validation_macro_f1_strict_improvement_earliest_tie',
                  optimizer='Adam',learning_rate=.001,loss='sparse_categorical_crossentropy',label_order=list(LABELS),
                  input_dim=20000,max_len=28,mask_zero=True,embedding_dim=128,recurrent_units=64,
                  hidden_units=64,dropout=.3,training_provenance=inputs.provenance,
                  training_id_hash=canonical_digest(inputs.train_ids),validation_id_hash=canonical_digest(inputs.validation_ids),
                  dependencies={p:importlib.metadata.version(p) for p in ('tensorflow','keras','numpy','scikit-learn')},
                  code_sha256={p:sha256(code_root/p) for p in ('src/models/rnn.py','src/training/recurrent.py','src/training/protocol.py','src/training/inputs.py')})
    if model_id=='bilstm':
        identity['code_sha256']['src/models/bilstm.py']=sha256(code_root/'src/models/bilstm.py')
        identity['architecture']={'kind':'bidirectional_lstm','merge_mode':'concat','return_sequences':False,
                                  'lstm_dropout':0,'lstm_recurrent_dropout':0,'dropout_layers':2}
    identity['source_git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=code_root,text=True).strip()
    identity['source_worktree_dirty']=bool(subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=code_root,text=True).strip())
    # Private sample IDs stay in the input manifest; public identity retains digests.
    identity['training_provenance']={k:v for k,v in inputs.provenance.items() if k!='ids'}
    if resume:
        existing=json.loads((run_dir/'run_config.json').read_text())
        if existing!=identity:
            raise ValueError('Resume configuration/source/dependency/data mismatch')
        model,state,history=load_checkpoint(run_dir,identity)
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError('Refuse to overwrite an existing run')
        run_dir.mkdir(parents=True,exist_ok=True)
        atomic_json(run_dir/'run_config.json',identity)
        # Prove persistent output write/readback before starting. Destination approval is a CLI prerequisite.
        if json.loads((run_dir/'run_config.json').read_text())!=identity:
            raise ValueError('Durable output readback failed')
        model=factory()
        state=SelectionState(maximum_epochs=maximum_epochs)
        history=[]
        summary=[]; model.summary(print_fn=summary.append)
        (run_dir/'model_summary.txt').write_text('\n'.join(summary)+'\n',encoding='utf-8')
        atomic_json(run_dir/'hardware.json',hardware)
    started=time.monotonic(); peak=psutil.Process().memory_info().rss
    train_step=make_train_step(model)
    batch_seconds=[]
    atomic_json(run_dir/'status.json',dict(status='running',evidence_mode=evidence_mode,completed_epochs=state.completed_epochs))
    try:
        already_stopped=state.completed_epochs>=maximum_epochs or (state.completed_epochs>=5 and state.wait>=2)
        for epoch in range(state.completed_epochs+1,maximum_epochs+1) if not already_stopped else []:
            epoch_start=time.monotonic()
            order=batch_indices(len(inputs.train_x),batch_size,epoch)
            covered=np.concatenate(order)
            if sorted(covered.tolist())!=list(range(len(inputs.train_x))):
                raise ValueError('Incomplete/duplicate epoch sampler coverage')
            loss_sum=accuracy_sum=0.
            for ix in order:
                before=time.monotonic()
                loss,accuracy=train_step(inputs.train_x[ix].astype('int32'),inputs.train_y[ix].astype('int64'))
                batch_seconds.append(time.monotonic()-before)
                loss_sum+=float(loss.numpy())*len(ix);accuracy_sum+=float(accuracy.numpy())*len(ix)
                peak=max(peak,psutil.Process().memory_info().rss)
            probabilities=predict_batches(model,inputs.validation_x,batch_size)
            metrics=validation_metrics(inputs.validation_y,probabilities)
            improved,stop=state.observe(epoch,metrics['macro_f1'])
            record=dict(epoch=epoch,phase=evidence_mode,training_loss=loss_sum/len(covered),
                        training_accuracy=accuracy_sum/len(covered),validation_loss=metrics['loss'],
                        validation_accuracy=metrics['accuracy'],validation_macro_f1=metrics['macro_f1'],
                        sample_count=len(covered),validation_sample_count=len(inputs.validation_y),
                        training_coverage_sha256=canonical_digest(sorted(inputs.train_ids)),
                        batches=len(order),last_batch_size=len(order[-1]),improved=improved,
                        epoch_seconds=time.monotonic()-epoch_start,checkpoint_id=f'epoch-{epoch:02d}')
            history.append(record)
            save_checkpoint(run_dir,model,state,history,identity)
            print(json.dumps(record),flush=True)
            if stop:
                break
        if not 5<=state.completed_epochs<=10:
            raise RuntimeError('Incomplete final epoch protocol')
        # Select any evaluated epoch, including epochs 1-4; never select by test outcomes.
        selected_folder=run_dir/'checkpoints'/f'epoch-{state.selected_epoch:02d}'
        selected=selected_folder/'model.keras'
        selected_state=json.loads((selected_folder/'state.json').read_text())
        if selected_state['identity_sha256']!=canonical_digest(identity) or sha256(selected)!=selected_state['model_sha256']:
            raise ValueError('Best checkpoint integrity failure')
        best_model=tf.keras.models.load_model(selected,safe_mode=True)
        selected_metrics=validation_metrics(inputs.validation_y,predict_batches(best_model,inputs.validation_x,batch_size))
        if selected_metrics['macro_f1']!=state.best_score:
            raise ValueError('Restored selected checkpoint score differs')
        probe=np.zeros((3,28),dtype='int32');probe[0,:3]=[1,2,3];probe[1,:2]=[4,5];probe[2,0]=1
        expected=validate_probabilities(best_model(probe,training=False).numpy())
        export=run_dir/export_name
        best_model.save(export)
        digest=sha256(export)
        with tf.device('/CPU:0'):
            restored=tf.keras.models.load_model(export,safe_mode=True,compile=False)
            actual=validate_probabilities(restored(probe,training=False).numpy())
        np.testing.assert_allclose(expected,actual,atol=1e-5,rtol=1e-4)
        peak=max(peak,psutil.Process().memory_info().rss)
        result=dict(schema_version=1,model_id=model_id,evidence_mode=evidence_mode,status='complete',
                    completed_epochs=state.completed_epochs,selected_epoch=state.selected_epoch,parameter_count=model.count_params(),
                    validation_metrics=selected_metrics,training_sample_count=len(inputs.train_x),validation_sample_count=len(inputs.validation_x),
                    config_sha256=canonical_digest(identity),model_sha256=digest,
                    duration_seconds_this_session=time.monotonic()-started,
                    training_seconds_cumulative=sum(h['epoch_seconds'] for h in history),
                    sampled_peak_process_rss_mib=round(peak/2**20,1),
                    median_steady_batch_seconds=float(np.median(batch_seconds[1:])) if len(batch_seconds)>1 else None,
                    cpu_export_equivalence=dict(atol=1e-5,rtol=1e-4,max_abs_difference=float(np.max(np.abs(expected-actual))),
                                                synthetic_encoded_probes=probe.tolist(),probabilities=actual.tolist()),
                    resumed=resume,created_utc=datetime.now(timezone.utc).isoformat(),
                    nondeterminism_limits='Epoch shuffle/optimizer/dropout RNG restored; cross-device/version bitwise equivalence is not guaranteed.')
        atomic_json(run_dir/'validation_metrics.json',selected_metrics)
        atomic_json(run_dir/'model_metadata.json',result)
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in run_dir.iterdir() if p.is_file() and p.name not in ('artifact_manifest.json','status.json')}
        atomic_json(run_dir/'artifact_manifest.json',dict(schema_version=1,model_id=model_id,evidence_mode=evidence_mode,
                    complete=True,freeze_digest=None,config_sha256=canonical_digest(identity),label_order=list(LABELS),files=files))
        atomic_json(run_dir/'status.json',dict(status='complete',evidence_mode=evidence_mode,completed_epochs=state.completed_epochs,selected_epoch=state.selected_epoch))
        return result
    except BaseException as exc:
        atomic_json(run_dir/'status.json',dict(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                    evidence_mode=evidence_mode,completed_epochs=state.completed_epochs,error_type=type(exc).__name__))
        raise
