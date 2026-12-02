"""Explicit full-backbone AdamW loop, epoch-atomic recovery and safe HF export."""
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import uuid
import numpy as np
from src.contracts import canonical_digest
from src.models.distilbert import encode,offline,check_config,PROBES,REVISION
from .inputs import sha256,read_verified
from .recurrent import atomic_json
from .protocol import validation_metrics,validate_probabilities


def seed():
    import torch
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)


def source_identity(root):
    root=Path(root)
    names=['src/models/distilbert.py','src/training/transformer.py','src/training/transformer_inputs.py',
           'src/training/protocol.py','src/contracts.py','scripts/train_distilbert.py']
    return {name:sha256(root/name) for name in names}


def resource_record():
    import torch,psutil,platform
    return dict(python=platform.python_version(),os=platform.system(),torch=str(torch.__version__),
                dependencies={p:importlib.metadata.version(p) for p in ['transformers','tokenizers','safetensors','numpy','scikit-learn']},
                cuda_available=torch.cuda.is_available(),cuda_version=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                available_ram_mib=psutil.virtual_memory().available/2**20,
                disk_free_gib=shutil.disk_usage(Path.cwd()).free/2**30)


def probabilities(model,tokenizer,texts,device,batch=16):
    import torch
    model.eval();out=[]
    with torch.no_grad():
        for i in range(0,len(texts),batch):
            x={k:v.to(device) for k,v in encode(tokenizer,texts[i:i+batch]).items()}
            out.append(torch.softmax(model(**x).logits.float(),dim=-1).cpu().numpy())
    return validate_probabilities(np.concatenate(out))


def optimizer_windows(n,batch,epoch):
    """Every window targets 16 examples; last partial window retains all samples."""
    order=np.random.default_rng(42+epoch).permutation(n).tolist()
    return [[order[j:j+batch] for j in range(i,min(i+16,n),batch)] for i in range(0,n,16)]


def inventory(folder,exclude=()):
    folder=Path(folder)
    return {p.relative_to(folder).as_posix():dict(bytes=p.stat().st_size,sha256=sha256(p))
            for p in sorted(folder.rglob('*')) if p.is_file() and p.relative_to(folder).as_posix() not in exclude}


def verify_inventory(folder,records):
    folder=Path(folder)
    for name,r in records.items():
        p=Path(name)
        if p.is_absolute() or '..' in p.parts or (folder/p).is_symlink() or sha256(folder/p)!=r['sha256'] or (folder/p).stat().st_size!=r['bytes']:
            raise ValueError('Transformer artifact integrity/path failure')


def gpu_suitability(model,tokenizer):
    """Bounded real architecture forward/backward; never an optimizer update."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Final fitting requires an authorized external CUDA runtime')
    model.to('cuda');trials=[]
    for batch in [16,8,4]:
        reserve=[]
        try:
            torch.cuda.reset_peak_memory_stats()
            # Account for the two fp32 AdamW moment buffers before accepting a batch.
            reserve=[torch.zeros_like(p) for p in model.parameters() for _ in range(2)]
            # Force length 128 rather than claiming a short-text memory probe is sufficient.
            x=encode(tokenizer,['good '*150]*batch)
            model.train()
            loss=model(**{k:v.to('cuda') for k,v in x.items()},labels=torch.arange(batch,device='cuda')%3).loss
            loss.backward()
            if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite GPU suitability gradients')
            trials.append(dict(batch=batch,status='PASS',max_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
            model.zero_grad(set_to_none=True)
            del reserve
            return batch,trials
        except torch.cuda.OutOfMemoryError:
            trials.append(dict(batch=batch,status='OOM'))
            del reserve
            model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    raise RuntimeError('No suitable batch >=4; preserve work and obtain sufficient authorized GPU memory')


def save_epoch(run,model,tokenizer,optimizer,scheduler,history,identity,epoch_started):
    import torch
    epoch=len(history);target=run/'checkpoints'/f'epoch-{epoch:02d}'
    if target.exists():
        raise ValueError('Refuse checkpoint overwrite')
    stage=target.with_name(target.name+'.staging-'+uuid.uuid4().hex);stage.mkdir(parents=True)
    model.save_pretrained(stage/'model',safe_serialization=True);tokenizer.save_pretrained(stage/'model')
    state=dict(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
               torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
               python_rng=random.getstate(),numpy_rng=list(np.random.get_state()[:1])+[np.random.get_state()[1].tolist()]+list(np.random.get_state()[2:]))
    torch.save(state,stage/'resume.pt')
    history[-1]['epoch_seconds']=time.monotonic()-epoch_started
    best=max(history,key=lambda h:h['validation_macro_f1'])['epoch']
    atomic_json(stage/'state.json',dict(identity=identity,history=history,best_epoch=best,
                files=inventory(stage,exclude=('state.json',))))
    target.parent.mkdir(parents=True,exist_ok=True);os.replace(stage,target)
    pointer=dict(epoch=epoch,path=target.relative_to(run).as_posix(),state_sha256=sha256(target/'state.json'))
    atomic_json(run/'history.json',history)
    if best==epoch:
        atomic_json(run/'best.json',pointer)
    atomic_json(run/'latest.json',pointer)


def fit(model,tokenizer,data,run,identity,*,batch=16,device='cuda',mode='final_training',resume=False,interrupt_after=None):
    import torch,psutil
    from transformers import get_linear_schedule_with_warmup
    run=Path(run);check_config(model.config)
    if batch not in [4,8,16] or 16%batch:
        raise ValueError('Per-device batch must divide target effective batch 16')
    if mode=='final_training':
        from .transformer_inputs import COUNTS,ID_HASHES
        if device!='cuda' or not torch.cuda.is_available():
            raise RuntimeError('Full local CPU fitting is not authorized')
        if set(data)!=set(COUNTS) or any(len(data[p])!=n or canonical_digest([r['sample_id'] for r in data[p]])!=ID_HASHES[p] for p,n in COUNTS.items()):
            raise ValueError('Final fitting requires all frozen train/validation IDs')
        if getattr(model.config,'pretrained_revision',None)!=REVISION or (model.config.dim,model.config.n_layers,model.config.n_heads)!=(768,6,12):
            raise ValueError('Final model must be pinned full DistilBERT')
    elif mode!='synthetic_smoke':
        raise ValueError('Unknown evidence mode')
    if set(data)!={'train','validation'}:
        raise ValueError('Only train/validation allowed')
    if any(not p.requires_grad for p in model.parameters()):
        raise ValueError('Backbone freezing is prohibited')
    if {r['sample_id'] for r in data['train']}&{r['sample_id'] for r in data['validation']}:
        raise ValueError('Partition leakage')
    seed();model.to(device)
    config=dict(identity=identity,evidence_mode=mode,batch=batch,accumulation_steps=16//batch,effective_batch=16,
                epochs=3,learning_rate=2e-5,weight_decay=.01,seed=42,max_length=128,precision='fp32',
                dependencies=resource_record()['dependencies'],torch=str(torch.__version__),device=device,
                parameter_count=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    # Standard AdamW: decay weights, exclude biases and normalization vectors.
    groups=[dict(params=[p for n,p in model.named_parameters() if p.ndim>1],weight_decay=.01),
            dict(params=[p for n,p in model.named_parameters() if p.ndim<=1],weight_decay=0.)]
    optimizer=torch.optim.AdamW(groups,lr=2e-5)
    steps_per_epoch=math.ceil(len(data['train'])/16)
    scheduler=get_linear_schedule_with_warmup(optimizer,0,3*steps_per_epoch)
    history=[]
    if resume:
        if read_verified(run/'run_config.json',sha256(run/'run_config.json'))!=config:
            raise ValueError('Resume source/data/config/dependency mismatch')
        pointer=json.loads((run/'latest.json').read_text())
        relative=Path(pointer['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe checkpoint pointer')
        checkpoint=run/relative
        record=read_verified(checkpoint/'state.json',pointer['state_sha256'])
        if record['identity']!=config:
            raise ValueError('Checkpoint identity mismatch')
        verify_inventory(checkpoint,record['files'])
        restored,_=offline(checkpoint/'model');model.load_state_dict(restored.state_dict());del restored
        state=torch.load(checkpoint/'resume.pt',map_location='cpu',weights_only=True)
        optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng'])
        nr=state['numpy_rng'];np.random.set_state((nr[0],np.array(nr[1],dtype='uint32'),nr[2],nr[3],nr[4]))
        if state['cuda_rng']:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        history=record['history']
        # A crash after an epoch rename but before latest commit leaves an orphan; preserve it, never overwrite.
        orphan=run/'checkpoints'/f'epoch-{len(history)+1:02d}'
        if orphan.exists():
            orphan.rename(orphan.with_name(orphan.name+'.orphan-'+uuid.uuid4().hex))
    else:
        if run.exists() and any(run.iterdir()):
            raise ValueError('Refuse to overwrite an existing run')
        run.mkdir(parents=True,exist_ok=True);atomic_json(run/'run_config.json',config)
        atomic_json(run/'hardware.json',resource_record())
    if (run/'status.json').exists() and json.loads((run/'status.json').read_text()).get('status')=='complete':
        raise ValueError('Run already complete; do not retrain')
    started=time.monotonic();peak=psutil.Process().memory_info().rss
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    atomic_json(run/'status.json',dict(status='running',completed_epochs=len(history)))
    try:
        for epoch in range(len(history)+1,4):
            before=time.monotonic();model.train();loss_total=0.;correct=0;covered=[]
            windows=optimizer_windows(len(data['train']),batch,epoch)
            for window in windows:
                optimizer.zero_grad(set_to_none=True);window_n=sum(map(len,window))
                for ix in window:
                    rows=[data['train'][i] for i in ix];covered.extend(ix)
                    x={k:v.to(device) for k,v in encode(tokenizer,[r['raw_text'] for r in rows]).items()}
                    y=torch.tensor([r['label_id'] for r in rows],device=device)
                    output=model(**x,labels=y);loss=output.loss
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite training loss')
                    (loss*(len(ix)/window_n)).backward()
                    loss_total+=float(loss.detach())*len(ix)
                    correct+=int((output.logits.argmax(-1)==y).sum())
                    peak=max(peak,psutil.Process().memory_info().rss)
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):
                    raise ValueError('Disconnected/nonfinite trainable gradients')
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step();scheduler.step()
            if sorted(covered)!=list(range(len(data['train']))):
                raise ValueError('Incomplete epoch coverage')
            probs=probabilities(model,tokenizer,[r['raw_text'] for r in data['validation']],device,batch)
            metrics=validation_metrics(np.array([r['label_id'] for r in data['validation']]),probs)
            item=dict(epoch=epoch,evidence_mode=mode,training_loss=loss_total/len(covered),training_accuracy=correct/len(covered),
                      validation_loss=metrics['loss'],validation_accuracy=metrics['accuracy'],validation_macro_f1=metrics['macro_f1'],
                      validation_metrics=metrics,sample_count=len(covered),validation_sample_count=len(probs),
                      training_id_sha256=canonical_digest([r['sample_id'] for r in data['train']]),
                      validation_id_sha256=canonical_digest([r['sample_id'] for r in data['validation']]),
                      optimizer_steps=len(windows),global_step=epoch*steps_per_epoch,last_effective_batch=len(data['train'])%16 or 16,
                      sampled_peak_rss_mib=peak/2**20,
                      gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,
                      epoch_seconds=0.)
            history.append(item)
            save_epoch(run,model,tokenizer,optimizer,scheduler,history,config,before)
            print(json.dumps(item),flush=True)
            if interrupt_after==epoch:
                raise KeyboardInterrupt()
        selected=max(history,key=lambda h:h['validation_macro_f1'])['epoch']
        chosen=run/'checkpoints'/f'epoch-{selected:02d}'
        chosen_record=json.loads((chosen/'state.json').read_text());verify_inventory(chosen,chosen_record['files'])
        best,tokenizer=offline(chosen/'model')
        expected=probabilities(best,tokenizer,PROBES,'cpu',batch)
        export=run/'bert_sentiment_model'
        if export.exists():
            export.rename(export.with_name('preserved-export-'+uuid.uuid4().hex))
        best.save_pretrained(export,safe_serialization=True);tokenizer.save_pretrained(export)
        loaded,loaded_tokenizer=offline(export)
        actual=probabilities(loaded,loaded_tokenizer,PROBES,'cpu',batch)
        np.testing.assert_allclose(expected,actual,atol=1e-5,rtol=1e-4)
        assert encode(tokenizer,PROBES,tensors=None)==encode(loaded_tokenizer,PROBES,tensors=None)
        peak=max(peak,psutil.Process().memory_info().rss)
        result=dict(schema_version=1,status='complete',evidence_mode=mode,completed_epochs=3,selected_epoch=selected,
                    config=config,validation_metrics=history[selected-1]['validation_metrics'],
                    training_seconds=sum(h['epoch_seconds'] for h in history),session_seconds=time.monotonic()-started,
                    sampled_peak_rss_mib=max([peak/2**20]+[h['sampled_peak_rss_mib'] for h in history]),
                    gpu_peak_allocated_mib=max([torch.cuda.max_memory_allocated()/2**20]+[h['gpu_peak_allocated_mib'] for h in history]) if device=='cuda' else None,
                    final_session_hardware=resource_record(),resumed=resume,
                    cpu_equivalence=dict(texts=PROBES,encoded=dict(encode(tokenizer,PROBES,tensors=None)),probabilities=actual.tolist(),
                                         max_abs_difference=float(np.max(np.abs(expected-actual))),atol=1e-5,rtol=1e-4),
                    nondeterminism='Epoch-boundary optimizer/scheduler/RNG restored; cross-device/version bitwise parity is not guaranteed.',
                    training_accuracy_semantics='Sample-weighted online batch accuracy with dropout enabled; validation uses eval/no_grad.')
        atomic_json(run/'metadata.json',result)
        atomic_json(run/'artifact_manifest.json',dict(schema_version=1,evidence_mode=mode,complete=True,
                    files=inventory(run,exclude=('artifact_manifest.json','status.json'))))
        atomic_json(run/'status.json',dict(status='complete',completed_epochs=3))
        return result
    except BaseException as exc:
        atomic_json(run/'status.json',dict(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                                         completed_epochs=len(history),error=type(exc).__name__))
        raise
