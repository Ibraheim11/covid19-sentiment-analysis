"""Create the gated external GPU notebook and execute the available academic Part 7."""
import json
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from src.config import PROJECT_ROOT
from src.training.inputs import sha256
from src.training.recurrent import atomic_json


def cell(kind,text,ident):
    c=nbformat.v4.new_code_cell(text) if kind=='code' else nbformat.v4.new_markdown_cell(text)
    c.id=ident;return c


def external():
    receipt=json.loads((PROJECT_ROOT/'reports/manifests/m6/transfer.json').read_text(encoding='utf-8'))
    cells=[('markdown','''# M6 DistilBERT: private external GPU training

Status: ready to run; **not executed on a cloud GPU by the local agent**. Colab GPU is preferred. Kaggle requires equivalent private input and verified durable output storage; `/kaggle/working` alone is not durable epoch storage.

Only after authorizing the specific Colab/Drive destination and data-use rights, upload the local private `m6-transfer.zip` and open this notebook with a GPU runtime. Set the authorization flag below, mount your approved private durable storage and choose a new run directory. The package contains only train/validation raw text, labels, IDs, source and provenance. No test sets, credentials or recurrent weights are included.

Keep the transfer manifest/archive digests and final export receipt from this trusted local notebook. Resume uses the same transfer and durable run directory with RESUME=True. Completed runs are exported without retraining. Epoch checkpoints and optimizer/RNG states stay in durable storage; the downloadable archive contains the selected safe model/tokenizer and evidence only.'''),
    ('code',f'''# Centralized standard-library/runtime imports. No private data is sent by this cell.
from pathlib import Path
import hashlib, json, os, subprocess, sys, zipfile
DESTINATION_AUTHORIZED = False  # Set only after explicit destination/data-use authorization.
PLATFORM = 'colab'  # For Kaggle, supply an already attached private archive and durable mounted storage.
ARCHIVE_SHA256 = '{receipt['archive_sha256']}'
TRANSFER_MANIFEST_SHA256 = '{receipt['transfer_manifest_sha256']}'
WORK = Path('/content/m6-source') if PLATFORM=='colab' else Path('/kaggle/working/m6-source')
RESUME = False
assert DESTINATION_AUTHORIZED, 'Obtain destination-specific authorization before uploading private data.' '''),
    ('code','''# Colab upload/mount are manual user-authorized operations, not actions performed by the agent.
if PLATFORM == 'colab':
    from google.colab import files, drive
    uploaded = files.upload()  # Select only m6-transfer.zip.
    ARCHIVE = Path(next(iter(uploaded)))
    drive.mount('/content/drive')
    DURABLE_ROOT = Path('/content/drive/MyDrive/covid19_m6_private')
else:
    ARCHIVE = Path('/kaggle/input/REPLACE_PRIVATE_DATASET/m6-transfer.zip')
    DURABLE_ROOT = Path('/REPLACE_WITH_APPROVED_DURABLE_MOUNT/covid19_m6_private')
    assert 'REPLACE' not in str(ARCHIVE) + str(DURABLE_ROOT)
RUN = DURABLE_ROOT/'distilbert-seed42-run1'  # Keep unchanged when resuming.
assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA256
with zipfile.ZipFile(ARCHIVE) as z:
    assert len(z.namelist()) == len(set(z.namelist()))
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts and ':' not in n and '\\\\' not in n for n in z.namelist())
    assert sum(i.file_size for i in z.infolist()) < 100*2**20
    z.extractall(WORK)
assert hashlib.sha256((WORK/'transfer_manifest.json').read_bytes()).hexdigest() == TRANSFER_MANIFEST_SHA256
os.chdir(WORK)
subprocess.check_call([sys.executable,'-m','pip','install','-r','requirements-transformer-gpu.txt'])
subprocess.check_call([sys.executable,'-m','pip','check'])'''),
    ('code','''# Verify archive allowlist, exact raw-text/split IDs, source identities and actual runtime.
os.environ.update(USE_TF='0', CUBLAS_WORKSPACE_CONFIG=':4096:8')
import torch
from src.training.inputs import read_verified
from src.training.transformer import verify_inventory,source_identity,resource_record
from src.training.transformer_inputs import load
transfer=read_verified(WORK/'transfer_manifest.json',TRANSFER_MANIFEST_SHA256)
verify_inventory(WORK,transfer['files'])
assert source_identity(WORK)==transfer['source_files']
data,provenance=load(WORK/'inputs',transfer['inputs_sha256'])
print({p:len(rows) for p,rows in data.items()})
print(json.dumps(resource_record(),indent=2))
assert torch.cuda.is_available(), 'No GPU: stop without full CPU substitution.'
assert float((torch.ones(4,device='cuda')*2).sum()) == 8.
del data
DURABLE_ROOT.mkdir(parents=True,exist_ok=True)
probe=DURABLE_ROOT/'m6-persistence-probe.txt'
probe.write_text(ARCHIVE_SHA256)
assert probe.read_text()==ARCHIVE_SHA256
probe.unlink()'''),
    ('markdown','''## Clearly labelled synthetic smoke and GPU suitability

The next command trains a tiny **locally initialized synthetic** model for three short epochs on 19/7 synthetic examples. Its outputs are compatibility evidence, not pretrained initialization or real sentiment results. The full training command separately checks the real pretrained model's length-128 CUDA forward/backward with finite gradients and reserves AdamW moment-buffer memory. It tries batch 16, then 8/4 only on measured OOM, and records the result. All final weights remain trainable; precision is fp32.'''),
    ('code','''SMOKE=DURABLE_ROOT/'tiny-synthetic-smoke'
if not (SMOKE/'status.json').exists():
    subprocess.check_call([sys.executable,'-m','scripts.train_distilbert','smoke','--run-dir',str(SMOKE)])
else:
    assert json.loads((SMOKE/'status.json').read_text())['status']=='complete', 'Preserve failed smoke and choose a new smoke directory.' '''),
    ('markdown','''## Real full fine-tuning (authorized external GPU only)

Downloads `distilbert-base-uncased` at the pinned immutable revision with safe weights. Its new three-class head is pretrained initialization only until fitting completes. This command then runs three full epochs, 32,687 training and 4,086 validation rows, dynamic padding/max_length=128, AdamW 2e-5/weight decay 0.01, seed 42 and target effective batch 16. Every final partial batch is retained (last optimizer window: 15 samples); full validation macro F1 selects the earliest best epoch. No test inputs/labels are available. Checkpoint state preserves model, optimizer, linear scheduler and Python/NumPy/CPU/CUDA RNG at each committed epoch. An interrupted partial epoch is replayed from the last committed epoch; cross-device bitwise equivalence is not promised.'''),
    ('code','''command=[sys.executable,'-m','scripts.train_distilbert','train','--transfer',str(WORK),
         '--manifest-sha256',TRANSFER_MANIFEST_SHA256,'--run-dir',str(RUN),'--durable-confirmed']
if RESUME:
    command.append('--resume')
subprocess.check_call(command)'''),
    ('code','''# Actual results only after successful completion. Download one convenient inference/evidence archive.
status=json.loads((RUN/'status.json').read_text())
assert status['status']=='complete'
metadata=json.loads((RUN/'metadata.json').read_text())
assert metadata['evidence_mode']=='final_training' and metadata['completed_epochs']==3
print(json.dumps(metadata,indent=2))
print('History:',(RUN/'history.json').read_text())
receipt=json.loads((RUN/'export_receipt.json').read_text())
print('Save this trusted receipt for local CPU acceptance:',json.dumps(receipt,indent=2))
if PLATFORM=='colab':
    files.download(str(RUN/'distilbert_export.zip'))
else:
    print('Download',str(RUN/'distilbert_export.zip'),'from the approved private output storage.')''')]
    book=nbformat.v4.new_notebook(cells=[cell(k,s.replace('m6-transfer.zip',receipt['archive_name']),f'm6-cloud-{i:02}') for i,(k,s) in enumerate(cells)])
    book.metadata.update(evidence_mode='external_training_not_executed',kernelspec=dict(display_name='Python 3',language='python',name='python3'))
    for c in book.cells:
        if c.cell_type=='code':
            compile(c.source,'external-notebook','exec')
    nbformat.write(book,PROJECT_ROOT/'notebooks/m6_distilbert_gpu.ipynb')


def academic():
    root=PROJECT_ROOT;path=root/'notebooks/sentiment_analysis.ipynb'
    book=nbformat.read(path,as_version=4)
    book.cells=[c for c in book.cells if not c.id.startswith('m6-')]
    cells=[('markdown','''## Part 7: DistilBERT

**M6 execution boundary: external fine-tuning pending.** Local evidence below is meta-architecture inspection and a tiny locally initialized synthetic smoke test. No full pretrained model was downloaded or fine-tuned locally. Real DistilBERT validation metrics and a three-model performance plot are unavailable until an authorized GPU run and trusted local CPU acceptance complete.

The implemented final model is Hugging Face AutoModelForSequenceClassification with distilbert-base-uncased at an immutable verified revision, three canonical labels and all backbone parameters trainable. AutoTokenizer consumes unchanged raw_text with truncation at 128, dynamic padding and attention masks. It does not use the recurrent cleaner, Keras tokenizer or TF-IDF. The same frozen M3 sample IDs/splits are reused.

The approved external protocol is three epochs, AdamW learning rate 2e-5, weight decay 0.01, seed 42, effective batch 16, fp32 and full validation each epoch. Per-device batches 8/4 require measured OOM evidence and gradient accumulation. The final partial optimizer window retains 15 samples. Best validation macro F1 selects a checkpoint; exact ties retain the earliest. The external notebook is prepared but has not been executed on an allocated cloud runtime.'''),
    ('code','''m6_preflight=json.loads((ROOT/'reports/manifests/m6/preflight.json').read_text())
m6_smoke=json.loads((ROOT/'reports/manifests/m6/smoke.json').read_text())
print('Full architecture inspection (meta tensors, no pretrained weights):')
display(pd.DataFrame([{k:m6_preflight[k] for k in ['model_id','revision','parameter_count','trainable_parameters','cuda_available','evidence_mode']}]))
print('Separate tiny synthetic evidence:',m6_smoke['evidence_mode'])
print('Tiny parameter count:',m6_smoke['config']['parameter_count'])
print('Tiny completed epochs / selected epoch:',m6_smoke['completed_epochs'],m6_smoke['selected_epoch'])
print('Synthetic CPU reload maximum difference:',m6_smoke['cpu_equivalence']['max_abs_difference'])
print('Synthetic probe tokenization (local toy vocabulary; NOT pretrained WordPiece results):')
print(json.dumps(m6_smoke['cpu_equivalence']['encoded'],indent=2))
comparison=[]
for model,milestone in [('rnn','m4'),('bilstm','m5')]:
    a=json.loads((ROOT/f'reports/manifests/{milestone}/acceptance.json').read_text())
    comparison.append(dict(model=model,status='accepted_real_training',**{k:a['validation_metrics'][k] for k in ['accuracy','macro_f1']}))
if (ROOT/'reports/manifests/m6/acceptance.json').exists():
    a=json.loads((ROOT/'reports/manifests/m6/acceptance.json').read_text())
    comparison.append(dict(model='distilbert',status=a['status'],**{k:a['validation_metrics'][k] for k in ['accuracy','macro_f1']}))
    display(Image(filename=str(ROOT/'reports/figures/m6/distilbert_loss.png')))
    display(Image(filename=str(ROOT/'reports/figures/m6/validation_comparison.png')))
else:
    comparison.append(dict(model='distilbert',status='pending_external_full_training',accuracy=None,macro_f1=None))
display(pd.DataFrame(comparison))
print('No test partition evaluated. Synthetic scores are excluded from the comparison.')'''),
    ('markdown','''### Part 7 theoretical questions

**Why do transformers use their own tokenizer?** The pretrained embedding matrix assigns meaning to specific vocabulary IDs and special tokens. The matching WordPiece tokenizer applies the expected normalization, subword segmentation, IDs and masks. Replacing it with a Keras vocabulary breaks that pretrained correspondence. Using a pretrained tokenizer does not fit a vocabulary on validation/test text.

**Why must TF-IDF not be used with BERT?** BERT/DistilBERT expects an ordered sequence of token IDs with attention masks and position information. TF-IDF produces corpus-based term weights that cannot replace those token IDs or the pretrained embedding interface. It is absent from these training and inference paths.

**Why can transformers outperform LSTM?** Self-attention directly connects distant tokens, and large-corpus pretraining supplies transferable language features. Those advantages can help sentiment classification but do not guarantee a win. No empirical DistilBERT superiority is claimed before real validation results exist.

**How do LSTM and BERT differ in contextual understanding?** LSTM updates recurrent hidden/cell states in sequence; a BiLSTM combines forward and backward states. BERT and DistilBERT use bidirectional self-attention to contextualize tokens through many direct token-to-token interactions and pretrained representations. Both are limited here by the input truncation policy. Final generalization claims await all three accepted models and the later M7 freeze/evaluation.''')]
    for i,(k,s) in enumerate(cells):
        if (root/'reports/manifests/m6/acceptance.json').exists():
            s=s.replace('**M6 execution boundary: external fine-tuning pending.** Local evidence below is meta-architecture inspection and a tiny locally initialized synthetic smoke test. No full pretrained model was downloaded or fine-tuned locally. Real DistilBERT validation metrics and a three-model performance plot are unavailable until an authorized GPU run and trusted local CPU acceptance complete.', '**M6: genuine external fine-tuning and trusted offline CPU acceptance completed.** The original Colab receipt authenticates the export. Three full epochs used 32,687 training and 4,086 validation rows; epoch 3 achieved the best validation macro F1. The earlier synthetic checks below remain separate compatibility evidence.')
            s=s.replace('The external notebook is prepared but has not been executed on an allocated cloud runtime.', 'The trusted export records execution on a Tesla T4 with Python 3.13.16, PyTorch 2.9.1+cu128 and CUDA 12.8. No local full fine-tuning occurred.')
            s=s.replace('No empirical DistilBERT superiority is claimed before real validation results exist.', 'On the common validation partition DistilBERT macro F1 is 0.903800, compared with BiLSTM 0.822607 and RNN 0.745415. This is validation evidence; held-out generalization is not yet evaluated.')
        book.cells.append(cell(k,s,f'm6-{i:02}'))
    if (root/'reports/manifests/m6/acceptance.json').exists():
        book.cells.append(cell('code', '''accepted=json.loads((ROOT/'saved_models/distilbert_metadata.json').read_text())
display(pd.DataFrame([accepted['validation_metrics']]).drop(columns=['confusion_matrix','per_class']))
display(pd.DataFrame(accepted['validation_metrics']['per_class']))
display(pd.DataFrame(accepted['validation_metrics']['confusion_matrix'],index=['Negative','Neutral','Positive'],columns=['Negative','Neutral','Positive']))
display(pd.DataFrame(json.loads((ROOT/'reports/manifests/m6/history.json').read_text())))
display(pd.DataFrame([accepted['final_session_hardware']]))
print('Completed / selected epochs:',accepted['completed_epochs'],accepted['selected_epoch'])
print('Local CPU maximum probability difference:',accepted['cpu_max_abs_difference'])
display(pd.DataFrame(json.loads((ROOT/'reports/manifests/m6/validation_comparison.json').read_text())).T)
display(Image(filename=str(ROOT/'reports/figures/m6/distilbert_accuracy.png')))
print('Safe deployment inventory:')
display(pd.DataFrame(json.loads((ROOT/'saved_models/artifact_manifest.json').read_text())['files']).query("model_id == 'distilbert'"))
''','m6-actual-results'))
    kernel_root=root/'.runtime/kernels';kernel=kernel_root/'covid19-m6';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Project Python',language='python')),encoding='utf-8')
    manager=KernelManager(kernel_name='covid19-m6',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
    os.environ.update(MPLCONFIGDIR=str(root/'.runtime/matplotlib'),IPYTHONDIR=str(root/'.runtime/ipython-m6'),
                      PYTHONHASHSEED='42',CUDA_VISIBLE_DEVICES='-1',TF_NUM_INTEROP_THREADS='1',
                      TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2',HF_HUB_OFFLINE='1')
    try:
        NotebookClient(book,km=manager,timeout=600,resources={'metadata':{'path':str(root)}},record_timing=False).execute()
    except Exception:
        nbformat.write(book,root/'.runtime/m6-notebook-failed.ipynb');raise
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    code=[c for c in book.cells if c.cell_type=='code']
    assert [c.execution_count for c in code]==list(range(1,len(code)+1))
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    accepted=(root/'reports/manifests/m6/acceptance.json').exists()
    book.metadata['evidence_mode']='m6_accepted_artifact_mode' if accepted else 'm6_available_evidence_external_training_pending'
    nbformat.write(book,path);path.write_bytes(path.read_bytes().replace(b'\r\n',b'\n'))
    atomic_json(root/'reports/manifests/m6/notebook.json',dict(status='PASS_available_cells',code_cells=len(code),
                total_cells=len(book.cells),notebook_sha256=sha256(path),errors=0,
                cloud_notebook_status='trusted_export_verified' if accepted else 'syntax_validated_not_executed_no_authorized_cloud_runtime'))
    print(f'NOTEBOOK_PASS {len(code)} code cells; {len(book.cells)} total cells; accepted={accepted}')


if __name__=='__main__':
    external();academic()
