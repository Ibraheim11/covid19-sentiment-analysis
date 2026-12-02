"""Execute notebook Part 5 using verified real RNN artifacts; never retrain in artifact mode."""

import json
import os
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from src.config import PROJECT_ROOT


def execute():
    root=PROJECT_ROOT;path=root/'notebooks/sentiment_analysis.ipynb'
    book=nbformat.read(path,as_version=4)
    book.cells=[c for c in book.cells if not c.id.startswith('m4-')]
    imports="""
from src.models.rnn import build_simple_rnn
from src.training.inputs import sha256
from src.training.protocol import validate_probabilities
import numpy as np
import tensorflow as tf
"""
    if 'from src.models.rnn' not in book.cells[1].source:
        book.cells[1].source+=imports
    book.cells[1].source=book.cells[1].source.replace('# Centralized imports: no TensorFlow/PyTorch/model/resource downloads.',
                                                  '# Centralized imports. Offline artifact evaluation; no model/resource downloads.')
    for cell in book.cells:
        if cell.id=='m3-07':
            cell.source=cell.source.replace('## M3 evidence boundary','## M3 evidence boundary (historical)').replace('No sentiment model, training history or final metric exists yet.',
                            'At M3 completion, no sentiment model, training history or final metric existed yet; the real M4 artifacts are evaluated below.')
    cells=[('markdown',"""## Part 5: Simple RNN Baseline

Execution mode: **verified loaded artifacts**, not newly executed training in this notebook. The separate shared training runner uses the frozen M3 training/validation IDs; it never receives either test set. All displayed histories and validation results below belong to the named real run and verified payloads. Synthetic smoke checks are recorded separately and are not final training evidence.

Integer input (28,) → Embedding(20,000 × 128, mask_zero=True) → SimpleRNN(64) → Dense(64, ReLU) → Dropout(0.3) → Dense(3, softmax). Outputs are Negative, Neutral, Positive. The Keras tokenizer and post-padded/post-truncated sequences are the unchanged training-only M3 artifacts; pad=0, OOV=1, length=28. No TF-IDF or new vocabulary fitting is used.

Adam uses learning rate 0.001 and sparse categorical crossentropy; batch=64, seed=42, max=10 epochs. Every epoch evaluates all validation rows. Strictly higher validation macro F1 selects a checkpoint, exact ties retain the earliest. Patience=2 can stop only after five completed epochs; the selected epoch may be earlier than five. Training metrics are sample-weighted across training batches with dropout enabled; validation is full-partition inference without dropout.

Colab GPU was preferred. After local resource/synthetic-smoke evidence, the user explicitly authorized this local CPU full run. No data transfer occurred."""),
    ('code',"""acceptance=json.loads((ROOT/'reports/manifests/m4/acceptance.json').read_text(encoding='utf-8'))
run=ROOT/acceptance['run_relative_path']
assert sha256(run/'artifact_manifest.json')==acceptance['run_artifact_manifest_sha256']
run_manifest=json.loads((run/'artifact_manifest.json').read_text(encoding='utf-8'))
for name,record in run_manifest['files'].items():
    assert sha256(run/name)==record['sha256']
rnn_metadata=json.loads((run/'model_metadata.json').read_text(encoding='utf-8'))
rnn_config=json.loads((run/'run_config.json').read_text(encoding='utf-8'))
assert rnn_metadata['evidence_mode']=='final_training'
print('Actual run:',acceptance['run_relative_path'])
print('Training source commit:',rnn_config['source_git_commit'])
print('Dataset / split:',rnn_config['training_provenance']['dataset_id'],rnn_config['training_provenance']['split_sha256'])
print('Actual model summary:')
print((run/'model_summary.txt').read_text(encoding='utf-8'))
display(pd.DataFrame([{k:rnn_config[k] for k in ['seed','batch_size','minimum_epochs','maximum_epochs','patience','optimizer','learning_rate','loss']}]))
print('Training / validation coverage:',rnn_metadata['training_sample_count'],rnn_metadata['validation_sample_count'])
print('Completed / selected epochs:',rnn_metadata['completed_epochs'],rnn_metadata['selected_epoch'])"""),
    ('code',"""history=pd.DataFrame(json.loads((run/'history.json').read_text(encoding='utf-8')))
display(history[['epoch','training_loss','validation_loss','training_accuracy','validation_accuracy','validation_macro_f1','sample_count','last_batch_size','epoch_seconds']])
print('Selected full-validation metrics:')
print(json.dumps(rnn_metadata['validation_metrics'],indent=2))
print('Training time seconds:',rnn_metadata['training_seconds_cumulative'])
print('Sampled peak process RSS MiB:',rnn_metadata['sampled_peak_process_rss_mib'])
for figure in acceptance['curves']:
    assert sha256(ROOT/figure['path'])==figure['sha256']
    display(Image(filename=str(ROOT/figure['path']),width=850))"""),
    ('code',"""assert sha256(ROOT/'saved_models/rnn_model.keras')==rnn_metadata['model_sha256']
loaded_rnn=tf.keras.models.load_model(ROOT/'saved_models/rnn_model.keras',safe_mode=True,compile=False)
golden=rnn_metadata['cpu_export_equivalence']
probe=np.asarray(golden['synthetic_encoded_probes'],dtype='int32')
probe_probabilities=validate_probabilities(loaded_rnn(probe,training=False).numpy())
np.testing.assert_allclose(probe_probabilities,golden['probabilities'],atol=1e-5,rtol=1e-4)
print('Trusted offline CPU reload / label order / probability normalization: PASS')
print('Parameters:',loaded_rnn.count_params())
print('Model hash:',rnn_metadata['model_sha256'])
print('Maximum golden difference:',float(np.max(np.abs(probe_probabilities-np.asarray(golden['probabilities'])))))
print('Shared M3 artifacts unchanged:')
for name,record in rnn_config['training_provenance']['shared_artifact_files'].items():
    assert sha256(ROOT/'saved_models'/name)==record['sha256']
    print(name,record['sha256'])"""),
    ('markdown',"""### Recurrent theory (A-05 theoretical entries)

**How does a Simple RNN process a sequence?** At each token it combines the current embedding with its previous hidden state. The resulting hidden state summarizes the ordered prefix; the final state feeds the classifier. Padding is masked so zero padding does not represent an extra word.

**What are vanishing gradients?** Backpropagation through time repeatedly multiplies recurrent Jacobians. When their effective magnitudes are below one, gradients can shrink rapidly, weakening the learning signal for earlier tokens. Large products can instead cause exploding gradients. Finite gradient checks detect numerical failure but do not prove that vanishing gradients are absent.

**Why may LSTM handle long-term dependencies better?** Its input, forget and output gates regulate a cell-state path that can preserve information and gradient flow over longer spans. This may help long-distance dependencies compared with an ungated Simple RNN. No claim that LSTM performs better on this dataset is made before the separately authorized experiment.

These are validation-selected RNN results. Neither the internal nor external test set has been evaluated. Generalization comparison and final conclusions await all three frozen models. M5 has not started.""")]
    for i,(kind,source) in enumerate(cells):
        cell=nbformat.v4.new_code_cell(source) if kind=='code' else nbformat.v4.new_markdown_cell(source)
        cell.id=f'm4-{i:02d}';book.cells.append(cell)
    kernel_root=root/'.runtime/kernels';kernel=kernel_root/'covid19-m4';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Project Python',language='python')),encoding='utf-8')
    manager=KernelManager(kernel_name='covid19-m4',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
    os.environ.update(MPLCONFIGDIR=str(root/'.runtime/matplotlib'),IPYTHONDIR=str(root/'.runtime/ipython-m4'),
                      PYTHONHASHSEED='42',CUDA_VISIBLE_DEVICES='-1',TF_NUM_INTEROP_THREADS='1',
                      TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2',HF_HUB_OFFLINE='1')
    book.metadata['evidence_mode']='m4_verified_loaded_artifacts'
    try:
        NotebookClient(book,km=manager,timeout=600,resources={'metadata':{'path':str(root)}},record_timing=False).execute()
    except Exception:
        nbformat.write(book,root/'.runtime/m4-notebook-failed.ipynb');raise
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    nbformat.write(book,path)
    code=[c for c in book.cells if c.cell_type=='code']
    assert all(c.execution_count is not None for c in code)
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    print(f'NOTEBOOK_PASS {len(code)} code cells; {len(book.cells)} total cells; verified artifact mode')


if __name__=='__main__':
    execute()
