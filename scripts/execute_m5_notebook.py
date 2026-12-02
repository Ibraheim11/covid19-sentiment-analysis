"""Execute Part 6 from verified BiLSTM artifacts without fitting or test evaluation."""
import json
import os
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from src.config import PROJECT_ROOT


def execute():
    path=PROJECT_ROOT/'notebooks/sentiment_analysis.ipynb'
    book=nbformat.read(path,as_version=4)
    book.cells=[c for c in book.cells if not c.id.startswith('m5-')]
    for c in book.cells:
        if c.cell_type=='markdown':
            c.source=c.source.replace('M5 has not started.','M5 BiLSTM validation evidence follows in Part 6.')
    cells=[('markdown', '''## Part 6: Bidirectional LSTM

Execution mode: **verified loaded artifacts**. The separate CPU runner fits every frozen training row and selects the earliest strictly best validation macro F1 checkpoint. No test partition is evaluated. Shared M3 vocabulary, labels, length 28 and splits remain unchanged; no TF-IDF is used.

Embedding(20,000,128, mask_zero=True) أ¢â€ â€™ Bidirectional(LSTM(64), concat) أ¢â€ â€™ Dropout(0.3) أ¢â€ â€™ Dense(64, ReLU) أ¢â€ â€™ Dropout(0.3) أ¢â€ â€™ Dense(3, softmax). Adam 0.001, sparse categorical crossentropy, batch 64, seed 42, maximum 10 epochs and patience 2 after at least five completed epochs follow the approved protocol. Selected epoch and completed epochs are reported separately.'''),
    ('code', '''bilstm_acceptance=json.loads((ROOT/'reports/manifests/m5/acceptance.json').read_text())
bilstm_run=ROOT/bilstm_acceptance['run_relative_path']
assert sha256(bilstm_run/'artifact_manifest.json')==bilstm_acceptance['run_artifact_manifest_sha256']
bilstm_manifest=json.loads((bilstm_run/'artifact_manifest.json').read_text())
for name,record in bilstm_manifest['files'].items():
    assert sha256(bilstm_run/name)==record['sha256']
bilstm_metadata=json.loads((bilstm_run/'model_metadata.json').read_text())
assert bilstm_metadata['evidence_mode']=='final_training'
print('Actual run:',bilstm_acceptance['run_relative_path'])
print((bilstm_run/'model_summary.txt').read_text(encoding='utf-8'))
print('Completed / best epoch:',bilstm_metadata['completed_epochs'],bilstm_metadata['selected_epoch'])
print('Training / validation rows:',bilstm_metadata['training_sample_count'],bilstm_metadata['validation_sample_count'])
display(pd.DataFrame(json.loads((bilstm_run/'history.json').read_text())))
print(json.dumps(bilstm_metadata['validation_metrics'],indent=2))
print('Training seconds / peak RSS MiB:',bilstm_metadata['training_seconds_cumulative'],bilstm_metadata['sampled_peak_process_rss_mib'])
display(pd.DataFrame(bilstm_acceptance['validation_comparison']).T)
for figure in bilstm_acceptance['curves']:
    assert sha256(ROOT/figure['path'])==figure['sha256']
    display(Image(filename=str(ROOT/figure['path']),width=850))'''),
    ('code', '''assert sha256(ROOT/'saved_models/lstm_model.keras')==bilstm_metadata['model_sha256']
loaded_bilstm=tf.keras.models.load_model(ROOT/'saved_models/lstm_model.keras',safe_mode=True,compile=False)
golden=bilstm_metadata['cpu_export_equivalence']
actual=validate_probabilities(loaded_bilstm(np.asarray(golden['synthetic_encoded_probes'],dtype='int32'),training=False).numpy())
np.testing.assert_allclose(actual,golden['probabilities'],atol=1e-5,rtol=1e-4)
assert loaded_bilstm.count_params()==2667267
print('Trusted CPU reload / finite fixed-order probabilities: PASS')
print('Model SHA-256:',bilstm_metadata['model_sha256'])
print('Neither test partition has been evaluated.')'''),
    ('markdown', '''### Part 6 discussion

**Why can LSTM outperform Simple RNN?** Input, forget and output gates regulate a cell state, helping gradients and information persist across longer dependencies. This is an architectural motivation; the table above records the actual validation comparison, without assuming an empirical win.

**How does LSTM capture word order?** Each state depends on the preceding state and current token. The bidirectional layer combines forward and backward ordered summaries; padding is masked. Truncation at 28 tokens limits the available context.

**What are its limitations compared with transformers?** Recurrence processes positions sequentially and compresses context into states. Attention can directly relate distant positions and pretrained transformers bring broader language representations. Transformer performance and final generalization conclusions await M6 and the later frozen-model test evaluation.''')]
    for i,(kind,source) in enumerate(cells):
        cell=nbformat.v4.new_code_cell(source) if kind=='code' else nbformat.v4.new_markdown_cell(source)
        cell.id=f'm5-{i:02d}';book.cells.append(cell)
    kernel_root=PROJECT_ROOT/'.runtime/kernels'
    kernel=kernel_root/'covid19-m5';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Project Python',language='python')),encoding='utf-8')
    manager=KernelManager(kernel_name='covid19-m5',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
    os.environ.update(MPLCONFIGDIR=str(PROJECT_ROOT/'.runtime/matplotlib'),IPYTHONDIR=str(PROJECT_ROOT/'.runtime/ipython-m5'),
                      PYTHONHASHSEED='42',CUDA_VISIBLE_DEVICES='-1',TF_NUM_INTEROP_THREADS='1',
                      TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2',HF_HUB_OFFLINE='1')
    try:
        NotebookClient(book,km=manager,timeout=600,resources={'metadata':{'path':str(PROJECT_ROOT)}},record_timing=False).execute()
    except Exception:
        nbformat.write(book,PROJECT_ROOT/'.runtime/m5-notebook-failed.ipynb');raise
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    code=[c for c in book.cells if c.cell_type=='code']
    assert [c.execution_count for c in code]==list(range(1,len(code)+1))
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    print(f'NOTEBOOK_PASS {len(code)} code cells; {len(book.cells)} total cells; verified artifact mode')
    book.metadata['evidence_mode']='m5_verified_loaded_artifacts'
    nbformat.write(book,path)
    path.write_bytes(path.read_bytes().replace(b"\r\n",b"\n"))

if __name__=='__main__':
    execute()
