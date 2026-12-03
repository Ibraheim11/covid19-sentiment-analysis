"""Append genuine M7 evidence and execute the complete academic notebook."""
import json
import os
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from scripts.evaluate_models import ROOT,OUT,read,once
from src.training.inputs import sha256


def execute():
    path=ROOT/'notebooks/sentiment_analysis.ipynb'
    book=nbformat.read(path,4)
    book.cells=[c for c in book.cells if not c.id.startswith('m7-')]
    first=next(c for c in book.cells if c.cell_type=='code')
    if 'from src.evaluation import verify_freeze' not in first.source:
        first.source+='\nfrom src.evaluation import verify_freeze\n'
    def add(kind,source,identifier):
        cell=nbformat.v4.new_code_cell(source) if kind=='code' else nbformat.v4.new_markdown_cell(source)
        cell.id=identifier;book.cells.append(cell)
    add('markdown','''## M7 — Frozen evaluation and Part 8 saving evidence

Execution mode: **verified first-evaluation artifacts**. All preceding milestone sections are preserved as historical development/validation evidence; their “no test evaluation” statements describe those earlier milestones. This section reports the subsequent authorized M7 evaluation. No model was retrained, retuned, refitted or selected on these test results. Streamlit remains unimplemented.

The non-circular freeze predates final label access. The user confirmed retaining the accepted recurrent rejection policy for two external cleaned-empty inputs. Therefore external RNN/BiLSTM scores below are explicitly **conditional on 3,796 predictions**, their full 3,798-record benchmarks remain incomplete, and no class is invented for failures. DistilBERT predicts all 3,798. All models predict all 4,085 internal records. Predictions and raw tweets stay private; only aggregates are displayed.''','m7-00')
    add('code','''EVAL = ROOT/'reports/evaluation/m7'
freeze=json.loads((EVAL/'freeze_manifest.json').read_text())
frozen=verify_freeze(freeze)
for name,item in frozen['files'].items():
    assert sha256(ROOT/name)==item['sha256']
exposure=json.loads((EVAL/'test_exposure.json').read_text())
assert freeze['frozen_at_utc'] < exposure['first_label_access_at_utc']
summary=json.loads((EVAL/'summary.json').read_text())
for item in summary['records']:
    assert sha256(ROOT/item['path'])==item['sha256']
results=[json.loads((ROOT/item['path']).read_text()) for item in summary['records']]
comparison=pd.read_csv(EVAL/'model_comparison.csv')
print('Freeze:',freeze['payload_sha256'])
print('Frozen at:',freeze['frozen_at_utc'],'; first label access:',exposure['first_label_access_at_utc'])
print('Validation-selected deployment default:',frozen['deployment_default'])
print('Coverage:',summary['n_predicted'],'valid predictions /',summary['n_total'],'records; failures:',summary['failure_count'])
for partition in ['internal_test','external_test']:
    display(Markdown('### '+partition.replace('_',' ').title()))
    display(comparison.loc[comparison.partition==partition,['model_id','n_total','n_predicted','benchmark_status','metric_scope','accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']])''','m7-01')
    add('code','''for result in results:
    display(Markdown('### '+result['model_id']+' — '+result['partition'].replace('_',' ')))
    print('Metric scope:',result['metric_scope'],'; failures:',result['failures'])
    print(result['classification_report'])
    display(pd.DataFrame(result['per_class']))
    display(pd.DataFrame(result['confusion_matrix'],index=['True Negative','True Neutral','True Positive'],columns=['Pred Negative','Pred Neutral','Pred Positive']))
    display(Image(filename=str(ROOT/'reports/figures/m7'/(result['model_id']+'_'+result['partition']+'_confusion.png')),width=650))''','m7-02')
    add('code','''for figure in ['internal_test_comparison','external_test_comparison','validation_vs_test','per_class_f1']:
    display(Image(filename=str(ROOT/'reports/figures/m7'/(figure+'.png')),width=1000))
selection=[]
for model,record in frozen['model_selection'].items():
    selection.append(dict(model=model,validation_macro_f1=record['validation_metrics']['macro_f1'],selected_epoch=record['selected_epoch'],completed_epochs=record['completed_epochs']))
display(pd.DataFrame(selection))
print('Default selection uses validation only; test rankings do not alter it.')''','m7-03')
    add('code','''timing=[]
for model in ['rnn','bilstm','distilbert']:
    bench=json.loads((EVAL/(model+'_benchmark.json')).read_text())
    size=json.loads((EVAL/(model+'_sizes.json')).read_text())
    timing.append(dict(model=model,median_ms=bench['median_ms'],p95_ms=bench['p95_ms'],load_seconds=bench['load_seconds'],model_only_bytes=size['model_only_bytes'],deployment_payload_bytes=size['deployment_payload_bytes'],training_seconds=size['training_seconds'],training_hardware=size['training_hardware']))
    print(model,'hardware:',json.dumps(bench['hardware']))
    print('Dependencies:',json.dumps(bench['dependencies']))
display(pd.DataFrame(timing))
print('Batch 1, ten warmups, one pass over the same first 100 validation sample_ids; one CPU thread.')
print('Latency includes preprocessing/tokenization, forward and probability conversion. Loading includes framework import, tokenizer and model reload; UI excluded.')
print('Shared interactive host: no timing guarantee. Training hardware differs; durations are not a controlled speed comparison.')
print('Sizes are verified uncompressed payload bytes; no comparable compressed deployment archives created.')
print('Saved model/tokenizer inventory:')
inventory=json.loads((ROOT/'saved_models/artifact_manifest.json').read_text())
display(pd.DataFrame(inventory['files'])[['relative_path','role','model_id','bytes','sha256']])
print('Safe .keras recurrent models, common trusted Keras tokenizer/label encoder/sequence config, and HF safe model/tokenizer/config are saved locally. Large/private payloads are excluded from Git.')''','m7-04')
    add('code','''analysis=[]
for result in results:
    neutral=result['per_class'][1]
    matrix=np.asarray(result['confusion_matrix'])
    validation=frozen['model_selection'][result['model_id']]['validation_metrics']['macro_f1']
    analysis.append(dict(model=result['model_id'],partition=result['partition'],metric_scope=result['metric_scope'],neutral_precision=neutral['precision'],neutral_recall=neutral['recall'],neutral_f1=neutral['f1'],neutral_as_negative=int(matrix[1,0]),neutral_as_positive=int(matrix[1,2]),validation_minus_test_macro_f1=validation-result['macro_f1'],**result['error_analysis']))
display(pd.DataFrame(analysis))
print('Neutral errors above are measured from the matrices, without publishing individual tweets or IDs.')
print('A gap between validation and test is descriptive evidence of generalization limits, not sufficient to establish a cause or justify retuning.')''','m7-05')
    # Text is derived from genuine aggregate records after evaluation; no hand-filled metrics.
    records=[read(ROOT/r['path']) for r in read(OUT/'summary.json')['records']]
    lines=[]
    for part in ['internal_test','external_test']:
        subset=sorted([r for r in records if r['partition']==part],key=lambda r:r['macro_f1'],reverse=True)
        lines.append(f"**{part.replace('_',' ').title()} ranking:** "+' > '.join(f"{r['model_id']} ({r['macro_f1']:.6f})" for r in subset)+'.')
    add('markdown','''### Evidence-based comparison, Neutral errors and limitations

'''+ '\n\n'.join(lines)+'''

External recurrent rankings use conditional coverage and cannot be described as complete benchmark superiority. The deployment default remains **DistilBERT**, selected before exposure by validation macro F1 0.903800, ahead of BiLSTM 0.822607 and RNN 0.745415. Test results do not change this choice.

The tables quantify Neutral precision/recall/F1 and Neutral-to-negative/positive confusions. Neutral language can share topic words with emotionally labelled tweets; class imbalance and ambiguous annotation are plausible contributors, not proven causes. Aggregate confidence-at-least-0.9 errors demonstrate why confidence is a model estimate rather than calibrated correctness. No private examples are reproduced.

Recurrent training curves in Parts 5–6 and the transformer curves in Part 7 should be read together with validation/test gaps above. DistilBERT validation loss rose while validation macro F1 improved; checkpoint selection followed the predeclared macro F1 rule. Such divergence can reflect confidence changes and does not authorize changing the chosen checkpoint after testing. Test gaps provide descriptive generalization evidence; no significance or causal overfitting claim is made from a single fixed split.

Gated BiLSTM states can preserve context better than Simple RNN states, while pretrained bidirectional attention provides DistilBERT with transferable contextual representations. These architectural explanations are consistent with the measured ranking but do not isolate causation. Recurrent context is truncated to 28 tokens; transformer context to 128 WordPiece tokens.

This COVID-era Twitter corpus may contain temporal, topic, language, annotation, user and near-duplicate biases. The frozen collision/contamination audit does not prove complete semantic independence. The external set has a different collection distribution; neither source establishes broad population validity. Probabilities are uncalibrated and predictions provide no medical/public-health advice. The two recurrent empty-input failures remain a documented coverage limitation.

Part 8 saving evidence above inventories actual reloadable models, tokenizers, labels and configuration. Model publication/packaging and the Streamlit application remain later work; no working deployment or screenshot is claimed.''','m7-06')
    kernel_root=ROOT/'.runtime/kernels';kernel=kernel_root/'covid19-m7';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Project Python',language='python')),encoding='utf-8')
    manager=KernelManager(kernel_name='covid19-m7',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
    os.environ.update(MPLCONFIGDIR=str(ROOT/'.runtime/matplotlib'),IPYTHONDIR=str(ROOT/'.runtime/ipython-m7'),PYTHONHASHSEED='42',
                      CUDA_VISIBLE_DEVICES='-1',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    try:
        NotebookClient(book,km=manager,timeout=600,resources={'metadata':{'path':str(ROOT)}},record_timing=False).execute()
    except Exception:
        nbformat.write(book,ROOT/'.runtime/m7-notebook-failed.ipynb');raise
    finally:
        if manager.has_kernel: manager.shutdown_kernel(now=True)
    code=[c for c in book.cells if c.cell_type=='code']
    assert [c.execution_count for c in code]==list(range(1,len(code)+1))
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    book.metadata['evidence_mode']='m7_verified_first_evaluation_artifacts'
    nbformat.write(book,path);path.write_bytes(path.read_bytes().replace(b'\r\n',b'\n'))
    once(OUT/'notebook.json',dict(status='PASS',code_cells=len(code),total_cells=len(book.cells),errors=0,notebook_sha256=sha256(path),mode=book.metadata['evidence_mode']))
    print('NOTEBOOK_PASS',len(code),'code cells;',len(book.cells),'total cells')


if __name__=='__main__': execute()
