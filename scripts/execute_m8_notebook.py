"""Append deployment evidence; execute every academic notebook code cell in artifact mode."""
import json
import os
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from src.config import PROJECT_ROOT as ROOT
from src.training.inputs import sha256

def execute():
    path=ROOT/'notebooks/sentiment_analysis.ipynb'
    book=nbformat.read(path,4)
    book.cells=[c for c in book.cells if not c.id.startswith('m8-')]
    book.cells.append(nbformat.v4.new_markdown_cell('''## Part 9 — Offline Streamlit deployment (M8)

The application uses one serialized spawned CPU worker for the selected model. Framework imports stay in that worker; model switching reaps it before loading the next family. Trusted frozen artifacts are hash checked before deserialization. Recurrent inference reuses the fixed cleaner, training-only vocabulary and 28-token post-padding; DistilBERT uses raw text and its saved WordPiece tokenizer at maximum length 128. No training, fitting, TF-IDF, private input history or automatic downloads occur.

The validation-selected default remains DistilBERT. Confidence is an uncalibrated model estimate. Empty/oversized/invalid input and recurrent cleaned-empty inputs receive explicit errors. Memory admission requires calibrated peak RSS × 1.25 + 256 MiB available before spawn. Calibration belongs to this pinned host/runtime and must be repeated explicitly on a different deployment environment.

This section loads genuine synthetic-input runtime and Streamlit AppTest evidence, without rerunning evaluation or calibration. Earlier milestone statements about future deployment are historical. Eight genuine user-supplied desktop/mobile captures have been visually reviewed. The visual manifest records original hashes and bounded observations. Minor comparison Status-column truncation remains; the complete coverage warning is readable. Static captures do not establish sidebar interactions, all navigation pages, browser version/zoom or whole-page overflow. Mobile analyzer toolbar shows 390 ? 844 emulation; no physical-device acceptance is claimed. Docker remains deferred.''',id='m8-01'))
    book.cells.append(nbformat.v4.new_code_cell('''import json
from pathlib import Path
m8_root = Path.cwd()
if not (m8_root / 'reports').exists(): m8_root = m8_root.parent
m8_base = m8_root / 'reports/manifests/m8'
m8_runtime = json.loads((m8_base / 'runtime_acceptance.json').read_text())
m8_ui = json.loads((m8_base / 'ui_acceptance.json').read_text())
m8_preservation = json.loads((m8_base / 'preservation.json').read_text())
assert m8_runtime['status'] == m8_ui['status'] == m8_preservation['status'] == 'PASS'
print('Actual worker acceptance:', m8_runtime['status'])
for result in m8_runtime['public_synthetic_predictions']:
    print(result['model_id'], result['intended_tone'], result['predicted_class'], round(result['confidence'], 6))
print('Real-model Streamlit AppTest:', m8_ui['status'], 'HTTP health:', m8_ui['health_status'])
print('M7 evidence files preserved:', m8_preservation['m7_files'])
from hashlib import sha256
from IPython.display import Image, display
m8_visual = json.loads((m8_base / 'visual_acceptance.json').read_text())
assert m8_visual['status'] == 'PASS' and len(m8_visual['screenshots']) == 8
for capture in m8_visual['screenshots']:
    capture_path = m8_root / capture['path']
    assert sha256(capture_path.read_bytes()).hexdigest() == capture['sha256']
    print(capture['path'], capture['observation'])
    display(Image(filename=str(capture_path), width=min(capture['width'], 960)))
for limitation in m8_visual['limitations']: print('Limitation:', limitation)
print('Visual cases: PASS (8/8). M8 overall: WARN for bounded limitations.')
print('No training or held-out reevaluation executed.')''',id='m8-02'))
    kernel_root=ROOT/'.runtime/kernels';kernel=kernel_root/'covid19-m8';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Project Python',language='python')))
    manager=KernelManager(kernel_name='covid19-m8',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
    os.environ.update(MPLCONFIGDIR=str(ROOT/'.runtime/matplotlib'),IPYTHONDIR=str(ROOT/'.runtime/ipython-m8'),PYTHONHASHSEED='42',CUDA_VISIBLE_DEVICES='-1',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    try: NotebookClient(book,km=manager,timeout=600,resources={'metadata':{'path':str(ROOT)}},record_timing=False).execute()
    except Exception:
        nbformat.write(book,ROOT/'.runtime/m8-notebook-failed.ipynb');raise
    finally:
        if manager.has_kernel:manager.shutdown_kernel(now=True)
    code=[c for c in book.cells if c.cell_type=='code']
    assert [c.execution_count for c in code]==list(range(1,len(code)+1))
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    book.metadata['evidence_mode']='m8_verified_artifacts_no_training_or_reevaluation'
    nbformat.write(book,path);path.write_bytes(path.read_bytes().replace(b'\r\n',b'\n'))
    (ROOT/'reports/manifests/m8/notebook.json').write_text(json.dumps(dict(status='PASS',code_cells=len(code),total_cells=len(book.cells),errors=0,notebook_sha256=sha256(path),mode=book.metadata['evidence_mode']),indent=2)+'\n')
    print('NOTEBOOK_PASS',len(code),len(book.cells))
if __name__=='__main__':execute()
