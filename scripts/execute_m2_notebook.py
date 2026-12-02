"""Build and execute the M2 academic section with the existing project interpreter."""

import json
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

from src.config import PROJECT_ROOT


def execute_notebook() -> Path:
    root = PROJECT_ROOT
    kernel_root = root / ".runtime/kernels"
    kernel = kernel_root / "covid19-m2"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                                   "display_name": "Project Python 3.11.18", "language": "python"}), encoding="utf-8")
    cells = [
        ("markdown", """# COVID-19 Twitter Sentiment Analysis

Author: AI Engineer : Ibrahem Ashraf Shaldoum

## M2: data engineering and exploratory analysis

Execution mode: **M2 whitespace audit**, not training or final artifact evaluation. All displayed aggregates and figures are computed from the immutable local development CSV. The external set is reserved intact; its inputs alone identify contamination. No external labels select development records or model settings. M3 preprocessing, tokenization, splits and all model work remain pending.

The academic authority is the local NLP Assignment.pdf. The exact five-to-three mapping is explicit project instruction; unseen rendered PDF entries are not claimed verified. This tracked notebook redacts source previews and is not an unredacted final M9 submission."""),
        ("code", """# Centralized imports: no TensorFlow/PyTorch/model/resource downloads.
from pathlib import Path
import hashlib
import importlib.metadata
import io
import json
import subprocess
import sys
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
if not (ROOT / 'configs/base.json').is_file():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.contracts import canonical_digest
from src.data import load_originals, prepare_development
from src.integrity import verify_originals
from src.reproducibility import initialize_run
from scripts.audit_data import run_pipeline

MODE = 'm2_whitespace_audit'
config = load_config()
seed_record = initialize_run(config)
code_files = ['src/data.py', 'src/labels.py', 'src/contamination.py', 'src/eda.py', 'scripts/audit_data.py']
code_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in code_files}
provenance = {'mode': MODE, 'seed': config.seed, 'config_digest': config.digest,
              'python': sys.version.split()[0], 'pandas': pd.__version__,
              'source_code_sha256': canonical_digest(code_hashes),
              'source_git_tip_at_execution': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'source_files': code_hashes}
print(json.dumps(provenance, indent=2))"""),
        ("markdown", """## Load and inspect (A-01-001 through A-01-006)

The shared loader verifies source bytes before/after strict CSV parsing, validates the exact six ordered columns, handles quoted multiline records, then reads pandas with ISO-8859-1. Empty fields become missing values; literal NA-like text remains text. User IDs, location and date are metadata, never model features. `.head()` is executed on actual loaded rows below; both displayed fields are explicitly redacted to avoid source-level disclosure."""),
        ("code", """print('Original source verification:', verify_originals(ROOT))
development, external = load_originals(ROOT)
print('Development shape:', development.frame.shape)
print('External shape:', external.frame.shape)
preview = development.model_frame().head().copy()
preview.loc[:, ['Text', 'Label']] = '[redacted source preview]'
display(preview)
buffer = io.StringIO()
development.frame.info(buf=buffer)
print(buffer.getvalue())
print('Original development class counts:')
display(development.frame.Sentiment.value_counts().rename_axis('Original sentiment').to_frame('Records'))"""),
        ("markdown", """## Select, simplify and isolate groups (A-01-007 through A-01-013)

The model view first selects OriginalTweet/Sentiment, renames them Text/Label, then checks missing/empty values. Missing Location alone removes nothing. Irrelevant development rows are excluded if present; unknown labels fail explicitly. Extremely Negative/Negative map to Negative; Neutral remains Neutral; Positive/Extremely Positive map to Positive.

Original text is preserved independently for future transformer input. Only a case/punctuation-preserving whitespace key is used here. Conflicting simplified-label groups are quarantined in full, external-input matches excluded next, then agreeing groups collapse to the minimum original ordinal. All reasons are disjoint, with secondary flags/full lineage stored privately. No final cleaning, vocabulary fitting or split occurs."""),
        ("code", """prepared = prepare_development(development)
print('Selected model columns:', list(development.model_frame().columns))
audit = run_pipeline(ROOT)
stats = audit['statistics']
print('Provisional dataset_id:', audit['dataset_id'])
print('Training ready:', audit['manifest']['training_ready'])
print(json.dumps(stats['policy'], indent=2))
print('Missing values by original development column:')
display(pd.Series(stats['development']['missing_by_column'], name='Missing records').to_frame())
display(pd.DataFrame({'Before exclusions': stats['simplified_before_exclusions'],
                      'Whitespace eligible': stats['eligible_class_counts']}))
print('External labels used for selection:', audit['manifest']['external_labels_used_for_selection'])"""),
        ("markdown", """## Development EDA (A-01-014 through A-01-016)

Figures show development data only. Character counts use Python Unicode length on raw text, including line endings. Word counts split whitespace; they are not linguistic tokens or model sequence lengths. No statistic here chooses final padding, vocabulary or model settings. The saved 220-dpi figures are aggregate evidence; sample-level outputs and lineage remain ignored."""),
        ("code", """display(pd.DataFrame({'Original development characters': stats['development']['lengths']['characters'],
                      'Original development words': stats['development']['lengths']['whitespace_words'],
                      'Eligible development characters': stats['eligible_lengths']['characters'],
                      'Eligible development words': stats['eligible_lengths']['whitespace_words']}))
for figure in audit['figures']:
    display(Image(filename=str(ROOT / figure), width=900))"""),
        ("markdown", """## Part 1 theoretical answers (A-01-017 through A-01-019)

The following answers use the actual eligible development denominator. They do not use external test class frequencies or model performance."""),
        ("code", """counts = stats['eligible_class_counts']
total = sum(counts.values())
largest = max(counts, key=counts.get)
smallest = min(counts, key=counts.get)
percentages = ', '.join(f'{label}: {count:,} ({100*count/total:.2f}%)' for label, count in counts.items())
display(Markdown(f'''**Is the dataset balanced?** No. The eligible development distribution is {percentages}. The largest class has {counts[largest]/counts[smallest]:.2f} times the records of the smallest, so equal class support cannot be assumed.

**Which sentiment class appears most?** {largest}, with {counts[largest]:,} of {total:,} eligible development records. The original five-class distribution is displayed separately above.

**Why can class imbalance affect model performance?** A model can receive more learning signal from frequent classes and favor them. Aggregate accuracy can hide poor minority-class recall. Later validation therefore examines macro F1 and per-class precision/recall/support, alongside the other approved metrics. This EDA does not establish model scores, select a balancing method or change any test boundary.'''))"""),
        ("markdown", """## M2 evidence boundary

This is an executed provisional whitespace-stage audit, not the final training universe. M3 must inspect cleaned-empty text, preprocessing collisions and practical near duplicates, then freeze common eligibility and group-isolated manifests before any tokenizer fitting or model training. Final academic notebook completion and all later theoretical/model sections remain pending."""),
    ]
    notebook = nbformat.v4.new_notebook(cells=[
        (nbformat.v4.new_code_cell(text) if kind == "code" else nbformat.v4.new_markdown_cell(text))
        for kind, text in cells])
    for index, cell in enumerate(notebook.cells):
        cell.id = f"m2-{index:02d}"
    notebook.metadata.kernelspec = {"display_name": "Project Python 3.11.18", "language": "python", "name": "python3"}
    notebook.metadata["evidence_mode"] = "m2_whitespace_audit"
    manager = KernelManager(kernel_name="covid19-m2", kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
    client = NotebookClient(notebook, km=manager, timeout=180, resources={"metadata": {"path": str(root)}}, record_timing=False)
    os.environ["MPLCONFIGDIR"] = str(root / ".runtime/matplotlib")
    os.environ["PYTHONHASHSEED"] = "42"
    try:
        client.execute()
    except Exception:
        nbformat.write(notebook, root / ".runtime/m2-notebook-failed.ipynb")
        raise
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    path = root / "notebooks/sentiment_analysis.ipynb"
    nbformat.write(notebook, path)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.execution_count is not None for cell in code)
    assert not any(out.output_type == "error" for cell in code for out in cell.outputs)
    print(f"NOTEBOOK_PASS {len(code)} code cells executed; {len(notebook.cells)} cells; no errors; source previews redacted")
    return path


if __name__ == "__main__":
    execute_notebook()
