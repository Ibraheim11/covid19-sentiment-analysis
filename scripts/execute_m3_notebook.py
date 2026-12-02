"""Extend the academic notebook with real M3 evidence and execute every cell."""

import json
import os
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from src.config import PROJECT_ROOT


def execute():
    root=PROJECT_ROOT
    path=root/'notebooks/sentiment_analysis.ipynb'
    book=nbformat.read(path,as_version=4)
    book.cells=[c for c in book.cells if not c.id.startswith('m3-')]
    book.cells[0].source += '\n\nM3 extends this historical Part 1 audit below. Execution mode: fixed preprocessing and trusted shared artifacts; no sentiment training or final evaluation.' if 'M3 extends' not in book.cells[0].source else ''
    imports="""
from src.preprocessing import preprocess_recurrent, preprocessing_spec
from src.tokenization import trusted_load
from scripts.audit_data import read_jsonl
"""
    if 'from src.preprocessing' not in book.cells[1].source:
        book.cells[1].source += imports
    # Reuse the accepted M2 audit artifacts; its original run command is historical.
    book.cells[5].source = book.cells[5].source.replace("audit = run_pipeline(ROOT)", "audit = {'dataset_id': 'ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e', 'statistics': json.loads((ROOT/'reports/manifests/ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e/aggregate_statistics.json').read_text(encoding='utf-8')), 'manifest': json.loads((ROOT/'reports/manifests/ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e/dataset_manifest.json').read_text(encoding='utf-8')), 'figures': [str(p.relative_to(ROOT)) for p in sorted((ROOT/'reports/figures/ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e').glob('*.png'))]}")
    cells=[('markdown',"""## Part 2: Text Preprocessing

One shared offline function validates input, decodes HTML/entities while ignoring script/style, normalizes NFC and case, removes URLs and mentions, demojizes emojis, expands contractions before punctuation removal, retains hashtag words, removes Unicode numbers/punctuation/symbols, normalizes spaces, applies Treebank tokenization and POS tagging, removes stopwords except not/no/nor/never, then applies POS-aware WordNet lemmatization. Cleaned-empty is explicit. No resource download occurs.

Only synthetic examples are shown. Immutable decoded raw_text remains independent for DistilBERT. English resources may mishandle slang, sarcasm and non-English text; descriptors lose emoji nuance and numeric cleaning loses information. These are fixed transformations, with no claimed performance benefit."""),
    ('code',"""examples = ["Dogs are running. I can’t buy food!", "<b>GOOD</b> &amp; @person #food_bank 🙂 https://example.invalid", "not no nor never", "the and 123"]
display(pd.DataFrame([{'Synthetic input':t, 'Cleaned':preprocess_recurrent(t).cleaned_text,
                       'Status':preprocess_recurrent(t).status} for t in examples]))
spec = preprocessing_spec()
manifests = [json.loads(p.read_text(encoding='utf-8')) for p in (ROOT/'reports/manifests').glob('*/dataset_manifest.json')]
finals = [m for m in manifests if m['stage']=='final_eligible' and m['preprocessing_sha256']==canonical_digest(spec)]
assert len(finals)==1
m3=finals[0]
payload=dict(m3); expected=payload.pop('payload_sha256')
assert canonical_digest(payload)==expected
private=ROOT/'data/processed'/m3['dataset_id']
for name, record in m3['private_files'].items():
    assert hashlib.sha256((private/name).read_bytes()).hexdigest()==record['sha256']
print('M3 dataset:',m3['dataset_id'])
print('Fixed preprocessing/resource digest:',m3['preprocessing_sha256'],spec['resource_sha256'])
print(json.dumps({'M2':m3['m2'], 'M3':m3['m3'], 'all_disjoint_exclusions':m3['total_exclusion_reasons'],
                  'external_rows':m3['external_rows_preserved'],'external_status':m3['external_status'],
                  'near_duplicates':m3['near_duplicates']},indent=2))
display(pd.Series(m3['eligible_class_counts'],name='Final eligible development').to_frame())"""),
    ('markdown',"""## Part 3: Label Encoding and Train-Test Split

LabelEncoder is fitted only on training labels and verified against Negative=0, Neutral=1, Positive=2. One common eligible-ID universe applies to all models. M2 exclusions remain excluded; M3 removes cleaned-empty rows, quarantines whole conflicting components, excludes external input collisions, then keeps the minimum original ordinal per agreeing component. Full member lineage is private.

Records sorted by SHA-256 sample ID enter StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42). Held-out folds 0–7 form training, fold 8 validation and fold 9 internal test. No seed/fold is selected by test outcomes. External labels are absent from selection interfaces. All 3,798 external records remain intact, including any recurrent cleaned-empty status. Practical near-duplicate checks are bounded audit-only findings and do not certify semantic separation."""),
    ('code',"""split=json.loads((private/'split_manifest.json').read_text(encoding='utf-8'))
assert split['payload_sha256']==m3['split_sha256']
assignments=split['assignments']
sets={p:{r['sample_id'] for r in assignments if r['partition']==p} for p in ['train','validation','internal_test']}
groups={p:{r['group_id'] for r in assignments if r['partition']==p} for p in sets}
for a,b in [('train','validation'),('train','internal_test'),('validation','internal_test')]:
    assert not sets[a]&sets[b] and not groups[a]&groups[b]
assert sum(map(len,sets.values()))==m3['eligible_count']
print('ID and group disjointness: PASS; complete eligible accounting: PASS')
print('LabelEncoder mapping:',m3['label_mapping'])
display(pd.DataFrame(m3['counts_by_partition_class']).rename(index={'0':'Negative','1':'Neutral','2':'Positive'}))
print('Actual split ratios:',m3['achieved_ratios'])
print('Actual recurrent shapes:',json.dumps(m3['sequence_shapes'],indent=2))
assert not m3['review_warnings']"""),
    ('markdown',"""## Part 4: Vectorization

Simple RNN and BiLSTM use integer token sequences and a learned embedding with mask_zero=True. Keras Tokenizer is fitted exclusively on cleaned training texts sorted by sample ID; pad=0 and OOV=1. The vocabulary cap is min(20,000, training unique tokens + 2). Recurrent length is ceil(training 95th percentile, NumPy linear method), clamped to [16,256]; padding and truncation are post. Held-out words cannot enter the vocabulary. Truncation can lose late sentiment cues.

TF-IDF is not used: these recurrent architectures require ordered sequences for embeddings, while BERT/DistilBERT requires its pretrained subword IDs, special tokens and attention masks. TF-IDF supplies weighted bag-of-words features and does not meet those input contracts.

Future DistilBERT training must use unchanged raw_text and sample_id from the same frozen manifests, fixed label IDs, max_length=128 including special tokens, truncation, dynamic batch padding and attention masks. Its length is independent of the recurrent sequence length. Transformer tokenization outputs are deferred to M6; no tokenizer is fitted and no pretrained asset is downloaded in M3."""),
    ('code',"""encoder=trusted_load(ROOT/'saved_models/label_encoder.pkl',m3['artifact_files']['label_encoder.pkl']['sha256'])
tokenizer=trusted_load(ROOT/'saved_models/keras_tokenizer.pkl',m3['artifact_files']['keras_tokenizer.pkl']['sha256'])
assert encoder.transform(['Negative','Neutral','Positive']).tolist()==[0,1,2]
assert tokenizer.word_index['<OOV>']==1
assert m3['sequence']['training_ID_hash']==canonical_digest(sorted(sets['train']))
print(json.dumps(m3['sequence'],indent=2))
print('Artifact integrity and trusted reload: PASS')
print('Training-only vocabulary statistics:',m3['sequence']['training_unique_tokens'])
print('Transformer preparation:',json.dumps(m3['transformer_contract'],indent=2))
print('Original sources after M3:',verify_originals(ROOT))"""),
    ('markdown',"""## M3 evidence boundary

Parts 1–4 implemented here are fully executed on immutable local sources and trusted M3 artifacts with privacy-redacted outputs. Synthetic CI verifies logic; local frozen-resource and Keras checks verify actual APIs and serialization. No sentiment model, training history or final metric exists yet. M4 requires separate authorization; this notebook is not the completed M9 submission.""")]
    for i,(kind,source) in enumerate(cells):
        cell=nbformat.v4.new_code_cell(source) if kind=='code' else nbformat.v4.new_markdown_cell(source)
        cell.id=f'm3-{i:02d}'
        book.cells.append(cell)
    kernel_root=root/'.runtime/kernels'
    kernel=kernel_root/'covid19-m3';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Project Python',language='python')),encoding='utf-8')
    manager=KernelManager(kernel_name='covid19-m3',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
    os.environ.update(MPLCONFIGDIR=str(root/'.runtime/matplotlib'),PYTHONHASHSEED='42',CUDA_VISIBLE_DEVICES='-1',
                      TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',
                      IPYTHONDIR=str(root/'.runtime/ipython-m3'))
    book.metadata['evidence_mode']='m3_fixed_preprocessing_artifacts'
    try:
        NotebookClient(book,km=manager,timeout=600,resources={'metadata':{'path':str(root)}},record_timing=False).execute()
    except Exception:
        nbformat.write(book,root/'.runtime/m3-notebook-failed.ipynb')
        raise
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    nbformat.write(book,path)
    code=[c for c in book.cells if c.cell_type=='code']
    assert all(c.execution_count is not None for c in code)
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    print(f'NOTEBOOK_PASS {len(code)} code cells; {len(book.cells)} total cells; no errors')


if __name__=='__main__':
    execute()
