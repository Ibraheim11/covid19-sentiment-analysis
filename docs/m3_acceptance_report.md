# M3 acceptance report

Author: AI Engineer : Ibrahem Ashraf Shaldoum
Date: 2026-12-02 (Africa/Cairo)

Status: local verification PASS; overall WARN for missing automatic PR check registration. Remote publication is [PR #3](https://github.com/Ibraheim11/covid19-sentiment-analysis/pull/3). The [CPU workflow](https://github.com/Ibraheim11/covid19-sentiment-analysis/actions/workflows/ci.yml) supplies explicit workflow_dispatch CI evidence bound to the delivered head; GitHub's PR check rollup remains empty. M2 was accepted by the M3 instruction. PR #2 had expected head `91d9479440dffd7426f2d4adb4233b33aa4ec638`, successful Foundation CPU checks run 46781392259 and mergeable=true before its authorized merge. Local main fast-forwarded to `1ceb9abbb70c991fec2a946203b09b964888ad0a`; prior branches/history remain preserved. Work is on `feature/m3-nlp-preprocessing`; its PR must remain unmerged.

## Implementation and actual data

The shared [cleaner](../src/preprocessing.py) implements validation, HTML/entity processing with script/style exclusion, NFC/lowercase/apostrophes, URL/mention removal, English emoji demojization, canonical negation/contraction expansion, hashtag-word retention, Unicode number/punctuation/symbol removal, spaces, Treebank tokens/POS, stopwords with protected not/no/nor/never, POS-aware WordNet lemmatization and explicit cleaned-empty results. Ordinary preprocessing downloads nothing and fails explicitly on missing/mismatched resources. Verified M1 packages/resources were reused without installation. Raw text remains separate and unchanged.

The final [aggregate manifest](../reports/manifests/8cedeef950f6321e6af476df49746cb979ffa9eafbed20105d3f8a810be8d704/dataset_manifest.json) binds sources, preprocessing/resource hashes, dependencies, split digest, artifacts and private lineage. The original 41,157 rows had 14 M2 exclusions (13 duplicate excess, 1 external overlap), leaving 41,143. M3 arithmetic is **41,143 − 34 cleaned-empty − 5 conflict − 14 external overlap − 232 duplicate excess = 40,858**. Each exclusion has exactly one primary reason. Across both stages: 299 excluded = 34 empty + 5 conflict + 15 overlap + 245 duplicate excess. No source record is unaccounted for.

M3 found 199 nonempty cleaned collision groups, 2 conflicting groups containing 5 excluded representatives, and 9 external-overlap groups containing 14 excluded representatives. The full M2 lineage remains available privately, including collapsed members. M2 eligible classes were Negative 15,391; Neutral 7,710; Positive 18,042. Final classes are Negative 15,312; Neutral 7,609; Positive 17,937. All three models must use exactly these IDs and partitions.

All **3,798 external inputs** remain intact: 3,796 recurrent-ready and 2 cleaned-empty, retained with explicit statuses. External labels never enter preprocessing selection, contamination checks, encoding fitting or split generation. Later evaluation must retain the full denominator and statuses without fabricated labels.

## Splits and encoding

Pinned scikit-learn 1.9.1 StratifiedGroupKFold uses ten shuffled folds, seed 42, ID-sorted input; folds 0–7 train, 8 validation, 9 internal test. No seed/fold search occurred.

| Partition | Negative | Neutral | Positive | Total | Actual proportion |
|---|---:|---:|---:|---:|---:|
| Training | 12,250 | 6,088 | 14,349 | 32,687 | 80.0015% |
| Validation | 1,531 | 761 | 1,794 | 4,086 | 10.0005% |
| Internal test | 1,531 | 760 | 1,794 | 4,085 | 9.9980% |

Every partition contains all classes; no size/class-proportion review threshold is exceeded. Checks cover complete eligible-ID accounting, pairwise ID/group/whitespace-key/cleaned-key separation and zero external exact-key intersection. Equivalent members cannot cross partitions.

LabelEncoder fitted on training labels maps Negative=0, Neutral=1, Positive=2. ID-sorted cleaned training text alone fits Keras Tokenizer: 34,395 distinct training tokens; vocabulary/input_dim cap 20,000, OOV `<OOV>`=1, pad=0, lower=False, filters empty. Training linear-method 95th percentile is 28 tokens; recurrent max_len=28 (clamp 16–256), post padding/truncation, mask_zero=True. Actual sequence shapes are (32687,28), (4086,28), (4085,28), with aligned sparse labels. Recurrent length is independent of transformer max_length=128.

`saved_models/label_encoder.pkl`, `saved_models/keras_tokenizer.pkl` and [sequence_config.json](../saved_models/sequence_config.json) are project-generated artifacts; the two pickles stay ignored. Hashes and byte sizes are in the aggregate manifest. Only expected-hash-verified project artifacts are reloaded; encoder mapping, tokenizer state and every partition's encoding match exactly after reload. Integer ranges, nonzero rows and masking compatibility are checked. No arbitrary pickle is accepted.

Private datasets, tensors and sample-level split/exclusion/group manifests remain under ignored `data/processed/8cedeef950f6321e6af476df49746cb979ffa9eafbed20105d3f8a810be8d704/`. IDs are ordered and hashed to prevent tensor/label misalignment. Transformer preparation specifies unchanged raw_text/sample_id, shared split, fixed labels, truncation, dynamic padding, attention masks and max_length=128; no transformer tokenizer or pretrained weight is downloaded/fitted.

## Verification and limits

Commands use the existing `.venv` from the project root:

```powershell
& '.\.venv\Scripts\python.exe' -m scripts.prepare_m3 --fresh
& '.\.venv\Scripts\python.exe' -m scripts.verify_m3
& '.\.venv\Scripts\python.exe' -m scripts.execute_m3_notebook
& '.\.venv\Scripts\python.exe' -m pytest -m 'not compatibility' -q
$env:RUN_COMPATIBILITY='1'
& '.\.venv\Scripts\python.exe' -m pytest -q
& '.\.venv\Scripts\python.exe' -m pip check
& '.\.venv\Scripts\python.exe' -m compileall -q src scripts tests
& '.\.venv\Scripts\python.exe' -m scripts.check_project --sources
```

Synthetic CI selection: 103 tests passed locally, 7 compatibility cases excluded. Full regression including the five existing installed-library cases and two M3 frozen-resource/Keras cases passed: **110 tests**. After canonical serialization was corrected, all **105 non-environment tests** passed again; the unchanged five environment cases were not redundantly repeated. Notebook Parts 1–4 executed with 8 code cells, 18 total cells, no error outputs. Synthetic before/after examples and aggregate results expose no raw source tweets or private sample-level records. The M2 section reuses its accepted artifacts. A checkout CRLF discrepancy in historical aggregate JSON was diagnosed without overwriting historical evidence; `.gitattributes` now fixes hash-sensitive JSON/Python/notebook line endings. Initial sandbox fixture access failed; the same tests passed with authorized workspace access. An overly strict negation-count assertion was corrected to require preservation while allowing additional lemma-derived tokens.

The first fresh rerun correctly refused a different Keras pickle: Keras document-frequency dictionaries use hash-dependent set iteration, although learned token IDs were stable. Nested tokenizer mappings are now canonicalized before trusted pickle serialization, preserving token IDs. Initial unaccepted artifacts were preserved in ignored `.runtime/m3-prototype`; they are not release artifacts. A subsequent fresh run under PYTHONHASHSEED=42 passed byte equivalence against canonical artifacts generated in an independent process: every cleaned row was recomputed, and eligible/external text, assignments, tensor arrays, tokenizer, encoder and sequence configuration matched. No conflicting output is silently accepted. Final schema review enriched exclusion/group provenance and explicit aggregate identity fields without changing eligibility, partitions or encoding; earlier schema outputs were retained privately.

The bounded near-duplicate audit uses character 5-gram Jaccard ≥0.90 with four deterministic hash-selected anchors, at most 40 indexed rows per bucket, and 200,000 comparisons. It observed 4,456,834 candidate encounters, 200,000 comparisons, 0 threshold matches in that bounded subset, and 101,689 saturated insertion attempts. It changes no eligibility or split. The cap and index saturation mean unexamined near duplicates remain possible; zero observed matches is not proof of semantic or approximate separation. English preprocessing limitations and final model/runtime/generalization quality remain unverified.

Original PDF/train/test byte sizes and SHA-256 matched before processing and after artifact generation. No data/model upload, dependency reinstall, system configuration change, sentiment training or M4 work occurred. Existing PDF visual-verification limitations are preserved. External GPU/data-transfer permission and actual full-training/CPU model acceptance remain later gates.

## Completion evidence

The independent [validation record](../reports/manifests/8cedeef950f6321e6af476df49746cb979ffa9eafbed20105d3f8a810be8d704/validation.json) binds manifest/code/tensor hashes and confirms full accounting, ID/group/both-key separation, zero external exact intersection, independently repeated split assignments, training-only vocabulary equality, label alignment and actual mask_zero behavior. Dependency check, compilation, source-integrity and documentation checks pass: 30 Markdown files, 216 valid relative links, 147 academic IDs and 25 decisions remain intact. Fresh rerun passed, and the final enriched manifest and notebook were reverified. The feature branch was committed/pushed, its remote head verified, and PR #3 opened against synchronized main. The PR event did not automatically schedule Actions despite an active workflow and enabled Actions. An explicit workflow_dispatch trigger now runs the existing CPU job on the exact feature head, without altering PR review state. Manual CI passed with 103 tests and 7 excluded local compatibility cases; it is not shown as a PR check. Final remote SHA and exact-head CI outcome are supplied in the delivery response and durable Actions run record. M4 requires explicit authorization after M3 review; this report does not authorize training or merging the M3 PR.
