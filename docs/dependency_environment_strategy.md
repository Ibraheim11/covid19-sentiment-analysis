# Dependency and environment strategy

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Explicit M1 compatibility gate

Use existing local Python 3.11.18 as the initial interpreter candidate; default Python 3.12.10 and launcher registration are not assumed equivalent. No framework is installed in the two previously inspected runtimes. Hardware RAM/GPU numbers are historical observations; no ready CUDA/WSL/framework path is inferred. Exact package pins are **pending M1 verification**, not guessed in M0-B.

M1 must recheck available RAM/disk, verify interpreter/architecture/pip, review approved wheel sources and dependency resolution, check required Keras Tokenizer API, and exercise imports, tiny architecture construction and save/load under authorized setup. It must record every failure. Installation, environments and GPU tests are not executed now. Version publication dates or successful dependency resolution alone do not establish runtime compatibility.

## Logical dependency groups

| Group | Candidate packages / assets | Planned use and constraints |
|---|---|---|
| Common runtime | numpy, pandas, scikit-learn; stdlib config/hash/csv/json | Canonical labels/data/metrics and CPU probability validation |
| Data/NLP | nltk, emoji, contractions; stopwords/wordnet/English tagger assets | Fixed explicit provisioning and manifest; no runtime resource download |
| Recurrent training | tensorflow with its compatible Keras API | Required Keras Tokenizer, pad_sequences, embedding/RNN/LSTM and .keras save/load; exact legacy API availability tested |
| Transformer training | torch, transformers; accelerate if Trainer requires it; safetensors | Approved GPU-compatible external build, num_labels=3/length 128, offline-loadable output |
| Streamlit inference | streamlit plus both verified CPU framework families and NLP/common dependencies | Same application environment may install both but lazily import only selected family in one child |
| Notebook execution | jupyter, ipykernel, nbformat, nbclient, nbconvert candidate tools | Clean restart-and-run-all, mode/provenance explicit; memory-conscious sequential framework processes |
| Visualization | matplotlib, seaborn; Streamlit-native probability chart | EDA, recurrent curves, matrices and comparison evidence |
| Tests | pytest; actual approved Streamlit testing API; optional coverage tool | Unit/integration/smoke/artifact/E2E markers; no tests replace genuine final models |
| Development | ruff candidate; pip/dependency inspection tools | Static checks, recorded exact environments; no unneeded ML infrastructure |
| Resource measurement | psutil candidate or validated platform fallback | CPU RSS/available RAM, process timeouts and later memory measurements; no unsupported VRAM claims |

requirements.txt must contain every academic minimum: **streamlit, tensorflow, transformers, torch, numpy, pandas, scikit-learn, nltk, emoji, contractions**. Add only verified runtime necessities such as safe weight loading/measurement. requirements-dev.txt includes the base environment plus notebook/test/development tools and training-only utilities when needed. Platform-specific torch wheel selection must be documented from approved official sources in M1; do not invent portable CUDA pins or silently install a GPU build on the CPU deployment path.

Proposed separation: local CPU-serving environment, external recurrent-training environment and external transformer-training environment. Environments may be separate kernels/processes to prevent eager dual-framework loading. Keep one understandable final requirements.txt and tested CPU install instructions; training-specific resolver output is archived under each run rather than pretending one unverified universal lock spans every GPU image.

## Compatibility verification matrix

| Boundary | M1 / later verification evidence |
|---|---|
| Python 3.11.18 + NumPy + scikit-learn/pandas | Resolver + real imports, synthetic data/label/metrics checks; record compiled-wheel ABI constraints |
| TensorFlow/Keras + legacy Tokenizer | Instantiate required API, train-only fit test on synthetic data, masking/post padding, .keras round trip; no silent replacement with TF-IDF/TextVectorization |
| External TensorFlow save -> local CPU load | Same approved artifact format, actual compatible versions, selected checkpoint output equivalence; local CPU inference works without GPU |
| torch + Transformers + Trainer | Actual compatible signatures/imports/device test; requested memory options supported; no arbitrary newest-version assumption |
| Transformer/tokenizer save -> local CPU | Auto classes load solely from local bundle, labels correct, tokenizer files complete, safe tensors; identical probe inputs/outputs within tolerance |
| NLTK resources | Exact resource IDs/locators/content hashes; both external/local preprocessing outputs identical |
| Full local app | Sequential RNN/BiLSTM/DistilBERT worker loading, offline prediction and measured peak RSS; no startup all-model load |
| Notebook | Kernel metadata, exact dependency snapshot and artifact-evaluation mode runs all cells offline after provisioned prerequisites |

Only after passing M1 should candidate versions become exact pins/lock records. M4-M6 rerun compatibility preflight in the actual external runtime and record differences, with local artifact acceptance before promotion. An unverified flag/API is a gate, not a claim it works. Retain selected supported versions even if official latest docs differ.

## Resource and operational limits

Installing both TensorFlow and PyTorch consumes significant disk/cache space and may incur memory pressure during resolution/install/import. Only about0.97 GiB was available previously; do not equate7.80 GiB total with usable current headroom. Recheck before later setup, process one environment/install/import at a time, stop cleanly on resource failure and do not change system/driver/WSL settings as a workaround. Separate training environments reduce joint imports but do not remove final CPU inference compatibility requirements.

Keep environment directories/cache files ignored. No credentials, private pip configuration or whole environment-variable dumps in evidence. Archive sanitized package versions, wheel provenance where obtainable, resource hashes and platform details; hashes are integrity checks, not evidence a third-party artifact is trusted. Ordinary inference must work with network disabled after explicitly authorized provisioning.

Official sources checked during planning: [required legacy Tokenizer API](https://www.tensorflow.org/api_docs/python/tf/keras/preprocessing/text/Tokenizer), [Keras serialization](https://keras.io/guides/serialization_and_saving/), [Transformers model persistence](https://huggingface.co/docs/transformers/en/main_classes/model), [NLTK resources](https://www.nltk.org/data.html). These describe interfaces; they do not establish exact installed-version compatibility.
