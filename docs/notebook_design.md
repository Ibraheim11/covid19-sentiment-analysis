# Academic notebook design

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Primary deliverable and execution modes

One notebooks/covid19_sentiment_analysis.ipynb is the clean, structured, well-commented academic deliverable. It imports tested source modules; do not paste alternate preprocessing/training/inference implementations into cells. Command-line training scripts remain independently reproducible with source/config/data/split identities.

Initial cells declare mode and provenance. mode=train executes authorized full train/validation work in verified external environments via shared runners, recording actual run IDs. mode=artifact_evaluation loads trusted complete run records/artifacts and displays/recomputes only permitted outputs; every loaded history/result is labelled “Loaded from run <run_id>, source <version>, split <digest>”, never “trained in this execution”. External final metric records come from the frozen M7 runs. A smoke mode may be shown only as explicitly non-final evidence and cannot satisfy the final notebook.

Expected final mode: fully executed artifact_evaluation on the verified Python 3.11-compatible local CPU stack (or a documented compatible resource-sufficient CPU runtime), using all accepted model bundles, offline NLTK assets, manifests and authentic histories/metrics. Heavy models are processed sequentially in isolated workers/runner contexts. A clean train-mode notebook on approved external GPUs is optional additional evidence; inability to train all models inside one low-memory local kernel is not disguised.

Centralize initial library imports and reproducibility/config declarations at the top. Import lightweight modules/plotting/data libraries there; declare selected-family framework dependencies and execute their actual heavy imports inside the shared isolated runner/worker, so “centralized imports” does not force TensorFlow+torch simultaneously resident. Record interpreter/kernel/dependency manifest before results. No inference/resource download cell runs automatically.

## Section plan

| Section | Part / IDs | Content and executed evidence |
|---|---|---|
| 0 Introduction | Overview | Author, COVID-19 Twitter sentiment goal, approved models, source authority and known limitations; no anticipated winner |
| 1 Imports/config | DEC-002/009/017 | Centralized imports, mode, seed 42, source/archive version, paths/digests, runtime/resource preflight |
| 2 Load and inspect | A-01-001..006 | pandas ISO-8859-1 load; .head(), shape, .info(), original class counts; source integrity checked |
| 3 Select/clean/labels | A-01-007..013 | Rename Text/Label, retain two model columns with separate provenance, missing/duplicate/Irrelevant policy, exact mapping with project authority |
| 4 Audit and EDA | A-01-014..019 | Original/eligible distributions, char/word plots and imbalance answers; raw counts distinguished from simulated/processed counts |
| 5 Preprocessing | A-02-001..017 | Exact operation order, synthetic before/after examples, negation/resources/emoji limitations; raw transformer path explained |
| 6 Encode/split/tokenize | A-03-001..006 | LabelEncoder mapping0/1/2, group-isolated manifest, actual train/validation/test shapes/ratios; training-only vocab and recurrent length |
| 7 Vectorization note | A-04-001..005 | Explicit no TF-IDF for these models; padded integer sequences versus transformer outputs; traditional branch not elected |
| 8 Simple RNN | A-05-001..011 | Architecture/summary, actual full-run or loaded-run identity, history/validation checkpoint, final frozen metrics references and conditional theory |
| 9 BiLSTM | A-06-001..022 | Architecture, mandatory loss/optimizer/batch/completed epochs, gated stopping, actual train/validation loss and accuracy curves, theory |
| 10 DistilBERT | A-07-001..023 | Auto classes, max_length=128, revision/three labels, full-run configuration and effective batch, raw inputs, checkpoint/history and theory |
| 11 Final evaluation | A-06-013..017; A-07-015..019 | Freeze identity, fixed class-order metrics/per-class support, separate internal/external3x3 matrices and all-model comparison; hardware-labelled timing/size |
| 12 Persistence | A-08-001..006 | Verified .keras/tokenizer/encoder/sequence and HF payloads, metadata/hashes and genuine offline CPU round-trip evidence |
| 13 Streamlit | A-09-001..011 | Correct per-family path, three-model UI, confidence/probability behavior, actual screenshot and CPU/offline resource constraints |
| 14 Dependencies | A-10-001..011 | requirements.txt content and actual verified environment snapshot; minimum ten packages; no fictional pins |
| 15 Conclusion | A-10-012..015 | Best model under declared validation selection; final tests described separately; evidence-based reasoned explanation and limitations |
| 16 Submission checklist | A-SUB-001..012 | Nine deliverables and notebook quality, archive locations/digests, README/run prerequisites |

IDs shown as ranges are references to existing stable IDs, not new requirements. Complete per-ID milestone mapping is in the [traceability matrix](requirements_traceability_matrix.md).

Training .head() output must satisfy the assignment while avoiding unnecessary raw-tweet publication. Keep any required source preview in the permission-appropriate academic submission; a public sanitized notebook must explicitly label redaction and not be misrepresented as the unmodified final academic artifact. Do not display external test text/labels for development selection.

## All theoretical entries assigned

| ID | Source question / obligation | Notebook location and acceptance |
|---|---|---|
| A-01-017 | Answer: Is the dataset balanced? | Section 4; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-01-018 | Answer: Which sentiment class appears most? | Section 4; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-01-019 | Answer: Why can class imbalance affect model performance? | Section 4; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-05-009 | If RNN is elected, answer: Why may Simple RNN perform poorly? | Section 8; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-05-010 | If RNN is elected, answer: What does vanishing gradient mean? | Section 8; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-05-011 | If RNN is elected, answer: Why is LSTM usually better for sentiment classification? | Section 8; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-06-020 | Answer: Why does LSTM perform better than Simple RNN? | Section 9; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-06-021 | Answer: How does LSTM capture word order? | Section 9; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-06-022 | Answer: What are LSTM limitations compared with transformer models? | Section 9; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-07-020 | Answer: Why does BERT/DistilBERT use its own tokenizer? | Section 10; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-07-021 | Answer: Why should TF-IDF not be used with BERT? | Section 10; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-07-022 | Answer: Why can transformers outperform LSTM? | Section 10; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-07-023 | Answer: How do LSTM and BERT differ in understanding context? | Section 10; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-10-012 | Explain which model performed best. | Section 15; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-10-013 | Explain why that model performed best. | Section 15; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-10-014 | Explain why Simple RNN may perform worse than LSTM. | Section 15; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |
| A-10-015 | Explain why BERT/DistilBERT can understand context better than LSTM. | Section 15; reasoned prose tied to observed evidence where empirical; no unsupported architecture-win claim |

Part5 questions apply because RNN is elected; final conclusion's RNN explanation remains mandatory independently. Transformer questions cover own tokenizer/no TF-IDF/possible advantage/context differences; LSTM questions cover memory/order/limitations; EDA questions use actual development counts. Explain vanishing gradients as theory, not as a measured diagnosis without evidence.

## Execution and final quality gates (M9)

Prerequisites: accepted M1 environments/resources, M3 common manifests, M4-M6 full-run accepted bundles/histories, M7 freeze/evaluation records, M8 genuine app screenshot, permitted source/weights access and enough RAM. Missing artifacts/provenance stops execution; no hidden fallback to synthetic scores. Clear execution state, restart kernel/run all in declared mode, validate cell outputs/order and no stale tracebacks, verify figures/metrics/run identities against manifests, then archive executed notebook/environment evidence.

Notebook may load immutable precomputed final metrics with explicit provenance rather than retune/re-evaluate tests repeatedly. Any actual repeat is labelled and retains the freeze identity; never change configs based on its outcomes. Notebook training cells in artifact mode display their original completed-run evidence without claiming they ran locally now. Final packaging checks these distinctions, all theoretical answers and all nine submission categories.
