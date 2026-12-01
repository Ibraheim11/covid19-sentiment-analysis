# System architecture

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Design boundaries

A single modular Python project has two execution contexts: local development/CPU serving and an approved external GPU session for training. No database, hosted API, microservice, broker or orchestration platform is needed. The notebook and command-line runners call the same modules; the app calls the same preprocessing/inference contracts. The optional RNN is now elected by accepted DEC-003; it remains academically Optional.

Dependency direction: configuration/contracts -> data/preprocessing -> split/tokenization -> models/training -> evaluation/artifacts -> inference -> UI. Data modules never import training or Streamlit. Heavy framework imports belong to the selected runner or worker, not package initialization. Test fixtures cannot be promoted to genuine trained artifacts. Public interfaces below are specifications, not code files.

```mermaid
flowchart TD
  R["Immutable source CSVs + expected hashes"] --> V["C02-C03 schema, IDs and labels"]
  E["External input texts only"] --> K["C04 label-free contamination keys"]
  V --> W["C04 whitespace eligibility"]
  K --> W
  W --> D["C05 development EDA"]
  W --> P["C06 fixed recurrent cleaning"]
  K --> P
  P --> G["C04 cleaned collisions / exclusions"]
  G --> S["C08 shared frozen split manifest"]
  S --> T["C09 train-only Keras tokenizer + LabelEncoder"]
  S --> H["C07 raw-text HF tokenization"]
  T --> RR["C10-C11 RNN / BiLSTM external training"]
  H --> BB["C12 DistilBERT external training"]
  RR --> VAL["C13 validation-only checkpoint selection"]
  BB --> VAL
  VAL --> A["C14 verified artifacts + run provenance"]
  A --> F["Freeze all model/config identities"]
  F --> TEST["C13 separate internal + external final evaluation"]
  A --> I["C15 offline CPU inference"]
  I --> UI["C16 Streamlit"]
  TEST --> N["C18 notebook + C20 submission"]
  UI --> N
  CFG["C01 config/seeds + C17 tests + C19 transfer workflow"] -.-> S
  CFG -.-> A
```

External labels are available only to final evaluation (and historical M0-A descriptive audits); they are never passed to eligibility or model-selection interfaces. The external file remains complete. Fixed cleaning may inspect held-out input texts for approved contamination checks; learned vocabulary/statistics fit training only. See [data contracts](data_pipeline_design.md).

```mermaid
flowchart LR
  U["Streamlit session"] --> M["One process-global manager + lock"]
  M --> C["Stop/reap old child before replacement"]
  C --> W["One selected CPU child worker"]
  B["Verified local artifacts + NLTK resources"] --> W
  W --> J["JSON result via local pipe"]
  J --> U
```

The child is a local resource-lifetime boundary, not a network service. Terminating/reaping it releases framework allocations more reliably than dropping Python references. At most one prediction runs at a time and one model child exists across Streamlit sessions. Only the lightweight manager is cached; models never accumulate by dropdown value. M8 must measure whether even one chosen model fits; unavailable RAM causes a clear error rather than an invented result. Details: [inference design](inference_streamlit_design.md).

## Component contracts

### C01 - Configuration/reproducibility

- Owner / milestone: `src/config.py; src/reproducibility.py`; M1.
- Responsibility: Validate typed settings; resolve repository-relative paths; seed Python/NumPy/frameworks; record source/environment identity.
- Inputs -> outputs: Settings + source tree -> immutable RunConfig, config digest, seeded runtime.
- Dependencies: stdlib; optional framework imported only for its runner.
- Public interface: `load_config(path); initialize_run(config)`.
- Failure handling: Reject missing/unknown settings, invalid paths or unsupported schema; never silently invent defaults for an archived run.
- Acceptance: Same settings yield same canonical config digest; seed=42 logged; no import-time training/network.

### C02 - Loading/validation

- Owner / milestone: `src/data.py`; M2.
- Responsibility: Read strict ISO-8859-1; enforce source digest/schema; preserve original row ordinal and text.
- Inputs -> outputs: Immutable source bytes -> RawRecords + integrity report.
- Dependencies: pandas; hashlib; C01.
- Public interface: `load_sources(paths, expected_hashes); validate_source_schema(frame)`.
- Failure handling: Stop on checksum, malformed row, duplicate column or required-field schema mismatch.
- Acceptance: Six expected columns checked; only Text/Label missingness drives model-row exclusion; no raw write.

### C03 - Label simplification

- Owner / milestone: `src/labels.py`; M2-M3.
- Responsibility: Map five labels, remove Irrelevant if present, reject unknowns; own canonical LabelEncoder.
- Inputs -> outputs: Original labels -> simple labels, IDs, removal reasons.
- Dependencies: C02; scikit-learn.
- Public interface: `simplify_labels(records); build_label_encoder()`.
- Failure handling: Unknown label is an actionable error, never silently Neutral.
- Acceptance: Negative=0, Neutral=1, Positive=2; class/order round trip exact.

### C04 - Duplicate/contamination

- Owner / milestone: `src/contamination.py`; M2-M3.
- Responsibility: Fingerprint whitespace/cleaned text; group equivalences; apply disjoint exclusion precedence.
- Inputs -> outputs: Records + label-free external key sets -> eligible IDs + exclusion manifest.
- Dependencies: C02/C03; C06 in M3.
- Public interface: `assess_groups(records); determine_eligibility(records, external_keys)`.
- Failure handling: Fail closed on conflicting/inconsistent manifests; quarantine full conflicting groups.
- Acceptance: Reproduce M0-A simulation; no retained equivalent component touches external keys; row accounting exact.

### C05 - EDA

- Owner / milestone: `src/eda.py`; M2; refresh M3.
- Responsibility: Plot original and eligible class/length distributions; explain imbalance without model selection on external labels.
- Inputs -> outputs: Development audit + eligible view -> figures and narrative statistics.
- Dependencies: C02-C04; matplotlib; seaborn.
- Public interface: `build_eda_report(records, audit)`.
- Failure handling: Stop/flag empty or missing-class inputs; do not infer balancedness without counts.
- Acceptance: Class and tweet-length plots, labelled denominators and required Part 1 answers.

### C06 - Recurrent preprocessing

- Owner / milestone: `src/preprocessing.py`; M3.
- Responsibility: One stateless fixed-resource cleaning pipeline for eligibility/training/serving.
- Inputs -> outputs: Raw text + preprocessing spec/resource digests -> tokens + cleaned text or typed rejection.
- Dependencies: NLTK; emoji; contractions; stdlib.
- Public interface: `preprocess_recurrent(text, spec) -> CleanResult`.
- Failure handling: Reject non-string; classify cleaned-empty; missing resource is explicit offline setup error.
- Acceptance: Every academic operation and negation survives planned tests; same text/spec produces same result in training/inference.

### C07 - Transformer inputs

- Owner / milestone: `src/tokenization.py`; M3 design/M6 run.
- Responsibility: Preserve raw text; HF tokenization with mandatory length 128; attention-mask aware dynamic padding.
- Inputs -> outputs: Raw eligible text + saved local HF tokenizer -> input_ids/attention_mask.
- Dependencies: Transformers; PyTorch only in transformer worker/runner.
- Public interface: `prepare_transformer_batch(texts, tokenizer, max_length=128)`.
- Failure handling: Missing tokenizer offline -> error; never apply recurrent cleaning or Keras vocabulary.
- Acceptance: No fitted tokenizer on held-out data; length<=128 incl special tokens; independent input path.

### C08 - Shared deterministic split

- Owner / milestone: `src/splitting.py`; M3.
- Responsibility: Freeze one group-isolated stratified manifest consumed by every model.
- Inputs -> outputs: Eligible IDs/labels/groups + seed 42 -> train/validation/internal_test IDs + diagnostics.
- Dependencies: C03/C04/C06; scikit-learn.
- Public interface: `build_split_manifest(eligible, spec); validate_splits(manifest)`.
- Failure handling: Reject group/sample overlap, missing class, bad coverage or contamination; report achieved ratios.
- Acceptance: Same version/settings -> same ID assignment/hash; complete external preserved; no real split in M0-B.

### C09 - Tokenizer/encoder management

- Owner / milestone: `src/tokenization.py; src/labels.py`; M3.
- Responsibility: Fit Keras tokenizer and choose vocabulary/sequence length on training only; serialize canonical mapping.
- Inputs -> outputs: Train cleaned strings + split manifest -> tokenizer/encoder/sequence spec.
- Dependencies: C06/C08; TensorFlow/Keras; scikit-learn.
- Public interface: `fit_recurrent_tokenizer(train_ids); encode_labels(); load_tokenizers()`.
- Failure handling: Reject wrong fit IDs, zero vocab, mismatch or unavailable mandatory Keras Tokenizer API.
- Acceptance: OOV/pad IDs distinct; shared recurrent settings; manifest fit-ID hash equals training-ID hash.

### C10 - Simple RNN

- Owner / milestone: `src/models/rnn.py; src/training/recurrent.py`; M4.
- Responsibility: Construct and train elected baseline; validate checkpoint via macro F1.
- Inputs -> outputs: Training/validation inputs + model spec -> run, history, best checkpoint.
- Dependencies: C08/C09; TensorFlow/Keras; C13/C14.
- Public interface: `build_rnn(spec); train_recurrent(model_id="rnn", manifests)`.
- Failure handling: NaN/OOM/interruption -> failed or resumable run, no fabricated results.
- Acceptance: 128-d embedding,64-unit RNN,64 Dense,dropout,3-softmax; actual full epochs5-10 for final run.

### C11 - BiLSTM

- Owner / milestone: `src/models/bilstm.py; src/training/recurrent.py`; M5.
- Responsibility: Construct required recurrent choice; shared runner and fair partitions.
- Inputs -> outputs: Same IDs/tokenizer contract + spec -> run/history/checkpoint.
- Dependencies: C08/C09/C13/C14; TensorFlow/Keras.
- Public interface: `build_bilstm(spec); train_recurrent(model_id="bilstm", manifests)`.
- Failure handling: Same run failure semantics; batch 64->32 documented and restarted/resumed only with compatible run metadata.
- Acceptance: Embedding 128,BiLSTM 64 each direction,dropout,Dense 64,dropout,3-softmax; PDF training settings retained.

### C12 - DistilBERT

- Owner / milestone: `src/models/distilbert.py; src/training/transformer.py`; M6.
- Responsibility: Use AutoTokenizer/AutoModelForSequenceClassification; three labels; GPU route after preflight.
- Inputs -> outputs: Raw train/validation IDs + pretrained revision/spec -> run/history/checkpoint.
- Dependencies: C07/C08/C13/C14; torch; Transformers; accelerate candidate.
- Public interface: `build_transformer(spec); train_transformer(manifests, spec)`.
- Failure handling: No GPU/download permission -> stop; OOM fallback logged; never drop samples or use tests to tune.
- Acceptance: max_length 128; full eligible training partition; validation macro F1 checkpoint; exported CPU-reloadable model.

### C13 - Evaluation/comparison

- Owner / milestone: `src/evaluation.py`; M4-M7.
- Responsibility: Common fixed-order metrics; validation selection; frozen internal/external reporting and measurements.
- Inputs -> outputs: Predictions + permitted partition labels + freeze manifest -> metric JSON/CSV/plots.
- Dependencies: scikit-learn; numpy; pandas; plotting.
- Public interface: `compute_metrics(y,p); evaluate_frozen(bundle, partition); compare_runs(run_ids)`.
- Failure handling: Reject wrong partition, missing freeze, invalid probabilities or incompatible run IDs.
- Acceptance: All required metrics/support/3x3 matrix; test isolation; hardware-labelled timings; no test retune.

### C14 - Persistence

- Owner / milestone: `src/artifacts.py; src/experiment.py`; M3-M7.
- Responsibility: Atomic artifact/run persistence; hashes; provenance; trust checks; export archives.
- Inputs -> outputs: Verified run + best checkpoint -> saved bundle/manifests/checkpoints.
- Dependencies: hashlib/json; selected serialization framework.
- Public interface: `save_bundle(run); verify_bundle(path); write_run_record(record)`.
- Failure handling: Partial saves stay incomplete; hash mismatch rejects loading before deserialization.
- Acceptance: All chosen files present/hash-matched; CPU save/load equivalence and label/resource versions verified.

### C15 - Runtime inference

- Owner / milestone: `src/inference.py; src/worker.py`; M8.
- Responsibility: Validate inputs; supervise exactly one CPU worker; shared preparation and probability checks.
- Inputs -> outputs: model ID + text + trusted artifact root -> PredictionResult or safe error.
- Dependencies: C06/C07/C09/C14; one family framework lazily in child.
- Public interface: `predict(text, model_id); acquire_worker(model_id, bundle_digest)`.
- Failure handling: Timeout/OOM/corruption -> terminate/reap child and visible error; no fallback predictions.
- Acceptance: No startup model load, training or network; bounded worker/cache concurrency; finite 3-probabilities.

### C16 - Streamlit UI

- Owner / milestone: `app.py`; M8.
- Responsibility: Responsive text/dropdown/button/result/probability display with validation and domain note.
- Inputs -> outputs: User request + C15 -> result/confidence/probability chart.
- Dependencies: streamlit; C15 only, no direct heavy model imports.
- Public interface: `main(); render_prediction(result)`.
- Failure handling: Actionable sanitized errors, disabled predict during work; no secret/raw-text logs.
- Acceptance: All Part9 controls and three models; confidence described as estimate; actual-artifact E2E evidence.

### C17 - Automated tests

- Owner / milestone: `tests/`; M1-M9.
- Responsibility: Exercise contracts from synthetic unit fixtures to real-artifact offline acceptance.
- Inputs -> outputs: Specs/code/fixtures + optional trusted artifacts -> genuine test reports.
- Dependencies: pytest; selected optional groups.
- Public interface: `pytest markers: unit,integration,smoke,artifact,e2e,docker`.
- Failure handling: Missing prerequisites -> explicit skip/block, never false PASS.
- Acceptance: CPU CI no full training/downloads; final actual-model tests cannot be replaced by synthetic stubs.

### C18 - Notebook

- Owner / milestone: `notebooks/covid19_sentiment_analysis.ipynb`; M2-M9.
- Responsibility: Orchestrate imported modules and present Parts1-10/theory with authentic execution.
- Inputs -> outputs: Source/data/manifests + training mode OR verified runs -> fully executed academic notebook.
- Dependencies: C01-C14; Jupyter; optional selected frameworks.
- Public interface: `mode=train or artifact_evaluation; mode explicit at top`.
- Failure handling: Missing/inconsistent provenance -> stop; never portray loaded results as fresh training.
- Acceptance: 147-entry trace links; all theoretical answers and final artefacts; clean restart-and-run-all.

### C19 - External GPU workflow

- Owner / milestone: `scripts/train_external.py; scripts/verify_transfer.py`; M4-M6.
- Responsibility: Preflight upload permission/checksums/dependencies/GPU; smoke/full runs and resumable exports.
- Inputs -> outputs: Approved source/data/manifests -> complete run/artifact transfer.
- Dependencies: C01/C08-C14; approved Colab/Kaggle runtime.
- Public interface: `preflight_external(); run_external(spec); export_run(run_id)`.
- Failure handling: Lost session -> resume verified checkpoint; no checkpoint -> marked restart; no GPU assumptions.
- Acceptance: Full partitions, persisted logs/checkpoints, exact source/split identity; local CPU validation.

### C20 - Packaging/reproducibility

- Owner / milestone: `scripts/package_submission.py; README.md`; M9.
- Responsibility: Assemble final notebook/app/deps/evidence and separate verified artifact archive.
- Inputs -> outputs: Frozen accepted runs + reports + source version -> submission/release archive.
- Dependencies: C14/C17/C18; stdlib archive checks.
- Public interface: `validate_submission(); package_submission(manifest)`.
- Failure handling: Refuse missing/stale/fabricated evidence, unsafe archive paths or unverified artifacts.
- Acceptance: Nine submission categories; offline run instructions and checksums; no raw/secret accidental publication.


## Cross-cutting acceptance

No raw source writes, no test-driven retuning, no inference-time downloads, no local CUDA assumption and no claims of an architecture win before real runs. Every run and archive carries source/data/split/config/artifact identities. See [repository ownership](repository_structure.md), [roadmap](implementation_roadmap.md) and [acceptance gates](milestone_acceptance_criteria.md). Compatibility and legacy Keras Tokenizer availability remain an explicit M1 gate.
