# Repository structure and file ownership

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Planned layout; no implementation created

```text
covid19-sentiment-analysis/
  AGENTS.md                  README.md
  NLP Assignment.pdf         Corona_NLP_train.csv  Corona_NLP_test.csv
  app.py                     requirements.txt     requirements-dev.txt
  .gitignore                 Dockerfile           .dockerignore
  configs/                   data/raw/            data/processed/
  src/                       src/models/          src/training/
  scripts/                   notebooks/           tests/fixtures/
  saved_models/              resources/nltk_data/
  reports/figures/           reports/metrics/     reports/screenshots/
  reports/manifests/         reports/runs/        docs/
  .github/workflows/         .runtime/
```

Additional directories are proportionate: configs holds versioned declarative settings; resources holds explicitly provisioned offline NLTK assets; reports/manifests holds IDs/hashes; reports/runs holds file-based experiments; tests/fixtures holds synthetic examples; .runtime is ignored ephemeral worker state. No database or training infrastructure is added. Framework environments and their caches live outside tracked source and are ignored if later created locally. Docker is optional.

Every concrete planned file or generated file pattern is owned below. Slash-separated files in a row share owner/policy; angle-bracket/glob names are deliberate runtime templates, not files created now. For generated libraries' checkpoint and tokenizer payloads, the actual inventory must be enumerated by the artifact manifest rather than guessing every version-dependent filename.

| Planned file / family | Owner milestone | Category | Git / distribution | Purpose |
|---|---|---|---|---|
| `AGENTS.md` | M0-B | Rules | Tracked | Milestone, source-integrity and approval rules; authoring this file is authorized now. |
| `README.md` | M1 scaffold; M9 final | Academic guide | Tracked | Setup/run/verified artifact acquisition, source permissions, notebook modes and final results navigation. |
| `app.py` | M8 | Source + submission | Tracked | Streamlit controls using shared inference; no training code. |
| `requirements.txt` | M1; verify M9 | Runtime + submission | Tracked | All ten academic minimum packages plus verified runtime additions; usable CPU-serving install instructions. |
| `requirements-dev.txt` | M1 | Development manifest | Tracked | Include base manifest plus notebook/test/lint/build dependencies; exact pins only after M1 checks. |
| `.gitignore` | M1 | Rules | Tracked | Exclude raw/processed/private data, weights, caches, venvs, credentials and ephemeral outputs. |
| Dockerfile | M8 optional | Deployment source | Tracked if elected | CPU image, verified dependency inputs/resources; no baked secrets or unapproved model download. |
| `.dockerignore` | M8 optional | Build rules | Tracked if elected | Exclude raw CSVs, local paths, secrets, venvs, unnecessary reports and model bundles by default. |
| `NLP Assignment.pdf` | Existing immutable input | Authoritative source | Local immutable; public tracking only after rights review | Retain root source unchanged; no relocation by M0-B. |
| `Corona_NLP_train.csv / Corona_NLP_test.csv` | Existing immutable inputs | Raw source | Ignored from public Git by default | Preserve originals at root; M2 may create verified copies under data/raw, never move or overwrite. |
| `data/raw/Corona_NLP_train.csv / data/raw/Corona_NLP_test.csv` | M2 | Verified raw copies | Ignored; permission-controlled transfer | Copy only after later authorization; prove byte-identical hashes to roots and make loader use one explicit configured source location. |
| `data/processed/<dataset_id>/eligible.jsonl` | M3 | Generated sensitive data | Ignored; private reproducibility archive | Raw/clean text fields and stable IDs for shared eligibility; never public by default. |
| `data/processed/<dataset_id>/external_view.jsonl` | M3/M7 | Generated view | Ignored; private archive | Complete external IDs/raw inputs; labels accessible only to final evaluator; no row removal. |
| `data/processed/<dataset_id>/recurrent_sequences.npz` | M3 | Generated tensor data | Ignored; private archive | ID-aligned training/validation/internal tensors; created from frozen training-only tokenizer. |
| `configs/base.json` | M1 | Versioned settings | Tracked | Seed, paths, policies, schema versions, input bounds; relative paths only. |
| `configs/rnn.json / configs/bilstm.json / configs/distilbert.json` | M4/M5/M6 | Versioned settings | Tracked | Starting architecture and actual training defaults; validation-only revisions. |
| `src/__init__.py / src/models/__init__.py / src/training/__init__.py` | M1 | Source | Tracked | Lightweight import boundaries; no eager framework imports, I/O or downloads. |
| `src/config.py / src/reproducibility.py / src/contracts.py` | M1 | Source | Tracked | Typed config/seeds/canonical hashing/error and record contracts; no test-side effects. |
| `src/data.py / src/labels.py / src/contamination.py / src/eda.py` | M2 | Source | Tracked | Source loading, label collapse, group/contamination evidence and plots. |
| `src/preprocessing.py / src/splitting.py / src/tokenization.py` | M3 | Source | Tracked | Fixed-resource recurrent cleaning; deterministic group split; train-only tokenizer and HF input preparation. |
| `src/models/rnn.py` | M4 | Source | Tracked | Simple RNN factory only; no import-time training. |
| `src/models/bilstm.py` | M5 | Source | Tracked | BiLSTM factory; independent parameters but shared tokenizer contract. |
| `src/models/distilbert.py` | M6 | Source | Tracked | Approved pretrained revision and three-label model construction in authorized training only. |
| `src/training/recurrent.py / src/training/callbacks.py` | M4-M5 | Source | Tracked | Full partition fitting, minimum-five-epoch stop guard, macro-F1 checkpoint and recovery. |
| `src/training/transformer.py` | M6 | Source | Tracked | Trainer/equivalent loop, supported memory fallbacks, validation-only best model. |
| `src/evaluation.py / src/experiment.py / src/artifacts.py` | M4-M7 | Source | Tracked | Metrics, file-based run records, manifests, atomic exports and trusted reload. |
| `src/inference.py / src/worker.py` | M8 | Source | Tracked | Lightweight global manager and one CPU worker; validated JSON protocol, eviction and shared pipelines. |
| `scripts/audit_data.py / scripts/prepare_data.py` | M2/M3 | Source entry points | Tracked | Thin audit/eligibility/split runners importing src; read-only mode defaults. |
| `scripts/provision_nltk.py` | M1/M3 | Explicit setup entry point | Tracked | Provision only approved resource list to resources/nltk_data, verify digests; never called during inference. |
| `scripts/train_external.py / scripts/verify_transfer.py` | M4-M6 | Source entry points | Tracked | Approved transfer/preflight/full/smoke/resume driver; no cloud orchestration infrastructure. |
| `scripts/evaluate_models.py / scripts/validate_artifacts.py` | M7 | Source entry points | Tracked | Frozen test evaluation and verified local CPU artifact tests. |
| `scripts/package_submission.py` | M9 | Source entry point | Tracked | Validate nine deliverables and safe archive; no automatic upload/release publication. |
| `notebooks/covid19_sentiment_analysis.ipynb` | M2-M9 | Primary academic deliverable | Tracked after output/privacy/size review; submission archive | One orchestrating notebook, fully executed final artifact mode or complete evidenced train mode. |
| `tests/conftest.py` | M1 | Test source | Tracked | Deterministic small synthetic fixtures and strict pytest markers; no source CSV dependency in basic CI. |
| `tests/test_config.py / tests/test_contracts.py / tests/test_integrity.py` | M1-M2 | Unit/integration source | Tracked | Config validation, canonical IDs/digests, source integrity without secrets. |
| `tests/test_data.py / tests/test_labels.py / tests/test_contamination.py` | M2 | Unit/integration source | Tracked | Schema/codec/missing/label/group-policy and adversarial overlap cases. |
| `tests/test_preprocessing.py / tests/test_splitting.py / tests/test_tokenization.py` | M3 | Unit/integration source | Tracked | All NLP operations, negations/resources, disjoint/reproducible group splits and train-only vocabulary. |
| `tests/test_models.py / tests/test_training.py` | M4-M6 | Model/smoke source | Tracked | Three-class shape, tiny synthetic smoke, finite loss, min epochs and recovery; gated by frameworks. |
| `tests/test_evaluation.py / tests/test_artifacts.py` | M4-M7 | Unit/artifact acceptance source | Tracked | Known-answer metrics, probability checks, trust/integrity/reload equivalence and CPU bundle readiness. |
| `tests/test_inference.py / tests/test_app.py / tests/test_packaging.py` | M8-M9 | Unit/E2E source | Tracked | Bounds, switching/timeouts/UI actual model predictions and reproducible bundle; explicit artifact marks. |
| `tests/test_docker.py` | M8 optional | Integration source | Tracked if elected | CPU image startup/offline actual artifacts; daemon-dependent explicit prerequisite. |
| `tests/fixtures/synthetic_cases.json` | M2-M3 | Test fixture | Tracked | Hand-authored non-tweet schema/labels/cleaning/overlap examples; cannot become final model evidence. |
| `.github/workflows/ci.yml` | M1 basic; M8 integration | CI source | Tracked | CPU unit/static checks, dependency cache, explicit optional artifact tests; no full training/model downloads. |
| `resources/nltk_data/<approved resource files>` | M1/M3 | Provisioned runtime assets | Ignored; controlled runtime/package archive | stopwords, wordnet and verified English tagger as needed; hashes/licences in resource manifest. |
| `reports/manifests/<dataset_id>/dataset_manifest.json` | M2-M3 | Reproducibility manifest | Tracked sanitized; submission/archive | Source digests/schema/normalizer/resources/eligibility counts and dataset version. |
| `reports/manifests/<dataset_id>/exclusions.jsonl` | M2-M3 | Exclusion manifest | Tracked only after privacy review; private archive otherwise | IDs/hashes/reasons/class counts, never raw tweet text; disjoint primary reasons. |
| `reports/manifests/<dataset_id>/split_manifest.json` | M3 | Reproducibility manifest | Tracked IDs only; submission/archive | One frozen assignment consumed by all models; source/eligibility/policy digests. |
| `reports/manifests/<dataset_id>/resource_manifest.json` | M1/M3 | Reproducibility manifest | Tracked metadata; runtime archive | Exact package/resource IDs/hashes and approved setup; no user-machine absolute paths. |
| `reports/manifests/<dataset_id>/freeze_manifest.json` | M7 | Reproducibility manifest | Tracked; submission/archive | All final artifact/config/run identities fixed before test metrics. |
| `reports/runs/<run_id>/run.json / history.json / validation_metrics.json` | M4-M6 | Run evidence | Tracked sanitized small records; archive full logs | Config/deps/hardware/source/split/epoch logs, evidence_mode and validation checkpoint provenance. |
| `reports/runs/<run_id>/environment.json / dependencies.txt / training.log` | M4-M6 | Run provenance | Ignored full logs unless sanitized; archive | Actual environment inventory and complete training logs, no credentials/private paths/raw text. |
| `reports/runs/<run_id>/checkpoints/<checkpoint files>` | M4-M6 | Resumable model state | Ignored; private persistent external storage/archive | Model/optimizer/scheduler/RNG/trainer state; incomplete checkpoints never accepted for resume. |
| `reports/figures/<run_or_dataset_id>/*.png` | M2-M7 | Generated academic evidence | Tracked reviewed figures; submission/archive | EDA, learning curves and fixed-order confusion matrix visualizations; metadata binds run. |
| `reports/metrics/<run_id>/{internal_test,external_test,validation}.json` | M4-M7 | Generated evaluation evidence | Tracked sanitized; submission/archive | Partition-specific metrics/support/matrix/prediction status; final tests only after freeze. |
| `reports/metrics/comparison.csv` | M7 | Academic deliverable | Tracked; submission/archive | Three-model results with separate partition rows, provenance, timings and artifact sizes. |
| `reports/screenshots/streamlit_working.png` | M8 | Academic deliverable | Tracked sanitized; submission/archive | Actual app prediction using approved synthetic public demo text; no private desktop/tweet content. |
| `saved_models/label_encoder.pkl / keras_tokenizer.pkl / sequence_config.json` | M3 | Deployment artifacts | Ignored; verified model archive | Trusted project encoder/tokenizer + exact recurrent padding/vocabulary specification. |
| `saved_models/rnn_model.keras / lstm_model.keras` | M4/M5 | Trained model artifacts | Ignored; release/model archive | Validation-selected RNN/BiLSTM exports; lstm_model.keras contains BiLSTM. |
| `saved_models/bert_sentiment_model/<save_pretrained files>` | M6 | Trained artifacts | Ignored; release/model archive | config, safe weights and complete tokenizer outputs validated offline; enumerate actual files in manifest. |
| `saved_models/model_metadata.json / artifact_manifest.json` | M7 aggregate | Deployment manifests | Tracked sanitized copy; included with archive | Run/model/data/config/resource/dependency provenance and every payload file digest. |
| `.runtime/<worker temporary outputs>` | M8 | Ephemeral runtime outputs | Ignored; never submission | Temporary status/diagnostics only if needed; prefer in-memory pipe; bounded cleanup and no user-text persistence. |
| `docs/<milestone>_acceptance_report.md (M0-C and M1-M9)` | Owning future milestone | Acceptance evidence | Tracked sanitized | Record real scope, commands/tests, source/trace integrity, status and limitations; not created in M0-B |
| `docs/*.md (the eight existing and 17 M0-B documents)` | M0-A/M0-B; maintained by owner milestone | Planning/academic trace | Tracked | Requirements/evidence/design/acceptance; only actual documentation exists at this milestone. |

## Current originals and future organization

Keep root PDF and CSV files immutable and in place. M2 may copy CSV bytes to data/raw only after source integrity checks and authorization; verify hashes before/after copy, refuse overwrite of differing existing files, and retain roots as originals. Configuration selects one explicit source pair, so duplicate locations cannot be accidentally concatenated. Record original digests independent of paths. The PDF stays authoritative at root; do not manufacture a replacement. No copying, moving or directory implementation happens in M0-B.

Git-tracked source, schemas/settings/tests/docs/sanitized manifests and permitted small reports are separate from ignored raw/processed text, weights, caches and private logs. A public Git repository is not an assumed right to redistribute data or assignment files. Release/archive bundles carry large artifacts with checksums; private data transfer remains separately permission-checked. Final submission links a verified archive when weights are separate, with clear placement under saved_models and CPU offline validation instructions.

The complete currently authorized documentation inventory is the eight baseline docs plus the 17 M0-B documents, maintained under docs. Their owners and purpose are linked from [roadmap](implementation_roadmap.md); M0-B creates only those 17 and root AGENTS.md, plus narrow baseline/trace updates.

## Consistency rules

Public interfaces in [architecture](system_architecture.md) map to modules above. File-based schemas are defined in [data pipeline](data_pipeline_design.md), [evaluation](evaluation_protocol.md) and [artifact contract](model_artifact_contract.md). Do not add hidden duplicate implementations in the notebook or scripts. Runtime-generated files must be versioned in manifests, not silently assumed from a directory name.
