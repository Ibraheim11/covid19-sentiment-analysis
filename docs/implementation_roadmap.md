# Implementation roadmap

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Sequencing and authorization

```mermaid
flowchart LR
  B["M0-B accepted"] --> C["M0-C baseline checkpoint"]
  C --> M1["M1 compatibility/foundation"]
  M1 --> M2["M2 data/EDA"]
  M2 --> M3["M3 eligibility/split/tokenizers"]
  M3 --> M4["M4 RNN"]
  M4 --> M5["M5 BiLSTM"]
  M5 --> M6["M6 DistilBERT"]
  M6 --> M7["M7 freeze all, then tests"]
  M7 --> M8["M8 CPU Streamlit"]
  M8 --> M9["M9 notebook/submission"]
```

Each transition requires explicit authorization of that milestone; the diagram is not permission to execute. M1 is the dependency/runtime gate before installation-dependent implementation. M3 freezes common partitions before training. M4-M6 use validation only and all must complete before M7 opens final test labels. M7 direct CPU evaluation adapters provide measurements without depending on the later M8 worker/UI. M8 cannot “fix” metrics by retuning models; material preprocessing/model fixes invalidate provenance and require reviewed recovery. M9 consumes frozen evidence.

The per-ID [academic matrix](requirements_traceability_matrix.md) specifies exact implementation and verification owners for all 147 rows, including all 126 mandatory rows. Optional traditional TF-IDF work is not elected; RNN is elected while retaining its Optional academic classification. Implementation or verification can span milestones where serialization/UI/final packaging must be checked later. Every milestone gets an owner acceptance report; none of those future reports is created now.

## M0-C - Baseline Audit and Git Checkpoint

- Objective: Recheck the accepted documentation baseline and prepare/execute only explicitly authorized Git checkpoint actions.
- Scope: Source/doc integrity, accepted DEC/requirement trace, planned tracked/ignored inventory and concrete checkpoint review.
- Out of scope: No implementation, package setup, data processing, model work or unapproved remote/push/merge.
- Prerequisites: Explicit M0-C user authorization after M0-B review; accepted baseline and unchanged originals.
- Tasks: Read rules; validate hashes/UTF-8/links/trace; review data/secret exclusions; identify exact checkpoint contents; perform only Git actions explicitly authorized by that task.
- Planned files: docs/m0c_acceptance_report.md; documentation baseline; later .git metadata only if specifically authorized.
- Academic implementation IDs: No new academic implementation; validate the complete accepted 147-ID baseline.
- Academic verification IDs: All existing IDs/metadata/source evidence for baseline integrity; no model compliance claim.
- Engineering decisions: DEC-001, DEC-017, DEC-018, DEC-022, DEC-024.
- Earlier dependencies: M0-A Closure + M0-B accepted.
- Required tests: Read-only source/hash/link/trace/inventory checks; no model tests.
- Acceptance criteria: No integrity loss, stable IDs, concrete reviewed checkpoint, true Git state and authorization recorded.
- Required evidence: Actual command outputs, before/after inventory/hashes and checkpoint ID if authorized.
- Risks: Source/private data accidentally staged; assuming checkpoint implies public push.
- Rollback/recovery: Stop before mutation on mismatch; unstage only newly staged authorized items if needed without deleting source; preserve evidence; never force rewrite history.
- Status conditions: PASS only when required acceptance/tests/evidence above are complete and source integrity holds; WARN for explicitly bounded non-material limitations or pending optional prerequisites, with no false required-test PASS; FAIL for source change, leakage, missing mandatory API/output, fabricated evidence, unauthorized action or unresolved material prerequisite. No status authorizes the next milestone.

## M1 - Project Foundation and Environment Compatibility

- Objective: Establish modular source foundation and a verified local/external dependency plan.
- Scope: Approved setup, source contracts/config, Python 3.11 candidate compatibility, resource planning/provisioning as authorized, base tests/README/CI.
- Out of scope: No final data preprocessing/split, pretrained downloads/full training, final metrics or app deployment.
- Prerequisites: M0-C accepted and explicit M1 authorization; RAM/disk recheck; approved package sources.
- Tasks: Create base modules/configs/tests/manifests; verify required Keras Tokenizer and serialization; resolve compatible dependencies; separate training stacks if needed; test CPU imports/random tiny shapes; record exact pins and resource paths.
- Planned files: src/__init__.py, src/config.py, src/reproducibility.py, src/contracts.py; configs/base.json; requirements*.txt; README.md; .gitignore; tests base; .github/workflows/ci.yml; docs/m1_acceptance_report.md.
- Academic implementation IDs: A-10-001 through A-10-011
- Academic verification IDs: All existing IDs/metadata/source evidence for baseline integrity; no model compliance claim.
- Engineering decisions: DEC-002, DEC-006, DEC-017, DEC-018, DEC-020, DEC-021, DEC-023, DEC-024.
- Earlier dependencies: M0-C checkpoint/approved source baseline.
- Required tests: T01,T23; permitted synthetic compatibility/import/serialization probes; static/link/integrity checks.
- Acceptance criteria: Exact compatible versions recorded from actual checks; CPU path verified; no dual-framework startup requirement; unavailable mandatory API is a blocker.
- Required evidence: Interpreter/dependency snapshots, real resolver/import/probe outputs and resource manifest; no fake compatibility claims.
- Risks: Low free RAM, legacy Tokenizer API changes, NumPy/framework ABI mismatch, external runtime drift.
- Rollback/recovery: Preserve lock/resolver evidence and sources; discard only newly created disposable environment under authorization, return to prior verified config; never alter drivers/WSL as a silent fix.
- Status conditions: PASS only when required acceptance/tests/evidence above are complete and source integrity holds; WARN for explicitly bounded non-material limitations or pending optional prerequisites, with no false required-test PASS; FAIL for source change, leakage, missing mandatory API/output, fabricated evidence, unauthorized action or unresolved material prerequisite. No status authorizes the next milestone.

## M2 - Data Engineering and EDA

- Objective: Build source validation, label and whitespace audit/EDA with immutable lineage.
- Scope: Verified optional copies under data/raw, pandas academic inspection, label policy, whitespace audit and stage-specific manifests/plots.
- Out of scope: No final recurrent cleaning/tokenizer fit/splits or model fitting.
- Prerequisites: M1 passes; source hashes unchanged; data-use/preview permissions understood.
- Tasks: Read ISO-8859-1, head/shape/info; select Text/Label before cleaning; preserve sidecar provenance; label mapping/unknown rejection; reproduce duplicate/external key evidence without external-label selection; plot development distributions.
- Planned files: src/data.py, src/labels.py, src/contamination.py, src/eda.py; scripts/audit_data.py; tests data/labels/contamination/integrity; notebook sections2-4; reports/figures and provisional manifests; docs/m2_acceptance_report.md.
- Academic implementation IDs: A-01-001 through A-01-019
- Academic verification IDs: A-01-001 through A-01-019
- Engineering decisions: DEC-007, DEC-012, DEC-013, DEC-017, DEC-024.
- Earlier dependencies: M1 source/contracts and verified runtime.
- Required tests: T02-T05; actual immutable source audit; no raw/public publication by default.
- Acceptance criteria: 41,157/3,798 observed or discrepancy investigated; original classes/missing/duplicates reported; expected 11/13/1 reproduced independently; no source modified.
- Required evidence: Checksums/parser/shape/info/class outputs, group hashes, exclusions simulation, EDA plots and answers with denominators.
- Risks: Dropping valid rows for missing Location, accidental newline row counting or duplicate copy concatenation.
- Rollback/recovery: Regenerate only derived reports/views from immutable source; retain failed reports with status, invalidate provisional stage outputs.
- Status conditions: PASS only when required acceptance/tests/evidence above are complete and source integrity holds; WARN for explicitly bounded non-material limitations or pending optional prerequisites, with no false required-test PASS; FAIL for source change, leakage, missing mandatory API/output, fabricated evidence, unauthorized action or unresolved material prerequisite. No status authorizes the next milestone.

## M3 - NLP Preprocessing and Dataset Splitting

- Objective: Freeze fixed-resource cleaning, final shared eligibility/splits and train-only recurrent encoding.
- Scope: All academic NLP operations, cleaned/empty/near-duplicate audit, common group manifolds, split manifest, LabelEncoder/tokenizer/sequence configs.
- Out of scope: No final model training or test-driven tuning; no assumption41,143 remains final.
- Prerequisites: M1/M2 pass; approved resources available; policy and raw/HF text separation fixed.
- Tasks: Implement/test exact cleaner; detect all approved input-only collisions; finalize exclusion manifest; check complete external recurrent input coverage or explicitly resolve empty-input handling before training; freeze group-stratified split; fit tokenizer on train IDs only.
- Planned files: src/preprocessing.py, src/splitting.py, src/tokenization.py; scripts/prepare_data.py, scripts/provision_nltk.py; configs/base.json; tests NLP/split/tokenizer; ignored processed views/tensors; manifests/tokenizer/encoder/sequence files; notebook sections5-7; docs/m3_acceptance_report.md.
- Academic implementation IDs: A-02-001 through A-02-017; A-03-001 through A-03-006; A-04-001 through A-04-005; A-08-002 through A-08-004
- Academic verification IDs: A-02-001 through A-02-017; A-03-001 through A-03-006; A-04-001 through A-04-005; A-08-002 through A-08-004
- Engineering decisions: DEC-007, DEC-008, DEC-009, DEC-012, DEC-013, DEC-014, DEC-017, DEC-025.
- Earlier dependencies: M2 validated sources/labels; M1 fixed-resource/runtime checks.
- Required tests: T06-T11; full development group/isolation/accounting and external input-only checks; deterministic second build.
- Acceptance criteria: Every required NLP transform/negation/resource case passes; manifests reproducible/disjoint, all classes present, no external intersection, same eligible IDs for all models; no fitting beyond train.
- Required evidence: Actual before/after class counts, excluded IDs/reasons/hashes, achieved split ratios, tokenizer fit-ID/spec/resource digests and validation reports.
- Risks: Cleaned collisions, empty external recurrent inputs, stratification infeasibility or resource-dependent text drift.
- Rollback/recovery: Invalidate/regenerate derived manifests/tokenizer from immutable source before training; no test-label feedback. Material policy changes documented before freeze; never patch splits after test results.
- Status conditions: PASS only when required acceptance/tests/evidence above are complete and source integrity holds; WARN for explicitly bounded non-material limitations or pending optional prerequisites, with no false required-test PASS; FAIL for source change, leakage, missing mandatory API/output, fabricated evidence, unauthorized action or unresolved material prerequisite. No status authorizes the next milestone.

## M4 - Simple RNN Baseline

- Objective: Train the elected RNN on complete eligible training data with genuine provenance.
- Scope: RNN factory/recurrent runner/callbacks, external preflight/smoke/full run, validation selection and local CPU artifact acceptance.
- Out of scope: No internal/external final test evaluation, BiLSTM/transformer retuning or reduced final training subset.
- Prerequisites: M1/M3 pass; explicit external transfer rights, actual GPU/deps and durable checkpoint path verified.
- Tasks: Implement architecture; test gated stopping and full epoch coverage; transfer hashes/manifests; smoke separately; train final 5-10 epochs,batch 64/32; choose validation best; export/verify CPU bundle/history.
- Planned files: src/models/rnn.py, src/training/recurrent.py, src/training/callbacks.py, src/evaluation.py validation subset, src/experiment.py, src/artifacts.py; external scripts; tests models/training/artifacts; configs/rnn.json; run reports, rnn_model.keras; notebook section8; docs/m4_acceptance_report.md.
- Academic implementation IDs: A-05-001 through A-05-011; A-08-001
- Academic verification IDs: A-05-001 through A-05-008; A-08-001
- Engineering decisions: DEC-003, DEC-006, DEC-010, DEC-011, DEC-014, DEC-015, DEC-017, DEC-022, DEC-025.
- Earlier dependencies: Frozen M3 partitions/tokenizer/resources; verified M1 stack.
- Required tests: T12-T16,T18; smoke distinct from full run, interrupted resume and genuine CPU reload.
- Acceptance criteria: All full train IDs used; finite run; actual 5-10 epochs; correct3-softmax; validated best checkpoint/history/export and RNN theoretical discussion.
- Required evidence: Genuine run/environment/coverage/history/validation metrics, selected-vs-completed epoch metadata, hashes and CPU parity report.
- Risks: Cloud interruption, vanishing-gradient limitations, OOM or accidental smoke evidence promotion.
- Rollback/recovery: Resume verified compatible latest state; else linked new run. Preserve completed logs/best checkpoint; never invent performance.
- Status conditions: PASS only when required acceptance/tests/evidence above are complete and source integrity holds; WARN for explicitly bounded non-material limitations or pending optional prerequisites, with no false required-test PASS; FAIL for source change, leakage, missing mandatory API/output, fabricated evidence, unauthorized action or unresolved material prerequisite. No status authorizes the next milestone.

## M5 - BiLSTM Training

- Objective: Train the required recurrent model with the same common partitions and encoding.
- Scope: BiLSTM factory, reused tested runner, full external fit/validation selection, required learning curves and artifacts.
- Out of scope: No final test-based selection; no test feedback to RNN or encoder refit.
- Prerequisites: M4 runner/callback/CPU acceptance and M1/M3 frozen inputs; external preflight repeated.
- Tasks: Implement128 embedding/BiLSTM 64 each/dropout/Dense 64/3softmax; full5-10epoch run; mandatory loss/Adam/batch; record curves; choose validation best; export and CPU-test.
- Planned files: src/models/bilstm.py; configs/bilstm.json; recurrent runner/tests reused; lstm_model.keras; reports/runs/figures; notebook section9; docs/m5_acceptance_report.md.
- Academic implementation IDs: A-06-001 through A-06-012; A-06-018 through A-06-022; A-08-001
- Academic verification IDs: A-06-001 through A-06-012; A-06-018 through A-06-019; A-08-001
- Engineering decisions: DEC-004, DEC-006, DEC-010, DEC-011, DEC-014, DEC-015, DEC-017, DEC-022, DEC-025.
- Earlier dependencies: M1/M3 and accepted M4 shared runner; no dependence on any test score.
- Required tests: T12-T16,T18; min-five/max-ten gate, all train IDs, save/load/masking/curve provenance.
- Acceptance criteria: Architecture/config compliant; actual completed 5-10 epochs,batch 32/64; train-vs-validation loss/accuracy curves; genuine validation best and CPU bundle.
- Required evidence: Run metadata/histories/curves/checkpoint/hash/CPU report plus order/memory/context theoretical answers.
- Risks: Batch/memory pressure or accidentally monitoring validation loss instead of primary macroF1.
- Rollback/recovery: Verified resumable state or new linked run; allowed batch 32 fallback logged; do not reduce final examples or change tests.
- Status conditions: PASS only when required acceptance/tests/evidence above are complete and source integrity holds; WARN for explicitly bounded non-material limitations or pending optional prerequisites, with no false required-test PASS; FAIL for source change, leakage, missing mandatory API/output, fabricated evidence, unauthorized action or unresolved material prerequisite. No status authorizes the next milestone.

## M6 - DistilBERT Fine-tuning

- Objective: Fine-tune the approved transformer with complete raw-text training partitions.
- Scope: Auto classes, revision/labels/max_length=128, PyTorch runner/memory fallbacks, external final run and CPU-safe export.
- Out of scope: No test feedback, recurrent preprocessing on HF inputs, pretrained instantiation before authorized setup or unapproved downloads.
- Prerequisites: M1/M3 pass, M4/M5 provenance interface stable; approved model/download/data permissions and actual GPU/persistence preflight.
- Tasks: Verify APIs/revision; implement raw input/dynamic padding; smoke separately; fit full train partition with recorded effective batch; validation-only checkpoints; save_pretrained complete payload; local offline CPU parity.
- Planned files: src/models/distilbert.py, src/training/transformer.py; configs/distilbert.json; external scripts/tests; saved_models/bert_sentiment_model payload; run reports; notebook section10; docs/m6_acceptance_report.md.
- Academic implementation IDs: A-07-001 through A-07-014; A-07-020 through A-07-023; A-08-005 through A-08-006
- Academic verification IDs: A-07-001 through A-07-014; A-08-005 through A-08-006
- Engineering decisions: DEC-005, DEC-006, DEC-010, DEC-011, DEC-015, DEC-017, DEC-022, DEC-025.
- Earlier dependencies: Same M3 manifests and canonical labels; accepted compatibility/export contracts.
- Required tests: T11-T13,T15-T18; max_length=128/num_labels/raw-path/sampler coverage/effective batch/CPU offline load.
- Acceptance criteria: Three-label fine-tuned model, full train IDs, genuine validation best, complete safe export and all transformer theory answers; fallback settings logged.
- Required evidence: Actual GPU/runtime/deps, model revision/config, finite history/step/effective batch/coverage, validation metrics and CPU equivalence hashes.
- Risks: GPU quota/OOM/version drift, incomplete tokenizer save, incompatible local CPU load.
- Rollback/recovery: Persist complete best/latest and trainer state; controlled fallback with revised run metadata, compatible resume or new linked run. No test-driven fix.
- Status conditions: PASS only when required acceptance/tests/evidence above are complete and source integrity holds; WARN for explicitly bounded non-material limitations or pending optional prerequisites, with no false required-test PASS; FAIL for source change, leakage, missing mandatory API/output, fabricated evidence, unauthorized action or unresolved material prerequisite. No status authorizes the next milestone.

## M7 - Frozen Model Evaluation and Comparison

- Objective: Freeze all accepted models, then evaluate internal and external benchmarks separately.
- Scope: Freeze manifest, full metrics/matrices/comparison, common CPU latency/size protocol and final aggregate bundle.
- Out of scope: No training, hyperparameter retune or checkpoint choice from final tests.
- Prerequisites: M4/M5/M6 accepted full-run/CPU-compatible bundles; M3 frozen sample set; no unresolved external input handling.
- Tasks: Validate model/data/resource provenance; record validation selection; freeze all three identities; open test labels; run complete separate evaluations; measure timings/sizes honestly; consolidate model metadata/artifact manifest.
- Planned files: src/evaluation.py final paths; scripts/evaluate_models.py, scripts/validate_artifacts.py; tests evaluation/artifacts; freeze/model/artifact manifests; reports/metrics/figures; notebook section11/12; docs/m7_acceptance_report.md.
- Academic implementation IDs: A-06-013 through A-06-017; A-07-015 through A-07-019
- Academic verification IDs: A-06-013 through A-06-017; A-07-015 through A-07-019; A-08-001 through A-08-006
- Engineering decisions: DEC-010, DEC-011, DEC-012, DEC-017, DEC-022, DEC-024.
- Earlier dependencies: All three full models must finish validation-based development first.
- Required tests: T16-T18,T22; full prediction coverage/classorder/freeze/API isolation and actual same-probe CPU measurements.
- Acceptance criteria: Six final model-partition records with mandatory/full metrics,3x3 matrices and provenance; no test retune; honest hardware timing; all artifacts complete.
- Required evidence: Immutable freeze digests before metrics, full prediction-status counts, metrics/table/figures/measurements and aggregate archive inventory.
- Risks: Accidental partial-coverage comparison, hidden post-test model change or inconsistent measurement boundary.
- Rollback/recovery: Preserve exposed test record; structural corrections require explicit reviewed version and post-exposure labelling, never pretend test remains untouched.
- Status conditions: PASS only when required acceptance/tests/evidence above are complete and source integrity holds; WARN for explicitly bounded non-material limitations or pending optional prerequisites, with no false required-test PASS; FAIL for source change, leakage, missing mandatory API/output, fabricated evidence, unauthorized action or unresolved material prerequisite. No status authorizes the next milestone.

## M8 - Streamlit Deployment

- Objective: Deliver the offline CPU app using verified saved artifacts and shared inference.
- Scope: Single-worker manager, all required UI features, safe errors/bounded memory; optional CPU Docker if elected.
- Out of scope: No model training, runtime downloads, new data-policy tuning or claims from mocked E2E.
- Prerequisites: M7 accepted bundle/metadata; actual RAM preflight; compatible CPU runtime/resources; Docker prerequisites only if elected.
- Tasks: Implement input/probability/label contracts and one-child lifecycle; responsive UI; test all actual model selections/errors/offline behavior; capture genuine screenshot; optional CPU image/health test.
- Planned files: src/inference.py, src/worker.py, app.py; tests inference/app/resource; optional Dockerfile/.dockerignore/tests/test_docker.py; reports/screenshots; notebook section13; docs/m8_acceptance_report.md.
- Academic implementation IDs: A-09-001 through A-09-011
- Academic verification IDs: A-02-001 through A-02-017; A-04-001 through A-04-005; A-05-001 through A-05-008; A-09-001 through A-09-011
- Engineering decisions: DEC-016, DEC-019, DEC-020, DEC-024, DEC-025.
- Earlier dependencies: M7 artifacts/CPU profile; M3 same cleaner; M1 environment.
- Required tests: T19-T23,T25 if Docker elected; actual trained-model UI/E2E and worker RSS/cleanup.
- Acceptance criteria: Text/dropdown/predict/class/confidence/all 3 probabilities work; explicit errors/domain note; no all-model startup/network/training; memory thresholds verified.
- Required evidence: Actual app/CPU/network-disabled logs,3model predictions and screenshots, switching/process/RSS tests, optional real Docker results.
- Risks: Framework memory retained, concurrent session duplication, missing offline resources or insufficient headroom.
- Rollback/recovery: Kill/reap failed worker, preserve previous accepted bundle/source, show safe unavailable message; no invented fallback model or system changes.
- Status conditions: PASS only when required acceptance/tests/evidence above are complete and source integrity holds; WARN for explicitly bounded non-material limitations or pending optional prerequisites, with no false required-test PASS; FAIL for source change, leakage, missing mandatory API/output, fabricated evidence, unauthorized action or unresolved material prerequisite. No status authorizes the next milestone.

## M9 - Final Audit and Delivery

- Objective: Produce all nine authentic academic deliverables and verify independent runnability.
- Scope: Fully executed notebook, all theory/conclusion, README/dependency/artifact instructions, sanitized evidence, archive and final trace audit.
- Out of scope: No post-test retuning, fabricated outputs, unapproved publication/merge or source deletion.
- Prerequisites: M1-M8 pass required gates, permitted model/data distribution and actual artifact/notebook resources available.
- Tasks: Run declared notebook mode cleanly; verify run provenance/17theory/all 147 coverage; inspect plots/screenshot/metrics; package safe archives with hashes; test offline app/notebook prerequisites and separate-weight instructions.
- Planned files: scripts/package_submission.py; tests packaging; final notebook, README/requirements, model archive, figures/metrics/screenshot/conclusion; docs/m9_acceptance_report.md and final checklist.
- Academic implementation IDs: A-10-012 through A-10-015; A-SUB-001 through A-SUB-012
- Academic verification IDs: A-01-001 through A-01-019; A-02-001 through A-02-017; A-03-001 through A-03-006; A-04-001 through A-04-005; A-05-001 through A-05-011; A-06-001 through A-06-022; A-07-001 through A-07-023; A-08-001 through A-08-006; A-09-001 through A-09-011; A-10-001 through A-10-015; A-SUB-001 through A-SUB-012
- Engineering decisions: DEC-001 through DEC-025 with DEC-019 conditional status explicit.
- Earlier dependencies: All required earlier acceptance evidence and frozen final metrics.
- Required tests: T21-T24,T25 if elected; final UTF-8/link/source/hash/trace/package audit and clean notebook execution.
- Acceptance criteria: Nine artifact categories complete and genuine; all 17 theoretical entries answered; all mandatory requirements verified; weights separately runnable; no scope/privacy/integrity loss.
- Required evidence: Executed notebook/provenance, final metrics/matrices/table/conclusion, actual app screenshot, requirements/environment records, archive/file SHA-256 and final PASS checklist.
- Risks: Stale loaded results presented as fresh training, missing downloadable weights, private content leakage or unsupported final winner claim.
- Rollback/recovery: Rebuild only packaging/docs from frozen accepted evidence; preserve original test record; no model change to repair presentation.
- Status conditions: PASS only when required acceptance/tests/evidence above are complete and source integrity holds; WARN for explicitly bounded non-material limitations or pending optional prerequisites, with no false required-test PASS; FAIL for source change, leakage, missing mandatory API/output, fabricated evidence, unauthorized action or unresolved material prerequisite. No status authorizes the next milestone.


## All engineering decisions assigned

| Decision | Design owner | Implementation / verification |
|---|---|---|
| DEC-001 | [repository_structure.md](repository_structure.md) | M1; M9 |
| DEC-002 | [dependency_environment_strategy.md](dependency_environment_strategy.md) | M1; M4-M8 compatibility |
| DEC-003 | [model_training_design.md](model_training_design.md) | M4; M8; M9 |
| DEC-004 | [model_training_design.md](model_training_design.md) | M5; M8; M9 |
| DEC-005 | [model_training_design.md](model_training_design.md) | M6; M8; M9 |
| DEC-006 | [dependency_environment_strategy.md](dependency_environment_strategy.md) | M1; M4-M8 |
| DEC-007 | [data_pipeline_design.md](data_pipeline_design.md) | M2-M3; M7-M9 |
| DEC-008 | [data_pipeline_design.md](data_pipeline_design.md) | M3; M7 |
| DEC-009 | [data_pipeline_design.md](data_pipeline_design.md) | M1; M3-M6 |
| DEC-010 | [evaluation_protocol.md](evaluation_protocol.md) | M4-M7; M9 |
| DEC-011 | [evaluation_protocol.md](evaluation_protocol.md) | M4-M7; M9 |
| DEC-012 | [data_pipeline_design.md](data_pipeline_design.md) | M2-M3; M7 |
| DEC-013 | [data_pipeline_design.md](data_pipeline_design.md) | M2-M3; M7 |
| DEC-014 | [data_pipeline_design.md](data_pipeline_design.md) | M3; M8 |
| DEC-015 | [cloud_training_workflow.md](cloud_training_workflow.md) | M4-M6 |
| DEC-016 | [inference_streamlit_design.md](inference_streamlit_design.md) | M8; M9 |
| DEC-017 | [evaluation_protocol.md](evaluation_protocol.md) | M1-M9 |
| DEC-018 | [git_ci_docker_strategy.md](git_ci_docker_strategy.md) | M0-C onward, authorized actions only |
| DEC-019 | [git_ci_docker_strategy.md](git_ci_docker_strategy.md) | M8 optional; M9 status |
| DEC-020 | [test_strategy.md](test_strategy.md) | M1-M9 |
| DEC-021 | [git_ci_docker_strategy.md](git_ci_docker_strategy.md) | M1; M8 integration |
| DEC-022 | [model_artifact_contract.md](model_artifact_contract.md) | M4-M9 |
| DEC-023 | [notebook_design.md](notebook_design.md) | M1-M9 |
| DEC-024 | [security_privacy_reliability.md](security_privacy_reliability.md) | M1-M9 |
| DEC-025 | [nlp_preprocessing_design.md](nlp_preprocessing_design.md) | M3-M9 |

## Change and gate discipline

Do not choose a new seed/split/preprocessing rule based on final test performance. If a mandatory configuration cannot be met with available resources, return FAIL/blocked prerequisite for that execution milestone and seek an explicit reviewed design/academic exception; don't relabel a smaller smoke run as final. Near-duplicate/collision policy changes before training regenerate all common manifests/tokenizers. Failed external run logs and historical test exposures are retained; accepted source/artifacts are immutable versions. Final human acceptance, merges, publication and progression remain explicit actions under [AGENTS rules](../AGENTS.md) and [milestone gates](milestone_acceptance_criteria.md).
