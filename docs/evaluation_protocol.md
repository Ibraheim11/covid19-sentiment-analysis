# Evaluation and experiment protocol

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Roles, selection and freeze

Training fits weights/tokenizer state. Validation selects hyperparameters, checkpoint and architecture using macro F1. Internal test is a held-out development partition; external test is the preserved independent source. Final model comparisons report **both partitions separately** after freeze; neither changes model choice/configuration.

Each epoch computes full-validation probabilities. Highest validation macro F1 selects checkpoint; exact ties retain earliest epoch; deterministic model-level validation tie rule is model order rnn,bilstm,distilbert and is recorded if used, never represented as statistical superiority. At M7, collect all three accepted validation-best bundles; write freeze_manifest.json with artifact/config/tokenizer/resource/source/split digests and selection results **before opening final test labels or calculating test metrics**. Hash freeze payload excluding self-digest, record timestamp separately. Freeze references immutable component payload/config/run hashes, not a future aggregate manifest/archive or test metrics; aggregate metadata can reference the freeze digest afterward without a circular hash. No individual model receives test feedback while another is still being tuned.

If a later structural bug is discovered, preserve the first test record; fix under explicit review, version the artifacts, label any repeat as a post-exposure evaluation and do not claim the original test remained untouched. No test-performance-driven rerun, threshold tuning or exclusion policy change.

## Metric contract

| Item | Definition |
|---|---|
| Class order | Negative=0, Neutral=1, Positive=2, fixed for predictions/reports/axes |
| Predicted class | Argmax of three probabilities; exact ties select lowest class index |
| Accuracy | Correct / all evaluated samples; no weighting |
| Per-class precision/recall/F1/support | Explicit labels=[0,1,2]; zero_division=0; support is observed true count |
| Macro precision/recall/F1 | Arithmetic mean over all three class scores, including zeros for absent predictions |
| Weighted F1 | Per-class F1 weighted by true support; does not replace primary macro F1 |
| Confusion matrix | 3x3, rows=true and columns=predicted; integer counts plus optional row-normalized labelled plot |
| Confidence | Maximum class probability, not calibrated correctness or medical/public-health assurance |
| Validation constraints | Finite vector length 3, probabilities in [0,1], absolute sum error<=1e-5; otherwise fail prediction |
| Class presence | All development partitions must contain all classes; no missing-class aggregation shortcut |

Use one compute_metrics contract for all models. Recurrent model outputs softmax probabilities; transformer outputs logits and receives one stable softmax. Never softmax recurrent probabilities again. Tests use known-answer synthetic labels/probabilities and verify macro vs weighted differences and zero division, rather than echoing implementation formulas only.

Complete external set has3,798 observed records. Every external ID gets a prediction or explicit failure status. If any model cannot predict a raw/cleaned input, publish coverage and failures; **do not silently remove rows or fabricate labels**. Primary full-benchmark results are incomplete/FAIL until an explicitly reviewed, input-only handling rule consistent with inference is fixed before final training/freeze. Conditional subset diagnostics may be labelled but cannot substitute as the final comparison. This is an M3 preflight gate because external cleaned-empty cases can be detected using approved input-only checks, before test labels/results. Internal eligible samples must have100% predictions or fail evaluation.

## Required plots and table

EDA: development original/simplified class distribution and tweet character/word length plots, with raw vs eligible denominators labelled. Recurrent models: training vs validation loss and training vs validation accuracy by completed epoch, plus validation macro F1 and selected epoch marker. BiLSTM's first two curves are academically mandatory; the same RNN curves improve comparison. Transformer: actual logged training/validation loss and validation metrics with aggregation/progress semantics; never infer accuracy from loss.

For each model/partition, save metric JSON, per-class table and labelled confusion matrix figure under run_id paths. Final comparison CSV has model_id, run_id, evidence_mode, partition, n_total/n_predicted, accuracy, macro_precision, macro_recall, macro_f1, weighted_f1, per-class support or linked report, selected_epoch, completed_epochs, batch/effective_batch, training_seconds, latency median/p95, artifact_bytes, hardware/environment IDs, split/freeze/artifact digests. Include three model rows per final partition (six final rows), with separate validation record. No invented placeholder scores: pending is null with status, not0 or estimated.

## Comparable measurement design

Training duration: wall-clock from first final training batch to last completed epoch including validation/checkpoint I/O; excludes provisioning, pretrained download and later final test evaluation, which get separate timings. Record interrupted segments and cumulative actual fitting time, CPU/GPU model, memory, precision, batch and dataset size. Durations across different GPUs are hardware-dependent, not direct speed rankings.

CPU inference comparison at M7 uses the same fixed100 validation input IDs (first100 by canonical sample_id) and batch_size1 for each model,10 warmup calls then one timed pass over100, if100 exist (otherwise report actual predeclared count). Measure shared preparation+forward+probability conversion using a monotonic clock, synchronize any accelerator measurement, exclude artifact loading and UI/queue waits. Record warm/cold load separately, repetitions, median/p95, CPU/thread settings, resource contention and framework versions. Direct selected-family evaluation adapters supply this measurement before M8 worker/UI exists; M8 separately measures true app/worker end-to-end latency and marks its boundary. No latency guarantee or unsupported hardware-equivalence claim.

Artifact size: sum payload byte sizes from manifest, excluding checkpoints/logs and duplicate copies; report uncompressed model-only, total deployment payload and compressed archive sizes separately. All three measurements carry hardware/environment and exact run identities.

## Lightweight experiment tracking

No MLflow/database service. Use reports/runs/<run_id> with JSON histories/metrics, sanitized logs and checkpoint subdirectory. run_id = UTC timestamp plus deterministic config/source/split prefix plus collision-resistant random suffix; identity provenance is in content hashes, not the timestamp. evidence_mode:smoke|final_training|artifact_evaluation; status:planned|running|interrupted|failed|completed|accepted.

Run record required schema: schema_version, run_id,parent_run_id nullable, model_id, source_version/cleanliness or archive_digest, source_dataset hashes, dataset_id, split_manifest_hash, seed 42, preprocessing/resource/tokenizer hashes, architecture spec, hyperparameters, dependency versions, hardware/driver/framework runtime, start/end times, sample coverage, epochs/steps, history paths/hashes, validation metrics/checkpoint selector, final metrics references nullable until M7, artifact digests, errors/status. Training records may append final metric references as a separate evaluation record rather than mutate signed provenance. External test metrics cannot be read by training APIs.

Atomic writes use a temporary sibling then replace after serialization/validation; keep last complete version and explicit completion markers. Separate sanitized public summaries from private complete logs. [Artifact contract](model_artifact_contract.md), [cloud workflow](cloud_training_workflow.md) and [test plan](test_strategy.md) define acceptance evidence.
