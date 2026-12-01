# Model architecture and training design

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Shared run contract

Final model runs consume the exact M3 split/eligibility/tokenizer/resource manifests; no runner is allowed to resplit or fit a tokenizer on validation/test data. Model factories accept versioned configs; runners produce immutable run IDs, per-epoch histories, validation metrics, best checkpoint, dependency/hardware records and artifact inventory. TensorFlow/Keras handles both recurrent models; PyTorch/Transformers handles DistilBERT. Full fitting uses every eligible **training** ID, not the entire development universe or a smoke subset. Verify one epoch's sampler coverage (allow batching/padding, no dropped final batch).

Run phases: preflight -> labelled smoke -> final training -> validation-selected export -> CPU artifact acceptance -> M7 freeze/test evaluation. Smoke uses synthetic or explicitly small **training-only** samples and a separate run_id/evidence_mode=smoke; no results are final until the full-run contract passes. Do not instantiate pretrained weights in M0-B. Test labels/results are not inputs to any training or checkpoint API.

## RNN baseline (M4)

Integer int32 input [batch,recurrent_max_len] -> Embedding(input_dim=recorded cap,output_dim=128,mask_zero=True) -> SimpleRNN(64) -> Dense(64,relu) -> Dropout(0.3 candidate) -> Dense(3,softmax). All padding is post-zero; padding ID never represents a word. Model output order is Negative/Neutral/Positive.

Proposed loss sparse_categorical_crossentropy (probabilities, not logits), Adam initial learning rate 1e-3, batch 64 with documented32 fallback, maximum10 epochs, completed 5-10 final epochs and minimum-five-epoch gated stopping. Reuse BiLSTM stop/checkpoint protocol below for comparability. These RNN training settings are project choices; PDF Part5 architecture/input conditions are mandatory once the optional baseline is elected. Save training/validation loss and accuracy and validation macro F1 each epoch, even though PDF specifically requires curves for LSTM.

RNN recurrence compresses sequence history through a repeated state transition. Backpropagated gradient products can diminish over long spans (vanishing gradients), weakening long-dependency learning. This motivates comparison, not an assumption that RNN must lose any measured experiment.

## BiLSTM (M5)

Integer input -> Embedding 128 with mask_zero -> Bidirectional(LSTM64 per direction,return_sequences=False) -> Dropout0.3 -> Dense 64,relu -> Dropout0.3 -> Dense 3,softmax. Concatenated directional representation has128 features. Use the same saved Keras tokenizer/sequence settings as RNN, independently trained model weights. Keep recurrent_dropout=0 initially to avoid unnecessary execution-path assumptions; ordinary Dropout satisfies the assignment.

Mandatory recurrent training: Adam, sparse categorical crossentropy, actual completed 5-10 epochs, batch 64 or32. Proposed max 10, Adam initial1e-3 and Dropout0.3; validation may justify documented non-mandatory changes before final freeze. Batch32 fallback requires OOM/resource evidence and a logged config, never test improvement. Do not silently reduce below 32 or train on fewer final examples to make a run fit.

### Minimum-five-epoch early stopping and best checkpoint

At every epoch end:
1. Compute whole-validation probabilities and fixed-order macro F1, loss and accuracy. Publish val_macro_f1 before selection/stop callbacks consume it.
2. Save a checkpoint only for strictly higher validation macro F1 (min_delta=0); exact ties retain the earliest epoch. Retain a separately verified latest resumable checkpoint including optimizer/RNG/training progress.
3. Track non-improving epochs with patience2, but **do not set stop_training until at least five epochs are fully completed**. Stop after epoch 5 if the patience condition already holds; otherwise continue until patience holds or epoch 10 completes.
4. After successful completed 5-10 epoch fitting, restore the best validation-F1 checkpoint from **any evaluated epoch** and export it. Best epoch may precede5; the training run still must complete at least5 epochs. Record completed_epochs and selected_epoch separately.

Use a tested gated EarlyStopping/custom equivalent consistent with the verified Keras API; do not rely solely on callback warmup to select a different best model or accidentally stop at epoch 4. If using Keras start_from_epoch, verify zero-based semantics and retain the independent full-validation checkpoint selector. Restore best model weights explicitly and prove equivalence to the selected checkpoint. Failure/NaN before epoch 5 is an incomplete/failed run, not an academically compliant early stop. Interruptions resume only from verified compatible state and record cumulative actual epochs.

Keras documents callback stop/restore behavior and warmup support; this minimum-epoch gate and separate selector are project design choices. [EarlyStopping](https://keras.io/api/callbacks/early_stopping/), [callbacks](https://keras.io/api/callbacks/), [Embedding masking](https://keras.io/api/layers/core_layers/embedding/).

LSTM gates provide a memory route and regulate gradients; order is represented by sequential processing. Bidirectionality reads both directions within each tweet. Transformers can attend across tokens and use pretrained context, but comparative performance must come from real evaluation, not theory alone.

## DistilBERT (M6)

Use distilbert-base-uncased with an approved immutable model/tokenizer revision, AutoTokenizer and AutoModelForSequenceClassification(num_labels=3,id2label/label2id canonical). Backbone plus three-label classification head is fine-tuned on raw eligible training tweets. Output logits [batch,3]; loss uses integer label IDs; inference softmax applies exactly once. Use PyTorch and Trainer or a tested equivalent loop; never TF-IDF or the Keras vocabulary.

| Setting | Initial proposal | Status |
|---|---|---|
| Maximum token length | 128 including special tokens | Mandatory academic constraint |
| Learning rate | 2e-5 | PDF recommended |
| Epochs | 3 | PDF recommended; record actual epochs |
| Per-device train batch | 16 | PDF recommended, resource-gated |
| Weight decay | 0.01 | PDF recommended |
| Evaluation/save | Every completed epoch | PDF recommended; validate full validation partition |
| Selection | Validation macro F1, maximize; exact tie earliest | Accepted engineering baseline |
| Padding | Dynamic to batch longest, cap128; masks retained | Memory-conscious design |
| Precision | fp32 initially; mixed precision only after supported-device finite-loss/parity checks | Conditional |
| Checkpointing | Best and latest complete resumable state persisted | Required engineering evidence |

Memory fallback order after real preflight: per-device train batch 8 then4 (and evaluation batch reduced separately), gradient accumulation to target effective batch 16, keep dynamic padding, enable supported mixed precision only after verification, and compatible gradient checkpointing only if necessary. Effective batch = per_device_batch * accumulation_steps * world_size (world_size=1 proposed). Log partial-final-accumulation behavior/actual examples; never claim every optimizer update has exactly the target size. Fallbacks do not reduce length 128 or drop final training samples. Log optimizer-step counts, precision, accumulated batch and resource evidence; keep comparable training IDs.

No unsupported model or dependency flag is assumed available: M1/M6 checks exact Trainer signatures and safetensors support. Best checkpoint selection uses validation results only. Export a complete offline save_pretrained model/tokenizer; safe weights preferred. A pretrained classification head newly initialized for three labels is expected and provenance-recorded, not reported as pre-existing trained sentiment weights.

## Resource, history and acceptance

Training occurs externally for all models; GPU allocation and runtime are not guaranteed. Install/import only the selected framework in its training environment where practical; never train RNN and DistilBERT concurrently under limited RAM/VRAM. Avoid materializing all transformer padded tensors unnecessarily. Preserve complete histories, checkpoints and run status on interruption; [cloud workflow](cloud_training_workflow.md) defines recovery.

Per-epoch history fields: epoch, phase, training_loss, validation_loss, training_accuracy, validation_accuracy, validation_macro_f1, sample_count, elapsed_seconds, checkpoint_id. For transformer training_accuracy may require a documented training-only inference pass; don't fabricate it from loss. Recurrent required loss/accuracy curves use actual history. Transformer training loss versus validation loss is recorded with aggregation semantics; supplementary curves are labelled.

Acceptance: correct architecture/output and padding; full train-ID coverage; finite losses/probabilities; complete validation checkpoint provenance; actual epoch/batch constraints; reproducible config/resource records; trusted CPU save/load tests. No test metric is computed before M7 freezes all three model configurations. No accuracy/time guarantee or specific architecture winner is predicted.
