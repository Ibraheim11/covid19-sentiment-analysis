# M6 DistilBERT acceptance report

Author: AI Engineer : Ibrahem Ashraf Shaldoum

Date: 2026-12-03 (Africa/Cairo)

## Status: WARN - full external training pending

M5 was accepted and PR #5 merged normally at verified head `f4621834968b94427b8a20ef2135cd25333539c9`, after exact-head successful CI run 46988843251, private-repository and clean merge-state checks. Main was fast-forwarded to `9e9feddf57ef5b4750fa5ca520ed1a9f685806b9`; work continues on `feature/m6-distilbert`. Previous branches and accepted artifacts are preserved.

The implementation and available notebook cells are verified. No authorized external GPU session or destination-specific private-data upload permission was supplied. Local PyTorch is **2.9.1+cpu**, with CUDA unavailable; local full fine-tuning is explicitly prohibited. Therefore real DistilBERT completed epochs, selected epoch, training metrics, pretrained download, final model export, full-model GPU suitability and trained-model local CPU acceptance are **pending**, not zero-valued results. M6 final training acceptance and M7 readiness remain incomplete.

## Implemented protocol and evidence

The lazy AutoTokenizer/AutoModelForSequenceClassification implementation pins `distilbert/distilbert-base-uncased` to immutable revision `12040accade4e8a0f71eabdb258fecc2e7e948be`, verified from the [official model API](https://huggingface.co/api/models/distilbert/distilbert-base-uncased). Safe weights and remote-code-disabled loading are mandatory. Installed Auto classes were checked using meta allocation: **66,955,779 parameters, all trainable**. This is architecture evidence, not pretrained initialization. See [preflight](../reports/manifests/m6/preflight.json).

The explicit PyTorch loop uses unchanged raw text, canonical Negative/Neutral/Positive labels, max_length=128, truncation, dynamic padding and attention masks. AdamW uses 2e-5, weight decay 0.01 on weight matrices (bias/normalization vectors excluded), a linear zero-warmup scheduler, fp32, seed 42 and three epochs. Every epoch uses all 32,687 training and 4,086 validation rows. Batch 16 is tried first; measured length-128 CUDA OOM permits 8/4 with accumulation to 16. The resource probe reserves two fp32 AdamW moment buffers and checks finite full-backbone gradients without an optimizer update. No backbone freezing, dataset reduction or max-length fallback exists.

Sampling retains the final partial optimizer window: 2,043 updates per epoch, 6,129 total; the final window contains 15 examples. Microbatch losses are weighted by actual window sample count. Training loss/accuracy are sample-weighted online dropout-enabled measurements; validation is full-partition eval/no_grad. Strict macro F1 improvement selects the earliest best checkpoint. Epoch time includes training, validation and large checkpoint payload writes; final small JSON/pointer bookkeeping is excluded.

Committed epoch checkpoints retain safe model/tokenizer weights, trusted optimizer/scheduler state, Python/NumPy/CPU/CUDA RNG and complete history. Hash-verified epoch-boundary recovery rejects source/data/config/dependency mismatches, preserves orphan/incomplete checkpoints and replays an interrupted partial epoch. Cross-device/version bitwise determinism is not promised. Completed runs are never refitted. GPU execution and its fallback paths remain untested until an authorized runtime exists.

The separate **4,931-parameter locally initialized synthetic model** completed three epochs on 19/7 synthetic examples, retained the final partial window and passed exact offline safe CPU save/load parity (maximum difference 0.0). Its synthetic metrics are excluded from real-model comparisons. A canonical-JSON failure involving TorchVersion and BatchEncoding was fixed using plain strings/dicts; failed private smoke directories were preserved. [Smoke evidence](../reports/manifests/m6/smoke.json) is not final training evidence.

## Transfer, external execution and acceptance

The approximately 5 MiB private transfer archive is local and ignored. It contains only train/validation JSONL records with sample_id/raw_text/label_id, source and training dependencies/provenance. Raw text is unchanged; frozen ID order and split digests are enforced. No original CSV/PDF, held-out data, recurrent weights, credentials or extra raw columns are included. The [transfer receipt](../reports/manifests/m6/transfer.json) pins archive, input, source and manifest hashes. No data was uploaded.

Real-data readback identified Unicode line separators inside tweets; the loader now uses LF-delimited JSONL iteration, with a regression case for NEL and Unicode line separators. All 36,773 staged raw texts match frozen M3 text exactly. The original preparation archive is preserved; only the corrected v2 archive is designated for transfer.

Use the [external GPU notebook](../notebooks/m6_distilbert_gpu.ipynb):

1. Authorize the specific private Colab/Drive destination and data use. Open the notebook with a GPU runtime, then upload only the ignored local `.runtime/m6-transfer-v2.zip`. Set `DESTINATION_AUTHORIZED=True` and select approved durable output storage.
2. Run cells in order. They verify the trusted archive/source/split identities, install only the separate training requirements, check actual GPU/RAM/disk/dependencies and durable writes, run the labelled tiny smoke, then perform real full fine-tuning. If interrupted, use the same transfer/output directory with `RESUME=True`. Kaggle is an alternative only with an equivalent private input and verified durable mounted output; an ephemeral working directory alone is insufficient.
3. Download `distilbert_export.zip` and retain the printed SHA-256 receipt. Return that trusted archive/receipt for local CPU acceptance. The archive contains the selected safe model/tokenizer and actual metadata/history/config/hardware; resumable optimizer checkpoints stay in private durable storage.

The external notebook is syntax-validated and intentionally unexecuted here. Actual cloud allocation, package/CUDA compatibility, full-model memory suitability, training and export remain runtime gates. No cloud login/upload or full local CPU run was attempted.

`scripts/verify_distilbert_artifacts.py` provides trusted hash-checked extraction, traversal/symlink/size checks, frozen source/data/config/coverage/step verification, offline Auto loading with local_files_only, eval/no_grad, canonical labels, tokenizer parity and finite probability equivalence. Only genuine completed three-epoch full training can be promoted to `saved_models/bert_sentiment_model/`. On success it extends the shared manifest from a preserved M5 snapshot, creates genuine loss/comparison plots and records CPU acceptance. These full-model acceptance paths are implemented but cannot be reported passed without real trained weights. Shared deployment manifests remain at the accepted recurrent-only state while training is pending.

## Notebook, tests and preservation

Academic Part 7 preserves Parts 1-6, uses centralized imports, displays actual architecture/synthetic evidence with explicit boundaries and answers all four transformer theory questions. All **14 code cells / 30 total cells** executed without errors. The comparison retains accepted RNN macro F1 **0.745415** and BiLSTM **0.822607**; DistilBERT is explicitly pending/null. No fabricated three-model plot or real training output is inserted. See [notebook verification](../reports/manifests/m6/notebook.json).

Focused transformer checks: **7 passed** (input boundaries/raw preservation, tokenizer masks/dynamic length, canonical configuration, gradients, safe CPU reload, exact three-epoch recovery, earliest ties, full 32,687-row sampler coverage, source mismatch, unsafe export/archive rejection and no full CPU fitting). Lightweight regressions: **121 passed, 17 deselected**. Pip check and compileall passed; final project/source/preservation checks are recorded in [local verification](../reports/manifests/m6/verification.json). CI adds a separate tiny offline transformer job; existing RNN/BiLSTM jobs remain intact. It downloads neither pretrained weights nor real data. Final feature commit/PR/exact-head CI are reported in the PR and final execution report.

Original sources, frozen M3 payloads, accepted RNN and BiLSTM weights, histories, metrics and checkpoints match their trusted hashes. M5 aggregate manifest is preserved as `saved_models/m5_artifact_manifest.json`; no recurrent payload was rewritten. No test partition was evaluated, dependency reinstall or system change performed, M6 PR merged or M7 started. The historical unavailable rendered-PDF review remains unchanged.
