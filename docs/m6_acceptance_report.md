# M6 DistilBERT acceptance report

Author: AI Engineer : Ibrahem Ashraf Shaldoum
Date: 2026-12-03 (Africa/Cairo)

## Status: PASS â€” genuine training and offline artifact acceptance

M5 PR #5 was merged normally at its authorized head `f4621834968b94427b8a20ef2135cd25333539c9`; M6 continues on `feature/m6-distilbert`, existing PR #6. The previously accepted M6 implementation was reused. No retraining, local dependency reinstall, held-out evaluation, M6 merge or M7 work occurred during final acceptance.

## Trusted export and provenance

The user supplied the original Colab [export receipt](../reports/manifests/m6/export_receipt.json) separately from the archive. Before extraction, the archive size (247,320,383 bytes) and SHA-256 `8144e7802a767a94b7cb6e7315411ec9f129ed9a3f406dd8428ae0f09b85c88b` matched that receipt. The extracted manifest SHA-256 matched `8017a7107dc53c81cd1b25d1e4660b5ddf3c6fc54098d84ce544c1d4cedf5966`. Existing traversal/symlink/duplicate/size guards and inventory verification passed. Expected digests were never replaced with locally calculated values.

The existing acceptance pipeline verified source identities against the reviewed transfer, pinned pretrained revision `12040accade4e8a0f71eabdb258fecc2e7e948be`, dataset ID, frozen split SHA-256 `7de3ceba628682be0d467f1eee824e7a103c7ce1fbfea1eee76543f12bc35454`, transfer/input hashes and every epoch's train/validation ID hashes. All 66,955,779 parameters were trainable. The raw-text protocol retained maximum length 128, fp32, seed 42, batch/effective batch 16, AdamW 2e-5 and weight decay 0.01.

The [actual history](../reports/manifests/m6/history.json) records three completed epochs, each covering all 32,687 training and 4,086 validation samples. Each epoch completed 2,043 optimizer steps (6,129 total); final effective batch 15 was retained. Full validation macro F1 selected epoch **3**. Epoch macro F1 values were 0.881595, 0.901738 and 0.903800. Training loss fell from 0.484559 to 0.256262 to 0.182018; validation loss was 0.325612, 0.332398 and 0.333159. Selection follows macro F1 despite rising validation loss. No internal/external test data was available to the transferred training interfaces or used in acceptance.

## Actual runtime and Colab troubleshooting

Receipt-authenticated [hardware metadata](../reports/manifests/m6/hardware.json) and exported final-session metadata independently record **Linux, Python 3.13.16, PyTorch 2.9.1+cu128, CUDA 12.8, Tesla T4**, transformers 4.57.6, tokenizers 0.22.2, safetensors 0.8.0, NumPy 2.2.6 and scikit-learn 1.9.1. Batch-16 suitability passed at 1,482.53 MiB allocated; training peak CUDA allocation was 1,491.88 MiB. Summed epoch time was **1,111.623 seconds (18.53 minutes)**; session time was **1,131.455 seconds**. Epoch times include training, validation and checkpoint writes. Sampled process peak RSS was 2,117.08 MiB. This run was not resumed.

The following is **user-provided transcribed troubleshooting evidence**, not independently retained pip logs: initial pip check exited 1 because ipython 7.34.0 lacked jedi; torchvision 0.29.1+cu130 required torch>=2.14.0; gradio 6.32.0 and gradio-client 2.7.2 required huggingface-hub>=1.16.0,<3.0, while diffusers 0.43.0 required >=1.32.0,<3.0, conflicting with installed hub 0.36.2. The user removed unused torchvision, gradio, gradio-client and diffusers and installed jedi. A second check exited 1 because timm 1.0.31 and fastai 2.8.12 required torchvision and hf-gradio 0.4.1 required gradio-client. Those three unused packages were then removed. The user reports project pins were not intentionally changed and CUDA tensor/Drive persistence probes succeeded. Final pip-check stdout and full uninstall logs were not retained; no final cloud pip-check PASS is asserted. Exported runtime versions above are independently verified.

## Validation comparison

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Loss |
|---|---:|---:|---:|---:|---:|---:|
| rnn | 0.774841 | 0.764523 | 0.736178 | 0.745415 | 0.771418 | 0.582044 |
| bilstm | 0.835047 | 0.836649 | 0.813248 | 0.822607 | 0.833996 | 0.470007 |
| distilbert | 0.912628 | 0.913878 | 0.895859 | 0.903800 | 0.912078 | 0.333159 |

All metrics use the same frozen validation partition and canonical Negative/Neutral/Positive order. These are checkpoint-selection results, not final test estimates. DistilBERT per-class metrics and confusion matrix are retained in [acceptance](../reports/manifests/m6/acceptance.json). Genuine [loss](../reports/figures/m6/distilbert_loss.png), [accuracy](../reports/figures/m6/distilbert_accuracy.png) and [comparison](../reports/figures/m6/validation_comparison.png) plots come from actual recorded results. Online dropout-enabled training measurements and eval-mode validation measurements have different semantics.

## Offline deployment, integrity and preservation

The trusted model was promoted to `saved_models/bert_sentiment_model/`. Its six-file inventory comprises config.json, model.safetensors (267,835,644 bytes), tokenizer.json, tokenizer_config.json, special_tokens_map.json and vocab.txt. [Deployment evidence](../reports/manifests/m6/deployment.json) records exact sizes/hashes. Weight SHA-256 is `dfd3e36658e9dd55f8af84e5c3d9d902dca3df8a52c45c3f028127788aac0e67`. Only safe weights were loaded, with local_files_only, remote code disabled, CPU eval/no_grad and canonical labels 0/1/2. Tokenization matches exported reference IDs/masks; probabilities are finite, normalized and ordered. Both export acceptance and an independent deployed-copy reload matched reference predictions within atol=1e-5/rtol=1e-4; maximum absolute difference **3.026798367500305e-09**. Confidence remains uncalibrated.

The shared artifact manifest adds DistilBERT and its metadata through metadata_by_model, retaining the M5 snapshot and all recurrent records. The RNN-owned model_metadata.json is deliberately preserved; distilbert_metadata.json supplies the new model's actual provenance. Original sources and all frozen M3, RNN and BiLSTM payloads/checkpoints/history match accepted hashes; [preservation evidence](../reports/manifests/m6/preservation.json) records these checks. No large weights, private datasets or archives are committed/uploaded to GitHub.

## Notebook, checks and delivery

Academic Part 7 now includes actual training history/runtime, selection, all validation metrics, per-class results, confusion matrix, safe artifact evidence, curves, the three-model comparison and four theoretical answers. Parts 1â€“6 remain implemented and are re-executed in artifact mode. [Notebook execution evidence](../reports/manifests/m6/notebook.json) records all code-cell counts and zero errors. The external training notebook remains the prepared source, not a fabricated executed Colab notebook; the receipt-authenticated export is the actual GPU evidence.

Focused offline transformer tests: **7 passed**. Lightweight regression: **121 passed, 17 deselected**. Deployed full-model CPU reload and preservation checks passed separately; synthetic tests are not substituted for real artifact acceptance. Final local checks and actual commands are recorded in [verification](../reports/manifests/m6/verification.json). Exact final commit and CI links are recorded in PR #6 and the delivery response, avoiding a self-referential commit hash in this file.

M6 is complete subject to successful final exact-head CI recorded in delivery. M7 may be proposed after review, but requires explicit human authorization. PR #6 must not be merged by this task. Historical unavailable rendered-PDF review remains unchanged; no academic source mapping is invented.
