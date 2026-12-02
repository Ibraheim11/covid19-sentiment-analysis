# M5 BiLSTM acceptance report

Author: AI Engineer : Ibrahem Ashraf Shaldoum
Date: 2026-12-03 (Africa/Cairo)

## Outcome and protocol

Full local CPU training completed successfully in the authorized resumed M5 execution. Existing implementation, preflight and five-epoch synthetic smoke evidence were reused. No previous full BiLSTM run or active Python process was found. The accepted M4 main baseline is `0b932a9d3727e74dd484f32c92a921bb553f5b6c`.

The approved 2,667,267-parameter BiLSTM uses a masked 20,000 ط£â€” 128 embedding, 64 LSTM units per direction with concatenation, two 0.3 dropout layers, Dense(64, ReLU) and three-softmax. Adam 0.001, sparse categorical crossentropy, seed 42 and batch 64 were unchanged. Maximum 10 epochs, minimum five and patience two use full-validation macro F1 with earliest exact ties. The recurrent protocol is shared with M4.

Every epoch covered all **32,687 training rows** and **4,086 validation rows**, including a final training batch of 47. Actual completed epochs: **5**; selected epoch: **2**. Epoch training/validation time totals **207.156 seconds**; training session including selection/export **221.500 seconds**. Sampled peak process RSS: **549.1 MiB**. Sampling is not an OS-enforced peak-memory guarantee. Hardware/dependency and exact configuration provenance remain in the run files; source commit plus source file digests identify the dirty pre-commit training tree honestly.

## Validation comparison

| Metric | Accepted RNN | BiLSTM |
|---|---:|---:|
| Accuracy | 0.774841 | 0.835047 |
| Macro precision | 0.764523 | 0.836649 |
| Macro recall | 0.736178 | 0.813248 |
| Macro F1 | 0.745415 | 0.822607 |
| Weighted F1 | 0.771418 | 0.833996 |
| Loss | 0.582044 | 0.470007 |

BiLSTM macro F1 increased by 7.719 percentage points on this shared validation partition. This is validation selection evidence, not final test performance. Later epochs' overfitting remains visible in genuine histories and curves; no retuning occurred. Fixed label order is Negative, Neutral, Positive. Per-class scores/support and the confusion matrix are in the [acceptance record](../reports/manifests/m5/acceptance.json).

## Artifacts and preservation

The local ignored `saved_models/lstm_model.keras` SHA-256 is `4d4dde6e0881f84e67edf65b276112b31c9c7cda36781704b7b315622f4be377`. Trusted CPU reload maximum absolute probability difference: **0.0**. Export checks include finite normalized three-class probabilities, shapes, architecture, selected checkpoint, complete sample coverage and payload hashes. The shared manifest extends the accepted RNN entries without changing their payloads; its original M4 manifest is retained byte-for-byte. All 35 accepted M4 payloads, frozen M3 payloads and the three immutable source size/hash checks passed before and after training. No weights or datasets were uploaded.

[Run history](../reports/runs/bilstm-m5-cpu-seed42/history.json), [run configuration](../reports/runs/bilstm-m5-cpu-seed42/run_config.json), [run artifact manifest](../reports/runs/bilstm-m5-cpu-seed42/artifact_manifest.json), [saved bundle manifest](../saved_models/artifact_manifest.json) and [preservation record](../reports/manifests/m5/preservation.json) provide reproducibility evidence. Weights/checkpoints and shared tokenizer pickles remain local/ignored; a clone needs a separately authorized trusted artifact transfer. The bundle is recurrent-only and is not the final three-model freeze.

## Verification and boundaries

Focused recurrent/bundle tests: **21 passed**, including BiLSTM architecture/masking/gradients, optimizer/dropout interruption recovery versus uninterrupted training, complete synthetic coverage, final-data rejection, bundle preservation and RNN regressions. Lightweight suite: **117 passed, 14 deselected**. Compileall, pip check, project links/147 stable requirement IDs and original-source checks passed. [Local test record](../reports/manifests/m5/local_tests.json) records commands and the initial historical-temp-directory setup failure, resolved using a new workspace basetemp. Keras/NumPy copy-keyword deprecation warnings did not fail tests.

Commands used: `python -m scripts.train_bilstm integrity`, `python -m scripts.train_bilstm train`, `python -m scripts.verify_bilstm_artifacts`, `python -m scripts.execute_m5_notebook`, `python -m scripts.check_project --sources`. The notebook executes Parts 1أ¢â‚¬â€œ6 in verified loaded-artifact mode, names the real run, verifies hashes/reload and displays actual history, curves, validation comparison and the three Part 6 theoretical answers. Notebook execution passed: 13 code cells, 27 total cells, sequential execution counts, no errors, aggregate/synthetic textual outputs; see the [notebook record](../reports/manifests/m5/notebook.json).

No internal/external test evaluation, transformer work, downloads, dependency reinstall or system changes occurred. M5 PR merge and M6 remain unauthorized. PDF rendered-page verification remains unavailable as documented historically; no new academic source claims are made. Git/PR/exact-head CI outcome is reported separately after the final feature commit.
