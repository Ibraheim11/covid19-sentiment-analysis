# M4 acceptance report

Author: AI Engineer : Ibrahem Ashraf Shaldoum

Date: 2026-12-02 (Africa/Cairo). Local M4 gates: **PASS**. [PR #4](https://github.com/Ibraheim11/covid19-sentiment-analysis/pull/4) targets main and must remain unmerged. Exact-head remote CI evidence is supplied at delivery and in the [CPU workflow runs](https://github.com/Ibraheim11/covid19-sentiment-analysis/actions/workflows/ci.yml); manual dispatch is accepted when PR registration is unavailable.

## M3 integration and authorized route

The M4 instruction accepted M3 technical/data verification and exact-head manual CI run 46935318570 at `99b50a57eaf19ef4a07d5ae8ce986f5ed4c02c76`. GitHub REST returned mergeable=true/clean and GraphQL MERGEABLE/CLEAN; the connector's false flag contradicted those authoritative responses. No actual conflict or missing required-check blocker was reported by GitHub. The connector's internal stale/normalization mechanism is unavailable, so none is claimed proven. Protection/rules APIs returned HTTP 403 explicitly stating that this private repository's plan does not enable the feature; repository metadata confirmed private, non-archived and write/admin access. Normal merge with the expected-head guard succeeded without admin/bypass flags, protection changes, review-state changes, close/reopen or force-push. Local main safely fast-forwarded to **8e298a1b7750eec08c3fc79efd50dd8c3b5dd9d7**; previous branches/history remain intact.

Colab GPU remained preferred, but no approved external session or transfer was available. Actual local preflight found Python 3.11.18, TensorFlow 2.20.0, Keras 3.15.1, NumPy 2.2.6, four physical/eight logical CPU cores, 2,228 MiB available RAM and 170.8 GiB free disk. A real synthetic smoke run used about 496 MiB sampled peak RSS with approximately 0.031 seconds median steady batch time; it was not final data or a performance guarantee. After these results, the user explicitly authorized **full local CPU training on all frozen train/validation rows**, 5–10 epochs, without test evaluation. No data transfer, package reinstall or GPU/system setup occurred.

## Implementation and full run

The lazy [factory](../src/models/rnn.py), shared [training protocol](../src/training/protocol.py), [input boundary](../src/training/inputs.py) and [runner](../src/training/recurrent.py) implement integer input (28,), Embedding(20000,128,mask_zero=True), SimpleRNN(64), Dense(64,relu), Dropout(0.3), Dense(3,softmax). Actual summary: **2,576,707 trainable parameters**, zero non-trainable parameters. Adam lr=0.001; sparse categorical crossentropy; batch=64; seed=42; max=10/min=5; patience=2. Batch32 is permitted only with recorded resource fallback evidence and was not used.

Run: `reports/runs/rnn-m4-cpu-seed42`, evidence_mode=final_training, training source commit `f3cb6d1` (full SHA in run config), clean tracked source at launch. The accepted [M3 manifest](../reports/manifests/8cedeef950f6321e6af476df49746cb979ffa9eafbed20105d3f8a810be8d704/dataset_manifest.json), shared artifacts, tensor and ID-order hashes were verified. Only training/validation tensors and IDs enter the runner. No resplit, cleaning, tokenizer/encoder fitting, eligibility change or internal/external evaluation occurs. Held-out integrity checks hash bytes without parsing test labels.

**Five epochs completed**, every epoch covering **32,687 unique training rows**, **4,086 validation rows**, 511 training batches and final partial batch of **47**. Batch losses/accuracies are sample-weighted with training dropout enabled; validation is full-partition inference. Validation macro F1 selects strictly improving checkpoints; ties retain the earliest. Non-improvement patience was exhausted before five, so the minimum-epoch gate correctly continued through epoch 5, then stopped. Selected epoch: **1**, distinct from completed epochs: **5**.

| Epoch | Train loss | Val loss | Train accuracy | Val accuracy | Val macro F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.718029 | 0.582044 | 0.695751 | 0.774841 | 0.745415 |
| 2 | 0.383581 | 0.632695 | 0.863065 | 0.769212 | 0.743243 |
| 3 | 0.196748 | 0.778386 | 0.933246 | 0.732746 | 0.710232 |
| 4 | 0.090064 | 0.932786 | 0.970875 | 0.747675 | 0.723614 |
| 5 | 0.050843 | 1.163639 | 0.983418 | 0.757954 | 0.729727 |

Exact values are in [real history](../reports/runs/rnn-m4-cpu-seed42/history.json). Selected full-validation metrics: accuracy **0.774841**, macro precision **0.764523**, macro recall **0.736178**, macro F1 **0.745415**, weighted F1 **0.771418**, loss **0.582044**. Per-class F1 is Negative 0.786493 / Neutral 0.632102 / Positive 0.817649, support 1531/761/1794. These are validation results, not final benchmark metrics. Rising validation loss despite improved training fit indicates overfitting; no retuning was performed after this observation.

Recorded epoch duration totals **90.093 seconds**; sampled process RSS peak **559.8 MiB** (sampling is not an OS high-water guarantee). Hardware, exact configuration, source/dependency identities, per-epoch coverage digests, optimizer iterations and dropout RNG state are preserved. Atomic epoch checkpoints retain resumable optimizer state, history and selection state. Epoch-1 best and epoch-5 latest checkpoints remain private under the run's ignored `checkpoints/`. Recovery tests interrupt after epoch 2 and verify resumed versus uninterrupted predictions; cross-platform/version bitwise continuation is not promised.

## Artifacts, notebook and integrity

The [acceptance record](../reports/manifests/m4/acceptance.json) binds real run/artifact/curve hashes and full coverage. `saved_models/rnn_model.keras` is locally exported and ignored. SHA-256: **262f3c4147246b189d6ac38568115d63bf83b195cde3ba29b735011bcbce8359**. The selected checkpoint, export and trusted offline CPU reload agree on synthetic encoded probes with **maximum absolute difference 0.0**, fixed tolerance atol=1e-5/rtol=1e-4, finite normalized probabilities and label order Negative/Neutral/Positive.

Readable [model metadata](../saved_models/model_metadata.json), [artifact manifest](../saved_models/artifact_manifest.json), [history](../saved_models/rnn_history.json) and [validation metrics](../saved_models/rnn_validation_metrics.json) are saved. The bundle is complete for M4 RNN only; freeze_digest remains null and it is not an M7 all-model freeze. Shared M3 encoder/tokenizer/sequence bytes remain unchanged. Model weights, checkpoints and private data stay out of Git and are not uploaded/released.

Real [accuracy](../reports/figures/m4/rnn_accuracy.png), [loss](../reports/figures/m4/rnn_loss.png) and [validation macro F1](../reports/figures/m4/rnn_macro_f1.png) curves were generated from hash-verified history and visually inspected. [Notebook](../notebooks/sentiment_analysis.ipynb) Part 5 loads verified named artifacts, displays actual architecture/history/validation/saving evidence, explains sequence processing, vanishing gradients and why LSTM may preserve longer dependencies, and does no training in artifact mode. All **11 code cells / 23 total cells** executed without error outputs; only synthetic probes and aggregate results are displayed.

All **17 frozen M3 payload hashes** plus accepted manifest/validation hashes and the original PDF/train/test source sizes/SHA-256 match before/after M4. [Integrity record](../reports/manifests/m4/frozen_integrity.json). External/internal tests remain reserved for M7; 147 requirements and 25 decisions are preserved.

## Verification and reproducibility

Local: **126 tests passed** including all existing compatibility tests and M4 synthetic tests. Foundation-only selection: **115 passed**, 11 compatibility cases excluded. M4 targeted selection: **16 passed**, including real architecture/masking, finite gradients, probabilities, serialization, interrupt/resume, minimum-five gate, ties, complete partial batches and test-data isolation. Keras emits NumPy copy-keyword deprecation warnings; finite/parity checks pass. CI runs synthetic data only in separate lightweight and TensorFlow CPU jobs; no private data or full fitting enters CI.

From the repository root, reuse `.venv`:

```powershell
& '.\.venv\Scripts\python.exe' -m scripts.train_rnn integrity
& '.\.venv\Scripts\python.exe' -m scripts.train_rnn prepare
& '.\.venv\Scripts\python.exe' -m scripts.train_rnn preflight
& '.\.venv\Scripts\python.exe' -m scripts.train_rnn smoke --run-dir '.runtime/m4-smoke-new'
```

Full-run command, only under the user's recorded local CPU authorization and with a new run directory (do not overwrite this accepted run):

```powershell
$env:PYTHONHASHSEED='42'
& '.\.venv\Scripts\python.exe' -m scripts.train_rnn train --inputs 'data/processed/8cedeef950f6321e6af476df49746cb979ffa9eafbed20105d3f8a810be8d704/m4_training_inputs' --inputs-sha256 142415ae23e0ad53c0f1c86f0abd815cd55afca2c45408be5bb4ee6e34b396ff --run-dir 'reports/runs/rnn-m4-cpu-seed42-new' --runtime local_cpu --authorize-local-cpu --acknowledge-durable-storage
```

Resume adds `--resume` with the same source commit/configuration/run directory. External execution is optional and remains separately permission/runtime-gated: clone the reviewed source, transfer only approved staged train/validation inputs after explicit destination/data-use approval, verify exact dependencies/GPU/durable storage, then invoke the same runner with `--runtime external_gpu --acknowledge-transfer-permission --acknowledge-durable-storage`. No external transfer is necessary for the completed CPU run. Later external artifacts require trusted manifest hashes and local `scripts.train_rnn accept` before promotion.

Branch: `feature/m4-simple-rnn`. PR and exact-head CI are verified at delivery; do not merge M4 or start M5. Local M4 training/artifact gates are complete; M5 requires separate explicit approval. This report does not claim final test quality, GPU readiness or completion of later models.
