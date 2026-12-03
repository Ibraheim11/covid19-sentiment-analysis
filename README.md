# COVID-19 Sentiment Analysis

Author: **AI Engineer : Ibrahem Ashraf Shaldoum**

An academic NLP project to compare Simple RNN, Bidirectional LSTM and DistilBERT on COVID-19 Twitter sentiment, then serve saved models through a Streamlit application.

**Status: M3 accepted and merged; M4 Simple RNN fully trained and CPU-verified on `feature/m4-simple-rnn`.** The RNN completed five epochs on all frozen training rows and selected epoch 1 by validation macro F1 (0.7454; validation accuracy 0.7748). Notebook Parts 1–5 are executed. BiLSTM, DistilBERT, final test evaluation and the app remain later milestones. The repository remains private; see the [M4 acceptance report](docs/m4_acceptance_report.md) and historical [M3 report](docs/m3_acceptance_report.md).

## Assignment and classes

The original local `NLP Assignment.pdf` is the academic authority. It is intentionally excluded from Git. The requirements register contains 147 stable entries: 126 mandatory, 14 optional and seven recommended. All 17 theoretical entries and nine submission artifact categories have planned deliverables. The optional Simple RNN is adopted project scope; its academic classification remains Optional.

Classes and label IDs: **Negative=0, Neutral=1, Positive=2**. Extremely Negative maps to Negative and Extremely Positive to Positive; Neutral remains Neutral. This exact mapping is explicit project instruction. Rendered PDF mapping entries were not verified; acceptance does not erase that limitation.

## Planned system and models

A single modular Python project will share source validation, stable identities, leakage controls, partition manifests, metric logic and artifact contracts. Recurrent models use a common negation-preserving cleaning pipeline and a training-only Keras tokenizer. DistilBERT uses preserved original text and its own tokenizer. Training scripts and the academic notebook will orchestrate shared modules rather than duplicate them.

| Model | Architecture and status |
|---|---|
| Simple RNN | Embedding 128 -> SimpleRNN 64 -> Dense 64 -> Dropout -> three-class softmax; M4 trained/CPU verified |
| BiLSTM | Embedding 128 -> BiLSTM 64 per direction -> Dropout -> Dense 64 -> Dropout -> three-class softmax |
| DistilBERT | distilbert-base-uncased, AutoTokenizer/AutoModelForSequenceClassification, three labels, maximum token length 128 |

Recurrent final training is planned for 5-10 completed epochs, batch 64 or 32, Adam and sparse categorical crossentropy, with a minimum-five-epoch stop guard. Validation macro F1 chooses checkpoints; all models/configurations freeze before final internal/external evaluation. No final test feedback may drive retuning.

The future app will use verified local saved artifacts, CPU inference and one memory-bounded selected worker. It will not train or download models/NLTK resources during ordinary inference.

## Local dataset prerequisites

Obtain permission-appropriate copies independently and place these files in the project root:

- `NLP Assignment.pdf`
- `Corona_NLP_train.csv`
- `Corona_NLP_test.csv`

These files are not included in Git or the remote baseline. Preserve original bytes; do not rename/move/overwrite them as a setup shortcut. The observed CSVs have 41,157 development and 3,798 external test rows, six columns and required ISO-8859-1 loading. Required model fields are OriginalTweet/Sentiment, renamed Text/Label.

| Local source | Bytes | Expected SHA-256 |
|---|---:|---|
| NLP Assignment.pdf | 71,562 | `e2b081c7c0098637d687f35a7878936b34bf81e15819bc27829334258fc2c1d0` |
| Corona_NLP_train.csv | 10,500,262 | `684ff5f7382c7de2a3beb06fdc8d15520ab982f08b8124254b0c62586d146915` |
| Corona_NLP_test.csv | 1,002,494 | `73ae36853128f9013c1c44b219ffe61aa7c6b8bc643b1566f97564a454a42dd2` |

The M2 whitespace stage retains **41,143** representatives. M3 retains **40,858** after 34 cleaned-empty, 5 conflicting-label, 14 external-overlap and 232 additional duplicate excess exclusions. All **3,798** external records remain, including two explicit recurrent cleaned-empty statuses.

## Windows CPU installation and verification

Use 64-bit **CPython 3.11.18** and verify available RAM/disk before setup. Run from the repository root in PowerShell; quote paths containing `&`. Installation uses PyPI and the [official PyTorch CPU index](https://pytorch.org/get-started/locally/). [TensorFlow native Windows](https://www.tensorflow.org/install/pip) runs on CPU. Do not add CUDA packages or change global Python settings.

```powershell
& '<verified-python-3.11.18.exe>' -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip --version
& '.\.venv\Scripts\python.exe' -m pip install -r requirements-dev.txt
& '.\.venv\Scripts\python.exe' -m pip check
& '.\.venv\Scripts\python.exe' -m scripts.provision_nltk
& '.\.venv\Scripts\python.exe' -m scripts.provision_nltk --check
& '.\.venv\Scripts\python.exe' -m pytest -m 'not compatibility' -q
& '.\.venv\Scripts\python.exe' -m scripts.check_environment
& '.\.venv\Scripts\python.exe' -m scripts.check_project --sources
```

`requirements.txt` pins the complete installed Windows CPU application dependency closure. `requirements-dev.txt` includes that manifest and pins notebook, visualization, training utilities and test dependencies. `requirements-ci.txt` installs the synthetic foundation/data/NLP/split test closure without TensorFlow, PyTorch or NLTK resource downloads. The sanitized [dependency provenance](reports/manifests/environment/dependencies.json) records actual versions and wheel hashes/official source URLs. These are verified Windows locks; another OS or external GPU runtime requires its own compatibility gate.

Run setup once with network access. The only provisioned NLTK packages are `stopwords`, `wordnet` and `averaged_perceptron_tagger_eng`; their [manifest](reports/manifests/environment/resource_manifest.json) records licenses, IDs and file hashes. `--check` is offline and fails on missing/changed files. No `punkt` or optional multilingual resource is needed by the approved design. Runtime modules never provision resources.

`check_environment` runs common libraries, TensorFlow/Keras, PyTorch/Transformers, NLTK and Streamlit in sequential subprocesses, recording sampled RSS and elapsed time. Its models/vocabulary are tiny synthetic compatibility fixtures, created locally and removed afterward. Hugging Face checks run offline using safe weights. Detailed local logs stay under ignored `.runtime`; sanitized results are in [compatibility evidence](reports/manifests/environment/compatibility.json). To run the five compatibility cases through pytest instead, set `$env:RUN_COMPATIBILITY='1'` and run `& '.\.venv\Scripts\python.exe' -m pytest -m compatibility`; they are opt-in and excluded from lightweight CI.

`configs/base.json` contains relative paths, canonical labels, schema, seed and input bounds. Imports do not create directories, import frameworks or download resources. Call `initialize_run(config, framework='tensorflow')` or `framework='torch'` explicitly in the selected process; set `PYTHONHASHSEED=42` **before** launching Python. Numerical parity across platforms/framework versions is not guaranteed.

The approved directory layout exists locally, including empty future output directories. Empty directories are not Git artifacts. Dataset discovery uses one explicit root/raw location and verifies bytes, with no automatic copy or fallback. Originals remain at root; M2 uses verified root sources and writes provisional views only under ignored `data/processed`. No duplicate raw copies are needed.

## M2 data audit and notebook

Reuse the existing environment and permission-appropriate root sources:

```powershell
& '.\.venv\Scripts\python.exe' -m scripts.audit_data
& '.\.venv\Scripts\python.exe' -m scripts.execute_m2_notebook
& '.\.venv\Scripts\python.exe' -m pytest -m 'not compatibility' -q
& '.\.venv\Scripts\python.exe' -m scripts.check_project --sources
```

The pipeline verifies strict ISO-8859-1 CSV field content against pandas, selects Text/Label before missing removal, preserves raw text, quarantines whole conflicting groups, excludes external-input overlap and collapses agreeing groups to their minimum original ordinal. The external input interface has no labels. The actual development count is 41,157 -> 41,143; class counts are Negative 15,391 / Neutral 7,710 / Positive 18,042. All 3,798 external inputs are retained, without external class-driven decisions.

[Executed notebook](notebooks/sentiment_analysis.ipynb): all five implemented code cells execute with the project interpreter; source previews are explicitly redacted. It covers loading, head/shape/info, selection/labels, EDA and all three Part 1 questions. This partial M2 notebook is not the final M9 academic submission. Its user-requested filename supersedes the historical planned filename; only one academic notebook is created.

[Aggregate statistics](reports/manifests/ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e/aggregate_statistics.json), [M2 manifest](reports/manifests/ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e/dataset_manifest.json) and [five 220-dpi figures](reports/figures/ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e) preserve historical M2 evidence. Raw/eligible texts, external inputs, exclusions, identity payloads and full group lineage stay under ignored `data/processed/<dataset_id>`.

## Reproduce M3 locally

Reuse the verified environment and offline NLTK resources. From the repository root:

```powershell
& '.\.venv\Scripts\python.exe' -m scripts.prepare_m3 --fresh
& '.\.venv\Scripts\python.exe' -m scripts.verify_m3
& '.\.venv\Scripts\python.exe' -m scripts.execute_m3_notebook
```

The [final M3 manifest](reports/manifests/8cedeef950f6321e6af476df49746cb979ffa9eafbed20105d3f8a810be8d704/dataset_manifest.json) binds the fixed cleaner/resources, common splits, artifacts and private lineage. Training/validation/internal-test sizes are **32,687 / 4,086 / 4,085**. Only training fits LabelEncoder and Keras Tokenizer: 34,395 unique training tokens, cap 20,000, pad 0, OOV 1, recurrent length 28, post padding/truncation. The two generated pickles remain ignored under `saved_models`; readable sequence settings and aggregate provenance are tracked. Never load arbitrary pickles.

The notebook executes Parts 1–4 using synthetic preprocessing examples and aggregate real-data evidence. The bounded character 5-gram near-duplicate audit is audit-only; comparison limits and index saturation leave residual approximate/semantic overlap risk. Future DistilBERT uses unchanged raw text and the common sample IDs/splits, with max_length=128. No TF-IDF, sentiment training or transformer download occurs in M3.

## M4 RNN training and verified artifacts

The [M4 report](docs/m4_acceptance_report.md), [acceptance record](reports/manifests/m4/acceptance.json), [real history](reports/runs/rnn-m4-cpu-seed42/history.json) and [saved artifact manifest](saved_models/artifact_manifest.json) record the genuine CPU run. After resource/smoke evidence, the user authorized local CPU full training. Five epochs used all 32,687 training and 4,086 validation rows; each epoch retained the partial final batch. Epoch 1 was selected by full-validation macro F1. Neither test partition was evaluated. Rising validation loss is recorded without retuning.

`saved_models/rnn_model.keras` and resumable checkpoints are local and ignored. A clone contains verified metadata/history/curves, not model weights. Obtain the trusted project-generated RNN payload through a separately approved private transfer, verify its expected SHA-256 from the manifest, and place it under `saved_models`; no download is automatic. Shared M3 artifacts must match their unchanged hashes. No weights or datasets were uploaded during M4.

```powershell
& '.\.venv\Scripts\python.exe' -m scripts.train_rnn integrity
& '.\.venv\Scripts\python.exe' -m scripts.train_rnn prepare
& '.\.venv\Scripts\python.exe' -m scripts.train_rnn preflight
& '.\.venv\Scripts\python.exe' -m scripts.train_rnn smoke --run-dir '.runtime/m4-smoke-new'
& '.\.venv\Scripts\python.exe' -m scripts.execute_m4_notebook
```

The executed notebook uses verified loaded artifacts and does not retrain. Full fitting and resume commands, runtime authorization boundaries and trusted CPU acceptance are in the M4 report. `requirements-rnn-ci.txt` adds a dedicated TensorFlow CPU synthetic job; the lightweight job remains framework-free. Neither CI job fits private data or performs full sentiment training.

## Documentation navigation

- [Agent and milestone rules](AGENTS.md)
- [Academic requirements](docs/assignment_requirements.md) and [per-ID implementation/verification matrix](docs/requirements_traceability_matrix.md)
- [Dataset audit](docs/dataset_audit.md), [accepted planning decisions](docs/preliminary_decisions.md) and [remaining conditions](docs/risks_and_open_questions.md)
- [M0-A acceptance history](docs/m0a_acceptance_report.md), [closure evidence](docs/m0a_closure_report.md), [M0-B design acceptance](docs/m0b_acceptance_report.md) and [final baseline audit](docs/m0_baseline_acceptance_report.md)
- [System architecture](docs/system_architecture.md), [planned repository ownership](docs/repository_structure.md), [data contracts](docs/data_pipeline_design.md) and [NLP pipeline](docs/nlp_preprocessing_design.md)
- [Model training](docs/model_training_design.md), [cloud recovery/transfer](docs/cloud_training_workflow.md) and [dependency verification](docs/dependency_environment_strategy.md)
- [Evaluation](docs/evaluation_protocol.md), [artifact contract](docs/model_artifact_contract.md), [Streamlit inference](docs/inference_streamlit_design.md) and [academic notebook](docs/notebook_design.md)
- [Tests](docs/test_strategy.md), [security/privacy/reliability](docs/security_privacy_reliability.md), [Git/CI/Docker plan](docs/git_ci_docker_strategy.md), [roadmap](docs/implementation_roadmap.md) and [milestone acceptance criteria](docs/milestone_acceptance_criteria.md)

Detailed `docs/environment_audit.md` stays local and ignored because it contains machine/user-directory specifics. It is not supplied in a clone. Its pre-baseline SHA-256 is recorded in the final audit without publishing its contents. Relevant constraints are retained in the tracked acceptance/design summaries. Historical local evidence in other reports is preserved; this repository must remain private and needs a new privacy/rights review before any future public release.

## Roadmap and milestone boundaries

| Milestone | Intended outcome |
|---|---|
| M0-A / Closure | Accepted requirements, data/environment evidence and leakage-policy simulation |
| M0-B | Accepted architecture, contracts, traceability and implementation plan |
| M0-C | Accepted documentation baseline preserved on main |
| M1 | Foundation and actual dependency/runtime compatibility |
| M2 | Verified source validation, whitespace eligibility, aggregate EDA and executed Part 1 notebook |
| M3 | Fixed NLP preprocessing, final eligibility, shared splits and train-only tokenization |
| M4 / M5 / M6 | Genuine full RNN / BiLSTM / DistilBERT training and CPU artifact acceptance |
| M7 | Freeze all models, evaluate internal/external tests separately and compare |
| M8 | CPU Streamlit integration, memory/offline acceptance and optional Docker |
| M9 | Fully executed notebook, nine deliverable categories and final packaging |

Installation and verification commands appear above. Future training: use approved Colab GPU sessions, Kaggle fallback, permission-checked data transfer, verified manifests and durable checkpoints. Future deployment: provision resources/artifacts explicitly, verify CPU reload and run the later Streamlit app offline. Training and deployment remain later milestones.

## Reproducibility and limits

Immutable source hashes, canonical sample/group IDs, seed 42, fixed resources, common group-stratified target 80/10/10 partitions, training-only vocabulary fitting, run/environment/config manifests and artifact hashes will support reproducibility. Group constraints may prevent exact target ratios. Fixed seeds do not guarantee bitwise GPU determinism.

The audited host had four physical/eight logical CPU cores, 7.80 GiB usable RAM and approximately 0.97 GiB free at sampling, plus a 4 GiB GPU. These historical observations do not prove current available RAM or GPU usability. M1 CPU framework/API results are recorded separately in its acceptance report; they do not verify external GPU compatibility. WSL discovery was denied. External GPU availability, session duration and data-use/upload permissions are unverified. Final sentiment-model training/artifact acceptance, evaluation and actual-app memory acceptance remain future gates. No accuracy, timing or architecture-win claim is made.

## Data and model distribution policy

Ignore raw/processed data, assignment PDF, credentials/local settings, model weights/checkpoints/caches and generated archives. Keep sources local and intact. The initial main baseline contains reviewed documentation/rules/ignore policy; M1 foundation changes are reviewed separately through a pull request.

Future large models belong in a trusted, checksum-verified permission-appropriate archive/release rather than direct Git commits. Raw data or model publication requires the appropriate rights and explicit action authorization. Pickles must be trusted project-generated artifacts; never load arbitrary uploaded bundles. Final submission must remain runnable with separately supplied verified weights and honest run provenance.

**Stop after M7. Do not merge its PR or start M8 without explicit human approval.**

## M5 BiLSTM training and verified artifacts

The [M5 report](docs/m5_acceptance_report.md) and [acceptance record](reports/manifests/m5/acceptance.json) document the genuine full CPU run on the unchanged M3 splits. The executed notebook Part 6 loads verified artifacts without retraining, shows actual validation metrics and learning curves, and answers the LSTM theory questions. Neither test partition has been evaluated.

The local ignored `saved_models/lstm_model.keras` is bound to the extended [bundle manifest](saved_models/artifact_manifest.json); accepted RNN and shared M3 payloads remain unchanged. Weights and datasets were not uploaded. Use only separately supplied trusted payloads whose hashes match the manifests. Commands: `python -m scripts.train_bilstm integrity`, `python -m scripts.verify_bilstm_artifacts`, `python -m scripts.execute_m5_notebook`. Full training has already completed and should not be repeated; checkpoint resume requires the identical recorded source/configuration/dependencies. CI uses synthetic data only.

## M6 DistilBERT: accepted trained artifacts

The [M6 report](docs/m6_acceptance_report.md) records genuine three-epoch Colab Tesla T4 fine-tuning on all 32,687 training and 4,086 validation rows. The original export receipt and full inventory passed verification before trusted offline CPU acceptance. Epoch 3 was selected: validation accuracy **0.912628**, macro F1 **0.903800**, compared with BiLSTM **0.822607** and RNN **0.745415**. These are validation results; neither held-out partition has been evaluated.

The accepted safe model/tokenizer reside locally in `saved_models/bert_sentiment_model/`; large weights and private data remain excluded from Git. Offline CPU reference probability difference is **3.03e-9**. The executed [academic notebook](notebooks/sentiment_analysis.ipynb) includes actual history, metrics, theory, curves and artifact evidence. [Deployment inventory](reports/manifests/m6/deployment.json), [receipt](reports/manifests/m6/export_receipt.json) and [comparison](reports/manifests/m6/validation_comparison.json) provide reproducible evidence. Colab dependency repairs are documented separately as user-provided testimony in the report. No local retraining or dependency reinstall occurred.

M6 integration was subsequently authorized and completed in M7; its historical implementation/evidence is preserved.

## M7 frozen evaluation

The [M7 report](docs/m7_acceptance_report.md), [non-circular freeze](reports/evaluation/m7/freeze_manifest.json) and [comparison CSV](reports/evaluation/m7/model_comparison.csv) record genuine first evaluation of all three accepted models. All 23,649 model/record combinations are accounted for: 23,645 valid predictions and four explicit recurrent cleaned-empty failures. The user confirmed retaining rejection; recurrent external scores are conditional on 3,796/3,798 records and the complete recurrent external benchmark remains incomplete. DistilBERT and all internal tests have complete coverage.

| Model | Internal macro F1 | External macro F1 | External coverage |
|---|---:|---:|---:|
| rnn | 0.741401 | 0.733774 (conditional) | 3,796/3,798 |
| bilstm | 0.813889 | 0.811531 (conditional) | 3,796/3,798 |
| distilbert | 0.900943 | 0.895440 | 3,798/3,798 |

**DistilBERT is the deployment default selected using validation macro F1 before test exposure.** Test outcomes do not change selection. The executed [notebook](notebooks/sentiment_analysis.ipynb) includes actual metrics, classification reports, six confusion matrices, comparison figures, Neutral-class error analysis, latency, size and saved-artifact evidence. [Summary](reports/evaluation/m7/summary.json) indexes the genuine aggregates; [final artifact inventory](reports/evaluation/m7/final_artifact_manifest.json) binds the freeze while preserving the accepted M6 inventory.

Evaluation used separate sequential offline CPU processes with trusted artifacts, no gradients, fixed preprocessing/tokenizers and bounded batches. `scripts/evaluate_models.py` owns freeze/evaluation contracts; first-result files are preserved locally. Do not retrain, retune or repeat held-out inference to improve scores. `scripts/summarize_m7.py` and `scripts/execute_m7_notebook.py` load preserved evidence; they do not run held-out inference. Private predictions, datasets, weights and archives stay excluded from Git. No Streamlit deployment is claimed. Stop after M7; M8 and M7 PR merge require explicit authorization.

## M8 — Offline Streamlit application (WARN: visual acceptance pending)

Run the existing pinned environment with `python -m streamlit run app.py`, then open `http://127.0.0.1:8501`. The app requires the trusted local `saved_models/` bundle and verified offline NLP resources described above; large models and datasets are deliberately excluded from Git. Ordinary startup does not load a model or read raw datasets. DistilBERT remains the validation-selected default.

The application displays sentiment, confidence and all three probabilities, with model comparison, model information and about pages. One serialized spawned CPU worker loads the selected model; switching reaps the previous worker. Inference workers disable outbound connections. Model/provenance hashes, input limits, explicit errors and calibrated memory admission protect the serving path. Confidence is uncalibrated; English is recommended and sarcasm/domain shifts can reduce reliability. No prediction history is saved.

Existing host calibration measures approximately 760 MiB RNN, 762 MiB BiLSTM and 574 MiB DistilBERT peak worker RSS. Loading requires available RAM of calibrated peak × 1.25 + 256 MiB. Profiles are pinned to runtime and freeze; a different environment needs explicit controlled calibration using the reviewed `scripts/calibrate_inference.py` workflow and a new evidence destination, never an automatic app download or setup action. Memory admission estimates headroom; it does not reserve OS memory. Existing profiles and acceptance should not be overwritten merely to rerun checks.

[Acceptance report](docs/m8_acceptance_report.md) and [visual manifest](reports/manifests/m8/visual_acceptance.json) record eight genuine desktop/mobile screenshots, original SHA-256 hashes and reviewed results. All three desktop predictions include probabilities; input errors and the external coverage warning are visible. Mobile analyzer emulation shows 390 ? 844. Minor comparison Status-column truncation remains; its complete coverage warning is readable. Static captures do not establish sidebar interaction, all rendered navigation pages, browser version/zoom or whole-page overflow.

Nine synthetic runtime predictions and real-model AppTest passed; calibration is reused. The [academic notebook](notebooks/sentiment_analysis.ipynb) executes every code cell in verified-artifact mode and embeds all eight hash-checked screenshots. Accepted artifacts, original sources and all 62 M7 evidence files remain preserved. Final regression results are recorded in the acceptance report and `reports/manifests/m8/local_checks.json`. M8 mandatory gates pass with bounded WARN limitations; inherited M7 coverage/PDF provenance limits remain. Docker remains deferred. M9 is technically ready for a separately authorized handoff. Do not merge PR #8 or start M9 without explicit authorization.
