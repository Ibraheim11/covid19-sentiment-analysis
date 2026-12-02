# COVID-19 Sentiment Analysis

Author: **AI Engineer : Ibrahem Ashraf Shaldoum**

An academic NLP project to compare Simple RNN, Bidirectional LSTM and DistilBERT on COVID-19 Twitter sentiment, then serve saved models through a Streamlit application.

**Status: M0 accepted; M1 foundation and local CPU compatibility verified on `feature/m1-project-foundation`.** The foundation provides strict configuration, project-relative paths, label constants, canonical hashing, explicit seeding/logging and read-only source verification. No sentiment training, preprocessing pipeline, final splits, academic notebook, app or final metrics are implemented. See the [M1 acceptance evidence](docs/m1_acceptance_report.md) for actual compatibility results and limitations. The repository remains private.

## Assignment and classes

The original local `NLP Assignment.pdf` is the academic authority. It is intentionally excluded from Git. The requirements register contains 147 stable entries: 126 mandatory, 14 optional and seven recommended. All 17 theoretical entries and nine submission artifact categories have planned deliverables. The optional Simple RNN is adopted project scope; its academic classification remains Optional.

Classes and label IDs: **Negative=0, Neutral=1, Positive=2**. Extremely Negative maps to Negative and Extremely Positive to Positive; Neutral remains Neutral. This exact mapping is explicit project instruction. Rendered PDF mapping entries were not verified; acceptance does not erase that limitation.

## Planned system and models

A single modular Python project will share source validation, stable identities, leakage controls, partition manifests, metric logic and artifact contracts. Recurrent models use a common negation-preserving cleaning pipeline and a training-only Keras tokenizer. DistilBERT uses preserved original text and its own tokenizer. Training scripts and the academic notebook will orchestrate shared modules rather than duplicate them.

| Model | Starting design, not trained |
|---|---|
| Simple RNN | Embedding 128 -> SimpleRNN 64 -> Dense 64 -> Dropout -> three-class softmax |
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

The verified **41,143** whitespace-stage result is an in-memory simulation after 13 duplicate excess exclusions and one external-overlap development exclusion. It is not a final processed dataset. M3 cleaning/collision checks can change eligibility and class counts.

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

`requirements.txt` pins the complete installed Windows CPU application dependency closure. `requirements-dev.txt` includes that manifest and pins notebook, visualization, training utilities and test dependencies. `requirements-ci.txt` installs only the small foundation-test closure. The sanitized [dependency provenance](reports/manifests/environment/dependencies.json) records actual versions and wheel hashes/official source URLs. These are verified Windows locks; another OS or external GPU runtime requires its own compatibility gate.

Run setup once with network access. The only provisioned NLTK packages are `stopwords`, `wordnet` and `averaged_perceptron_tagger_eng`; their [manifest](reports/manifests/environment/resource_manifest.json) records licenses, IDs and file hashes. `--check` is offline and fails on missing/changed files. No `punkt` or optional multilingual resource is needed by the approved design. Runtime modules never provision resources.

`check_environment` runs common libraries, TensorFlow/Keras, PyTorch/Transformers, NLTK and Streamlit in sequential subprocesses, recording sampled RSS and elapsed time. Its models/vocabulary are tiny synthetic compatibility fixtures, created locally and removed afterward. Hugging Face checks run offline using safe weights. Detailed local logs stay under ignored `.runtime`; sanitized results are in [compatibility evidence](reports/manifests/environment/compatibility.json). To run the five compatibility cases through pytest instead, set `$env:RUN_COMPATIBILITY='1'` and run `& '.\.venv\Scripts\python.exe' -m pytest -m compatibility`; they are opt-in and excluded from lightweight CI.

`configs/base.json` contains relative paths, canonical labels, schema, seed and input bounds. Imports do not create directories, import frameworks or download resources. Call `initialize_run(config, framework='tensorflow')` or `framework='torch'` explicitly in the selected process; set `PYTHONHASHSEED=42` **before** launching Python. Numerical parity across platforms/framework versions is not guaranteed.

The approved directory layout exists locally, including empty future output directories. Empty directories are not Git artifacts. Dataset discovery uses one explicit root/raw location and verifies bytes, with no automatic copy or fallback. Originals remain at root; `data/raw` and `data/processed` are empty in M1.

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
| M2 | Source validation, data engineering and EDA |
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

**Stop after M1. Merge and M2 require explicit human approval.**
