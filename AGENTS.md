# Project agent rules

Author: AI Engineer : Ibrahem Ashraf Shaldoum

## Objective and authority

Build a reproducible COVID-19 Twitter sentiment system satisfying the original local-only `NLP Assignment.pdf` (intentionally untracked): required LSTM/BiLSTM and BERT/DistilBERT, elected optional Simple RNN, saved artifacts, Streamlit and a clean academic notebook. The original PDF is the academic authority. Read [requirements](docs/assignment_requirements.md) and the [147-entry matrix](docs/requirements_traceability_matrix.md). Preserve existing A-/DEC-/P-/R-/Q-/M0A-IDs and valid evidence; never renumber to conceal changes.

M0-A including closure and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, with compatibility/resource/runtime conditions retained. The M0-C user instruction accepts M0-B and authorizes final baseline audit, local main initialization, the reviewed documentation commit and creation/preservation of the private Ibraheim11/covid19-sentiment-analysis repository. That historical M0-C authorization did not authorize implementation. The 2026-12-02 M1 user instruction accepts M0 and now authorizes M1 foundation, local CPU dependencies/resources, synthetic compatibility checks, tests/CI, and an M1 feature-branch commit/push/pull request. The M2 user instruction accepts M1 and explicitly authorizes merging PR #1 at head 138d890bbe0db16f742e9fc52bf7ef60ee7798a3 after successful CI/mergeability verification, safe fast-forward synchronization, then feature/m2-data-eda and its commit/push/PR. This file is an instruction artifact, not evidence that planned code exists.

The M3 user instruction accepts M2 and authorizes merging PR #2 only at verified head 91d9479440dffd7426f2d4adb4233b33aa4ec638 after successful CI/mergeability checks, safe main synchronization, and feature/m3-nlp-preprocessing with commit/push/PR. M3 permits the fixed shared offline cleaner, real-data eligibility/collision/contamination and bounded near-duplicate audits, common group-stratified splits, training-only LabelEncoder/Keras Tokenizer fitting, padded sequences, trusted shared artifacts, privacy-redacted executed notebook Parts 2–4, focused tests/CI, README and one acceptance report. Reuse working dependencies and verified resources. No sentiment training, transformer tokenizer fitting, pretrained downloads, dataset upload, M3 PR merge or M4 work. This supersedes the historical M2-only scope below.

The M4 user instruction accepts M3 implementation/data verification and exact-head manual CI, authorizes normal server-enforced PR #3 merge at head 99b50a57eaf19ef4a07d5ae8ce986f5ed4c02c76, safe main synchronization and feature/m4-simple-rnn. It authorizes the RNN factory/runner, synthetic smoke/CI/tests, full training when a suitable authorized runtime exists, trusted artifacts/CPU acceptance, executed notebook Part 5, README/report and feature commit/push/PR. Following actual CPU smoke/resource evidence, the user explicitly authorized local CPU full training on all 32,687 train and 4,086 validation rows, 5–10 epochs, with no test evaluation. Preserve frozen M3 eligibility/splits/tokenizers/settings. No data upload, dependency reinstall, M4 PR merge or M5 work. Do not close/reopen PRs merely to trigger CI; use exact-head manual CI if necessary. This supersedes prior milestone-only scope restrictions.

The M5 user instruction accepts M4 and authorizes normal PR #4 merge at verified head 0efc17dba5b45d525ff8fda1b166cc4ac79729b3 after exact-head CI/repository checks, safe main synchronization and feature/m5-bilstm. It authorizes the approved BiLSTM factory, reuse of frozen M3 inputs/M4 recurrent protocol, sequential resource-specific smoke/tests, and full local CPU training directly after successful suitability checks without another approval request. Preserve accepted RNN weights/results/checkpoints/history and all shared M3 artifacts. Export lstm_model.keras with genuine validation/coverage/history/CPU evidence, extend the manifest without changing RNN payloads, execute notebook Part 6, update README/one M5 report, and commit/push/open a PR. No M5 PR merge, M6, test evaluation, data upload, pretrained downloads, dependency reinstall or system changes. This supersedes previous milestone-only scope restrictions.

PDF rendered-page review remains unavailable and mapping entries after page2's heading are unrecovered. The exact collapse is explicit project instruction: Extremely Negative/Negative -> Negative; Neutral -> Neutral; Positive/Extremely Positive -> Positive. Do not invent academic source content or claim rendered verification.

The M6 user instruction accepts M5 and authorizes normal PR #5 merge only at verified head f4621834968b94427b8a20ef2135cd25333539c9 after successful exact-head CI and repository checks, safe main synchronization and feature/m6-distilbert. It authorizes the pinned full-backbone DistilBERT implementation, bounded local synthetic/compatibility tests, private train/validation-only transfer preparation, runnable external GPU notebook, trusted CPU acceptance, academic Part 7, tests/CI, README/one report and commit/push/PR. Full fitting is three epochs, AdamW 2e-5, weight decay 0.01, effective batch 16, raw text/max length 128 and full validation macro F1 selection. No full local CPU fine-tuning is authorized. Cloud data upload requires explicit destination-specific authorization; absent an authorized GPU runtime, finish verified implementation and return WARN for pending full training. Preserve M3/M4/M5 payloads; no held-out evaluation, M6 merge or M7 work. This supersedes previous milestone-only scope restrictions.

## Accepted engineering planning baseline

The M8 instruction accepts M7 with its preserved WARN/conditional recurrent external coverage, authorizes normal PR #7 merge only at verified head dc344654c75f60413aeca5041d0ced0d47568b6c after successful exact-head CI/repository checks, safe main synchronization and feature/m8-streamlit-deployment. It authorizes the offline CPU Streamlit app, shared validated inference, one selected spawned worker, controlled memory calibration/headroom gates, real-model local/browser acceptance, genuine synthetic-input screenshots, notebook execution, tests/CI, README/one report and commit/push/PR. No changes to accepted weights/tokenizers/preprocessing/frozen data/M7 evidence; no training, tuning, held-out reevaluation, data/weight upload, public hosting, M8 merge or M9 work. This supersedes historical milestone-only restrictions. Optional Docker is not elected; no container acceptance is claimed.

The M7 user instruction accepts M6 and authorizes normal PR #6 merge only at verified head 5f8355f4cff5eef87bf8679ebf91ae0b5b98969f after successful exact-head CI/repository checks, safe main synchronization and feature/m7-model-evaluation. M7 authorizes a non-circular immutable freeze before test exposure, sequential offline CPU evaluation of the three accepted models, genuine metrics/coverage/figures, validation-based default selection, CPU latency/size measurements, executed academic notebook, focused tests, README/one report and commit/push/PR. The user explicitly confirmed retaining rejection of the two external cleaned-empty recurrent inputs, with 3,796/3,798 recurrent predictions and conditional/incomplete external metrics; DistilBERT uses all 3,798. No retraining, fitting, resplitting, test-driven tuning, model/config changes, data/weight upload, M7 merge, Streamlit implementation or M8 work. This supersedes historical milestone-only restrictions.

- DEC-001: covid19-sentiment-analysis identity.
- DEC-002: initial local Python 3.11.18, subject to actual M1 compatibility.
- DEC-003: implement the academically optional Simple RNN.
- DEC-004: choose BiLSTM for the required recurrent model.
- DEC-005: choose distilbert-base-uncased.
- DEC-006: TensorFlow/Keras recurrent stack; PyTorch/Hugging Face transformer stack.
- DEC-007: Negative/Neutral/Positive, canonical label IDs0/1/2.
- DEC-008: target stratified80/10/10 common development split with equivalence isolation; report actual achieved ratios.
- DEC-009: seed 42; record nondeterminism limits.
- DEC-010: validation macro F1 primary selection; final test comparison after freeze.
- DEC-011: accuracy, macro precision/recall/F1, weighted F1, per-class scores/support and matrices.
- DEC-012: preserve full external test; never tune using test labels/metrics.
- DEC-013: deterministic duplicate/contamination policy.
- DEC-014: Keras tokenizer fit only on training IDs.
- DEC-015: Colab GPU preferred, Kaggle fallback; actual allocation/data-use permission unverified.
- DEC-016: local CPU Streamlit serving.
- DEC-017: seeds/dependencies/dataset/split/config/model provenance.
- DEC-018: Git/GitHub version control only under later authorized actions.
- DEC-019: optional CPU Docker; daemon support not assumed.
- DEC-020: Pytest unit/integration and appropriate later artifact/E2E checks.
- DEC-021: CPU GitHub Actions, no full training/unnecessary model downloads.
- DEC-022: verified large-artifact archive/release; no large-weight Git commit without explicit approval.
- DEC-023: modular Python with clean fully executed academic notebook.
- DEC-024: minimize public raw tweets/private paths/credentials/secrets.
- DEC-025: no TF-IDF for these models or serving paths.

Full qualifications and ownership: [decisions](docs/preliminary_decisions.md), [roadmap](docs/implementation_roadmap.md). M0-B starting dimensions/settings are designs pending their specified verification; exact package pins are an M1 gate, not assumed compatibility.

## Repository and source integrity

Use the [file inventory](docs/repository_structure.md) and [architecture contracts](docs/system_architecture.md). Keep lightweight imports; shared modules own preprocessing/training/inference, scripts/notebook orchestrate. No unnecessary services/database/broker/orchestration. Write professional UTF-8 documentation and valid relative links.

Preserve original root files unchanged:
- NLP Assignment.pdf:71562 bytes, SHA-256 e2b081c7c0098637d687f35a7878936b34bf81e15819bc27829334258fc2c1d0.
- Corona_NLP_train.csv:10500262 bytes, SHA-256 684ff5f7382c7de2a3beb06fdc8d15520ab982f08b8124254b0c62586d146915.
- Corona_NLP_test.csv:1002494 bytes, SHA-256 73ae36853128f9013c1c44b219ffe61aa7c6b8bc643b1566f97564a454a42dd2.

Verify hashes before/after source-related milestone work. Unexpected mismatch -> stop and report FAIL. Do not modify/move/rename/delete/overwrite originals. M2 may make byte-identical data/raw copies only within its authorization, retaining roots and refusing conflicting overwrites. Quote literal Windows paths; workspace contains an ampersand. Raw/processed datasets, large weights/checkpoints, credentials, venvs/caches and private logs stay out of public Git by default.

## Data/leakage rules

Read CSVs with ISO-8859-1 and strict multiline-aware parsing. Select/rename Text and Label before missing removal; Location-only missingness is not a model-row exclusion. Map declared classes; remove development Irrelevant if present, reject unknown labels. Preserve raw transformer text separately from recurrent cleaned text. Use SHA-256 canonical IDs/fingerprints, never randomized hash().

Apply whole-group conflict quarantine, input-only external overlap exclusion, then agreeing-group minimum-original-ordinal collapse, with disjoint primary reasons and lineage. Whitespace-stage41143 is simulation only; M3 may change eligibility. During M3 audit empty cleaned text, preprocessing collisions and practical near duplicates, freeze common group-isolated manifests and report actual class/split changes. No model may resplit/refit on held-out data. External original set remains complete, with explicit prediction statuses; no silent dropped rows or fabricated fallback labels.

Training fits parameters; validation selects checkpoints/hyperparameters; internal/external tests evaluate frozen models separately. Freeze all three models/configs before final test evaluation and never retune on final outcomes. Fixed preprocessing/resource checks may inspect external inputs only for approved contamination/integrity checks; training/selection interfaces receive no external labels. See [data contracts](docs/data_pipeline_design.md) and [evaluation](docs/evaluation_protocol.md).

## Models, artifacts and runtime

Recurrent final runs must satisfy actual 5-10completed epochs, batch 32/64, Adam/sparse categorical crossentropy and three-softmax; early stopping cannot bypass minimum 5. Separate selected_epoch from completed_epochs. HF maximum length 128 and Auto classes/num_labels=3 are mandatory; recommended hyperparameters remain recommended. Final fitting uses the full eligible training partition, not smoke subsets.

Exact framework/API/NumPy/resource/serialization compatibility must pass M1 and actual external-runtime/local-CPU checks. Do not assume advertised driver CUDA11.6 is an installed Toolkit or working framework runtime. No local GPU/WSL readiness claim. Historical host is i5-10300H4/8cores,7.80 GiB RAM with about0.97 GiB previously free, GTX 1650/4 GiB. Recheck before installation/runtime tests; no performance guarantee.

Use only trusted project-generated artifacts with pinned provenance/file hashes; arbitrary pickle/model loads are prohibited. Prefer safe transformer weights, local-only loading and actual CPU save/load equivalence. App inference does no training, network/model/resource download or vocabulary fitting. Plan one selected CPU worker with bounded memory/concurrency, not all three resident models. Validate input and finite fixed-order probabilities; confidence is a model estimate.

## Tests, evidence and approvals

Follow [test levels](docs/test_strategy.md) and [milestone gates](docs/milestone_acceptance_criteria.md). Unit/synthetic/smoke evidence never substitutes for full training, actual-model artifact/E2E tests or academic final metrics. Record actual commands, outcomes, failures and unavailable prerequisites. No fabricated training histories, scores, screenshots, compatibility or GPU evidence. Final notebook is fully executed in declared train/artifact mode; loaded results name their actual run/provenance.

Execute only the explicitly authorized milestone. Current M2 permits strict CSV/schema/label/identity/whitespace-duplicate and input-only contamination modules, ignored intermediate datasets and private sample-level lineage, aggregate EDA statistics/figures, the fully executed privacy-redacted notebooks/sentiment_analysis.ipynb, focused tests/CPU CI, README and one M2 report. Reuse .venv; do not reinstall working dependencies. Original sources stay immutable. No full NLP cleaning, tokenizer fitting, final splits, pretrained download, model training or system changes. The explicit M1 merge authorization applies only to PR #1; do not merge the M2 PR or begin M3. Keep docs/environment_audit.md local and ignored without redacting its historical machine-path evidence; no tracked Markdown link may require that ignored document or ignored source files to render.

Stop after each authorized milestone and await explicit next-milestone approval. M0-C Git mutations are limited to the reviewed initial main documentation baseline, the authorized private repository and its verified push/upstream; no amendment, reset, force-push, history rewrite or unrelated branch. Later Git actions require their task's explicit authorization; **no merge without explicit human approval**. Do not publish/upload data, models or releases merely because packaging is ready; check destination/data-use permission and action authorization. Routine reversible work already inside an authorized milestone should proceed without repeated permission requests.
