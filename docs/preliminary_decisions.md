# Preliminary engineering decisions

**Accepted planning baseline (M0-B user instruction):** M0-A including closure and DEC-001 through DEC-025 are accepted, subject to their recorded compatibility, resource, runtime and permission conditions. Earlier statements that human baseline acceptance was pending are historical. This acceptance does not verify unseen rendered PDF content or authorize execution beyond M0-B. See the [M0-B report](m0b_acceptance_report.md) and [roadmap](implementation_roadmap.md).

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-A only  
Audit date: 2026-12-01 (Africa/Cairo)

All items below are **proposed for review**, not approved implementation decisions. Mandatory academic constraints remain binding; choosing between permitted alternatives still requires the requested review. No dependency version or hardware-specific training setting is finalized.

| ID | Proposed decision | Basis, qualification and approval need |
|---|---|---|
| P-001 | Simple RNN as the optional baseline. | Optional/recommended in PDF Part 5; election awaits approval. |
| P-002 | Bidirectional LSTM as the required recurrent model. | Proposed choice within mandatory LSTM-or-BiLSTM alternative; PDF does not require bidirectionality. |
| P-003 | DistilBERT using distilbert-base-uncased. | Recommended checkpoint in PDF; BERT remains a permitted alternative. |
| P-004 | TensorFlow/Keras for RNN and BiLSTM. | Keras APIs and tensorflow dependency are academic requirements; concrete versions remain open. |
| P-005 | PyTorch and Hugging Face Transformers for DistilBERT. | AutoModelForSequenceClassification and both dependencies align with PDF; compatibility remains open. |
| P-006 | Three sentiment classes: Negative, Neutral, Positive. | Academic three-class objective; exact collapse explicitly supplied by user. |
| P-007 | Stratified 80/10/10 internal dataset splitting. | Stratification is mandatory; ratio and separate validation split are engineering proposals. Do not create splits in M0-A. |
| P-008 | Random seed 42. | Engineering proposal, not a PDF requirement. |
| P-009 | Preserve the external test dataset for final evaluation. | External testing is optional in PDF, proposed here as a held-out benchmark. Decide overlap policy first. |
| P-010 | Macro F1-score as the primary comparison metric. | Engineering proposal; PDF also mandates accuracy, precision, recall, F1 and confusion matrices. Metric averaging is unspecified. |
| P-011 | Use identical sample partitions across all three models. | Engineering enhancement for fair comparisons, after selecting one common eligible sample universe. |
| P-012 | Fit Keras tokenizer exclusively on training data. | Leakage-control proposal; validate/test must not fit vocabulary. |
| P-013 | Use full text preprocessing for recurrent models. | Required Part 2 operations; precise choices such as emoji strategy and stopword source remain open. |
| P-014 | Use original or lightly cleaned text for DistilBERT. | Aligned with Part 2; define light cleaning without applying recurrent preprocessing. |
| P-015 | No TF-IDF for any of the three models. | Mandatory academic constraint. |
| P-016 | Shared preprocessing and inference logic. | Engineering proposal: share each model-family pipeline between training and app; recurrent and transformer pipelines remain distinct. |
| P-017 | Streamlit deployment using saved model artifacts. | Academic deployment and saved-artifact obligations; operational details remain open. |
| P-018 | No training during application inference. | Explicit user engineering constraint; app loads saved models only. |
| P-019 | No fabricated metrics or evaluation evidence. | Explicit user integrity constraint; all performance results remain pending genuine runs. |

## Additional proposed leakage policy

P-020: Preserve original source files and the external benchmark. Remove the one whitespace-equivalent overlap from the training candidate pool; deduplicate or group normalized internal duplicates before splitting; keep stable row identifiers and an exclusion ledger. Review and approval are required because the PDF does not specify normalized deduplication. No rows were removed and no partitions were generated in M0-A.

## Compatibility and configuration boundaries

The machine has Python 3.12.10 and 3.11.18, no installed ML stack in either inspected runtime, an older NVIDIA 512.72 driver advertising CUDA 11.6, GTX 1650 4 GiB VRAM, and about 0.97 GiB free RAM at sampling. WSL queries are denied. These observations rule out assuming a ready GPU path. Modern TensorFlow native-Windows GPU support is unavailable according to its installation documentation; WSL2 or external training needs later compatibility evaluation. See environment_audit.md for official links and separate framework feasibility assessments.

The PDF mandates recurrent loss sparse_categorical_crossentropy, adam, 5-10 epochs and batch size 32/64. Treat 5-10 as an unresolved epoch-budget/actual-epochs question if recommended EarlyStopping stops earlier. Transformer max length 128 is mandatory; its learning rate 2e-5, three epochs, batch 16, weight decay 0.01 and evaluation each epoch are recommendations. Do not silently lower a mandatory configuration because of memory pressure. Do not assume a legacy TensorFlow GPU build is compatible with either installed Python.

## Pending choices

Approve optional RNN election, BiLSTM/DistilBERT alternatives, P-020 leakage policy, split denominator and rounding, validation protocol, random seed, primary metric and averaging for remaining metrics, and training route. Clarify whether missing-value deletion follows selection of Text+Label, and verify the PDF mapping omission. Define emoji handling, negation-safe stopwords, recurrent max_len, model dimensions and serialization only in later authorized milestones. Deployment should later validate label/probability order and avoid loading all large artifacts simultaneously under low memory.

No proposed choice has been used to install packages, create splits, preprocess training inputs, train models or build an application.

## M0-A Closure: proposed project baseline

The closure request explicitly authorizes **recording and simulating**, not implementing, the following selections. All DEC-001 through DEC-025 remain **Proposed - pending human acceptance**. Existing P-001 through P-020 identifiers are preserved as the earlier proposal register. This DEC register refines their choices and supplies additional engineering decisions; it does not reclassify academic requirements.

| ID | Proposed project decision | Qualification |
|---|---|---|
| DEC-001 | Project name: covid19-sentiment-analysis. | Project identity; display title remains COVID-19 Sentiment Analysis. |
| DEC-002 | Python 3.11.18 as the initial local development interpreter, subject to dependency compatibility verification. | Use the already discovered interpreter; no environment or package changes now. |
| DEC-003 | Implement the optional Simple RNN baseline. | Academic option elected in the proposed design; Part 5 conditions apply if accepted. |
| DEC-004 | Implement Bidirectional LSTM as the required recurrent model. | Permitted selection within the mandatory LSTM/BiLSTM alternative; bidirectionality itself is not mandated by the PDF. |
| DEC-005 | Fine-tune distilbert-base-uncased using Hugging Face Transformers. | Recommended PDF checkpoint chosen in the proposed design; no download or training now. |
| DEC-006 | TensorFlow/Keras for recurrent models and PyTorch for DistilBERT. | Versions and external/local compatibility remain a later gate. |
| DEC-007 | Three sentiment classes: Negative, Neutral, Positive. | PDF class objective plus explicit project-provided collapse; never represent missing PDF mapping entries as recovered. |
| DEC-008 | Target a stratified 80/10/10 development split with duplicate-group isolation; report achieved proportions if grouping prevents exact targets. | Apply only after eligibility/collision review; no final partitions now. |
| DEC-009 | Random seed: 42. | Engineering selection, not a PDF-specified seed. |
| DEC-010 | Macro F1-score as the primary validation-based selection and final comparison metric. | Select checkpoints/models using validation only; test comparisons are descriptive after freezing. |
| DEC-011 | Report accuracy, macro precision, macro recall, macro F1, weighted F1, per-class metrics and confusion matrices. | Averaging/per-class detail extends the PDF minimum; fixed Negative/Neutral/Positive display order. |
| DEC-012 | Preserve external test data for final evaluation; never use test labels or test metrics for hyperparameter tuning. | Applies to internal test too; external input texts may be checked for contamination only. |
| DEC-013 | Apply the documented duplicate and contamination prevention policy. | P-020 is refined by the explicit ordering and representative rule in dataset_audit.md. |
| DEC-014 | Fit the Keras tokenizer only on training samples. | No validation or test vocabulary fitting. |
| DEC-015 | Prefer Google Colab external GPU training; use Kaggle as fallback, subject to actual GPU availability and data-use permissions. | No session, GPU, quota or permission has been verified. |
| DEC-016 | Local Streamlit CPU deployment. | Proposed target, not tested deployment; package/artifact/memory validation remains future work. |
| DEC-017 | Reproducibility through fixed seeds, dependency records, dataset manifests, training configurations and model metadata. | Reproducibility is a goal; fixed seeds alone do not guarantee bitwise GPU determinism. |
| DEC-018 | Git and GitHub version control, with no Git mutations during M0-A Closure. | Workspace remains without Git initialization; later actions require the relevant milestone authorization. |
| DEC-019 | Optional CPU-based Docker deployment. | Engineering enhancement; CLI presence does not prove daemon readiness. |
| DEC-020 | Pytest unit and integration tests. | Future engineering work; no test code or dependency file created now. |
| DEC-021 | GitHub Actions CI without full model training. | Future engineering work; no workflow created now. |
| DEC-022 | Store large trained artifacts using an appropriate downloadable archive or release mechanism; do not commit large weights without explicit approval. | Academic saved-folder/archive deliverable retained; delivery mechanism remains subject to size and access review. |
| DEC-023 | Modular Python source structure with a clean, fully executed academic Jupyter Notebook. | Modularity/execution discipline is a project enhancement; clean, structured and commented notebook is academically required. |
| DEC-024 | Avoid unnecessary publication of raw tweets, private paths, credentials and secrets in public evidence. | Keep local operational evidence distinct from any future sanitized public evidence; no publication now. |
| DEC-025 | No TF-IDF in RNN, BiLSTM, DistilBERT or their deployment inference paths. | Mandatory academic constraint, retained as project-wide design rule. |

### Authority and cross-reference

Approved by project instruction **for this closure**: original-file immutability; in-memory auditing/simulation; the exact label collapse (Extremely Negative/Negative to Negative, Neutral to Neutral, Positive/Extremely Positive to Positive); preservation of requirement IDs; documentation-only scope; no Git/package/system/training changes; no progression to M0-B. This authority permits documenting DEC choices and computing the simulation. It does not constitute final human acceptance of those proposed choices or authorize applying exclusions.

P-001/002/003 correspond to DEC-003/004/005; P-004/005 to DEC-006; P-006 to DEC-007; P-007/011 to DEC-008; P-008 to DEC-009; P-010 to DEC-010/011; P-009 to DEC-012; P-020 to DEC-013; P-012 to DEC-014; P-017 to DEC-016; P-015 to DEC-025. P-013/014/016/018/019 remain valid additional constraints on preprocessing, shared training/serving logic, artifact-only app inference and truthful evidence.

### Split and model-selection protocol (proposed)

The development denominator is the training-source sample universe after the accepted whitespace/collision eligibility policy, not the raw training file plus the external file. The verified whitespace-only simulated denominator is 41,143. M3 may reduce it further; regenerate manifests and distributions before freezing final splits. Target 80/10/10 by class with seed 42 and group isolation. Record actual integer counts, class proportions and rounding/group effects; do not promise exact proportions or generate split assignments in closure.

| Partition | Permitted role | Excluded uses |
|---|---|---|
| Training | Fit model parameters, Keras tokenizer and any learned preprocessing state | No fitting on other partitions |
| Validation | Early stopping, hyperparameters, checkpoint and model selection using macro F1 | Do not substitute internal/external test outcomes |
| Internal test | Evaluate frozen models on the held-out development partition | No checkpoint choice, threshold tuning, hyperparameter tuning or eligibility tuning |
| External test | Final independent evaluation on the complete preserved external test set | No retuning, model selection or performance-driven data-policy revision |

Select each checkpoint using validation macro F1. Proposed deterministic tie rule: higher validation macro F1 wins; exact ties retain the earliest evaluated checkpoint. Compare/select architectures using validation only; no architecture is presumed to outperform another. Freeze every model, tokenizer, label mapping, preprocessing configuration and hyperparameter configuration, record artifact identifiers and split-manifest digests, then evaluate internal and external test sets. Report their metrics separately. External evaluation must never trigger retuning; diagnose later issues transparently rather than presenting a retuned run as an untouched final test.

Keep the same eligible sample IDs/labels and partition manifests across all three models. Input preparation remains model-specific. Report accuracy, macro precision/recall/F1, weighted F1, per-class results and confusion matrices with consistent label/probability ordering. Test model comparisons are reporting after freeze, not an additional selection loop.

### Academic configuration boundaries

Mandatory recurrent loss/optimizer, three-class output, transformer maximum length 128 and input formats are unchanged. Transformer recommended settings remain recommended. Conservatively accept recurrent training evidence only when actual completed epochs fall within 5-10 and batch size is 32 or 64. Proposed later configuration must honor that range; recommended EarlyStopping does not create an automatic exception. If a future run would stop before five epochs, obtain explicit academic clarification before treating it as compliant. This records a conservative acceptance boundary, not a claim that an instructor clarified the wording or a finalized callback configuration.

### Execution and resources (proposed)

Use local development for repository work, data audit/EDA, preprocessing, small smoke tests, unit tests, application development, CPU inference and Streamlit serving. Use Colab, with Kaggle fallback, for final RNN, BiLSTM and DistilBERT training. Final training must fit on the **full eligible training partition**; validation and test partitions remain held out. Smoke-test subsets and their metrics must be clearly tagged and never represented as final model evidence.

Avoid simultaneously loading unnecessary models; plan lazy loading and bounded memory. Recheck available RAM before later dependency installation and runtime tests, and measure actual memory later. Preserve checkpoints and completed logs. Plan reproducible code, configuration, split-manifest and artifact transfer, with integrity digests and verified compatibility between external training and local inference. No external GPU, account permission, quota or successful artifact reload has yet been verified.

Python 3.11.18, framework pins, batch/memory adaptations and artifact formats need later compatibility verification. Do not install packages, change drivers/CUDA, enable WSL or download models now. WSL access restrictions remain in force. Docker, Pytest, CI, modular source and GitHub are future proposed enhancements only.
