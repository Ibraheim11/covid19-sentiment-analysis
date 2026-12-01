# Risks and open questions

**Accepted planning baseline (M0-B user instruction):** M0-A including closure and DEC-001 through DEC-025 are accepted, subject to their recorded compatibility, resource, runtime and permission conditions. Earlier statements that human baseline acceptance was pending are historical. This acceptance does not verify unseen rendered PDF content or authorize execution beyond M0-B. See the [M0-B report](m0b_acceptance_report.md) and [roadmap](implementation_roadmap.md).

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-A only  
Audit date: 2026-12-01 (Africa/Cairo)

## Original findings requiring review (historical)

| ID | Evidence | Risk / question | Proposed next action (not executed) |
|---|---|---|---|
| R-001 | One shared whitespace-normalized tweet, Neutral in both files | External benchmark contamination despite zero exact overlap | Approve removing the training-side record while preserving the external test file; details in dataset_audit.md |
| R-002 | 11 normalized training duplicate groups, 13 excess rows | Internal hold-out leakage if equivalent texts cross partitions | Approve normalization-based deduplication or grouping before stratification; record policy and later preprocessing collisions |
| R-003 | PDF page 2 mapping heading without mapping entries in decoded content | Exact academic mapping cannot be attributed to a PDF table | Human visual review; user-supplied collapse is used only for this in-memory audit |
| R-004 | Poppler/PDF packages absent; all nine streams decoded with zero unmapped glyphs | No independent rendered visual confirmation of layout or missing table | Inspect original PDF visually in human review; no dependency installation in M0-A |
| R-005 | WSL status/list commands denied, Wsl/E_ACCESSDENIED | WSL2 installation, distributions and GPU readiness unknown | Later authorized environment access/verification; do not assume no distributions exist |
| R-006 | Driver 512.72, CUDA 11.6 banner; no installed framework | Driver/package/Python compatibility unresolved | Evaluate supported versions and route in next approved planning milestone; no setup now |
| R-007 | 7.80 GiB RAM total, 0.97 GiB available; GPU VRAM 4 GiB | Fine-tuning and simultaneous dual-framework inference may exceed memory | Review external GPU route and later measure memory; no time/performance guarantee |

## Academic ambiguities and configuration questions

| ID | Question | Evidence / consequence |
|---|---|---|
| Q-001 | Does missing-value removal apply after selecting Text and Label? | PDF selects columns before cleaning. Raw Location has 8,590 / 834 missing values while Text and Label have none. Dropping on all raw columns would remove valid samples. Proposed interpretation: select first; await review. |
| Q-002 | What exact internal split/validation proportions and rounding should be used? | PDF requires stratified train/test but no ratio. Training-versus-validation plots imply validation data. 80/10/10 and common partitions are proposals. |
| Q-003 | Which sample universe defines the 80/10/10 denominator? | Must decide normalized overlap and duplicate treatment before sample counts can be fixed. |
| Q-004 | Elect the optional RNN? | PDF says optional but recommended; final conclusion still asks why RNN may underperform even if no RNN experiment is run. |
| Q-005 | Approve BiLSTM and DistilBERT choices? | PDF permits LSTM/BiLSTM and BERT/DistilBERT; neither exact proposed choice is universally mandatory. |
| Q-006 | Do recurrent epochs 5-10 mean maximum budget when EarlyStopping is used? | Recurrent epoch range is under “Use”; EarlyStopping is recommended. Resolve before interpreting an earlier stop as compliant. |
| Q-007 | Which metric averaging and model-selection rule? | PDF does not specify macro/weighted/per-class averaging. Proposed macro F1 primary, with all mandatory metrics and class-level results. |
| Q-008 | Emoji conversion versus removal and exact light cleaning? | Both emoji strategies are permitted; transformer text should remain original/lightly cleaned. Keep training and serving behavior consistent within each family. |
| Q-009 | Which dependencies and training platform? | Both installed Pythons lack the required ML stack. Native TensorFlow GPU path is constrained. Versions and settings remain open. |
| Q-010 | Local versus hosted Streamlit and saved-model delivery? | PDF requires app, screenshot and folder/archive, but no public hosting URL. Do not invent a public deployment requirement. |

## Bounded limitations

The Python launcher reports no registered Python despite two directly executed runtimes. Use explicit executable paths until registration/selection is resolved in an authorized future milestone. WMI denial prevents a complete GPU inventory, but safe fallbacks confirmed CPU, RAM and disk. Registry OS naming conflicts with build/platform; record both instead of forcing an edition conclusion. Docker CLI/Compose exist, with configuration access warnings; daemon readiness is not established. No Git repository exists, and none was initialized.

The mandated ISO-8859-1 codec cannot establish original byte encoding. Audit text comparisons preserve case except whitespace normalization. Semantic duplicates, grouping by user, temporal shift, language distribution and collisions introduced by full NLP preprocessing are not assessed in M0-A. Existing normalized overlap is evidence of a concrete risk, not evidence that all leakage has been found.

External GPU availability, quota, data transfer permissions and account access were not checked. This report proposes consideration of Colab/Kaggle without asserting accelerator allocation. Saved-model memory use and latency remain unmeasured; no metrics or trained artifacts exist.

## Readiness decision

Initial M0-A returned WARN. Current technical closure is PASS with the explicit limitations and current dispositions below. Final human acceptance of the proposed baseline remains pending. No M0-B execution is authorized by technical PASS; stop after M0-A Closure and await explicit human approval.

## M0-A Closure: disposition of previous findings

The original R-/Q-ID tables above are retained as the initial WARN review record. The following current dispositions supersede their earlier open status without deleting evidence.

| ID | Current disposition | Evidence / remaining gate |
|---|---|---|
| R-001 | Technically resolved by explicit proposed policy and simulation | Exclude all matching development records; preserve all external rows. One training-side exclusion is disjoint from internal groups. Human policy acceptance pending. |
| R-002 | Technically resolved | Reproduced 11 agreeing groups, 13 excess rows; minimum-original-ordinal representative and full conflicting-group quarantine are defined. M3 collision controls documented. |
| R-003 | Project mapping explicit; academic-source limitation retained | User reaffirmed exact collapse. Missing page-2 entries are not attributed to the PDF; no contradictory academic mapping was observed. |
| R-004 | Visual attempt completed; limitation retained | Acrobat license blocked opening; browser access failed and Computer Use stopped. Zero rendered pages verified. Nine fresh text extractions matched baseline exactly. |
| R-005 | Non-blocking for proposed route; access limitation retained | WSL remains unavailable to inspect. Proposed Colab/Kaggle training does not depend on local WSL. No access bypass. |
| R-006 | Route risk bounded; compatibility deferred to authorized milestone | Python 3.11.18 proposed; external/local runtime and artifact compatibility must be verified before installation/training. No pins selected. |
| R-007 | Resource plan documented; execution feasibility still unmeasured | External final training, local CPU/lazy inference, RAM recheck and later measurement; no external allocation guaranteed. |
| Q-001 | Explicit proposed interpretation | Follow PDF selection-before-cleaning order: missing-value checks on selected Text+Label; no deletion for missing Location. No removal run. |
| Q-002 | Protocol documented | Target stratified 80/10/10 with seed 42, isolation and achieved proportions recorded; no split created. |
| Q-003 | Whitespace-stage denominator verified | 41,143 under disjoint simulated exclusions; M3 may reduce eligibility further. |
| Q-004 | Proposed selection recorded | DEC-003 elects optional RNN, pending acceptance; academic classification stays Optional. |
| Q-005 | Proposed selections recorded | DEC-004 BiLSTM and DEC-005 DistilBERT; academic alternatives remain intact. |
| Q-006 | Conservative compliance boundary documented | Actual recurrent training evidence must meet 5-10 epochs and batch 32/64. Earlier stopping is not automatically deemed compliant; explicit clarification would be needed for an exception. |
| Q-007 | Protocol documented | Validation macro F1 selects checkpoint/model; mandatory plus macro/weighted/per-class outputs; separate frozen internal/external test reports. |
| Q-008 | Deliberately deferred implementation detail | PDF permits emoji text/removal and original/light transformer text; choose and document exact permitted implementation in M3. Not silently decided here. |
| Q-009 | Proposed route selected; setup remains future work | Local Python 3.11.18 development/CPU serving; Colab final training, Kaggle fallback; verify actual resources, permission and dependency compatibility later. |
| Q-010 | Proposed deployment/artifact policy recorded | Local CPU Streamlit, optional CPU Docker, folder/archive or suitable downloadable release; no public hosting requirement invented. |

### Remaining limitations and acceptance boundary

No unresolved material **technical documentation** finding remains within the closure scope. Technical PASS relies on the user's explicit fallback allowing unavailable visual checks to be recorded and on the project-provided mapping, not on any claim of complete rendered academic verification. Unseen rendered PDF mapping content remains unconfirmed; if the academic authority later supplies contradictory content, reconcile it before implementation.

Human acceptance of the proposed leakage, split/evaluation, model and training-route baseline is still required. Later execution gates include actual external GPU allocation/data-use permissions, compatible dependency selection, sufficient RAM and saved-artifact reload parity. WSL/CIM denials, launcher discovery mismatch, OS naming disagreement and Docker daemon uncertainty remain explicitly bounded, non-blocking limitations for this proposed route. Do not infer successful setup or training.

No external test label or metric may guide exclusions, validation selection, tuning or any post-test revision. Historical class/label diagnostics are not model-selection evidence. M3 preprocessing-induced and practical near-duplicate checks remain future work, with no claim of complete semantic deduplication.
