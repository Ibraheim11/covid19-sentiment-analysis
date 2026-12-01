# M0-A acceptance report

**Accepted planning baseline (M0-B user instruction):** M0-A including closure and DEC-001 through DEC-025 are accepted, subject to their recorded compatibility, resource, runtime and permission conditions. Earlier statements that human baseline acceptance was pending are historical. This acceptance does not verify unseen rendered PDF content or authorize execution beyond M0-B. See the [M0-B report](m0b_acceptance_report.md) and [roadmap](implementation_roadmap.md).

**Current technical closure: PASS with explicit limitations; final human acceptance pending.** The original execution record below is preserved as historical evidence. See the closure update at the end and m0a_closure_report.md for current dispositions and the 14-item closure checklist.

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-A only  
Audit date: 2026-12-01 (Africa/Cairo)  
Workspace: `D:\AI&MlL\covid19-sentiment-analysis`

## Original execution status: WARN (historical)

The authorized M0-A documentation and read-only audits are complete. PASS is not justified because material leakage-policy and assignment-interpretation decisions remain unresolved; rendered PDF review and operational WSL/GPU checks are unavailable. No later milestone has begun.

## Original execution acceptance gates (historical)

| ID | User acceptance criterion | Result | Evidence |
|---|---|---|---|
| M0A-01 | Verify all three source files | PASS | Names, exact byte sizes and SHA-256 in source inventory below |
| M0A-02 | Review all nine assignment pages | WARN | All nine page content streams decoded/read; zero unmapped glyphs. No renderer available; page 2 has a mapping heading with no entries. Text coverage is documented, visual completeness is not certified. |
| M0A-03 | Distinguish mandatory, optional and recommended | PASS | Matrix: 126 mandatory, 14 optional, seven recommended academic entries; theory and deliverable types separately identified |
| M0A-04 | Document all submission requirements | PASS | Page 9 inventory and A-SUB entries; no extra public-hosting requirement invented |
| M0A-05 | Independently audit both datasets | PASS | Strict ISO-8859-1 CSV parse, missing/duplicate/conflict/class/length results; standard-library method documented |
| M0A-06 | Verify three-class distributions | PASS | In-memory user-authorized mapping; counts sum to original row totals |
| M0A-07 | Assess cross-dataset overlap | PASS | Zero exact-text/pair overlap; one whitespace-normalized shared key identified |
| M0A-08 | Complete environment checks or justify unavailability | PASS with limitations | CIM/WSL denied with codes; safe host fallbacks used; framework checks not runnable because packages absent; tool inventories and limitations explicit |
| M0A-09 | Create all seven documentation files | PASS | Exactly the seven requested docs created and verified |
| M0A-10 | Preserve original checksums | PASS | Post-write hashes and byte sizes matched baseline for all three sources |
| M0A-11 | No out-of-scope implementation/system modifications | PASS | Only requested Markdown files added; no packages, venv, Git initialization or training |
| M0A-12 | No unresolved material blocker to approval | WARN | Normalized leakage policy, missing PDF mapping/visual confirmation, compatibility/training-route review remain open |

## Source verification and integrity

| Source | Bytes | SHA-256 |
|---|---:|---|
| NLP Assignment.pdf | 71562 | `e2b081c7c0098637d687f35a7878936b34bf81e15819bc27829334258fc2c1d0` |
| Corona_NLP_train.csv | 10500262 | `684ff5f7382c7de2a3beb06fdc8d15520ab982f08b8124254b0c62586d146915` |
| Corona_NLP_test.csv | 1002494 | `73ae36853128f9013c1c44b219ffe61aa7c6b8bc643b1566f97564a454a42dd2` |

Baseline and post-documentation verification use the same exact byte sizes and SHA-256. Values above are case-insensitive digest matches. Source files were only read; no source was renamed, moved, overwritten or deleted.

## Requirements summary

Parts 1-10 cover data loading/cleaning/EDA, family-specific preprocessing, LabelEncoder/stratified splits, input formats/no TF-IDF, optional RNN, mandatory LSTM-or-BiLSTM, mandatory BERT-or-DistilBERT, saved artifacts, Streamlit app and dependency file/conclusion. Final submission has nine artifact categories and notebook-quality obligations. The 147-entry matrix decomposes academic obligations into 126 mandatory, 14 optional and seven recommended entries, including 17 theoretical entries. The 20 P-ID engineering proposals are outside those counts.

## Dataset summary

| Measure | Training CSV | External test CSV |
|---|---:|---:|
| Rows x columns | 41,157 x 6 | 3,798 x 6 |
| Missing Location | 8,590 | 834 |
| Missing Text / Label | 0 / 0 | 0 / 0 |
| Exact full-row duplicates (excess) | 0 | 0 |
| Exact Text+Label duplicates (excess) | 0 | 0 |
| Exact tweet duplicates (excess) | 0 | 0 |
| Exact-text conflicting-label groups | 0 | 0 |
| Whitespace-only/empty tweets | 0 | 0 |
| Irrelevant class | Absent | Absent |
| Normalized duplicate groups / excess rows | 11 / 13 | 0 / 0 |

| Original class | Train count (%) | Test count (%) |
|---|---:|---:|
| Extremely Negative | 5,481 (13.3173%) | 592 (15.5872%) |
| Negative | 9,917 (24.0955%) | 1,041 (27.4092%) |
| Neutral | 7,713 (18.7404%) | 619 (16.2981%) |
| Positive | 11,422 (27.7523%) | 947 (24.9342%) |
| Extremely Positive | 6,624 (16.0945%) | 599 (15.7715%) |

| Simplified class | Train count (%) | Test count (%) |
|---|---:|---:|
| Negative | 15,398 (37.4128%) | 1,633 (42.9963%) |
| Neutral | 7,713 (18.7404%) | 619 (16.2981%) |
| Positive | 18,046 (43.8467%) | 1,546 (40.7056%) |

Exact text and exact Text+Label cross-file overlap: zero. Whitespace-normalized overlap: one pair, Neutral in both files. No dataset was cleaned or rewritten. See dataset_audit.md for record IDs, digest, statistics, definitions and proposed leakage controls.

## Environment and training feasibility

Observed Windows 11 build 26300.9974 / AMD64; PowerShell 5.1; i5-10300H (four physical/eight logical cores); 7.80 GiB usable RAM and 0.97 GiB available at sampling; GTX 1650 with 4096 MiB VRAM; driver 512.72 advertising CUDA 11.6. No Toolkit detected in checked locations. C: and D: have about 186.94 and 174.15 GiB free. Python 3.12.10 and 3.11.18 are installed; both lack TensorFlow, PyTorch and Transformers. pip exists in both. No active or workspace virtual environment was found. The launcher reports no registered Pythons despite direct runtime availability.

CPU training of compact RNN/BiLSTM is plausible after approved setup; DistilBERT fine-tuning has substantial local memory constraints. TensorFlow modern native-Windows GPU support cannot be assumed; PyTorch native GPU use needs a compatible build/driver. WSL2 status/distributions and passthrough remain unverified because access was denied. Colab/Kaggle are candidates for later external GPU training; no accelerator allocation or account access is established. CPU Streamlit inference is plausible after memory and artifact validation, with selective model loading. No route has been benchmarked or proven runnable here. See environment_audit.md for a separate per-model route matrix and official compatibility links.

Git, gh, Docker and Compose CLIs exist. This workspace is not a Git repository. Docker configuration access was denied; daemon readiness was not tested.

## Files created

- docs/assignment_requirements.md
- docs/requirements_traceability_matrix.md
- docs/dataset_audit.md
- docs/environment_audit.md
- docs/preliminary_decisions.md
- docs/risks_and_open_questions.md
- docs/m0a_acceptance_report.md

## Validation and actual command evidence

- `Get-FileHash -LiteralPath ... -Algorithm SHA256` recorded all three baseline hashes; inline Python hashlib verified them after document creation.
- `open(..., encoding="ISO-8859-1", newline="")` with `csv.DictReader(..., strict=True)` independently yielded 41,157 and 3,798 records with six columns, with no malformed rows.
- In-memory Counter/group/intersection calculations produced the documented original/simplified distributions and overlap; sums agree with dataset totals.
- PDF object-stream and ToUnicode decoding found nine page objects and five font maps; every final page extraction reported `UNMAPPED []`. Initial font-switch extraction defects were corrected and re-read.
- `Get-CimInstance` returned Access denied / HRESULT 0x80041003. `wsl --status` and `wsl --list --verbose` returned Wsl/E_ACCESSDENIED. These are unavailable checks, not absence evidence.
- `nvidia-smi --query-gpu=name,memory.total,driver_version,pci.device_id --format=csv` returned `NVIDIA GeForce GTX 1650, 4096 MiB, 512.72, 0x1F9910DE`, resolving the initial banner GPU-name ERR!.
- `git status --short --branch` returned `fatal: not a git repository (or any of the parent directories): .git`.
- Both Docker version commands warned of denied access to their config; CLI versions were obtained. No credential contents were read.
- Seven UTF-8 Markdown documents, unique A-IDs, matching matrix counts, source integrity, and final workspace inventory were checked. There is no model/software test suite in this milestone.

Final validation command exited 0 with the following results:

```text
SOURCE UNCHANGED NLP Assignment.pdf 71562 e2b081c7c0098637d687f35a7878936b34bf81e15819bc27829334258fc2c1d0
SOURCE UNCHANGED Corona_NLP_train.csv 10500262 684ff5f7382c7de2a3beb06fdc8d15520ab982f08b8124254b0c62586d146915
SOURCE UNCHANGED Corona_NLP_test.csv 1002494 73ae36853128f9013c1c44b219ffe61aa7c6b8bc643b1566f97564a454a42dd2
MATRIX 147 unique IDs mandatory 126 optional 14 recommended 7
WORKSPACE INVENTORY PASS: exactly 3 original sources + 7 requested Markdown documents
```

## Risks, open decisions and M0-B readiness

Overall WARN is deliberate. Human review must confirm the PDF mapping omission, agree on normalized overlap/duplicate handling, approve optional RNN and BiLSTM/DistilBERT choices, split/validation protocol and metric averaging, and choose a viable compatibility/training route. Detailed questions and evidence are in risks_and_open_questions.md. No dependency pins, training batch adaptations or implementation plan is finalized here.

Recommend review of the seven documents, resolution of material issues, and **explicit human approval before M0-B**. M0-A stops here; this report does not authorize the next milestone.

## Scope compliance

Only the seven requested documentation files were created. Original inputs were preserved. No application code, notebook, training script, dependency file, Dockerfile, CI workflow or modified dataset was generated. No packages were installed/upgraded/uninstalled, no virtual environments or system settings were changed, no models were downloaded, and no training or external job ran. No remote repository was created; Git was not initialized; no commit, push or merge occurred.

## M0-A Closure update (current)

**Technical closure status: PASS with explicit limitations. Final human acceptance: PENDING.**

The original WARN table and seven-file validation output above describe initial M0-A, not the updated closure. Source checksums matched before edits and after updates. Independent in-memory analysis reproduced the normalized groups and simulated the explicit policy: 41,157 - 0 conflicting-label quarantine - 1 external-overlap row - 13 duplicate excess rows = **41,143** development representatives, with no double-counting. No processed dataset or split was written.

All 147 A-IDs are preserved with unchanged counts/classifications and valid fields. Conditional RNN acceptance wording and selected criteria were clarified. All theoretical entries and nine submission artifact categories are accounted for in the textual source evidence. The exact mapping is an explicit project instruction; the PDF's unrecovered mapping entries are not claimed as verified content.

The visual-review limitation remains after an actual local attempt: Acrobat's license agreement blocked document opening; browser access was unavailable and Computer Use stopped due to URL-verification uncertainty. No PDF page was visually reviewed. The closure request explicitly permits this recorded fallback. Fresh extraction matches all nine previous page transcripts, page-tree order confirmed, zero unmapped glyphs.

DEC-001 through DEC-025, deterministic exclusions, 80/10/10 group-isolated targets, validation-only checkpoint selection and separate frozen internal/external test evaluation are documented as proposed pending human acceptance. Colab is the proposed training route for all three models, Kaggle fallback; local Python 3.11.18 development and CPU Streamlit serving remain subject to compatibility/RAM checks. External availability and framework usability are not established.

The current 14-item closure checklist, individual finding dispositions, file-change reasons and validation evidence are in **m0a_closure_report.md**. Closure creates only that eighth Markdown document and modifies the seven relevant existing Markdown files. The original seven-file-only scope statement below is historical; closure still creates no implementation artifacts or system changes.

Recommendation: accept the technical closure evidence and review the proposed baseline/limitations for explicit human acceptance. Technical PASS does **not** approve the proposals, certify rendered PDF content, or authorize M0-B. No new milestone may begin without explicit human approval.
