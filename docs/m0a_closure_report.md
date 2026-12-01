# M0-A Closure report

**Accepted planning baseline (M0-B user instruction):** M0-A including closure and DEC-001 through DEC-025 are accepted, subject to their recorded compatibility, resource, runtime and permission conditions. Earlier statements that human baseline acceptance was pending are historical. This acceptance does not verify unseen rendered PDF content or authorize execution beyond M0-B. See the [M0-B report](m0b_acceptance_report.md) and [roadmap](implementation_roadmap.md).

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-A Closure only  
Date: 2026-12-01 (Africa/Cairo)  
Workspace: `D:\AI&MlL\covid19-sentiment-analysis`

## Overall technical closure status: PASS with explicit limitations

**Final human acceptance: PENDING. M0-B authorization: NOT GIVEN.**

The initial WARN findings have documented dispositions, independent evidence and concrete proposed policies. Technical PASS means the authorized closure checks and documentation are complete, including the explicit fallback for unavailable visual verification. It does not mean models exist, resources are provisioned, proposed decisions are accepted, or rendered academic content was fully verified.

The original seven documents were inspected before editing. All three source SHA-256 checks matched the recorded baseline before changes. Existing valid evidence and all A-/P-/R-/Q-/M0A-IDs were preserved. Changes are focused clarifications and closure sections; the original audit results and transcript remain.

## Previous findings and resolutions

| Finding | Resolution / status | Supporting evidence |
|---|---|---|
| PDF visual review unavailable | Attempted; limitation retained under user-authorized fallback | Installed Acrobat blocked on unaccepted license; browser host unavailable; native Chrome selection stopped by Computer Use for uncertain URL. No PDF page opened or visually verified. |
| Page-2 mapping entries unrecovered | Project mapping explicit; PDF attribution remains unverified | Closure reaffirms exact collapse. No missing PDF content invented; academic three-class objective confirmed in text. |
| Requirement reconciliation needed | Technically closed | All 147 IDs/fields/parts/pages/classifications reconciled with freshly reproduced transcript; selected acceptance wording clarified, no count/classification changes. |
| Normalized internal duplicates | Technically closed for discovery/policy | 11 groups, 24 involved rows, 13 excess; no label conflicts. Minimum original ordinal chosen in simulation. |
| External overlap | Technically closed for discovery/policy | One shared normalized key, disjoint from internal groups; all matching development records excluded by text membership only; external file complete. |
| Leakage-policy ambiguity | Explicit proposed policy recorded | Conflict quarantine -> external contamination -> duplicate excess; disjoint removal buckets and future M3 collision controls. Human acceptance pending. |
| Local GPU/WSL constraints | Proposed execution route recorded; access limits retained | Colab GPU for RNN/BiLSTM/DistilBERT, Kaggle fallback; local development and CPU Streamlit; no accelerator availability claimed. |
| Split, metrics and selection choices | Concrete proposed protocol recorded | 80/10/10 targets, seed 42, group isolation, validation macro F1, checkpoint freeze, separate internal/external metrics; no retuning after test. |

Full R-001 through R-007 and Q-001 through Q-010 dispositions are in risks_and_open_questions.md.

## PDF and requirements evidence

Fresh standard-library PDF extraction validated the page-tree Kids order, nine page objects and five embedded ToUnicode maps. All nine extracted pages exactly matched the original transcript and each had zero unmapped glyphs. Page character counts were 1077, 964, 1268, 953, 1009, 839, 923, 950 and 803 respectively. This confirms reproducibility of **textual evidence**, not rendered layout or absence of unseen rendered content.

The visual attempt did not succeed. Acrobat's license agreement was not accepted. Browser inventory returned “The browser access host is unavailable”; Computer Use then stopped native Chrome selection because the current URL could not be determined with sufficient confidence to enforce policy. No further UI actions were attempted. No local document was uploaded, and no PDF tab was created. WSL/access restrictions were not bypassed.

Exact label collapse is approved by project instruction for the audit/design: Extremely Negative -> Negative; Negative -> Negative; Neutral -> Neutral; Positive -> Positive; Extremely Positive -> Positive. It must not be described as a recovered PDF mapping table. The unrecovered rendered page-2 mapping remains an explicitly disclosed source limitation, not a silently resolved academic fact. No contradictory mapping is present in observed textual evidence. If later authoritative content contradicts the design mapping, reconcile it before implementation.

All 147 requirement rows retain unique stable IDs and nine nonempty fields. Counts remain **126 Mandatory, 14 Optional, seven Recommended**. There are 17 theoretical entries, including three conditional Part 5 entries; all nine final submission deliverable categories and three notebook-quality clauses remain covered.

No page/part/classification correction was needed. Clarified acceptance wording: A-01-010, A-01-013, A-05-009 through A-05-011, A-06-010 and A-08-001. RNN remains an academic option; DEC-003 proposes electing it. Recommended hyperparameters remain recommended. Recurrent actual epochs must conservatively satisfy 5-10; recommended EarlyStopping does not silently authorize earlier noncompliance. Clarification would be needed for any exception.

## Independently reproduced normalized duplicate audit

Method: independently read immutable sources with ISO-8859-1 using the installed Python standard library; derive `" ".join(raw_text.split())`; preserve raw strings. SHA-256 group IDs below hash normalized UTF-8 text. No full NLP preprocessing ran.

| Normalized UTF-8 SHA-256 | Rows | Original labels | Simplified labels | Simplified agreement | External overlap |
|---|---:|---|---|---|---|
| `03dac729237cd63d0b423c174bac67d73de7afb74ed4b9f282ae1658a844fc7b` | 2 | Neutral: 2 | Neutral: 2 | Yes | No |
| `03255511278384806b2e5d8d603ea2636b087e4964c417fe78cb3a1708a10ded` | 2 | Positive: 2 | Positive: 2 | Yes | No |
| `3a62f6cd5f2fa7b35be92b5b4895949ec9c72454af5efeb11e4748dd271e7b25` | 2 | Neutral: 2 | Neutral: 2 | Yes | No |
| `2808791f03054221236695115c45090502a2db81645e01d1f31d1b37a37dd4ce` | 2 | Positive: 2 | Positive: 2 | Yes | No |
| `3f5c2ebe2dcd1c17a7a5455eaed715fd174acdc3fcfd76388134efc330545bf7` | 2 | Negative: 2 | Negative: 2 | Yes | No |
| `43aecb2444bba6a56cb877199994f403e4b56a694a794f47d68ef2c68d999364` | 3 | Positive: 3 | Positive: 3 | Yes | No |
| `e66b007342b863d0a74eac4e3980b71d521df90180868025fcc78f569e381767` | 2 | Negative: 2 | Negative: 2 | Yes | No |
| `72b2094260d5a9142b39233cae419e46ee32080eaaa5ff697baa8650f10d27cd` | 2 | Negative: 2 | Negative: 2 | Yes | No |
| `97ea270c3a33944ba5cc27b61171a52e6b4922ae8dd805e7adda15299fc71875` | 3 | Negative: 3 | Negative: 3 | Yes | No |
| `bcf10bebd89a15bf4fd3233033ee46bb19b9cb4d37184672d5ea29494a431cd5` | 2 | Negative: 2 | Negative: 2 | Yes | No |
| `723e317b53fa2bf8bed8cb4597e5608a80d9c646ac81dbf2df1df7af27bf83fa` | 2 | Negative: 2 | Negative: 2 | Yes | No |

All groups have one original label and one simplified label. Both original-label and simplified-label normalized conflict group counts are **zero**. None of the 11 groups intersects external normalized text. The external set itself has zero normalized duplicate groups.

The cross-file key `8811248f9e7788f37e0dfc033a2675239894783cf4747b461bee44d514b8733a` has one training record and one external record. Both original/simplified labels are Neutral. This diagnostic label comparison is not a model-selection operation. Policy eligibility uses only external input-text membership; never external labels.

Exact cross-file text overlap: **0**. Exact cross-file text+original-label overlap: **0**. Normalized cross-file shared keys: **1**.

## Policy and exact simulated row arithmetic

The full proposed policy is in dataset_audit.md and DEC-013. Representative: smallest original parsed data-row ordinal in an immutable training source. Primary exclusion reason precedence:

1. Quarantine every development member of a conflicting simplified-label normalized group.
2. Exclude every remaining development member whose normalized key is in external test inputs.
3. For each remaining agreeing internal group, keep its minimum-ordinal representative and exclude excess members.

Each record receives one primary removal reason, with optional secondary flags. Audit source digest, ordinal, group hash and class distribution changes. Preserve all raw files and all external test rows. Missing Location is not an exclusion after selecting Text+Label.

| Accounting | Rows |
|---|---:|
| Raw development candidates | 41,157 |
| Conflicting-label quarantine | 0 |
| External-overlap exclusion after quarantine | 1 |
| Duplicate excess after the first two filters | 13 |
| **Simulated remaining development** | **41,143** |
| External test preserved | 3,798 |

**41,157 - 0 - 1 - 13 = 41,143.** Assertions confirmed disjoint removal/retention buckets and complete accounting. The external-overlap record is a singleton outside all internal duplicate groups. The retained set has 41,143 distinct normalized keys and zero external intersections. Thus the former provisional 41,143 count is independently verified, not assumed.

| Class | Before | Removed | Simulated remaining |
|---|---:|---:|---:|
| Negative | 15,398 | 7 | 15,391 |
| Neutral | 7,713 | 3 | 7,710 |
| Positive | 18,046 | 4 | 18,042 |

Simulation was entirely in memory. No exclusion manifest, processed CSV or final split was written.

During **M3 only**, detect recurrent-preprocessing collisions and empty cleaned texts; deterministically exclude empties, quarantine conflicting cleaned-key groups, collapse agreeing groups to the minimum ordinal, exclude development groups matching external cleaned keys using inputs only, and prevent equivalent groups crossing boundaries. Preserve identical eligible IDs/partitions across all models. Record class changes and practical near-duplicate checks without claiming complete semantic deduplication. The whitespace-stage count may therefore decrease later.

## Proposed decisions and authority

DEC-001 through DEC-025 are documented individually in preliminary_decisions.md, all **Proposed - pending human acceptance**. Earlier P-IDs remain intact. They cover identity, existing Python 3.11.18, RNN/BiLSTM/DistilBERT, frameworks, three classes, stratified group-safe 80/10/10 targets, seed 42, validation macro F1 and complete metrics, test preservation, leakage controls, train-only tokenizer fitting, external GPU route, CPU Streamlit, reproducibility, Git/GitHub, optional Docker, Pytest, CI, large-artifact handling, modular code/executed notebook, sanitized public evidence and no TF-IDF.

Authorized now by project instruction: recording the proposals, explicit mapping, read-only audits, in-memory policy simulation, preserving source/requirement integrity and updating docs only. No proposed implementation is approved or executed by documenting it. The newly specified policy, selections and route are ready for human acceptance; final human approval has not been inferred from the closure request.

## Training route and model selection

| Area | Proposed route |
|---|---|
| Local development | Repository work, data audit/EDA, preprocessing, small smoke tests, unit tests, app development, CPU inference and Streamlit |
| Simple RNN final training | Google Colab GPU preferred; Kaggle fallback |
| BiLSTM final training | Google Colab GPU preferred; Kaggle fallback |
| DistilBERT final fine-tuning | Google Colab GPU preferred; Kaggle fallback |
| Local deployment | CPU Streamlit using saved artifacts; optional CPU Docker later |

Local constraints remain i5-10300H (4/8 cores), 7.80 GiB usable RAM, previously sampled 0.97 GiB available, GTX 1650 4 GiB, driver 512.72/CUDA banner 11.6 and unverified framework GPU/WSL usability. The proposed route does not rely on a ready local GPU. Actual Colab/Kaggle allocation, quota, data-use permission and dependency/artifact compatibility remain **unverified future execution gates**.

Use the full eligible **training partition** for final fitting; keep validation/internal/external test data out of parameter fitting. Label smoke tests and their metrics clearly. Plan lazy loading, bounded memory, fresh RAM checks before installation/runtime tests, actual later memory measurements, preserved logs/checkpoints and reproducible transfer of code, configs, split manifests and artifacts. No dependency pin or hardware-specific training configuration is finalized here.

Training fits parameters; validation chooses hyperparameters/checkpoints with macro F1; internal test evaluates frozen models; external test gives final independent evaluation. Select checkpoints on validation macro F1 (earliest checkpoint for an exact tie), freeze all models/configurations/artifact identities before final testing, and report internal and external metrics separately. External outcomes must not trigger retuning. No architecture is presumed superior before genuine experiments.

## Files changed and reasons

| File | Action / reason |
|---|---|
| docs/assignment_requirements.md | Update limitation wording and append reproduced text/visual-attempt evidence and project mapping authority; preserve original transcript |
| docs/requirements_traceability_matrix.md | Clarify selected acceptance criteria and conditional RNN wording; append reconciliation; preserve all IDs/counts |
| docs/dataset_audit.md | Add anonymized group-label audit, deterministic policy, disjoint simulation and M3 controls; replace unnecessary raw-tweet quotation with digest reference |
| docs/environment_audit.md | Append proposed training/local-serving route and actual viewer-attempt limitations; preserve original environment evidence |
| docs/preliminary_decisions.md | Add all 25 DEC selections, authority distinctions, split/evaluation/resource protocol; retain all 20 P-IDs |
| docs/risks_and_open_questions.md | Preserve original finding IDs and add current dispositions, limitations and acceptance boundary |
| docs/m0a_acceptance_report.md | Preserve original WARN record and append current technical closure status and acceptance distinction |
| docs/m0a_closure_report.md | Create this consolidated closure evidence, arithmetic, validation and approval report |

No unrelated file was edited. All documentation remains UTF-8. Eight Markdown documents now exist, alongside the three original source files.

## Updated closure acceptance checklist

| Gate | Closure criterion | Result | Evidence |
|---|---|---|---|
| C-01 | All original files unchanged | PASS | All three baseline hashes and byte sizes matched before edits; final verification repeated after updates. |
| C-02 | Existing requirement IDs valid and unique | PASS | 147 existing A-IDs preserved, nine nonempty fields per row, part-prefix alignment, counts unchanged. |
| C-03 | Mandatory academic requirements accounted for | PASS with source limitation | 126 mandatory entries reconciled with nine-page textual evidence; no rendered verification claimed. |
| C-04 | Submission deliverables covered | PASS | A-SUB-001 through A-SUB-009 cover nine artifact categories; A-SUB-010 through A-SUB-012 cover notebook quality. |
| C-05 | Normalized duplicate findings reproducible | PASS | 11 groups, 24 involved rows, 13 excess; one distinct external shared key; zero exact cross-file overlaps. |
| C-06 | Duplicate label consistency investigated | PASS | All groups agree in original and simplified labels; zero conflicting normalized groups. |
| C-07 | Leakage policy unambiguous | PASS for documentation | Immutable inputs; conflict -> external overlap -> duplicate excess precedence; minimum original ordinal; disjoint accounting; pending human acceptance. |
| C-08 | Split/evaluation protocols documented | PASS for documentation | Target stratified 80/10/10, seed 42, group isolation, validation-only selection, frozen models and separately reported internal/external tests. |
| C-09 | Training route compatible with known constraints | PASS as proposed strategy | External training for all three models avoids relying on local CUDA/WSL; local bounded CPU development/inference. Availability and compatibility are later execution gates. |
| C-10 | All proposed decisions documented | PASS | DEC-001 through DEC-025 retained as Proposed, separate from A-IDs and existing P-IDs. |
| C-11 | Documentation valid UTF-8 | PASS | All eight Markdown documents decode strictly with no replacement/NUL characters. |
| C-12 | No unauthorized implementation/system modification | PASS | Only authorized docs changed; no data writes, splits, dependencies, Git mutations, training, models or configuration changes. |
| C-13 | Limitations explicitly recorded | PASS | Visual review, WSL/CIM, runtime usability, GPU allocation, permissions, memory and compatibility limitations retained. |
| C-14 | No academic ambiguity silently verified | PASS | Exact mapping attributed to project instruction; rendered source remains unconfirmed; conservative epoch compliance requires no unapproved exception. |

## Validation commands and actual results

Read-only checks ran as inline PowerShell-safe Python here-strings via `python -B -`; no script file was created. Group auditing used csv/collections/hashlib, PDF verification used re/zlib and source/document validation used pathlib/hashlib/json. Before edits all three file hashes matched baseline. The initial document-print command failed with a cp1256 UnicodeEncodeError on an arrow; rerunning with `sys.stdout.reconfigure(encoding="utf-8")` succeeded. This was a console-output issue, not document corruption or source-integrity failure.

Actual in-memory audit summary:

```text
train_rows=41157 test_rows=3798
internal_normalized_groups=11 involved_rows=24 excess_rows=13
normalized_original_conflicts=0 normalized_simplified_conflicts=0
exact_shared_texts=0 exact_shared_text_label_pairs=0
normalized_shared_keys=1 test_normalized_duplicate_groups=0
quarantine_rows=0 external_overlap_exclusions=1 internal_duplicate_exclusions=13
remaining_rows=41143 retained_normalized_unique=41143 retained_external_overlap=0
disjoint_buckets=True
remaining_classes: Negative=15391 Neutral=7710 Positive=18042
PDF page_tree_confirmed=True font_maps=5 pages=9
PDF each page matches_baseline_transcript=True unmapped=0
```

Policy simulation logic: group original rows by normalized text, compare simplified labels, then apply conflict/external/duplicate precedence; collect source ordinal sets and assert pairwise disjointness plus equality of their union to the original row-ID set. Verify retained-key uniqueness and empty retained/external intersection. Group hashes and label counts are shown above so the result is independently checkable without raw tweet publication.

The first focused documentation patch failed context verification before any file was changed. Existing document hashes were checked, and a corrected context-based diff was applied successfully. This was a patch-context failure, not a source-integrity failure.

The post-update validation command (`python -B -` with strict source/document/ID/inventory assertions and a second regex-normalization simulation) exited **0** with this actual output:

```text
SOURCE_MATCH NLP Assignment.pdf 71562
SOURCE_MATCH Corona_NLP_train.csv 10500262
SOURCE_MATCH Corona_NLP_test.csv 1002494
UTF8_PASS 8 documents
REQUIREMENTS_PASS 147 stable unique IDs; 126 mandatory / 14 optional / 7 recommended; 17 theory; 9 submission artifacts
DECISIONS_PASS DEC-001..DEC-025; existing P-001..P-020 retained; 14 closure gates
INVENTORY_PASS exactly 3 original inputs + 8 authorized Markdown documents
INDEPENDENT_SIMULATION_PASS regex normalization; 41157 - 0 - 1 - 13 = 41143; no retained external overlap
SIMULATED_CLASSES {"Negative": 15391, "Neutral": 7710, "Positive": 18042}
```

The final content comparison also confirmed that all eight documents matched the intended focused edits and that the original nine-page transcript remained byte-for-byte identical as decoded text.

### Source integrity

| Source | Bytes | SHA-256 |
|---|---:|---|
| NLP Assignment.pdf | 71,562 | `e2b081c7c0098637d687f35a7878936b34bf81e15819bc27829334258fc2c1d0` |
| Corona_NLP_train.csv | 10,500,262 | `684ff5f7382c7de2a3beb06fdc8d15520ab982f08b8124254b0c62586d146915` |
| Corona_NLP_test.csv | 1,002,494 | `73ae36853128f9013c1c44b219ffe61aa7c6b8bc643b1566f97564a454a42dd2` |

All three digests and sizes matched before and after documentation updates. No original source was modified, moved, renamed or deleted.

## Remaining limitations and human approval

No material technical documentation blocker remains under the closure request's explicit visual-review fallback. Rendered mapping provenance is still unconfirmed and must not be called verified academic content. Human acceptance may require a manual page-2 review; any later contradictory source finding requires reconciliation before implementation. Conservative epoch compliance is documented without inventing instructor approval.

External GPU availability, data-use permissions, dependency compatibility, sufficient runtime RAM and model-artifact parity are later execution gates. WSL/CIM denials, launcher discovery mismatch, OS naming disagreement and Docker daemon status remain bounded discovery limitations. No full semantic-deduplication or performance guarantee is made.

Recommended human acceptance: review this report and the linked existing documents; accept or revise DEC-001 through DEC-025 and the leakage/split/evaluation/resource policy, acknowledge the visual-source limitation, then explicitly accept M0-A. **A separate explicit human authorization is required to start M0-B.** Technical PASS alone authorizes no progression.

## Scope compliance and stop

Only the eight authorized Markdown documents were created/updated in docs/. No processed dataset, application code, notebook, training script, dependency file, Dockerfile, CI workflow or split manifest was created. No package installation, upgrade, removal, venv change, driver/CUDA/WSL/system configuration change, pretrained download, external upload or model training occurred. No Git initialization, commit, push, merge or remote creation occurred.

M0-A Closure stops here. Final human acceptance and M0-B approval remain pending.
