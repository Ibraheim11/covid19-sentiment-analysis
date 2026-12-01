# M0-B acceptance report

**M0-C acceptance update:** The current user instruction explicitly accepts M0-B and authorizes the final engineering baseline audit and specified private Git preservation. Earlier readiness/approval-pending statements below describe the original M0-B completion. Runtime/resource/compatibility conditions remain in force. See the [final baseline acceptance report](m0_baseline_acceptance_report.md).

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Overall planning status: PASS

This is a documentation/design acceptance, not runtime/model validation. The user explicitly accepts M0-A and DEC-001 through DEC-025 as the engineering planning baseline with existing compatibility/resource/runtime conditions. Original evidence/IDs and disclosed limitations remain intact. No M0-C or implementation activity has begun.

## Architecture and contracts delivered

Twenty components define responsibilities, inputs/outputs, dependencies, public interfaces, failures, acceptance and owner milestones. The modular Python project uses one common data/split/label contract, separate recurrent/HF input paths, validation-only selection, trusted saved artifacts, one bounded CPU model worker and a thin Streamlit UI. Mermaid diagrams show data, runtime and milestone flow; they are design diagrams, not observations of a running system.

Planned file ownership distinguishes immutable sources, verified future raw copies, generated private data, source/config/tests, reproducibility manifests, checkpoints/deployment weights, academic evidence and ignored temporary outputs. No planned folder/source file was implemented. Original CSVs stay at root; later permitted copies must be byte-identical and cannot overwrite or destroy originals.

Whitespace-stage41,143 remains a verified simulation, not a final generated dataset. M3 cleans fixed-resource recurrent text, isolates/quarantines collisions, excludes input-only external contamination and freezes common eligibility. Ten-fold StratifiedGroupKFold with seed 42, sorted inputs and8/1/1 fold aggregation targets80/10/10 without guaranteeing exact proportions. LabelEncoder mapping is0/1/2; Keras fit/length/vocabulary selection uses training IDs only. Transformer raw text remains intact with mandatory max_length=128.

RNN/BiLSTM designs use embedding 128, recurrent64 (BiLSTM per direction), Dense 64, dropout and three-softmax. Recurrent final runs complete5-10 epochs with batch 64/32, required Adam/loss and gated early stopping; validation macro F1 chooses best checkpoint independently of completed epoch count. DistilBERT uses required Auto classes, three labels/max_length=128, PDF-recommended starting settings and logged supported memory fallbacks. No architecture winner, duration or metric is assumed.

Colab external full training, Kaggle fallback, has16 transfer/preflight/export/CPU-validation steps plus durable interruption recovery. Dataset-use/upload permissions and real hardware are execution gates. Local CPU development/inference stays independent of unverified CUDA/WSL. Exact dependency pins and required legacy Keras Tokenizer availability are explicit M1 gates; no compatibility is invented.

Metrics include accuracy, macro precision/recall/F1, weighted F1, per-class support/results and3x3 matrices in fixed order. All models/configs freeze before final test metrics; internal/external results remain separate and cannot drive retuning. File-based runs record genuine histories, provenance and artifact hashes. Timings/sizes use documented boundaries and hardware labels.

Artifact contracts include all selected models, complete actual save_pretrained outputs, trusted-pickle limits, hash/label/resource checks and offline CPU round trips. Streamlit design has all required controls/results, clear errors/domain/confidence wording, no startup all-model loading and no training/network/resource downloads. One process-global locked manager replaces/reaps one selected child to bound framework memory; actual fit/headroom remains an M8 gate.

Notebook plan covers Parts1-10, all 17 theory entries and all nine submission artifact categories, with explicit train/artifact modes and loaded-run provenance. Tests distinguish synthetic units, integration, smoke, real-artifact acceptance and actual-model E2E. CPU CI does not perform full training or unnecessary model downloads. Optional CPU Docker and later Git actions remain conditional/authorized only in their owning milestones.

## Coverage and roadmap

- Academic IDs: **147 stable entries, 126 Mandatory,14 Optional,7 Recommended**.
- All 126 mandatory entries have explicit implementation and verification milestone columns in the existing matrix.
- All 17 theoretical entries have notebook-section/deliverable assignments; all nine final submission categories remain covered.
- DEC-001 through DEC-025 appear in accepted decision register and roadmap ownership table; their conditions remain.
- Roadmap: M0-C, M1, M2, M3, M4, M5, M6, M7, M8, M9. Each defines objective/scope/exclusions/prerequisites/tasks/files/academic+DEC IDs/dependencies/tests/acceptance/evidence/risks/recovery/status conditions.
- Implementation and verification assignments are future plans, never completion claims.

## Files created and modified

Created17 requested design documents:
- [system_architecture.md](system_architecture.md)
- [repository_structure.md](repository_structure.md)
- [data_pipeline_design.md](data_pipeline_design.md)
- [nlp_preprocessing_design.md](nlp_preprocessing_design.md)
- [model_training_design.md](model_training_design.md)
- [cloud_training_workflow.md](cloud_training_workflow.md)
- [dependency_environment_strategy.md](dependency_environment_strategy.md)
- [evaluation_protocol.md](evaluation_protocol.md)
- [model_artifact_contract.md](model_artifact_contract.md)
- [inference_streamlit_design.md](inference_streamlit_design.md)
- [notebook_design.md](notebook_design.md)
- [test_strategy.md](test_strategy.md)
- [security_privacy_reliability.md](security_privacy_reliability.md)
- [git_ci_docker_strategy.md](git_ci_docker_strategy.md)
- [implementation_roadmap.md](implementation_roadmap.md)
- [milestone_acceptance_criteria.md](milestone_acceptance_criteria.md)
- [m0b_acceptance_report.md](m0b_acceptance_report.md)

Created root [AGENTS.md](../AGENTS.md) with the accepted baseline, dataset/leakage/testing/resource/evidence/approval/Git rules. Updated the eight existing documents only to record current baseline acceptance, and extended the existing academic matrix with future implementation/verification/owner columns. Original first nine matrix fields and every existing ID/evidence transcript were preserved. No other implementation file was created.

## Actual validation and review

Source size/hash checks ran before design and again after file writes. Documentation checks validate strict UTF-8, relative links,147 stable matrix rows/unchanged original fields/counts,126 mandatory mappings,17 theory notebook assignments,25 DEC ownership rows,20 component contracts,ten roadmap milestone sections,17 requested files/root rules and the exact workspace inventory.

Automated checks are structural/read-only; architectural sufficiency, Mermaid flow/syntax and model/leakage/selection consistency are reviewed against the request and source-derived baseline. No Mermaid renderer, package solver, framework training/test suite, GPU or app test is claimed executed. Primary official documentation was consulted for Keras callbacks/masking/persistence, group stratification, NLTK resources and HF/Streamlit interfaces; links appear beside the relevant designs. Versions remain pending real verification.

The actual read-only validation used a PowerShell here-string piped to `python -B -`, with pathlib/hashlib for source/document integrity, strict UTF-8 decoding, re/urllib.parse for tables/links, stable-ID/coverage assertions and an exact workspace inventory. It exited **0** with:

```text
SOURCE_INTEGRITY_PASS 3/3 original byte sizes and SHA-256 unchanged
UTF8_PASS 25 Markdown docs + root AGENTS.md; 17 requested new design docs present
LINK_TABLE_FENCE_PASS 164 relative links resolve; 876 well-formed table rows; code fences paired
TRACE_PASS 147 stable unique IDs; 126 mandatory / 14 optional / 7 recommended; all 126 mandatory implementation and verification mappings
ACADEMIC_COVERAGE_PASS all 17 theoretical entries assigned; 9 submission artifact categories retained
DESIGN_STRUCTURE_PASS all 25 decisions / 20 component contracts / 10 complete roadmap milestone sections
BASELINE_EVIDENCE_PASS all 8 original document bodies exactly reconstruct to prior hashes; original first 9 matrix fields preserved
SCOPE_INVENTORY_PASS exactly 3 immutable inputs + 25 docs + AGENTS.md; no implementation or extra files
M0B_READONLY_VALIDATION_PASS
```

A preliminary table/link check identified one unescaped enum separator in the dataset-manifest table; it was escaped before the successful validation. No unresolved table or relative-link issue remained. Manual consistency review also made manifest self-hashing explicitly acyclic and near-duplicate findings audit-only unless a versioned pre-training policy change is authorized.

An in-memory documentation assembly call initially ended with ReferenceError: docs is not defined after the planned root/rule strings were prepared; no filesystem write had occurred. The subsequent assembly used the persisted document map and proceeded. This was an orchestration error, not a source or evidence integrity failure.

## Source integrity

| Original source | Bytes | SHA-256 |
|---|---:|---|
| NLP Assignment.pdf | 71,562 | `e2b081c7c0098637d687f35a7878936b34bf81e15819bc27829334258fc2c1d0` |
| Corona_NLP_train.csv | 10,500,262 | `684ff5f7382c7de2a3beb06fdc8d15520ab982f08b8124254b0c62586d146915` |
| Corona_NLP_test.csv | 1,002,494 | `73ae36853128f9013c1c44b219ffe61aa7c6b8bc643b1566f97564a454a42dd2` |

No source file was modified, copied, relocated, renamed, deleted or overwritten in M0-B.

## Remaining risks, limitations and readiness

Rendered PDF mapping entries remain unverified; exact collapse is explicit project instruction, not invented source content. WSL discovery was denied, framework GPU usability remains unverified, driver CUDA11.6 is not a Toolkit/runtime proof, and previously free RAM is historical. Colab/Kaggle allocation, permissions, session duration, exact dependency support, tokenizer exports and CPU memory fit remain future gates. Preprocessing may reduce41,143; external cleaned-empty cases must be handled explicitly before final fitting/freeze or final full metrics cannot pass. No complete semantic-deduplication claim.

M0-B planning is ready for human review and acceptance. Recommend M0-C only after explicit authorization; a PASS here does not initialize Git or approve any subsequent action. No installation, environment change, dataset generation, tokenizer fitting, pretrained download, model instantiation/training, app/notebook/CI/Docker code or Git mutation occurred.

Stop after M0-B and wait for explicit human approval.
