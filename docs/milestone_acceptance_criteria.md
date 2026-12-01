# Milestone acceptance criteria

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Status semantics and evidence boundary

PASS means all required gates for the authorized milestone have genuine complete evidence; it is not authorization for the next milestone. WARN is limited to disclosed non-material limitations/optional work and cannot conceal an unavailable required test. FAIL applies to integrity loss, unauthorized actions, leakage, fabricated metrics, unverified required runtime/data/artifact preconditions or missing mandatory deliverables. Stop on source hash mismatch before downstream work.

M0-A and closure are accepted by the current user instruction; their original WARN/PASS records remain historical. DEC-001..025 are the accepted engineering planning baseline, with compatibility/resource/runtime conditions intact. PDF visual review remains unavailable and missing rendered mapping entries are not claimed recovered; exact collapse comes from explicit project instruction. These retained limitations do not become “verified” through acceptance.

## Required milestone gates

| Milestone | PASS requires | Required evidence | WARN / FAIL distinction |
|---|---|---|---|
| M0-C | No integrity loss, stable IDs, concrete reviewed checkpoint, true Git state and authorization recorded. | Actual command outputs, before/after inventory/hashes and checkpoint ID if authorized. | WARN only bounded optional/non-material limits; FAIL on unmet required criterion/prerequisite, integrity/leakage/evidence/scope violation |
| M1 | Exact compatible versions recorded from actual checks; CPU path verified; no dual-framework startup requirement; unavailable mandatory API is a blocker. | Interpreter/dependency snapshots, real resolver/import/probe outputs and resource manifest; no fake compatibility claims. | WARN only bounded optional/non-material limits; FAIL on unmet required criterion/prerequisite, integrity/leakage/evidence/scope violation |
| M2 | 41,157/3,798 observed or discrepancy investigated; original classes/missing/duplicates reported; expected 11/13/1 reproduced independently; no source modified. | Checksums/parser/shape/info/class outputs, group hashes, exclusions simulation, EDA plots and answers with denominators. | WARN only bounded optional/non-material limits; FAIL on unmet required criterion/prerequisite, integrity/leakage/evidence/scope violation |
| M3 | Every required NLP transform/negation/resource case passes; manifests reproducible/disjoint, all classes present, no external intersection, same eligible IDs for all models; no fitting beyond train. | Actual before/after class counts, excluded IDs/reasons/hashes, achieved split ratios, tokenizer fit-ID/spec/resource digests and validation reports. | WARN only bounded optional/non-material limits; FAIL on unmet required criterion/prerequisite, integrity/leakage/evidence/scope violation |
| M4 | All full train IDs used; finite run; actual 5-10 epochs; correct3-softmax; validated best checkpoint/history/export and RNN theoretical discussion. | Genuine run/environment/coverage/history/validation metrics, selected-vs-completed epoch metadata, hashes and CPU parity report. | WARN only bounded optional/non-material limits; FAIL on unmet required criterion/prerequisite, integrity/leakage/evidence/scope violation |
| M5 | Architecture/config compliant; actual completed 5-10 epochs,batch 32/64; train-vs-validation loss/accuracy curves; genuine validation best and CPU bundle. | Run metadata/histories/curves/checkpoint/hash/CPU report plus order/memory/context theoretical answers. | WARN only bounded optional/non-material limits; FAIL on unmet required criterion/prerequisite, integrity/leakage/evidence/scope violation |
| M6 | Three-label fine-tuned model, full train IDs, genuine validation best, complete safe export and all transformer theory answers; fallback settings logged. | Actual GPU/runtime/deps, model revision/config, finite history/step/effective batch/coverage, validation metrics and CPU equivalence hashes. | WARN only bounded optional/non-material limits; FAIL on unmet required criterion/prerequisite, integrity/leakage/evidence/scope violation |
| M7 | Six final model-partition records with mandatory/full metrics,3x3 matrices and provenance; no test retune; honest hardware timing; all artifacts complete. | Immutable freeze digests before metrics, full prediction-status counts, metrics/table/figures/measurements and aggregate archive inventory. | WARN only bounded optional/non-material limits; FAIL on unmet required criterion/prerequisite, integrity/leakage/evidence/scope violation |
| M8 | Text/dropdown/predict/class/confidence/all 3 probabilities work; explicit errors/domain note; no all-model startup/network/training; memory thresholds verified. | Actual app/CPU/network-disabled logs,3model predictions and screenshots, switching/process/RSS tests, optional real Docker results. | WARN only bounded optional/non-material limits; FAIL on unmet required criterion/prerequisite, integrity/leakage/evidence/scope violation |
| M9 | Nine artifact categories complete and genuine; all 17 theoretical entries answered; all mandatory requirements verified; weights separately runnable; no scope/privacy/integrity loss. | Executed notebook/provenance, final metrics/matrices/table/conclusion, actual app screenshot, requirements/environment records, archive/file SHA-256 and final PASS checklist. | WARN only bounded optional/non-material limits; FAIL on unmet required criterion/prerequisite, integrity/leakage/evidence/scope violation |
| M0-B (current) | All22 planning validation gates below;17 requested docs + root rules; stable147 IDs and mapped126 mandatory rows; original hashes unchanged | Actual documentation/hash/link/coverage/inventory checks | No runtime/model/test-execution claims; material design contradiction must be corrected or WARN/FAIL |

## M0-B planning validation checklist

1. Three original source digests and sizes unchanged.
2. All 147 academic IDs stable and classifications126/14/7 preserved.
3. Nine submission artifact categories covered.
4. All 17 theoretical entries assigned to notebook sections and verification.
5. All 25 DEC entries represented with conditional gates.
6. Every mandatory entry has implementation and verification milestone.
7. Twenty logical components map to the consistent planned file inventory.
8. Three model designs satisfy assignment inputs/architectures/training/configuration strength.
9. Shared group-isolated splitting and deterministic leakage exclusions are unambiguous.
10. One recurrent preprocessing implementation across training/inference, independent raw/HF path.
11. External workflow covers transfer, full fitting, durable interruption recovery and local CPU acceptance.
12. Exact dependency compatibility remains a mandatory M1 gate.
13. Artifact contract includes all three models, trusted reload and actual version-dependent HF outputs.
14. UI/inference includes all required controls/results and bounded offline loading.
15. Notebook plan covers Parts1-10, every theory question and nine deliverables.
16. Tests distinguish synthetic units/smoke from actual final-run/artifact/E2E evidence.
17. All ten roadmap milestones have prerequisites/tests/acceptance/evidence/recovery/status rules.
18. All documentation strictly UTF-8.
19. Relative Markdown links resolve to actual project documents; planned files are code-formatted rather than broken links.
20. No unsupported installed-runtime/GPU/performance claim.
21. Existing PDF/WSL/framework/resource/distribution limitations preserved.
22. Only authorized docs/root rules and necessary baseline/trace updates; no implementation/install/Git/data/model activity.

## Later evidence review

Use the matrix's per-ID verification owner plus the roadmap acceptance report for each gate. A model metric without actual run/source/data/split/config/artifact identity is not evidence. A green CPU unit CI job does not prove GPU training or final app integration. A model folder without verified payload/provenance does not satisfy persistence. Final notebook must execute with valid outputs in its declared mode; loaded histories have explicit run provenance.

No merge without explicit human approval. Do not publish datasets/model archives or start later milestones simply because documentation/tests are ready. See [roadmap](implementation_roadmap.md), [test tiers](test_strategy.md) and [M0-B report](m0b_acceptance_report.md).
