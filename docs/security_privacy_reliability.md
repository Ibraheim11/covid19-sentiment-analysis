# Security, privacy and reliability

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Proportionate threat model

This is a local academic sentiment app processing user-entered text and permission-controlled COVID-19 tweet data. Main risks are untrusted serialized artifacts, accidental raw-data/secret publication, corrupt/misaligned bundles, oversized requests and memory exhaustion, test leakage, offline-resource surprises and interrupted cloud runs. No accounts, database, public authentication platform or complex production infrastructure is introduced.

| Risk / boundary | Lightweight control | Evidence / owner |
|---|---|---|
| Untrusted pickle/model execution | Accept only allowlisted project-generated bundle with trusted outer digest/provenance; verify every file before load; no user model uploads/paths; safe standard layers/weights | Rejection fixtures and real artifact trust/parity tests, M4-M7/M8 |
| Replaced manifest plus weights | Trust anchored in reviewed release/source record, not arbitrary companion SHA; authenticated transfer/destination permission checked | Signed/approved channel identity if available; actual export digest recorded; no trust claim from hashing alone |
| Archive corruption/path traversal/decompression abuse | Reject absolute/parent/symlink/duplicate paths; stream extraction with configured total/file size bounds and atomic staging | Malformed archive fixtures and full file hash inventory, M7/M9 |
| Raw tweets/identifiers/privacy | Raw/processed datasets ignored from public Git; permission review before cloud/upload/publication; hashed group evidence; minimal justified academic preview in private submission | Public sanitization checklist and approved file inventory, M2/M4/M9 |
| Secrets/private paths | Never commit credentials/.env/cloud configs/.aws/.codex/private logs; relative tracked paths; no environment-variable dumps | .gitignore/review and safe-log tests, M1/M9 |
| User input handling | String/blank/control/10,000-codepoint/40,000-byte bounds, no HTML evaluation, escaped UI display, reject unsupported model ID | T19/T21, M8 |
| Resource exhaustion | One global locked manager, one CPU model child, measured RAM headroom, bounded pipe messages/timeouts and cleanup | Process-count/RSS/timeout tests, M8 |
| Network/resource surprise | Preprovision verified NLTK/HF payloads; ordinary inference offline; no training/network downloader in app | Network-disabled real-artifact E2E, M8 |
| Mislabelled output | Canonical0/1/2 order in encoder/config/probabilities/matrices; shape/finite/sum checks; fail on inconsistent metadata | Contract/metric/round-trip tests, M3-M8 |
| Data/test contamination | Group key/spec invariants, label-free external input comparisons, shared manifest, validation-only choice and pre-test freeze | Exclusion accounting, disjoint sets and API-isolation evidence, M3/M7 |
| Dependency supply chain/compatibility | Approved official sources, exact verified versions and resolver snapshots; required legacy API gate; no arbitrary remote-code loading | M1 compatibility matrix; runtime rechecks M4-M8 |
| Cloud interruption/partial save | Best vs latest checkpoints, optimizer/RNG/state provenance, atomic completion markers, durable hash-verified exports | Interrupted/resume test and parent_run_id, M4-M6 |
| Unsafe or misleading logs | Run IDs/counts/error codes/timing instead of raw user text; sanitize stack traces/paths; private complete logs separate from public summaries | Log redaction tests and review, M1/M8/M9 |
| Reproducibility overclaim | Fixed seeds/config/resource/data identity; record hardware/library nondeterminism and exact resume limits | Run metadata and repeated contract tests; no promised bitwise GPU identity |
| Confidence/domain misuse | Estimated probability wording; COVID-19 Twitter domain/slang/sarcasm/language limits; no correctness guarantee | UI/notebook review M8/M9 |

## Failure and recovery rules

Source checksum/schema mismatch is FAIL before processing. Unknown labels or inconsistent IDs/maps fail rather than coercing. Corrupt/untrusted artifact is quarantined without deserialization; retain previous accepted bundle. Missing resources produce an explicit provisioning prerequisite, not hidden network recovery. OOM/timeouts kill/reap child and show a safe error; do not alter system/driver/WSL settings or silently predict with another model. Training failures remain incomplete with actual logs; resume verified state or restart under a new linked run ID.

Primary final metrics require complete predicted coverage; incomplete external predictions are not silently omitted. Any performance-driven change after final test exposure violates the selection protocol and must not be concealed. Approved contamination checks inspect external inputs without using external labels.

No unnecessary raw user text is persisted; ordinary app operation uses in-memory bounded requests. Screenshots use synthetic public text and exclude private desktop content. No automatic telemetry/client analytics or remote model calls are needed for the inference path. If future public multi-user deployment becomes necessary, revisit the threat model explicitly rather than quietly adding accounts/cloud infrastructure.

Only docs and root AGENTS.md are written in M0-B. Security controls above are future designs, not implemented safeguards. See [artifact trust](model_artifact_contract.md), [inference](inference_streamlit_design.md), [cloud recovery](cloud_training_workflow.md) and [tests](test_strategy.md).
