# External GPU training and recovery workflow

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Execution boundary

Colab GPU is preferred and Kaggle GPU fallback; neither has been accessed or verified. Local Codex owns source/tests/integration/artifact validation/CPU deployment. Human permission, actual service policy, allocation and runtime capabilities govern any later upload/download/training. No cloud session, credential, upload or training is launched by this plan.

| Step | Owner / milestone | Input and action | Required output/evidence | Failure / recovery |
|---|---|---|---|---|
| 1 | Local M4-M6 | Prepare reviewed source version, immutable source hashes, configs, frozen split/resource manifests | Approved commit when Git exists or deterministic source archive SHA-256; no reliance on uncommitted hidden notebook logic | Stop on dirty/unidentified source; make a reviewed versioned archive |
| 2 | Human/local before transfer | Verify dataset/assignment/code-use rights and intended Colab/Kaggle destination; exclude secrets/external labels from development training bundle | Permission record, allowed files/destination/access scope | No permission -> no upload; do not infer from possession of CSV |
| 3 | Approved external session | Transfer only approved source, development data, manifest/resource assets; external input fingerprints if permitted | Transfer inventory with role, bytes and SHA-256 | Partial transfer stays staging; verify before use |
| 4 | External preflight | Recompute CSV/source/archive hashes, enforce ISO-8859-1 and integrity contracts | Hash report matching local release | Mismatch -> stop and retransmit; never normalize/edit source to make hash match |
| 5 | External preflight | Verify split manifest hash, data/spec/resource identity and train/validation ID coverage | Exact eligible and partition IDs; no resplitting | Missing manifest -> stop; regenerate locally before authorized transfer |
| 6 | External M4-M6 | Capture Python/deps/GPU/driver/framework detection; verify one tiny device operation and CPU serialization compatibility plan | Actual hardware/memory/runtime records and compatible dependency lock evidence | No GPU/quota -> wait or approved Kaggle fallback; no promised device |
| 7 | External smoke | Separate evidence_mode=smoke; tiny training-only/synthetic inputs; verify finite loss, forward/save/reload and persistence access | Explicit smoke run and artifact metadata; not final metrics | Fix source/config via reviewed version; don't report smoke as completed academic training |
| 8 | External M4/M5 | Train RNN then BiLSTM on full eligible training IDs, same manifest, actual 5-10 epochs and batch 64/32 | Complete run/history, validation-best and latest resumable checkpoints | OOM -> permitted batch fallback logged; interruption -> verified latest compatible checkpoint |
| 9 | External M6 | Fine-tune DistilBERT full train IDs, raw inputs, length 128 and validation-only selection | Actual effective batch, precision, device and checkpoint evidence | Controlled documented memory fallback; never drop samples/use tests |
| 10 | External per epoch | Persist latest complete checkpoint and validation best to permitted durable storage | Atomic checkpoint directory, hashes, completion marker and run status | Ephemeral /content or working directory alone is insufficient |
| 11 | External per epoch/end | Export append-safe logs/history/validation metrics/environment/source IDs | Epoch progress files and final complete run record | On restart detect/truncate only incomplete trailing log record; preserve completed records |
| 12 | External complete run | Export saved model/tokenizer/label map/sequence/resources metadata | Contract-compliant deployment bundle | Missing payload -> run incomplete; don't infer from a folder name |
| 13 | External exporter | Compute all payload digests and safe archive inventory; manifest external to its own self-hash | artifact_manifest + archive SHA-256 from trusted channel | No self-referential hashing; reject path traversal/symlink payloads |
| 14 | Approved local transfer | Download/transfer bundle plus histories/metadata | Staged local archive whose digest matches approved export | Retry partial transfer; never overwrite previously accepted bundle in place |
| 15 | Local M4-M7 | Validate file presence/hash/specs/source/split/run identity before trusted deserialization | Artifact acceptance report; versioned promotion | Bad trust/hash -> quarantine bundle, no pickle load |
| 16 | Local CPU M4-M7 | Offline three-class predictions on synthetic known-ID probes; save/load equivalence and memory checks | CPU-reloadable bundle for each model, authentic tests | Incompatible version -> reproduce matching approved runtime or re-export from provenance; no test retune |

External training needs train/validation inputs only. Keep internal/external test labels out of runner bundles; M7 local frozen evaluation opens them. Where cloud access to a full source CSV technically contains development test labels, loader APIs still expose only manifest-selected train/validation records to training, and no test metrics are computed. Prefer a permission-approved partitioned private transfer derived in M3 with immutable source lineage. External input keys for contamination are generated by approved local checks; no training code needs external labels.

## Durable checkpoint and session design

Before full training, verify permitted durable storage writes and readback/hash checks; if persistence cannot be proven, do not start a final run. Colab/Kaggle session length and GPU type are not guaranteed. Persist after each epoch and optionally at bounded optimizer-step intervals when supported; incomplete writes use staging names. Keep latest resumable and best validation checkpoint separately; do not overwrite a completed accepted run.

Recurrent resume must retain model/optimizer state, completed epochs, RNG/seed, data order/shuffle state where supported, best score/epoch and early-stop patience. Transformer resume includes optimizer/scheduler/scaler if used, RNG, Trainer state and global step. Verify config/source/data/split/dependency identity before resume. If exact restoration cannot be established, label restart as a new run with parent_run_id; do not claim bitwise continuation. An interruption before complete epoch 5 cannot be reported as a successful recurrent final run. Record CPU/GPU nondeterminism limits.

Complete/partial/failed/resumed runs have explicit statuses. Durable locations must be access-reviewed; do not place secrets in mounted notebooks or logged commands. Never hardcode a user Drive path in tracked source. Transfer config/manifests with relative paths and checksum allowlists. Persistent checkpoints remain private large artifacts; export only the chosen accepted model to the final public/archive mechanism when rights allow.

## Local integration and stopping rules

Only promote after [artifact contract](model_artifact_contract.md) and offline CPU tests pass. Actual M1 dependency locks must support external saving and local loading; keep separate environment records if training stacks differ. Selective CPU worker loading handles framework memory; no local CUDA change is required. Smoke evidence, real training history and final frozen test metrics are different records; don't fill missing evidence with synthetic estimates.

If no acceptable GPU, permission, persistence or compatible inference runtime exists, record WARN/FAIL for the affected execution milestone and stop; do not silently substitute a reduced final training set. Reaching an accepted milestone never grants permission to start the next.
