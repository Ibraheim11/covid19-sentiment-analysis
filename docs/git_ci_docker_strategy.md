# Git, CI and CPU Docker strategy

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Authorization and repository workflow

The workspace is not a Git repository. No Git initialization, branch, commit, remote, push, merge, CI file or Docker configuration is created in M0-B. M0-C is the proposed baseline audit/checkpoint milestone, but its actual Git actions require the explicit next task's authorization. Preparing a concrete checkpoint does not itself permit a remote publication or merge.

Plan a reviewed documentation baseline on main, small auditable commits, milestone evidence checkpoints and PR validation. Feature branches:
- feature/m1-project-foundation
- feature/m2-data-eda
- feature/m3-nlp-preprocessing
- feature/m4-simple-rnn
- feature/m5-bilstm
- feature/m6-distilbert
- feature/m7-model-evaluation
- feature/m8-streamlit-deployment
- feature/m9-final-delivery

No merge without explicit human approval. Never force-push/rewrite shared history, delete source or expose data/credentials to achieve a milestone. Authoritative requirements/DEC IDs remain stable. Later PR descriptions state behavior/change, validation and limitations, with genuine evidence; no fabricated scores.

## Tracked versus excluded

Track source/scripts/tests/configs/docs, dependency records and sanitized small manifests/metrics/figures/screenshots. Ignore original/root/raw-copy CSVs, processed tweet text/tensors, large weights/checkpoints, venvs, caches, .runtime, secrets/private service config and unsanitized logs. Assignment/data public redistribution requires rights review even when files already exist locally. Explicit approved model archives/releases keep large weights out of Git; no LFS/release/remote publication setup is performed here.

Before any later checkpoint: confirm source hashes, inspect actual changed-file inventory, validate Unicode/relative links/requirement coverage and secret/data exclusions, then perform only the authorized actions. Keep release archive digest outside its payload manifest as an anchor. Do not commit machine-specific absolute paths from audit evidence to a public repository without sanitization/review.

## Future CPU GitHub Actions design

Owner M1 writes a small CPU-only ci.yml after authorization, using verified Python 3.11-compatible dependencies. Run static/UTF-8/link/trace checks, deterministic unit tests and synthetic data/metric tests; record dependency/cache identity. No raw data upload, unnecessary pretrained model download, live external service or full training. Optional framework job uses compatible CPU builds and tiny random/synthetic smoke marked non-final. Cache package/resource assets by OS/Python/lock/hash; do not cache credentials or private datasets.

Artifact integration/E2E is an explicit provisioned tier using a trusted pinned model archive and allowed private data where needed. If weights are unavailable, mark prerequisite skip; do not claim actual-model acceptance passed. Full final training stays in approved external sessions. Required PR gates reflect relevant test tiers, not a green job that silently skips every meaningful integration test.

## Optional CPU Docker (M8)

Docker CLI/Compose versions exist historically, but daemon status/config access was not verified. Before optional work, verify authorized daemon access and memory. Plan a compatible minimal Python CPU image with pinned verified requirements, non-root app user where supported, preprovisioned NLTK resources, offline local artifacts mounted read-only or added via a verified permitted build step. Bind Streamlit to the required interface/port with an explicit health check; no GPU/CUDA dependency, training or inference-time downloads.

Model bundles are external read-only mounts by default; validate hashes/trust at startup. Dockerfile/context must not ingest root/raw/processed CSVs, secrets, unreviewed checkpoints or private configs. .dockerignore enforces this. Persistent logs contain safe metadata only. Resource limits and one-child manager remain relevant; containerization is not a memory fix. CPU image build/health/offline actual-model prediction test supplies acceptance evidence if Docker is elected.

Docker is optional under DEC-019. If unavailable/not elected, clearly record it in final engineering delivery; do not invent an academic Docker requirement. [Repository ownership](repository_structure.md), [test tiers](test_strategy.md) and [roadmap gates](implementation_roadmap.md) describe planned files and prerequisites.
