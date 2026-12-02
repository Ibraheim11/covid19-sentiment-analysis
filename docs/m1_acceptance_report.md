# M1 foundation and environment acceptance report

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Date: 2026-12-02 (Africa/Cairo)  
Scope: M1 only; accepted main baseline `a051f7d8ca7fc70321736fabd16ba018b8b03fb4`.

## Local acceptance: PASS

The clean approved main baseline and all original source sizes/SHA-256 values were verified before work. The owning Windows account DELL created `feature/m1-project-foundation`; main remains unchanged. A project-local `.venv` uses verified CPython 3.11.18 x64 with pip 26.2.2. No global Python, driver, WSL or security-policy change occurred. Before installation: 1,327.4 MiB free RAM, 7.80 GiB usable total and 174.15 GiB free disk.

Implemented: strict immutable configuration/project-relative paths, schema/input bounds, canonical labels/JSON/SHA-256, explicit Python/NumPy/selected-framework seeding, basic logging, lightweight package boundaries, and read-only dataset discovery/source integrity. The approved future directories exist locally without placeholder implementations; data/raw and data/processed remain empty. Explicit NLTK setup, sequential synthetic compatibility checks, focused tests, minimal CPU CI and README instructions are included. No sentiment preprocessing, EDA, splits, final tokenizer fitting, pretrained download, sentiment training, academic notebook, app or M2 was implemented.

## Dependencies and resources

[Runtime pins](../requirements.txt): 89 packages. [Development pins](../requirements-dev.txt): runtime plus 95 additional packages. [CI pins](../requirements-ci.txt): seven lightweight packages. [Dependency provenance](../reports/manifests/environment/dependencies.json) contains 185 installed distribution records including bootstrap pip, official wheel URLs/hashes where recorded, and explicit bootstrap/hash-evidence qualifications. All installed versions match the manifests; a no-index dry-run requests no changes. The complete application lock is verified for Windows x64 CPU, not an untested external GPU or cross-platform lock. No NVIDIA CUDA packages were installed.

| Distribution | Actual version |
|---|---|
| accelerate | `1.16.0` |
| contractions | `0.1.73` |
| datasets | `5.0.1` |
| emoji | `2.16.0` |
| ipykernel | `7.4.0` |
| jupyter | `1.1.1` |
| keras | `3.15.1` |
| matplotlib | `3.11.2` |
| nltk | `3.10.4` |
| numpy | `2.2.6` |
| pandas | `2.3.3` |
| pip | `26.2.2` |
| pytest | `9.2.0` |
| scikit-learn | `1.9.1` |
| seaborn | `0.13.2` |
| streamlit | `1.68.0` |
| tensorflow | `2.20.0` |
| torch | `2.9.1+cpu` |
| transformers | `4.57.6` |

[Resource manifest](../reports/manifests/environment/resource_manifest.json): only stopwords, wordnet and averaged_perceptron_tagger_eng; 40 archive/extracted files hashed. Offline loading, English stopwords, WordNet and POS tagging pass using only the configured local resource directory. No punkt/omw or inference-time downloader is required. NLTK index license metadata is recorded literally: stopwords is **Unknown**, WordNet provides its notice and the tagger is MIT. The stopwords README/provenance is hashed; no corpus redistribution/upload is performed or implied. Later external transfer/redistribution retains its permission gate.

## Actual validation

Commands ran through `.venv/Scripts/python.exe` from the repository root:

- `-m pip check`: No broken requirements found.
- `-m pip install --dry-run --no-index -r requirements-dev.txt`: no changes required.
- `-m pytest -m 'not compatibility' -q --tb=short`: **33 passed, 5 deselected**, final run 0.42 seconds. The five deselections are separately executed real compatibility cases below, not silently skipped acceptance tests.
- `-m scripts.provision_nltk` and `-m scripts.provision_nltk --check`: three resources / 40 hashes PASS; setup is explicit, verification offline.
- `-m scripts.check_environment`: **5/5 PASS**. [Sanitized actual results](../reports/manifests/environment/compatibility.json).
- `-m streamlit version`: Streamlit 1.68.0; synthetic AppTest also passes.
- `-m compileall -q src scripts tests`: exit 0.
- `-m scripts.check_project --sources`: **PASS**: 28 Markdown files, 202 relative links, 147 academic IDs, 25 decisions and 3/3 original sizes/hashes.

| Separate subprocess | Result | Seconds | Sampled peak process-tree RSS (MiB) |
|---|---|---:|---:|
| common | PASS | 55.06 | 236.3 |
| tensorflow | PASS | 5.88 | 379.5 |
| transformers | PASS | 7.47 | 428.4 |
| nltk | PASS | 5.67 | 502.8 |
| streamlit | PASS | 1.19 | 58.0 |

TensorFlow CPU matmul, required Keras Tokenizer/pad_sequences and a locally created tiny .keras save/safe reload agree within 1e-6. PyTorch CPU matmul passes with torch.version.cuda=None. Hugging Face Auto classes, Trainer and accelerate import; tiny random DistilBERT config/three-label model, synthetic local tokenizer and safe-weight local-only save/reload agree within 1e-6. Common academic/notebook/visualization/test imports pass. No pretrained weights or final sentiment metrics are involved.

Framework cases ran sequentially with bounded threads and offline Hugging Face settings. Available RAM before/after the final suite was 2071.8/2283.1 MiB; these changing samples and small synthetic RSS values are not production-model/app capacity guarantees. Framework initialization is explicit; an isolated unit check confirms package/config imports load neither framework, NumPy nor Streamlit. Hash-seed configuration must precede process launch; numerical parity across hardware/versions is not guaranteed.

## Failures resolved and evidence limits

One official torch download connection closed; pip retried successfully. The initial pytest run had 19 passes and 14 setup errors because an existing user-temp directory denied access. tests/conftest.py now confines verified disposable temp roots to .runtime; final 33/33 pass. Initial pandas 3.1.2 native modules were rejected by Windows VerifiedAndReputableDesktop Application Control, propagating to datasets/seaborn/Trainer. Official PyPI pandas **2.3.3** passes under the unchanged policy, resolves all dependencies and passes the complete suite; that tested version is pinned. No file unblocking, security exclusion, policy edit, DLL renaming or Git ownership bypass occurred.

The first RSS sampler measured only the Windows venv launcher. It was corrected to include descendant processes; only the final process-tree readings above are valid. Earlier failed logs/reports remain local under ignored .runtime. The installer omitted one Jinja2 archive hash; an official-source re-fetch matched PyPI metadata, with that distinct evidence recorded. The detailed historical environment audit remains local, ignored and byte-identical to M0.

## Preservation and milestone boundary

Source hashes and unchanged historical requirement/decision documents are rechecked before commit; no raw text, private environment audit, resources, venv, caches, logs or generated model files are tracked. A-10-001 through A-10-011 have the M1 dependency foundation; final M9 academic verification and all later model/data gates remain pending. The 147 academic IDs and 25 DEC IDs are preserved.

The feature-branch commit/push, live SHA comparison, private visibility, pull request and CI results are post-execution evidence reported in the completion response; this report does not invent its own commit hash. CI uses only the seven-package foundation environment and no private sources, resources, framework weights or training. Main must remain at the accepted baseline. No merge is authorized. M1 is ready for review after preservation; M2 requires explicit human approval. External GPU allocation, external runtime/framework/serialization parity, data-transfer permission, resource-license metadata qualification and final model/app memory remain deferred conditions.
