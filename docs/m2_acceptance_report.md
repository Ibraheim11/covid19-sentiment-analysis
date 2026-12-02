# M2 data engineering and EDA acceptance report

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Date: 2026-12-02 (Africa/Cairo)  
Milestone: M2 only

## Local acceptance: PASS

PR #1 head `138d890bbe0db16f742e9fc52bf7ef60ee7798a3`, successful CI and CLEAN/MERGEABLE state were verified under repository owner DELL. The explicitly authorized merge preserves its history. Local main fast-forwarded to `c8b496e47c72f45aac0bb8d7894ee8acfaad12e1`, then feature/m2-data-eda was created. No branch/history was deleted or rewritten. The existing Python 3.11.18 .venv/pandas 2.3.3 was reused without installation; pip check passes. M1 runtime compatibility evidence is reused, not re-audited.

## Actual data and exclusions

Originals remain immutable at root; data/raw is empty. Both CSVs pass exact digest/size checks, strict multiline-aware six-column parsing and whole-field-content equivalence against pandas ISO-8859-1 loading. Model fields are selected/renamed before missing decisions. Raw transformer text remains unchanged; empty fields and literal NA-like strings have distinct semantics. Unknown development labels fail explicitly.

- Development: **41,157** original -> **41,143** whitespace-stage representatives.
- Whitespace duplicate groups: **11**, excess rows **13**; conflicting groups **0**.
- External overlap exclusions: **1**; total disjoint exclusions **14**.
- Missing development Text/Label, whitespace-empty text/label and Irrelevant: **0**; missing Location **8,590**, retained unless another approved reason applies.
- Original exact-text/full-row duplicate excess: **0/0**. Whitespace normalization explains the additional groups.
- External: **3,798/3,798** input rows preserved with ready status, unchanged raw text and source-linked IDs. No external labels enter the contamination interface, development selection, plots or class-frequency decisions.

| Simplified development class | Before exclusions | Eligible | Eligible percent |
|---|---:|---:|---:|
| Negative | 15,398 | 15,391 | 37.4086% |
| Neutral | 7,713 | 7,710 | 18.7395% |
| Positive | 18,046 | 18,042 | 43.8519% |

Original five classes: Extremely Negative 5,481; Negative 9,917; Neutral 7,713; Positive 11,422; Extremely Positive 6,624. A separate standard-library CSV/Counter calculation independently reproduces all observed reference counts; expectations are acceptance assertions, never pipeline-generated substitutes.

## Saved outputs and EDA

Dataset identity: `ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e`; stage=whitespace, training_ready=false. [Aggregate statistics](../reports/manifests/ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e/aggregate_statistics.json) and [dataset manifest](../reports/manifests/ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e/dataset_manifest.json) contain real counts, missingness, dtypes, duplicate/exclusion reports, length statistics, source/payload hashes and aggregate provenance. Sample IDs/text/labels, full group lineage, exclusions and identity payloads remain in six ignored private files under data/processed/<dataset_id>. The public manifest contains their hashes/byte counts rather than individual records. Stable sample IDs use source digest/role/original ordinal; full-key checks detect fingerprint collisions. Conflict > overlap > duplicate precedence, secondary flags and representative lineage are tested.

Five [figures](../reports/figures/ff6b70ae5ba326fc1f42a3cdb3d82cdbbac87e769585ce18b71801a1c118302e) are generated, visually inspected and validated as 2,200 x 1,320 PNGs at nominal 220 dpi: original classes, simplified classes, before/after exclusions, raw character lengths and whitespace word counts. Overlaid length plots use development data only. Original mean/median/p95/max are 204.2002/215/300/355 characters and 30.5003/32/48/64 whitespace words. Raw length is not a model-token or padding estimate. Positive is largest and Neutral smallest; the notebook explains imbalance and why aggregate accuracy can hide minority-class weakness without claiming model results.

## Notebook and tests

[notebooks/sentiment_analysis.ipynb](../notebooks/sentiment_analysis.ipynb) uses the user-requested filename rather than creating a second historical planned notebook. **All five code cells / 11 total cells executed with zero errors** through the project interpreter and a temporary local kernelspec. Imports/reproducibility are centralized; source modules own business logic. Actual head/shape/info/class inspection, cleaning, plots and A-01-017/018/019 answers are present. Head output is explicitly redacted in both fields; no raw tweet/identifier/location or external label preview is published. It is a provisional M2 notebook, not an unredacted final M9 submission. Source code hashes, runtime/config identity and actual Git tip at execution establish its provenance.

Actual commands (through .venv/Scripts/python.exe):

- `-m pytest -m 'not compatibility' -q --tb=short`: **79 passed, 5 deselected**, final run 0.95 seconds. Includes all 33 M1 unit regressions plus 46 M2 cases. Five unchanged opt-in M1 framework compatibility cases are deliberately not repeated.
- `-m scripts.audit_data`: real-source pipeline and aggregate outputs PASS.
- `-m scripts.execute_m2_notebook`: five executed code cells, no errors; images embedded and previews redacted.
- Independent local CSV verification and rerun: **13/13 output files byte-identical**, covering six private payloads, two aggregate manifests and five figures. Reconciled eligible/excluded ID union/disjointness, minimum-ordinal representatives, zero eligible external-key intersection, raw-text preservation and complete external row alignment.
- `-m pip check`: no broken requirements found; `-m compileall -q src scripts tests`: exit 0.
- Project integrity validation: 29 Markdown files, 210 relative links, 147 academic IDs, 25 decisions and 3/3 source checksums PASS. All six private output files are ignored; the local environment audit hash is unchanged. Staged review and Git/CI preservation are verified after this report is finalized.

Focused cases cover strict schemas/quoted multiline Latin-1, parser widths, source hashes, missing fields/Location, all mappings/unknown labels, deterministic IDs/shuffling, Unicode whitespace, agreeing/conflicting groups, input-only overlap, collision rejection, accounting, JSONL/manifest integrity and deterministic end-to-end synthetic reruns. CI extends the pinned lightweight manifest with already-verified pandas dependencies and runs all synthetic tests without private CSVs, model downloads or training.

An initial inspection reader used Python splitlines(), which also splits Unicode separators inside valid JSON strings. Inspection was corrected to physical UTF-8 JSONL lines and regression-tested; generated data was not corrupted or changed. A bar-label spacing improvement was made after visual review and the final notebook/figure hashes regenerated. Local execution logs and earlier figure snapshots remain ignored.

## Boundaries and next gate

All 147 academic IDs, 25 decisions and prior reports remain preserved. M2 implements/verifies A-01-001 through A-01-019 at its current execution/privacy scope; final M9 completeness/academic submission remains pending. Sources and the historical local environment audit are reverified unchanged, private payloads excluded, and only code/tests/notebook/aggregate evidence staged. Commit/push/live remote SHA, private visibility, PR and CI outcomes are post-execution evidence in the completion response rather than invented here.

No full NLP preprocessing, tokenizer fitting, final train/validation/test splitting, pretrained model download, sentiment training, GPU/system configuration or M3 work occurred. M3 still requires cleaned-empty/collision/near-duplicate audits and common final group-isolated manifests; 41,143 is provisional. Existing source PDF visual-provenance and external runtime/resource/transfer-permission conditions remain explicit. There is no local M2 blocker; its PR must not be merged and M3 needs explicit human approval.
