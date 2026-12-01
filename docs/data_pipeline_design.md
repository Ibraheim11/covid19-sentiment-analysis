# Data pipeline design and contracts

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Immutable source and canonical records

The two CSVs are independently decoded with ISO-8859-1, strict CSV structure and quoted-newline handling. Encoding success does not establish original byte provenance. Expected ordered source columns: UserName, ScreenName, Location, TweetAt, OriginalTweet, Sentiment. Require all six, reject duplicate/unnamed columns, malformed records and unapproved schema drift. Only OriginalTweet/Sentiment are model-required fields; rename their selected working columns to Text/Label before missing removal. IDs/dates/location are audit metadata, never model features.

RawRows schema: source_sha256:string[64 hex], source_role:development|external, row_ordinal:uint64 (1-based parsed data record excluding header), sample_id:string[64 hex], raw_text:string|null, original_label:string|null. Preserve original source bytes; do not normalize raw_text in place. Derived view adds simple_label:Negative|Neutral|Positive, label_id:0|1|2, whitespace_fingerprint, recurrent_text, cleaned_fingerprint, group_id and status. The publicly exposed dataframe for the assignment keeps Text and Label only; operational provenance is maintained separately keyed by sample_id. Transformer text is raw_text, not recurrent_text or a dedup-normalized reconstruction.

Mapping: Extremely Negative/Negative -> Negative; Neutral -> Neutral; Positive/Extremely Positive -> Positive. Remove Irrelevant development rows if present with reason; reject any other unexpected label before splitting. Missing Text/Label development rows are excluded with reasons; whitespace-only input is explicit empty_text. Missing Location alone excludes nothing. No observed raw development or external Text/Label is missing and no Irrelevant occurs, but implementations must handle these cases.

External input records are kept complete and unchanged. Their labels are loaded by a separate evaluator only after freeze; label-free contamination functions receive (sample_id, raw_text), never labels. Historical M0-A class/label diagnostics are not development selection evidence. If an external label is missing, unknown or Irrelevant later, stop final metric computation and report integrity/label incompatibility instead of dropping external records or inventing a label. Keep every external input/prediction-status row in evaluation evidence.

## Stable identities

Canonical UTF-8 encodings and SHA-256 are used; never Python hash() or row order after a dataframe shuffle.

- sample_id = SHA256 of canonical JSON array ["sample-v1", lower-case source byte SHA-256, source_role, original row_ordinal]. Canonical JSON: UTF-8, ensure_ascii=false, separators comma/colon without whitespace, sorted object keys, no NaN/Infinity, newline-free payload. Array ordering is fixed. Reject duplicate IDs; a changed source digest creates a new sample universe.
- whitespace key = " ".join(raw_text.split()), case/punctuation preserved; fingerprint = SHA256(key UTF-8), identical to M0-A group hashes. Verify key equality within same hash bucket to guard against accidental collision.
- cleaned key = exact final recurrent_text from the fixed versioned pipeline; fingerprint = SHA256(cleaned key UTF-8). Store preprocessing/resource spec digests separately in the dataset identity; don't compare cleaned fingerprints produced by different specs.
- equivalence group = connected component of equal whitespace keys OR equal nonempty cleaned keys. group_id = SHA256(canonical JSON ["group-v1", sorted original member sample_ids]). Preserve full member lineage including collapsed records in the group manifest.
- dataset_id = SHA256(canonical JSON containing source digests, schema/label/normalization/cleaning/resource versions and ordered eligible IDs/labels/groups). Provisional M2 manifests include stage=whitespace and only known spec fields; they are never accepted for training. Final M3 identity includes the complete eligibility/resource specification. A manifest's own digest is over its payload excluding its own digest field (self_hash or payload_sha256, as defined by that schema); external path names/timestamps are not identity inputs.

Fixed cleaning resources are provisioned separately before M3. Eligibility cleaning is deterministic without fitting any dataset-dependent vocabulary or parameters. Held-out input text may be processed for approved contamination checks, not class-driven tuning.

## Lifecycle and disjoint exclusion policy

```mermaid
flowchart TD
  A["Verify immutable CSV digests and schema"] --> B["Stable IDs; selected Text/Label; simplify"]
  B --> C["M2 whitespace groups and external input fingerprints"]
  C --> D["Quarantine conflicts; exclude external overlap; collapse excess"]
  D --> E["M3 fixed recurrent cleaning; detect empties"]
  E --> F["Equivalence components using both key types"]
  F --> G["Quarantine conflicting groups; exclude external input collisions"]
  G --> H["Collapse agreeing groups deterministically"]
  H --> I["Final eligibility and exclusion manifests"]
  I --> J["One group-stratified split manifest"]
  J --> K["Fit recurrent tokenizer on train IDs only"]
  J --> L["Use preserved raw text for HF tokenizer"]
```

Per stage, reason precedence is invalid required field/label (unknown is error; Irrelevant development exclusion), empty raw/cleaned input, simplified-label group conflict, external input contamination, agreeing-group duplicate excess. Evaluate the whole stage's equivalence graph before exclusions so a collapsed row cannot hide a conflict or external edge. Prior-stage exclusions stay excluded; report first primary reason plus secondary flags and lineage, never count the same source row twice.

Whitespace stage: quarantine every conflicting simplified-label group, exclude every remaining development record with an external whitespace key, then retain minimum original row_ordinal from each agreeing remaining group. Original labels may differ if simplified labels agree; record both label sets. This exactly matches accepted closure policy. M0-A independently simulated 41,157 - 0 - 1 - 13 = **41,143** representatives, class counts 15,391/7,710/18,042. This remains simulation, not generated data.

M3 stage: keep lineage from all prior members; exclude cleaned-empty development texts, quarantine entire conflicting-label components, exclude all development components touching external whitespace OR cleaned nonempty keys, then collapse agreeing components to the minimum original training ordinal. External cleaned-empty inputs remain in the complete external set; the recurrent model returns a typed empty-cleaned status, while transformer evaluation may still proceed. The full external denominator and per-model coverage/failures are reported; no silent conditional subset or fabricated distribution.

All final retained components are isolated in one split; no source ID can cross splits. If changing preprocessing creates a collision across existing partitions, invalidate provisional split/tokenizer/run artifacts and regenerate the common manifests before any final training. Never repair boundaries after seeing test metrics. Identical eligible sample IDs/labels/partitions apply to all three models. A recurrence-specific eligibility loss therefore reduces every development model's universe, and this tradeoff is documented.

Near-duplicate audit in M3: deterministic character 5-gram Jaccard on development/approved external inputs using a bounded candidate index, fixed threshold proposed 0.90 and versioned token-independent comparison. Report candidate counts and resource limits. Under the default policy these are audit-only findings and do not alter eligibility. Adding reviewed equivalence edges requires an explicit versioned policy change before training/freeze, with the fixed reviewed edge list included in the policy identity, full common-manifest regeneration and no external-label or test-outcome input. No automatic semantic claim or test-outcome-driven exclusion. If compute/permission prevents this practical audit, WARN with scope and no claim of complete semantic deduplication.

## Deterministic grouped split algorithm

Use one version-verified scikit-learn StratifiedGroupKFold with n_splits=10, shuffle=True, random_state=42 on records sorted lexicographically by sample_id; y=label_id, groups=group_id. Each yielded held-out fold is assigned a stable fold index in iterator order. Training = held-out folds 0-7 union; validation = fold8; internal_test = fold9. Do not use each fold's overlapping training indices as final assignments. No fold/seed is chosen based on model outcomes.

Precondition: at least ten independent eligible groups per class and three nonempty classes; otherwise FAIL and seek a documented design change. This concrete algorithm attempts stratification while enforcing group separation; it does not guarantee exact 80/10/10 with arbitrary groups. Report achieved counts and class percentages. Warn/review before training if any partition class proportion differs by >2 percentage points from overall development or split size differs >2 points from target; never silently relax group isolation or retry seeds based on test results. Missing any class in train/validation/internal test is FAIL. This is a planning review threshold, not a claimed statistical guarantee.

Validate ID pairwise disjointness, full eligible-ID union, group pairwise disjointness, original/cleaned key separation, zero external intersections, matching labels/class order and manifest reproducibility. Same canonical inputs, pinned splitter version and spec must produce identical mapping and payload hash. External data is never a tenth/eleventh fold. M0-B performs no splitter call.

The algorithm is based on the documented group-stratification behavior, with 8/1/1 fold aggregation as this project's design: [scikit-learn StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).

## Report and manifest schemas (version 1; specifications only)

| Record | Required fields and types | Invariants |
|---|---|---|
| dataset_manifest.json | schema_version, stage:raw_audit\|whitespace\|final_eligible, dataset_id, sources:[role,sha256,bytes,rows,encoding,columns], label_mapping, policy/spec/resource digests, stage_counts, original/simple class counts, eligible_count, eligible_id_hash, exclusion_manifest_hash, group_lineage_hash, created_utc | Counts reconcile raw = excluded unique + retained; no private absolute paths; expected reference counts never substituted for observations |
| audit report | audit_version, source role/digest, parser/settings, dtypes, per-column missing, duplicates by key, conflicts, empty counts, class counts/percentages, char/word statistics, overlap key counts, findings:[severity,check,evidence] | Original/derived denominators explicit; metadata types distinguished from inferred CSV types; missing checks recorded |
| exclusions.jsonl | schema_version, sample_id, source_role/digest, row_ordinal, stage, group_id, whitespace/cleaned fingerprints, original/simple labels, primary_reason enum, secondary_flags:list, retained_representative_id nullable | One primary row per excluded development ID; no raw text; no external exclusion records that alter benchmark |
| split_manifest.json | schema_version, dataset_id, eligibility/spec/resource hashes, algorithm/name/version, seed, fold assignment rule, assignments:[sample_id,group_id,label_id,partition,fold], counts_by_partition_class, achieved_ratios, payload_sha256 | Every eligible ID exactly once; train/validation/internal_test only; stable canonical order |
| resource_manifest.json | schema_version, package versions, resource IDs/locators/licenses, file inventory hashes, preprocessing_version | Identical fixed resources for eligibility/training/serving |
| external input-view manifest | source_sha256, total_count, input_id_hash, raw_text_spec, contamination_key_hashes, status_count | Complete 3,798 observed inputs retained; evaluation uses source-linked labels separately |

Reports contain no raw text unless private/local and necessary. JSONL encodes UTF-8 with LF; record order is source ordinal or sorted sample_id as specified; arrays are sorted before hashing. Sharded/generated tensor files carry ID order hashes to detect label misalignment. Store manifests under reports/manifests/<dataset_id>; generated text/tensors under ignored data/processed/<dataset_id>. [Repository inventory](repository_structure.md) owns these paths.

## Recurrent encoding contract and acceptance

Use actual LabelEncoder with classes exactly ["Negative","Neutral","Positive"]; verify transform/inverse_transform yields 0/1/2 and persist trusted label_encoder.pkl plus readable label map in metadata. Classes are specified domain constants, not learned from test labels.

Fit Keras Tokenizer only on cleaned training rows, sorted by sample_id for tie determinism. Proposed oov_token="<OOV>", lower=False, filters="", split=" "; reserve pad 0 and OOV 1 and verify the chosen API's actual behavior. Candidate vocabulary cap: min(20,000, training unique-token count + 2), including pad/OOV capacity. No held-out word counts choose this cap. Use the same tokenizer/config for both recurrent models.

Recurrent max_len = clamp(ceil(training sequence-length 95th percentile),16,256), recorded with percentile algorithm and training-ID digest. If validation-only experiments later adjust a configuration, retain complete run history and never use tests. Pad post with zero and truncate post; use Embedding(mask_zero=True), consistent across train/serve. Ensure emitted IDs in [0,input_dim), OOV nonzero, all-zero sequences rejected. Recurrent max_len is independent of mandatory transformer max_length=128.

Save tokenizer, label encoder, sequence_config.json with fit-ID hash/vocab cap/OOV/pad/index rules/max_len/padding/truncation/preprocessing/resource digests. Inference must not refit or infer settings from an input. See [preprocessing](nlp_preprocessing_design.md), [model design](model_training_design.md) and [test strategy](test_strategy.md).
