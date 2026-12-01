# Dataset audit

**Accepted planning baseline (M0-B user instruction):** M0-A including closure and DEC-001 through DEC-025 are accepted, subject to their recorded compatibility, resource, runtime and permission conditions. Earlier statements that human baseline acceptance was pending are historical. This acceptance does not verify unseen rendered PDF content or authorize execution beyond M0-B. See the [M0-B report](m0b_acceptance_report.md) and [roadmap](implementation_roadmap.md).

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-A only  
Audit date: 2026-12-01 (Africa/Cairo)

## Method and limits

Both files were independently parsed with Python 3.12.10 standard-library `csv.DictReader`, `newline=""`, `encoding="ISO-8859-1"` and strict CSV parsing. Every record had exactly six populated field positions; quoted multiline tweets were handled as records rather than counted as physical lines. Byte round-trips matched each original. ISO-8859-1 maps every byte, so successful decoding proves use of the mandated codec, not the true provenance of the source encoding or freedom from mojibake.

No pandas is installed. CSV has no inherent typed schema: runtime values here are strings, and inferred numeric types are reported separately. No `.head()`/`.info()` pandas execution is claimed. Missing counts mean zero-length fields; common NA-like literals (NA, N/A, NULL, null, NaN, nan, None, <NA>, #N/A) were checked and none occurred. Whitespace-only tweets are counted separately. This is an audit of original data, not a cleaned dataset.

Duplicate excess rows = sum(count-1) over equal keys; groups = number of keys with count > 1; rows in groups = sum(count) over those keys. Full rows use all six columns; Text+Label uses OriginalTweet plus original Sentiment; text uses case-sensitive, unchanged OriginalTweet. Conflicting labels mean one exact text has more than one distinct original label. Labels are collapsed in memory only.

| Source | Bytes | SHA-256 |
|---|---:|---|
| NLP Assignment.pdf | 71562 | `e2b081c7c0098637d687f35a7878936b34bf81e15819bc27829334258fc2c1d0` |
| Corona_NLP_train.csv | 10500262 | `684ff5f7382c7de2a3beb06fdc8d15520ab982f08b8124254b0c62586d146915` |
| Corona_NLP_test.csv | 1002494 | `73ae36853128f9013c1c44b219ffe61aa7c6b8bc643b1566f97564a454a42dd2` |

## Corona_NLP_train.csv

Shape: **41,157 rows x 6 columns**. Matches the supplied reference exactly. Strict decode, CSV structure and byte round-trip: passed.

| Column | Runtime/inferred type | Missing empty fields |
|---|---|---:|
| UserName | integer-valued strings (inferred integer) | 0 |
| ScreenName | integer-valued strings (inferred integer) | 0 |
| Location | string | 8590 |
| TweetAt | string | 0 |
| OriginalTweet | string | 0 |
| Sentiment | string | 0 |

UserName and ScreenName are numeric identifiers, not model features. TweetAt remains an unparsed string. All other fields are text. No missing Text or Label values occur.

| Quality check | Excess rows | Groups | Rows in groups |
|---|---:|---:|---:|
| Full row | 0 | 0 | 0 |
| Exact Text + original Label | 0 | 0 | 0 |
| Exact Text | 0 | 0 | 0 |

Conflicting exact-text groups: 0; involved rows: 0. Empty/whitespace-only tweets: 0. Irrelevant labels: 0. Unknown labels: none.

### Original class distribution

| Label | Count | Percent |
|---|---:|---:|
| Extremely Negative | 5481 | 13.3173% |
| Extremely Positive | 6624 | 16.0945% |
| Negative | 9917 | 24.0955% |
| Neutral | 7713 | 18.7404% |
| Positive | 11422 | 27.7523% |

### Simplified class distribution

| Label | Count | Percent |
|---|---:|---:|
| Negative | 15398 | 37.4128% |
| Neutral | 7713 | 18.7404% |
| Positive | 18046 | 43.8467% |

### Tweet length statistics

Character count is Python `len(original_text)` under the mandated decoding, including whitespace and line endings. Word count is `len(original_text.split())`, a whitespace count rather than linguistic tokenization. Standard deviation uses n-1; quantiles use linear interpolation at (n-1)*p. No model tokenizer is fitted.

| Statistic | Characters | Whitespace-separated words |
|---|---:|---:|
| count | 41157.0000 | 41157.0000 |
| mean | 204.2002 | 30.5003 |
| std_sample | 68.6551 | 11.5912 |
| min | 11.0000 | 1.0000 |
| p25 | 151.0000 | 21.0000 |
| median | 215.0000 | 32.0000 |
| p75 | 259.0000 | 40.0000 |
| p95 | 300.0000 | 48.0000 |
| p99 | 312.0000 | 52.0000 |
| max | 355.0000 | 64.0000 |

## Corona_NLP_test.csv

Shape: **3,798 rows x 6 columns**. Matches the supplied reference exactly. Strict decode, CSV structure and byte round-trip: passed.

| Column | Runtime/inferred type | Missing empty fields |
|---|---|---:|
| UserName | integer-valued strings (inferred integer) | 0 |
| ScreenName | integer-valued strings (inferred integer) | 0 |
| Location | string | 834 |
| TweetAt | string | 0 |
| OriginalTweet | string | 0 |
| Sentiment | string | 0 |

UserName and ScreenName are numeric identifiers, not model features. TweetAt remains an unparsed string. All other fields are text. No missing Text or Label values occur.

| Quality check | Excess rows | Groups | Rows in groups |
|---|---:|---:|---:|
| Full row | 0 | 0 | 0 |
| Exact Text + original Label | 0 | 0 | 0 |
| Exact Text | 0 | 0 | 0 |

Conflicting exact-text groups: 0; involved rows: 0. Empty/whitespace-only tweets: 0. Irrelevant labels: 0. Unknown labels: none.

### Original class distribution

| Label | Count | Percent |
|---|---:|---:|
| Extremely Negative | 592 | 15.5872% |
| Extremely Positive | 599 | 15.7715% |
| Negative | 1041 | 27.4092% |
| Neutral | 619 | 16.2981% |
| Positive | 947 | 24.9342% |

### Simplified class distribution

| Label | Count | Percent |
|---|---:|---:|
| Negative | 1633 | 42.9963% |
| Neutral | 619 | 16.2981% |
| Positive | 1546 | 40.7056% |

### Tweet length statistics

Character count is Python `len(original_text)` under the mandated decoding, including whitespace and line endings. Word count is `len(original_text.split())`, a whitespace count rather than linguistic tokenization. Standard deviation uses n-1; quantiles use linear interpolation at (n-1)*p. No model tokenizer is fitted.

| Statistic | Characters | Whitespace-separated words |
|---|---:|---:|
| count | 3798.0000 | 3798.0000 |
| mean | 213.8734 | 32.9113 |
| std_sample | 66.6776 | 11.7749 |
| min | 19.0000 | 2.0000 |
| p25 | 163.0000 | 24.0000 |
| median | 227.0000 | 34.0000 |
| p75 | 271.0000 | 43.0000 |
| p95 | 302.0000 | 50.0000 |
| p99 | 315.0300 | 54.0000 |
| max | 344.0000 | 62.0000 |

## In-memory label mapping

| Original | Simplified |
|---|---|
| Extremely Negative | Negative |
| Negative | Negative |
| Neutral | Neutral |
| Positive | Positive |
| Extremely Positive | Positive |

This exact mapping is explicitly authorized in the M0-A request. All 41,157 and 3,798 rows are represented in the simplified distributions. No Irrelevant or unknown class needs exclusion. The training majority is Positive (43.8467%); test majority is Negative (42.9963%). Neutral is the minority in both. These are imbalanced distributions; class imbalance can reward majority predictions and suppress minority recall. Macro F1 is proposed for model comparison, with per-class results retained.

## Cross-dataset overlap

Basic normalization is exactly `" ".join(text.split())`: collapse Unicode whitespace and trim edges, preserving case and punctuation. No URL removal, case folding, semantic similarity or full NLP preprocessing was performed.

| Key | Unique shared keys | Train rows involved | Test rows involved | Row-pair matches |
|---|---:|---:|---:|---:|
| exact_text | 0 | 0 | 0 | 0 |
| exact_text_original_label | 0 | 0 | 0 | 0 |
| whitespace_normalized_text | 1 | 1 | 1 | 1 |
| exact_text_simplified_label | 0 | 0 | 0 | 0 |

The one whitespace-normalized match has Neutral labels in both datasets:

- Train CSV record 2758 including header (zero-based data index 2756), UserName 6555.
- Test CSV record 3429 including header (zero-based data index 3427), UserName 3428.
- Record numbers refer to parsed CSV records, not physical lines.
- Normalized UTF-8 SHA-256: `8811248f9e7788f37e0dfc033a2675239894783cf4747b461bee44d514b8733a`.
- Raw tweet quotation omitted in closure; the normalized digest and parsed record identifiers above preserve reproducible evidence without unnecessary tweet publication.
- The test tweet includes leading whitespace and additional internal spaces; the training tweet does not.

Within training, basic normalization also produces **11 duplicate groups, 24 involved rows, 13 excess rows**, with no conflicting original labels. Test has zero such duplicate groups. Parsed training record groups: (2902,3263), (6971,16013), (9155,12482), (16211,24508), (16419,16820), (31158,33609,36735), (31559,31920), (31593,31631), (33495,33847,35419), (35370,38665), (39487,39649).

## Leakage interpretation and proposed control

Exact comparisons alone would miss observed overlap. Preserve the original files and external test set. Proposed for review: exclude the one training-side external-overlap record before final internal partitions; deduplicate or group whitespace-equivalent training records; create identical stratified partitions for all models. If deduplicating all 13 normalized excess rows and removing the distinct external-overlap training record, 41,143 training-source rows would remain; this is arithmetic only, not a created dataset or finalized split. Any policy must record counts and ordering, and later assess additional collisions caused by actual preprocessing.

Zero exact overlap does not prove absence of semantic duplication, user leakage, temporal shift or later preprocessing collisions. Neither source was modified; no tokenizer, full preprocessing or partition creation ran. Missing Location metadata (8,590 training, 834 test) must not be allowed to delete otherwise valid Text+Label rows accidentally.

## Reproduction specification

Use strict CSV reading as above. Compute hashes with `hashlib.sha256(path.read_bytes()).hexdigest()`. Count original labels with `collections.Counter`; aggregate the explicit mapping for three-class counts; divide counts by parsed record count for percentages. Build counters for tuples of all columns, `(OriginalTweet, Sentiment)`, exact text, and normalized text. Intersect train/test counter keys; sum source multiplicities and products for involved-row and pair counts. Group each text by a set of labels for conflicts. Compute raw character and whitespace word lengths, sample standard deviation and interpolated quantiles. These steps require only the installed Python standard library and reproduce the definitions used here.

## M0-A Closure: independently reproduced groups and policy simulation

The closure re-read both unchanged CSVs with `open(..., encoding="ISO-8859-1", newline="")` and `csv.DictReader(..., strict=True)`. It used `" ".join(raw_text.split())` as a deterministic comparison key, preserving the raw text in memory. Group IDs are SHA-256 of that normalized key encoded as UTF-8, not hashes of raw source bytes. No raw tweet is reproduced in this closure evidence.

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

There are nine groups of two rows and two groups of three: 24 involved rows and 13 excess rows. All 11 groups agree before and after simplification; no normalized original-label or simplified-label conflict occurs. External test has zero normalized duplicate groups. Exact cross-file text overlap and exact Text+original-Label pair overlap are both zero.

The sole cross-file normalized group is `8811248f9e7788f37e0dfc033a2675239894783cf4747b461bee44d514b8733a`: one training record (parsed record 2758 including header) and one external record (3429), both originally and simply Neutral. This historical label-consistency check is diagnostic only. The exclusion decision below uses external input text membership alone, never external labels. It is disjoint from all 11 internal duplicate groups.

### Proposed whitespace-level policy (pending human acceptance)

1. Treat both raw CSVs as immutable; verify SHA-256 before/after future processing. Derive stable record identities from source digest plus original parsed data-row ordinal. Select Text and Label before removing missing values, following PDF Part 1 ordering; missing Location alone does not exclude a sample. Unknown labels fail validation rather than being silently coerced.
2. Build the whitespace-normalized key without changing the raw text. Group development records by that key. If a group has multiple simplified labels, quarantine **every** development record in it. Record original and simplified label counts. Differing original labels that agree after simplification may collapse, with that fact recorded.
3. For remaining groups, exclude **all** development records whose key occurs in the external test text set. Preserve every external record unchanged. Inspect external input texts solely for contamination detection and integrity checks; no external labels or test metrics influence eligibility, model selection or hyperparameters.
4. For each remaining agreeing group, retain the record with the smallest original parsed data-row ordinal from the training source; preserve that representative's raw text. Exclude the other records as normalized duplicate excess. Resolve no ties by filesystem order, text length or label preference.
5. Log each excluded record with source digest, ordinal, group hash and one primary reason. Reason precedence is conflict quarantine, then external contamination, then duplicate excess. Keep additional reason flags for groups satisfying multiple conditions, but count each excluded row once. These are disjoint sets by construction.

### Exact in-memory simulation

| Disjoint accounting bucket, in policy order | Rows |
|---|---:|
| Original development candidate rows | 41,157 |
| Quarantined conflicting simplified-label rows | 0 |
| External-overlap development rows excluded after quarantine | 1 |
| Agreeing duplicate excess rows excluded after the preceding filters | 13 |
| Remaining development representatives | **41,143** |
| Original external test rows preserved | **3,798** |

Set assertions confirmed that exclusion buckets and retained rows are pairwise disjoint and exhaust the original 41,157 records. Retained normalized keys are unique (41,143), with zero remaining external key intersections. The external shared training record is a singleton, so no overlapping-group removal was double-counted. The former 41,143 estimate is now independently verified under this explicitly defined policy.

| Simplified class | Original development | Removed | Simulated remaining | Remaining percent |
|---|---:|---:|---:|---:|
| Negative | 15398 | 7 | 15391 | 37.4086% |
| Neutral | 7713 | 3 | 7710 | 18.7395% |
| Positive | 18046 | 4 | 18042 | 43.8519% |

These are simulated eligible counts, not split counts or final training metrics. No processed data, exclusion manifest or partition was written.

### Proposed M3 collision and leakage controls

During M3, audit recurrent-preprocessing equivalence and empty cleaned texts; no such preprocessing is run now. Proposed deterministic policy: exclude empty cleaned texts; quarantine entire conflicting simplified-label cleaned-key groups; for agreeing nonempty cleaned-key groups, collapse to the lowest original ordinal. Keep each retained equivalence group wholly within a single partition; any later change to group retention requires a documented accepted policy. Exclude development groups matching external cleaned-text keys using input texts only. External original rows remain complete and immutable; document fallback/error handling for any unusable external input without silently omitting it from evaluation.

Perform collision eligibility checks before creating final manifests; if already-created provisional manifests would be crossed, invalidate and regenerate them rather than allowing leakage. Keep identical eligible row IDs, labels and sample partitions across all models, even where eligibility comes from the recurrent pipeline. Fit learned preprocessing/tokenizer state only on training data. Deterministic, label-independent normalization may inspect held-out input text for contamination checking only. Keep test outcomes out of all policy/model tuning.

Record excluded rows, reasons, before/after class distributions, achieved split proportions and group-boundary checks. Audit near duplicates where practical using a documented method; do not claim complete semantic deduplication. The 41,143 count is the whitespace-stage result; M3 may reduce it further. No M3 execution or final splitting is authorized by this document.
