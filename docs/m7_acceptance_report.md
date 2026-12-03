# M7 frozen-model evaluation acceptance report

Author: AI Engineer : Ibrahem Ashraf Shaldoum
Date: 2026-12-03 (Africa/Cairo)

## Status: WARN — completed with explicitly accepted recurrent coverage limitation

All six first evaluation records are genuine. All 23,649 model/record combinations are accounted for: **23,645 predictions and four typed failures** (two external cleaned-empty inputs for each recurrent model). The user explicitly confirmed retaining the approved rejection policy before exposure. External recurrent metrics are conditional on 3,796/3,798 successes; the full recurrent external benchmark remains **incomplete/FAIL against the original full-coverage gate**. This accepted exception is not presented as a full-benchmark PASS. DistilBERT and all internal evaluations have complete coverage. No retraining, tuning, refitting, resplitting, model changes, uploads, Streamlit or M8 work occurred.

## Integration, freeze and preservation

M6 [PR #6](https://github.com/Ibraheim11/covid19-sentiment-analysis/pull/6) merged normally at expected head `5f8355f4cff5eef87bf8679ebf91ae0b5b98969f` after both [manual CI](https://github.com/Ibraheim11/covid19-sentiment-analysis/actions/runs/47118088146) and [PR CI](https://github.com/Ibraheim11/covid19-sentiment-analysis/actions/runs/47118060360) returned exact-head success. Live mergeability was clean. The protection API returned a paid-plan HTTP 403; the normal server-enforced merge succeeded without bypass or repository-setting changes. Local main fast-forwarded to **`05f547d148532e0c992fead88ec34da79bdae02c`** and `feature/m7-model-evaluation` was created. Accepted branches remain preserved.

[Freeze manifest](../reports/evaluation/m7/freeze_manifest.json) payload digest: `3f2a9f2aea39cc7016729c50656a4f1b2554f25528497d7bce02181cdb5417ab`. Freeze timestamp `2026-12-03T14:24:46.011411+00:00` precedes the recorded first label access `2026-12-03T14:24:53.497347+00:00`. It binds 27 component/source/config/resource files, 17 frozen M3 data/tensor payloads, original-source hashes, canonical labels, validation selection and the input-only handling policy. Timestamp is separate from the payload digest. The new [final aggregate inventory](../reports/evaluation/m7/final_artifact_manifest.json) references the freeze; the freeze does not reference this later aggregate or test metrics, avoiding circular hashes. The accepted M6 inventory is unchanged.

Original-source hashes/sizes and every frozen M3/accepted model, tokenizer, history and checkpoint payload match accepted provenance. Sequential CPU loaders use trusted hashes, Keras safe mode, local-only safe HF weights, evaluation/no-gradient mode and one CPU thread. Public synthetic checkpoint probes passed actual-model reload equivalence. [Before](../reports/evaluation/m7/preservation_before.json) and [after](../reports/evaluation/m7/preservation_after.json) checks record preservation; original inputs, accepted artifacts and previous evidence were not rewritten.

## Actual held-out metrics

| Model | Partition | Predictions / total | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| rnn | internal_test  | 4,085/4,085 | 0.767197 | 0.760112 | 0.732061 | 0.741401 | 0.763849 |
| rnn | external_test (conditional) | 3,796/3,798 | 0.762645 | 0.751811 | 0.728733 | 0.733774 | 0.760255 |
| bilstm | internal_test  | 4,085/4,085 | 0.828152 | 0.827493 | 0.804529 | 0.813889 | 0.826967 |
| bilstm | external_test (conditional) | 3,796/3,798 | 0.824552 | 0.824760 | 0.801340 | 0.811531 | 0.823739 |
| distilbert | internal_test  | 4,085/4,085 | 0.909425 | 0.910355 | 0.893651 | 0.900943 | 0.908912 |
| distilbert | external_test  | 3,798/3,798 | 0.905213 | 0.906769 | 0.886211 | 0.895440 | 0.904731 |

Fixed class order is Negative=0, Neutral=1, Positive=2. Metrics use labels=[0,1,2], zero_division=0 and lowest-index argmax ties. Recurrent softmax outputs are validated directly; transformer logits receive one stable softmax. No failures receive invented probabilities. Metric JSON, reports, per-class CSV and 3×3 count matrices retain denominators, failure statuses, sample-order hashes, run/freeze identity and private prediction-file digests. Sample predictions and tweets remain ignored locally.

## Per-class findings and comparison

| Model | Partition | Neutral precision | Neutral recall | Neutral F1 | Neutral → Negative | Neutral → Positive |
|---|---|---:|---:|---:|---:|---:|
| rnn | internal_test | 0.702786 | 0.597368 | 0.645804 | 81 | 225 |
| rnn | external_test | 0.677239 | 0.588331 | 0.629662 | 70 | 184 |
| bilstm | internal_test | 0.828125 | 0.697368 | 0.757143 | 102 | 128 |
| bilstm | external_test | 0.825188 | 0.711507 | 0.764143 | 95 | 83 |
| distilbert | internal_test | 0.916176 | 0.819737 | 0.865278 | 62 | 75 |
| distilbert | external_test | 0.911232 | 0.812601 | 0.859095 | 68 | 48 |

DistilBERT ranks first, BiLSTM second and RNN third on both reported partitions; external recurrent scores retain their conditional denominator caveat. **DistilBERT remains the deployment default solely because pre-exposure validation macro F1 was 0.903800**, versus 0.822607 and 0.745415. Final test ranks do not change that choice. Neutral errors are quantified above rather than illustrated with private tweets. Class imbalance and overlapping language are plausible explanations, not proven causes. The JSON records also measure word-length summaries and confidently wrong predictions; probabilities are uncalibrated.

The notebook connects actual learning curves and validation/test gaps to generalization limits. Rising DistilBERT validation loss despite improving macro F1 is reported without changing the checkpoint rule. One split cannot establish statistical superiority or a causal overfitting explanation. COVID-era topic/time/user/language/annotation bias, bounded duplicate detection, context truncation (28 recurrent tokens/128 WordPiece tokens) and incomplete recurrent external coverage limit conclusions.

## CPU latency, sizes and training context

Same first 100 validation inputs by ascending canonical sample_id; batch 1; ten warmup calls; one timed pass; one CPU thread. Latency includes preprocessing/tokenization, CPU forward and probability conversion. Loading and UI are excluded. Loading below separately measures framework import plus tokenizer/model loading; it is one process-level measurement per model, with no controlled cold-cache claim. Exact dependencies, hardware/RAM/contention snapshots, individual times and the shared validation-ID hash are in benchmark JSON. Timings describe a shared interactive Windows i5-10300H host, not a performance guarantee.

| Model | Median ms | p95 ms | Loading s | Model bytes | Complete payload bytes | Training s | Training hardware |
|---|---:|---:|---:|---:|---:|---:|---|
| rnn | 62.683 | 97.018 | 34.457 | 30,955,278 | 51,178,027 | 90.093 | local Intel i5-10300H CPU |
| bilstm | 172.895 | 200.945 | 5.479 | 32,055,296 | 52,278,064 | 207.156 | local Intel i5-10300H CPU |
| distilbert | 63.079 | 103.437 | 13.967 | 267,835,644 | 268,785,441 | 1111.623 | Colab Tesla T4 GPU |

Model-only bytes mean stored .keras/.safetensors file sizes, not expanded tensor storage. Complete deployment-directory payload counts the model, applicable tokenizer/config/label files, accepted metadata/history and hash-required NLP resources, once per actual path. It excludes environment packages, application source, checkpoints/logs and historical manifests. Resource ZIPs required by the accepted inventory remain counted as stored payloads; these totals are not advertised as expanded disk usage. The size JSON separates model bundle and NLP-resource bytes and lists verified files. No comparable per-model compressed deployment archives were created. The accepted M6 GPU export ZIP is 247,320,383 bytes and contains export evidence as well as the model; it is not a like-for-like deployment-size comparison. CPU and Tesla T4 training durations are actual historical measurements on different hardware, not controlled training-speed benchmarks.

## Deliverables, checks and delivery

The [comparison CSV](../reports/evaluation/m7/model_comparison.csv) contains six model/partition rows with complete metric, coverage, selection, training, timing, size and provenance fields; validation is retained separately. Ten high-resolution [figure records](../reports/evaluation/m7/summary.json) cover six confusion matrices, separate internal/external comparisons, validation versus test and per-class F1. The [academic notebook](../notebooks/sentiment_analysis.ipynb) preserves preceding sections and adds actual reports, tables, all ten figures, error/generalization discussion and saved-model/tokenizer inventories.

Notebook execution: **20 code cells, 38 total cells, zero errors**, verified artifact mode. No test inference was repeated by notebook execution. Local regressions: **137 passed, 18 deselected**; focused evaluation checks: **16 passed, one compatibility check deselected**; opt-in offline adapter integration: **two passed** (the lightweight adapter case overlaps regression). Existing tests plus actual trained-model CPU reference checks remain distinct from synthetic tests. Initial regression execution had 34 temporary-directory setup errors with 102 passing cases; a fresh workspace-local basetemp resolved this without code changes. Commands/failure details are in [local checks](../reports/evaluation/m7/local_checks.json). Pip check, compilation, project/source checks, privacy/staging checks and preservation passed; final verification is recorded separately.

Delivery branch: `feature/m7-model-evaluation`, targeting main. Final commit, PR and exact-head remote CI are recorded in the PR/delivery response to avoid self-referential commit hashes. CI uses synthetic fixtures, local tiny models and no weight downloads/private evaluation. No datasets, sample predictions, model weights or archives are staged/uploaded. M7 PR remains unmerged.

M8 may use the validation-selected default and verified saved artifacts after explicit authorization. The accepted recurrent coverage limitation remains visible; a complete recurrent external benchmark is not claimed. Streamlit and final packaging remain later milestones. Historical unavailable rendered-PDF mapping verification is unchanged. Stop after M7.
