# M8 acceptance report

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Date: 2026-12-03 (Africa/Cairo)  
Status: **WARN — desktop/mobile visual acceptance and genuine screenshots pending.**

## Implementation and acceptance

Resumed the existing M8 implementation on `feature/m8-streamlit-deployment`, based on merged M7 main `ab255539b67e6a917cf68f865bf2a861918be990`. No implementation restart, calibration repeat, retraining, test reevaluation, dependency reinstall, Docker or M9 work occurred. The interrupted runtime script had a duplicate `model_id` dictionary keyword in evidence recording; that routine reporting error was corrected before acceptance completed.

`app.py` provides analyzer, comparison, model information and about pages, explicit validation/errors, confidence and three class probabilities. The process-wide manager serializes requests and keeps one selected spawned worker; switching stops/reaps the prior worker first. JSON IPC is bounded, responses/probabilities are validated, trusted artifacts are hash checked before load, and inference workers disable outbound socket connections. Parent imports remain framework-light. Inputs are not persisted as prediction history. Long inputs are bounded and sequences truncated under accepted preprocessing.

## Genuine runtime evidence

[Worker acceptance](../reports/manifests/m8/runtime_acceptance.json) uses the three public synthetic examples in `src/app_data.py`, not dataset rows. All nine predictions matched intended example tone:

| Model | Positive confidence | Negative confidence | Neutral confidence |
|---|---:|---:|---:|
| Simple RNN | 0.976896 | 0.962534 | 0.543939 |
| BiLSTM | 0.999106 | 0.999476 | 0.886425 |
| DistilBERT | 0.998805 | 0.998012 | 0.991678 |

These examples demonstrate application execution, not accuracy estimates. The record contains all actual probabilities, request/inference/load timings and observed RSS. Cold load times in this run were approximately 31.8 s RNN, 8.9 s BiLSTM and 6.6 s DistilBERT; filesystem/cache state affects these numbers.

Previously completed calibration is preserved: roughly 760/762/574 MiB peak RSS for RNN/BiLSTM/DistilBERT. [Memory profiles](../reports/manifests/m8/memory_profiles.json) bind the measurements to runtime identity and accepted freeze. Admission requires peak × 1.25 + 256 MiB available, before spawning; an incompatible or missing profile fails closed. This is a measured admission estimate, not an OS memory reservation or hard RSS cap. Sequential runtime checks verified actual worker reuse, identical repeated predictions, switching/reaping, final cleanup, cleaned-empty rejection, empty/invalid/oversized input, low-memory rejection before spawn, missing/corrupt isolated artifact fixtures and real-model forced timeout cleanup. The initial unsuccessful calibration attempt remains recorded rather than concealed.

[Real-model UI acceptance](../reports/manifests/m8/ui_acceptance.json) drives Streamlit AppTest with all three saved models, actual prediction results and three probability elements. It verifies blank and cleaned-empty errors, stale-result clearing on change, navigation, external coverage warning and HTTP 200 health. This is programmatic UI acceptance; it does not establish pixel layout or screenshots. The local server binds only `127.0.0.1:8501`, with telemetry disabled. No independent supported browser automation connection was available: browser inventory reported its access host unavailable; Windows Computer Use then stopped because it could not reliably verify Chrome's URL. It was not retried or bypassed.

## Verification

- Focused tests already completed: **30 passed** (app, inference and spawned lifecycle).
- Regression: `python -m pytest -m 'not compatibility' -q --basetemp=.runtime/m8-regression -o cache_dir=.runtime/m8-pytest-cache`: **167 passed, 18 deselected**. Compatibility/runtime-specific suites are not represented as run by this command; genuine actual-model checks are recorded separately above.
- `python -m compileall -q src scripts tests` and `python -m scripts.check_project --sources`: passed, including three original source sizes/SHA-256 and all 147 stable requirement IDs.
- [Preservation](../reports/manifests/m8/preservation.json): original sources, frozen M3 data/shared artifacts, accepted M4/M5/M6 models and training payloads match the pre-M8 snapshot; **62/62 M7 evidence files** unchanged. No held-out labels were parsed by preservation checks.
- [Notebook execution](../reports/manifests/m8/notebook.json) records full sequential execution of every implemented code cell in verified-artifact mode, including the Part 9 deployment section. It loads genuine evidence without retraining or reevaluating held-out partitions.

Native stderr warnings (TensorFlow oneDNN CPU fallback, Streamlit bare-mode context and deprecated width argument) occurred; acceptance assertions and durable JSON records passed. PowerShell reports native stderr as an error stream, so redirected command exit alone is not used as evidence of acceptance failure or success.

## Required manual visual acceptance

Start the existing environment with `python -m streamlit run app.py`; open `http://127.0.0.1:8501` manually. Use only the built-in synthetic examples. Save genuine, unedited screenshots under `reports/figures/m8/` with these filenames; none exist or are claimed yet:

1. `desktop_distilbert_positive.png`: desktop viewport, default DistilBERT, Positive example, Analyze; show actual label/confidence and all three probabilities (scroll if necessary; add `_probabilities.png` if needed).
2. `desktop_rnn_positive.png` and `desktop_bilstm_positive.png`: switch to each model and analyze Positive; verify old result clears and new result names the selected model. Compare values with the evidence record within ordinary floating-point tolerance.
3. `desktop_empty_error.png`: clear text, Analyze; capture explicit empty-input error and no stale prediction. Also try `the and 123` with a recurrent model and verify cleaned-empty error; save `desktop_cleaned_empty_error.png`.
4. `desktop_comparison.png`: Model Comparison, External test; show conditional 3,796/3,798 recurrent coverage warning. Visit Model Information and About; check navigation and readable content.
5. `mobile_analyzer.png` and `mobile_prediction.png`: browser responsive viewport **390 × 844 CSS pixels** at 100% zoom; check sidebar open/close, model control, text input, button, result and probabilities. Verify no clipped controls or horizontal page overflow; scroll as needed and capture additional probability view if required. Emulation is not physical-device testing.

Record browser/version, viewport sizes, date, observed results and any layout defect. Do not claim completion from CSS or AppTest. When screenshots are supplied, review them and append their actual hashes/results to M8 evidence and notebook; execute the notebook again if its evidence content changes.

## CI checkout correction

The first PR CI run passed foundation but found the comparison CSV pinned to Windows CRLF bytes while Git stores LF. The app asset allowlist now pins both exact known CSV representations; arbitrary content still fails integrity. No M7 file was changed. A focused tamper/checkout test was added and all **31 focused tests passed** after the correction. Genuine-model evidence and notebook remain valid because inference and their inputs were unchanged. Final exact-head CI is recorded on PR #8.

## Delivery boundary

M8 remains WARN until required visual evidence is reviewed. The PR must clearly carry that limitation and remain unmerged. M7's accepted WARN for conditional external recurrent coverage and the original PDF visual provenance limitation remain unchanged. M9 readiness is conditional on M8 visual closure and explicit next-milestone approval. No model/data publication or hosting is authorized.
