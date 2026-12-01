# Inference and Streamlit design

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## Shared interface and validation

src/inference.py exposes predict(text, model_id) -> PredictionResult; model IDs are exactly rnn,bilstm,distilbert. PredictionResult: schema_version, model_id,bundle_id, predicted_class,confidence,probabilities:{Negative,Neutral,Positive}, inference_ms optional, warning_codes optional. ErrorResult has stable error_code and safe message; never a fake sentiment result.

Require a string with non-whitespace content, at most10,000 Unicode code points and at most40,000 UTF-8 bytes. Reject NUL and unexpected non-whitespace C0 controls; do not silently coerce arbitrary objects. This is an application resource bound, not an academic tweet-length requirement. Inspect trimming only for validation; transformer raw string remains unchanged. Cleaned-empty recurrent inputs return a clear validation error, never an all-zero sequence or invented prior distribution. Unsupported model names are rejected before path resolution.

Before loading, verify trusted artifact origin/allowlist, hashes/bytes/schema/dependencies/resource digest and label mapping. File paths cannot be chosen by the user. Missing/corrupt bundles show setup/validation errors. Probabilities must be length 3, finite, each in [0,1] with sum absolute error<=1e-5. Reject invalid output rather than silently normalizing it. Argmax fixed-order tie chooses Negative then Neutral then Positive; confidence=max(p), displayed as an estimated model probability, **not a correctness guarantee**.

## Family-specific pipelines

```mermaid
flowchart LR
  X["Validated raw input"] --> R{"Selected model"}
  R -->|RNN / BiLSTM| P["Shared recurrent preprocessing"]
  P --> K["Saved Keras tokenizer"]
  K --> PAD["Saved post-padding/truncation + mask"]
  PAD --> KM["Saved CPU Keras model"]
  KM --> Q["Validate three probabilities"]
  R -->|DistilBERT| H["Saved local HF tokenizer, max_length=128"]
  H --> B["CPU eval mode + no-gradient forward"]
  B --> S["Stable softmax on logits"]
  S --> Q
  Q --> O["Class + confidence + all probabilities"]
```

Use exactly the M3 cleaner/resources/tokenizer/settings for recurrent serving; no app copy of logic. Keras probabilities are not softmaxed again. HF raw-text tokenization stays independent; call model.eval() and torch no-gradient/inference context, no dropout during prediction, CPU only. Masks and max_length=128 match training; no TF-IDF anywhere.

## Bounded memory and model lifetime

The Streamlit process imports lightweight config/contracts/manager only, not TensorFlow/torch at startup. Cache one process-global ModelManager keyed by accepted bundle digest, not three model instances. It supervises **one selected model subprocess** using a stdlib spawn context (Windows-safe main guard later) and a local pipe exchanging length-bounded JSON bytes; no network service/message broker is introduced.

Manager lock serializes load/switch/predict across sessions; do not hold one model per user session. On model change, finish/abort current request under the lock, terminate/reap the old child and close its pipe **before** starting the replacement. Child imports only the selected framework and resources. Same active model is reused; deselected models have no retained Python/tensor references in the parent. On app shutdown or bundle change, terminate/reap and invalidate manager state. Application resource cleanup must be tested, not assumed from deleting a Python variable.

Proposed cold-load timeout120s and prediction timeout30s are bounded failure deadlines, not performance promises; M8 measures/records acceptable values before delivery. A timed-out/unresponsive/OOM child is killed and reaped; return a safe error and require explicit retry, no automatic network fallback. Validate bounded pipe message sizes and worker return types; never pass uploaded pickle/object code through IPC. One manager may serve multi-session requests sequentially; UI explains busy state without leaking another user's input.

M7/M8 measure each model's peak CPU RSS in a controlled process. Before a load, require configured free-memory headroom at least measured_peak_RSS*1.25 plus256 MiB reserve, with the measured profile/version recorded; unknown profile or insufficient RAM blocks a normal load until an authorized controlled calibration succeeds. Historical0.97 GiB free is not assumed sufficient. Track actual available/peak RAM during acceptance; no swap/system setting changes or simultaneous all-model imports to force success.

Streamlit cache API details are verified at M1/M8. A bounded manager cache and explicit child teardown, rather than cache eviction alone, controls framework memory. [Streamlit resource caching](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource) documents shared-object/thread-safety considerations; this design uses a process-global lock. No promise that cache.clear by itself releases native framework memory.

## Interface behavior

- Clear title/project purpose, responsive single-column form with a full-width text area; desktop result can use small side-by-side class/probability panels that stack on narrow screens.
- Dropdown labels Simple RNN, Bidirectional LSTM, DistilBERT; selection changes no model until prediction is requested. No all-model startup loading.
- Predict button disabled while a request runs; explicit loading/busy state, no duplicate asynchronous predictions.
- Result: sentiment, estimated confidence percentage, all three class probabilities in fixed-order chart/table; optional measured warm inference time labelled with timing boundary.
- Validation messages for blank/too-long/cleaned-empty/unsupported input; separate model-loading/artifact/resource/prediction errors. Details may be in safe diagnostics, not private paths/stack traces in the UI.
- Short domain note: trained on COVID-19 Twitter data; sarcasm, slang, language/domain shift and long arbitrary text may be unreliable. Do not present a model sentiment as medical advice or proven truth.
- No training button, background fitting, network/model download or NLTK download during ordinary inference. No input history/raw-text logging by default.

Actual-model E2E acceptance must exercise all three dropdown paths, saved resources, finite probabilities, input errors, corrupt/missing artifacts, switching cleanup and responsive layout. Screenshots use safe synthetic demo text and genuine trained predictions; no mocked screenshot is final evidence. CLI direct model acceptance in M7 is distinct from true worker/UI E2E in M8. See [tests](test_strategy.md), [artifact trust](model_artifact_contract.md) and [security](security_privacy_reliability.md).
