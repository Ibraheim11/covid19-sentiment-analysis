# NLP preprocessing design

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-B only  
Planning date: 2026-12-01 (Africa/Cairo)

M0-A and DEC-001 through DEC-025 are accepted by the M0-B user instruction as the engineering planning baseline, subject to compatibility, resource and runtime verification. Specifications below are designs for later authorized milestones, not implemented or measured behavior. See [accepted decisions](preliminary_decisions.md), [academic matrix](requirements_traceability_matrix.md) and [source limitations](m0a_closure_report.md).

## One recurrent function, separate transformer path

Owner M3: src/preprocessing.py exposes preprocess_recurrent(text, spec) -> CleanResult. Fields: cleaned_text, tokens, raw_char_count, status:ok|cleaned_empty, preprocessing_version and resource_spec_sha256. Non-string, unsafe control input or absent resource raises a typed error. It does not fit corpus statistics or mutate raw_text. Training, dataset eligibility and runtime worker call this same implementation; notebooks/scripts only orchestrate.

The following order is the proposed fixed version-1 specification, tested and frozen before generating final M3 manifests. No stage executes in M0-B.

| Order | Operation | Reason and exact policy |
|---|---|---|
| 0 | Validate | Require string; distinguish raw empty from cleaned-empty; reject NUL and non-whitespace C0 controls; bounded input length at app. Preserve unmodified raw_text separately. |
| 1 | HTML/entity handling | Decode entities; parse tags without execution, ignore script/style contents, replace structural tags with spaces. Bounded malformed input uses a deterministic conservative parser result, never evaluates HTML/JS. |
| 2 | Case and apostrophes | NFC-normalize working text; lowercase; normalize curly apostrophes to ASCII. No destructive apostrophe deletion yet. |
| 3 | URLs | Remove http/https/www URL spans as spaces, case-insensitively, including query/fragment until whitespace/markup boundary; test adjacent punctuation. |
| 4 | User mentions | Remove standalone @username spans at token boundaries; preserve surrounding words. |
| 5 | Emojis to text | Use approved emoji package demojization into English descriptors with space delimiters, replace descriptor underscores with spaces. Record package/version/alias policy. |
| 6 | Contractions | Apply contractions package with pinned table plus reviewed canonical negation overrides: can't/cannot -> can not, won't -> will not, shan't -> shall not, residual n't -> not with verified suffix rule. Lowercase any expanded text. |
| 7 | Hashtag symbol | Replace # symbol only, keep the following word; underscores act as word boundaries at punctuation stage. No invented CamelCase segmentation. |
| 8 | Numbers/punctuation/symbols | Replace Unicode numeric categories and punctuation/symbol characters with spaces; preserve Unicode letters and combining marks. Removed tokens never glue adjacent words together. |
| 9 | Whitespace | Collapse runs and strip, working view only. |
| 10 | Tokenize and POS | TreebankWordTokenizer on cleaned surface; English POS tagging for lemma POS, mapping J/V/N/R to WordNet a/v/n/r and default noun. No sentence tokenizer/punkt dependency planned. |
| 11 | Stopwords | Remove pinned NLTK English stopwords **minus {not,no,nor,never}**; protected negations override all lists. |
| 12 | Lemmatize | WordNetLemmatizer with mapped POS; protected negations bypass lemma mutation. Unknown lexemes preserved. No stemming. |
| 13 | Finalize | Remove zero-length outputs; single-space join; assert protected lexical negations surviving prior meaningful-text stages remain; return cleaned_empty if nothing remains. |

A negation inside a removed URL/HTML payload is not treated as surviving natural-language text. Contraction expansion precedes destructive punctuation removal so "can't" is not reduced to "cant". Full-pipeline tests, rather than only a stopword-list test, establish not/no/nor/never survival.

Emoji descriptors are a permitted conversion choice, not sentiment labels. They may add multiword/skin-tone descriptors, miss ASCII emoticons and alter nuance/sarcasm. English contraction/stopword/WordNet/POS resources have language and slang limits. The pipeline may lose pandemic identifiers/numeric meaning; DistilBERT uses the raw path to preserve such cues. These tradeoffs are documented, not claimed to improve performance before experiments.

## Resources and offline provisioning

M1 checks package/API availability and exact resource identifiers; M3 provisions only required NLTK stopwords, wordnet and the approved English averaged-perceptron tagger (candidate package ID averaged_perceptron_tagger_eng). Resource locator names/archive forms vary by pinned NLTK version; verify exact find/load behavior before locking. omw-1.4 is optional only if the chosen WordNet setup actually requires it. Treebank word tokenization itself uses regexes and avoids an unnecessary punkt download.

A later explicit scripts/provision_nltk.py setup operation downloads only the approved resource list to resources/nltk_data, verifies file hashes/licences and writes resource_manifest.json. No global system settings need change: pass an application-configured data path. Fail if resources are absent or mismatched. Transfer the exact same approved resources to external training/local serving or explicitly verified compatible equivalents. CI may use a verified permitted resource cache; it must never silently fetch model weights.

Ordinary inference performs no downloader/network call. The error message explains the explicit offline setup prerequisite, not an automatic retry. Resource/spec changes invalidate cleaned-data/split/tokenizer/model provenance and require controlled regeneration before tests.

Official behavior checked for planning: [WordNet lemmatizer](https://www.nltk.org/api/nltk.stem.wordnet.html), [Treebank tokenizer](https://www.nltk.org/api/nltk.tokenize.treebank.html), [NLTK data provisioning](https://www.nltk.org/data.html). Package/resource versions are deliberately not pinned here.

## Planned tests; not executed library results

| Case | Requirement | Synthetic input | Contract assertion |
|---|---|---|---|
| NLP-01 | Empty/whitespace | ""; spaces/tabs/newlines | Raw validator rejects empty input; preprocessing returns explicit empty status in batch audit; never invent tokens. |
| NLP-02 | Lowercase | "GOOD Food" | Retained lexical output is lowercase (food/good lemmas as resource-pinned); no case-dependent pipeline branch. |
| NLP-03 | URL | "good https://example.invalid/not?q=1 food" | No URL/domain/path/query token remains; text outside the URL remains. |
| NLP-04 | HTML | "<b>good</b> &amp; <script>bad()</script>" | Visible good retained; tag names/entity markup/script payload excluded; malformed markup never executes. |
| NLP-05 | Mention | "@person good supplies" | Mention removed as a span; ordinary surrounding words remain. |
| NLP-06 | Hashtag | "#StayHome #food_bank" | Hash symbol removed; hashtag words survive (stayhome; food bank), no segmentation claim for CamelCase. |
| NLP-07 | Emoji | "good 😊" | No emoji codepoint remains; version-pinned English demojized descriptor tokens retained after punctuation filtering. |
| NLP-08 | Contractions | "I can’t go; I won't buy" | Apostrophes normalized; expand before punctuation removal; two not tokens survive. |
| NLP-09 | Negations end to end | "not no nor never" | Exactly those four tokens survive stopwords and lemmatization unchanged. |
| NLP-10 | Contraction/stopword interaction | "I cannot recommend this" | cannot canonicalizes to can not; not remains while ordinary stopwords may disappear. |
| NLP-11 | Numbers/punctuation | "Food 123! covid19; ٣" | Numeric characters and punctuation gone, letters retained with token boundaries; no accidental token concatenation. |
| NLP-12 | Whitespace | "food\t\tbank\n now" | Final text joins tokens by one ASCII space with no leading/trailing spaces. |
| NLP-13 | Stopwords | "the food and the water" | Pinned English stopwords removed; food/water retained; negation whitelist overrides stopword lists. |
| NLP-14 | Lemmatization | "dogs"; isolated lemma unit running/POS=v | dogs -> dog, running with explicit verbal POS -> run; runtime contextual POS cases pinned in tested fixtures. |
| NLP-15 | Unexpected types | None, integer, bytes, list | Typed invalid_input; no str() coercion of missing/non-text data. |
| NLP-16 | Mixed Unicode/control | Arabic/English mix; decomposed accent; NUL | Non-English letters are not guessed English; unsafe control rejected; combining marks/letter form policy deterministic; resulting empty status explicit. |
| NLP-17 | Cleaned-empty | URL/mentions/numbers/stopwords only | No all-zero model input; development excluded consistently across models, app gives clear validation error. |
| NLP-18 | Resource absence | Missing stopwords/wordnet/tagger | Offline resource_missing error with setup instructions; downloader and network calls fail tests if invoked. |
| NLP-19 | Path consistency | Same raw synthetic string/spec/resources in batch and predict | Identical CleanResult text/tokens/spec digest; no notebook/app copy of the transformation. |
| NLP-20 | Transformer independence | Mixed-case punctuation/emoji raw string | Raw text is passed to HF tokenizer untouched; no recurrent pipeline call; max_length=128 with special tokens and mask. |

Expected library-sensitive fixture outputs must be verified against the selected M1/M3 versions; do not label these design assertions as test execution. Unit tests may call a narrow lemma/POS stage with a fixed POS to avoid misrepresenting contextual tagger determinism. Integration tests then cover the complete frozen-resource path.

## Transformer preparation

Preserve original decoded raw_text; runtime validation may inspect .strip() to reject blank input but does not substitute a cleaned version for the transformer. Use AutoTokenizer for distilbert-base-uncased with an approved pinned revision. Tokenizer's own lowercasing/subwords are independent of the recurrent cleaner. max_length=128 includes special tokens; truncation enabled; dynamic batch padding plus attention masks; three-label IDs fixed. At inference load only the saved tokenizer locally. Do not fit a new vocabulary on development/test text and do not use TF-IDF.

Empty raw external text is a data integrity failure; external cleaned-empty text causes a recurrent prediction status rather than benchmark deletion. [Data policy](data_pipeline_design.md) defines eligibility, group collisions and complete-external evaluation accounting. [Inference](inference_streamlit_design.md) defines app validation and safe errors.
