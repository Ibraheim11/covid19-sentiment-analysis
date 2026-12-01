# Assignment requirements

**Accepted planning baseline (M0-B user instruction):** M0-A including closure and DEC-001 through DEC-025 are accepted, subject to their recorded compatibility, resource, runtime and permission conditions. Earlier statements that human baseline acceptance was pending are historical. This acceptance does not verify unseen rendered PDF content or authorize execution beyond M0-B. See the [M0-B report](m0b_acceptance_report.md) and [roadmap](implementation_roadmap.md).

Author: AI Engineer : Ibrahem Ashraf Shaldoum  
Milestone: M0-A only  
Audit date: 2026-12-01 (Africa/Cairo)  
Workspace: `D:\AI&MlL\covid19-sentiment-analysis`

## Authority and coverage

The original assignment PDF is the academic authority. All nine page content streams were decoded and read, including Parts 1-10 and the final submission list. Five embedded ToUnicode character maps were resolved with Python standard-library `re` and `zlib`; the final extraction had zero unmapped glyphs on every page. An initial decoder did not track font changes within text blocks and garbled example filenames on pages 7-8; it was corrected and those pages were re-read. No inferred filenames were used.

No command-line PDF renderer or PDF Python package was available in the checked runtimes/PATH during the initial audit. Closure later found an installed Acrobat viewer but could not access a PDF through it or Chrome (details below). Visual page rendering remains unavailable for this review; visual/layout completeness is not certified. Text evidence covers all nine content streams; rendered mapping provenance remains unconfirmed.

Page 2 ends with “Use this mapping:” but contains no mapping entries before the page break. The five-to-three class objective is explicit. The precise collapse used for this audit comes from the M0-A user instructions, not from an invented PDF table. The closure request reaffirms that mapping as an explicit project design instruction. The rendered page-2 content remains unconfirmed; no PDF mapping table is invented.

## Classification and counts

The traceability matrix contains **147 atomic academic entries: 126 Mandatory, 14 Optional, 7 Recommended**. Priority and type are separate: 17 entries are theoretical questions (14 mandatory and three conditional on the optional RNN part). Deliverables and implementation obligations can be mandatory. These counts reflect the documented atomic decomposition, not an official grading rubric. Repeated UI wording and repeated label-mapping reporting are consolidated; distinct final submission obligations are retained. Optional RNN implementation clauses become binding if that baseline is elected. The Part 5 baseline is described as optional but recommended; its entries are counted once under Optional. The permitted BERT alternative and traditional-model TF-IDF branch are Optional, not extra required models. Engineering proposals are excluded from these academic counts.

## Parts and expected work

| Part | Pages | Requirements |
|---|---|---|
| 1 | 1-3 | pandas loading with ISO-8859-1; head, shape, info and class counts; rename/select Text and Label; remove missing rows, duplicates and Irrelevant if present; simplify to three classes; class and tweet-length plots; imbalance discussion and three questions |
| 2 | 3 | Recurrent preprocessing function: lowercasing, URL/HTML/mention removal, emoji handling, contraction expansion, hashtag word preservation, number/punctuation/space cleaning, tokenization, stopword removal while preserving negation, lemmatization; raw/lightly cleaned transformer text |
| 3 | 3-4 | LabelEncoder, printed mapping, stratified train/test split, reported split shapes |
| 4 | 4 | Padded sequences for recurrent models and transformer tokenizer outputs; explicitly explain exclusion of TF-IDF; traditional models are an optional separate branch |
| 5 | 4-5 | Optional recommended Simple RNN with Keras tokenization, sequences, padding, embedding, SimpleRNN, Dense and three-class softmax; three conditional theoretical explanations |
| 6 | 5-6 | LSTM or BiLSTM, embedding, dropout, three-class Dense softmax; sparse_categorical_crossentropy and adam; 5-10 epochs and batch 32/64; recommended EarlyStopping; five evaluation outputs, two learning curves and three questions |
| 7 | 6-7 | Hugging Face AutoTokenizer and AutoModelForSequenceClassification, num_labels=3, max length 128, fine-tuning via Trainer or equivalent; DistilBERT recommended and BERT alternative; five recommended training settings; five evaluation outputs and four questions |
| 8 | 7-8 | Save recurrent model, tokenizer, encoder and sequence settings; save transformer model and tokenizer |
| 9 | 8 | app.py; input, model dropdown, predict action, predicted sentiment, confidence and class probabilities; correct per-model inference order; no TF-IDF |
| 10 | 9 | requirements.txt with ten minimum packages; four conclusion topics |
| Submission | 9 | Notebook, app, requirements, model folder/archive, working-app screenshot, evaluation results, confusion matrices, comparison table, conclusion; clean structured commented notebook |

## Configuration strength and examples

Part 6 says “Use” before loss, optimizer, epochs and batch size, so these are mandatory configurations. EarlyStopping alone is expressly recommended. Part 7 labels learning rate 2e-5, epochs 3, batch size 16, weight decay 0.01 and per-epoch evaluation as recommended values. Maximum length 128 is outside that recommendation list and is mandatory. No dependency versions, split ratios, seed, vocabulary size, embedding dimension or recurrent max_len are specified by the PDF.

Part 8 lists example recurrent filenames: `label_encoder.pkl`, `keras_tokenizer.pkl`, `sequence_config.json`, `rnn_model.keras`, `lstm_model.keras`. The RNN artifact is conditional on electing RNN. The example transformer folder is `saved_models/bert_sentiment_model/`, with `config.json`, `model.safetensors` or `pytorch_model.bin`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, `special_tokens_map.json`. Artifact categories are required; example names are not elevated to fixed academic filenames. Actual serialization outputs must later match the chosen library and be reloadable.

## Submission inventory

1. Clean, structured, well-commented Jupyter Notebook (.ipynb).
2. Streamlit application `app.py`.
3. `requirements.txt` including streamlit, tensorflow, transformers, torch, numpy, pandas, scikit-learn, nltk, emoji, contractions.
4. Saved-model folder or downloadable archive.
5. Screenshot of the working Streamlit app.
6. Evaluation results.
7. Confusion matrices.
8. Model comparison table.
9. Short conclusion addressing the winning model, evidence for its performance, RNN limitations and transformer context.

These are future deliverables. M0-A creates only the seven requested Markdown documents.

## Source inventory

| Source | Bytes | SHA-256 |
|---|---:|---|
| NLP Assignment.pdf | 71562 | `e2b081c7c0098637d687f35a7878936b34bf81e15819bc27829334258fc2c1d0` |
| Corona_NLP_train.csv | 10500262 | `684ff5f7382c7de2a3beb06fdc8d15520ab982f08b8124254b0c62586d146915` |
| Corona_NLP_test.csv | 1002494 | `73ae36853128f9013c1c44b219ffe61aa7c6b8bc643b1566f97564a454a42dd2` |

## Page-by-page extracted evidence

The transcript below preserves extraction order, which separates some inline code and bullet markers from prose. Trailing standalone page/bullet markers are not additional requirements. Review the matrix for normalized atomic obligations. This is source evidence, not a claim that later implementation is complete.

```text
PAGE 1 UNMAPPED [] 
NLP Assignment
Sentiment Analysis using LSTM and BERT/DistilBERT with
Streamlit Deployment
Assignment Overview
In this project, you will build a sentiment analysis system using COVID-19 Twitter data. You will train and
compare deep learning and transformer-based models, save the trained models, and deploy them
using a Streamlit web application.
The main models in this assignment are:
LSTM / BiLSTM
 — deep learning sequence model
BERT / DistilBERT
 — transformer-based fine-tuned model
Simple RNN
 — optional baseline model for comparison
The assignment evaluates your ability to perform data preprocessing, model training, evaluation, model
saving, and deployment through a simple user interface.
Dataset
Dataset:
 COVID-19 NLP Text Classification
Files:
Corona_NLP_train.csv
Corona_NLP_test.csv
 optional for final testing
Important:
 Use the following encoding when loading the dataset:
encoding
=
"ISO-8859-1"
The main columns used in this assignment are:
OriginalTweet
Sentiment
Rename them as:
OriginalTweet
 → 
Text
Sentiment
 → 
Label
1. 
2. 
3. 
• 
• 
• 
• 
• 
• 
1

PAGE 2 UNMAPPED [] 
Part 1 — Data Loading and Exploration
Step 1.1 — Load the Dataset
You must:
Load the training dataset using 
pandas
Use 
encoding="ISO-8859-1"
Display the first rows using 
.head()
Check dataset shape
Check dataset information using 
.info()
Check the sentiment class distribution
Step 1.2 — Select Required Columns
You must:
Rename 
OriginalTweet
 to 
Text
Rename 
Sentiment
 to 
Label
Keep only the 
Text
 and 
Label
 columns
Step 1.3 — Clean the Dataset
You must:
Remove rows with missing values
Remove duplicate rows correctly
Remove the 
Irrelevant
 class if it exists
Correct duplicate removal example:
df_train

=

df_train
.
drop_duplicates
()
Step 1.4 — Label Simplification
The original dataset may contain five sentiment classes:
Extremely Negative
Negative
Neutral
Positive
Extremely Positive
For this assignment, convert them into three classes:
Negative
Neutral
Positive
Use this mapping:
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
2

PAGE 3 UNMAPPED [] 
Step 1.5 — Exploratory Data Analysis
You must include:
Class distribution plot
Tweet length distribution plot
Basic explanation of whether the data is balanced or imbalanced
Answer the following questions:
Is the dataset balanced?
Which sentiment class appears the most?
Why can class imbalance affect model performance?
Part 2 — Text Preprocessing
You must create a preprocessing function for the LSTM and RNN models.
The preprocessing function should include:
Convert text to lowercase
Remove URLs
Remove HTML tags
Remove user mentions
Convert emojis to text or remove emojis
Expand contractions
Remove hashtag symbol while keeping the hashtag word
Remove numbers and punctuation
Remove extra spaces
Tokenize text
Remove stopwords
Keep important negation words such as 
not
, 
no
, 
nor
, and 
never
Apply lemmatization
Important Note
For 
LSTM and RNN
, use the cleaned text.
For 
BERT/DistilBERT
, use the original tweet text or lightly cleaned text because transformer tokenizers
are designed to handle raw language better.
Part 3 — Label Encoding and Train-Test Split
You must:
Encode sentiment labels using 
LabelEncoder
Print the label mapping
Split the data into training and testing sets
• 
• 
• 
1. 
2. 
3. 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
3

PAGE 4 UNMAPPED [] 
Use stratified splitting to preserve class distribution
You must report:
Training set shape
Testing set shape
Label mapping
Part 4 — Important Vectorization Note
TF-IDF can be created only if you want to train traditional machine learning models such as:
SVM
Random Forest
Logistic Regression
Naive Bayes
However, TF-IDF is 
not used
 for LSTM, RNN, or BERT.
Correct input formats:
Model
Input Type
RNN
Tokenized and padded sequences
LSTM
Tokenized and padded sequences
BERT/DistilBERT
Transformer tokenizer outputs
SVM / Random Forest
TF-IDF vectors
Students must clearly mention that TF-IDF is not used in RNN, LSTM, or BERT.
Part 5 — Model 1: Simple RNN Optional Baseline
This part is optional but recommended for comparison.
Requirements
You must:
Use Keras Tokenizer
Convert text to sequences
Apply padding
Use an Embedding layer
Use a SimpleRNN layer
Add Dense layers
Use softmax output for 3 classes
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
4

PAGE 5 UNMAPPED [] 
Expected Observation
Simple RNN may produce weaker results than LSTM. This is normal because Simple RNN has difficulty
remembering long-term dependencies in text.
you should explain:
Why Simple RNN may perform poorly
What vanishing gradient means
Why LSTM is usually better for sentiment classification
Part 6 — Model 2: LSTM / BiLSTM
Requirements
You must:
Tokenize text using Keras Tokenizer
Pad sequences using 
pad_sequences
Use an Embedding layer
Use LSTM or Bidirectional LSTM
Add Dropout layers
Add Dense layer with softmax activation
Use 3 output classes
Training Requirements
Use:
Loss: 
sparse_categorical_crossentropy
Optimizer: 
adam
Epochs: 5–10
Batch size: 32 or 64
EarlyStopping is recommended
Evaluation Requirements
You must report:
Accuracy
Precision
Recall
F1-score
Confusion matrix
Training vs validation loss plot
Training vs validation accuracy plot
Questions to Answer
Why does LSTM perform better than Simple RNN?
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
1. 
5

PAGE 6 UNMAPPED [] 
How does LSTM capture word order?
What are the limitations of LSTM compared to transformer models?
Part 7 — Model 3: BERT / DistilBERT
Requirements
You must use a transformer model from Hugging Face Transformers.
Recommended model for faster training:
model_name

=

"distilbert-base-uncased"
Alternative model:
model_name

=

"bert-base-uncased"
You must:
Use 
AutoTokenizer
Use 
AutoModelForSequenceClassification
Set 
num_labels = 3
Use max length = 128
Fine-tune the model on the sentiment dataset
Use Hugging Face 
Trainer
 or an equivalent training loop
Training Requirements
Recommended values:
Learning rate: 
2e-5
Epochs: 3
Batch size: 16
Weight decay: 
0.01
Evaluation per epoch
Evaluation Requirements
You must report:
Accuracy
Precision
Recall
F1-score
Confusion matrix
2. 
3. 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
6

PAGE 7 UNMAPPED [] 
Questions to Answer
Why does BERT/DistilBERT use its own tokenizer?
Why should we not use TF-IDF with BERT?
Why can transformer models outperform LSTM?
What is the difference between LSTM and BERT in understanding context?
Part 8 — Model Saving
After training, you must save all required files for deployment.
Required Saved Files for LSTM/RNN
Save:
Trained Keras model
Keras tokenizer
Label encoder
Sequence configuration such as 
max_len
Example files:
saved_models/
├── label_encoder.pkl
├── keras_tokenizer.pkl
├── sequence_config.json
├── rnn_model.keras
└── lstm_model.keras
Required Saved Files for BERT/DistilBERT
Save:
Transformer model
Transformer tokenizer
Example:
trainer
.
save_model
(
"saved_models/bert_sentiment_model"
)
bert_tokenizer
.
save_pretrained
(
"saved_models/bert_sentiment_model"
)
Expected folder:
saved_models/
└── bert_sentiment_model/
    ├── config.json
1. 
2. 
3. 
4. 
• 
• 
• 
• 
• 
• 
7

PAGE 8 UNMAPPED [] 
    ├── model.safetensors or pytorch_model.bin
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── vocab.txt
    └── special_tokens_map.json
Part 9 — Streamlit Deployment
You must build a Streamlit web application named:
app.py
The application must allow the user to:
Enter a tweet or any text
Choose a model from a dropdown
Select between LSTM, RNN optional, and BERT/DistilBERT
Click a predict button
Display the predicted sentiment
Display prediction confidence
Display class probabilities
Minimum Interface Requirements
The app must include:
Text input area
Model selection dropdown
Predict button
Predicted class output
Confidence score
Important Deployment Logic
For LSTM/RNN:
Input text → preprocessing → Keras tokenizer → padding → model prediction
For BERT/DistilBERT:
Input text → BERT tokenizer → transformer model prediction
Do not use TF-IDF inside the Streamlit app for LSTM, RNN, or BERT.
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
8

PAGE 9 UNMAPPED [] 
Part 10 — Requirements File
You must create a 
requirements.txt
 file.
Minimum required packages:
streamlit
tensorflow
transformers
torch
numpy
pandas
scikit-learn
nltk
emoji
contractions
You must also write a short conclusion explaining:
Which model performed best
Why that model performed best
Why Simple RNN may perform worse than LSTM
Why BERT/DistilBERT can understand context better than LSTM
Submission Requirements
You must submit:
Jupyter Notebook 
.ipynb
app.py
 Streamlit application
requirements.txt
Saved models folder or downloadable saved model archive
Screenshot of the working Streamlit app
Evaluation results
Confusion matrices
Model comparison table
Short written conclusion
The notebook must be clean, structured, and well-commented.
• 
• 
• 
• 
1. 
2. 
3. 
4. 
5. 
6. 
7. 
8. 
9. 
9
```

## M0-A Closure review

The closure independently decoded the unchanged PDF again, checked the page-tree Kids order (nine pages), resolved the same five ToUnicode font maps and compared every page's text against the transcript above. All nine pages matched exactly; unmapped glyph count was zero on every page. This verifies reproducibility of textual evidence, not rendered layout.

A local visual attempt found an installed Acrobat Reader but its first-run license agreement blocked document access. No agreement was accepted. Browser inventory reported that the browser access host was unavailable; a native Chrome selection attempt was then stopped by Computer Use because it could not determine the current URL confidently enough to enforce policy. No local PDF was opened, no page was visually verified and no further UI attempt was made. This supersedes the earlier blanket inference that missing Poppler/Python packages implied no installed viewer.

The exact five-to-three collapse is an **explicit project design instruction**, reaffirmed by M0-A Closure: Extremely Negative -> Negative; Negative -> Negative; Neutral -> Neutral; Positive -> Positive; Extremely Positive -> Positive. The PDF still supports the three target classes but the mapping entries following its page-2 heading remain unrecovered and visually unconfirmed. Do not claim the PDF supplied that table. No observed academic statement conflicts with the project mapping. Residual uncertainty concerns the unverified rendered source content; the closure request explicitly permits retaining this limitation.

All 147 matrix entries were reconciled against the nine-page textual evidence and their metadata checked. Counts and IDs remain unchanged: 126 Mandatory, 14 Optional, seven Recommended. Seventeen theoretical entries remain covered (including three conditional Part 5 questions), along with all nine final submission artifact categories and three notebook-quality obligations. Part 5 remains optional academically even though DEC-003 proposes electing it. Recommended transformer settings and EarlyStopping have not been upgraded to mandatory requirements.

The initial seven-file-only statement above describes original M0-A execution. Closure adds only m0a_closure_report.md and updates relevant existing documents. No final academic deliverable is implemented in closure. Technical closure readiness is separate from final human acceptance and permission to start M0-B.
