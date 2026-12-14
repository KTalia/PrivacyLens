# PrivacyLens
 
An NLP pipeline that finds personal data (PII) in free text, replaces it with safe
placeholders such as `[PERSON]` or `[EMAIL]`, and measures both **how much personal
data was removed** (privacy) and **how much useful meaning is left** (utility).
 
Term project for the Natural Language Processing course
 
**Central question:** how well do a rule-based detector, a pre-trained NER model and
their combination remove PII, and how much meaning does the text lose in the process?
 
```
Ingest → Clean & profile → Detect (regex · Hugging Face NER · combined) → Anonymise → Evaluate → Store
```
 
## Data
 
[ai4privacy/pii-masking-200k](https://huggingface.co/datasets/ai4privacy/pii-masking-200k):
synthetic sentences with gold PII labels. **No real personal data is used.**
 
- English rows only, a random sample of **800 documents** (seed 42)
- **50 development** documents (for tuning rules and the threshold) and
  **750 test** documents (only for the final numbers)
- The dataset's ~50 labels are grouped into 7 types: PERSON, EMAIL, PHONE, LOCATION,
  ORG, DATE, ID. Labels that do not identify a person on their own (job title,
  gender, amounts, usernames, passwords) are out of scope.
 
## Installation
 
Requires Python 3.10–3.12. A GPU is optional (the results below were produced on an
NVIDIA RTX 4050 laptop GPU; on a CPU the pipeline runs, only slower).
 
```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
 
# Optional, for an NVIDIA GPU: install PyTorch with CUDA first
# (see https://pytorch.org/get-started for the right command)
pip install torch --index-url https://download.pytorch.org/whl/cu128
 
pip install -r requirements.txt
```
 
## Running
 
```bash
python run_pipeline.py                     # full run with config.yaml
python run_pipeline.py --config other.yaml # same pipeline, other settings
python tests/test_rules.py                 # unit tests for the regex and cleaning
```
 
The first run downloads the dataset and the models from Hugging Face (internet
needed, a few minutes); later runs use the local cache and take about 25 seconds
on a GPU. All settings (seed, sample size, dev size, models, NER threshold) are in
`config.yaml`.
 
## Methods
 
| Stage | File | What it does |
|---|---|---|
| 1 Ingest | `src/ingest.py` | Loads the dataset, keeps English, samples 800 rows, maps labels to the 7 types, merges first + last names into one PERSON span, splits dev/test |
| 2 Clean & profile | `src/clean.py` | Normalises whitespace, quotes and markup (no lower-casing), moves gold spans with the text, writes the data profile and a PII-type chart |
| 3a Regex | `src/detect_rules.py` | Patterns for e-mail, URL, IPv4/IPv6, IBAN, credit card, SSN, account numbers, IMEI, dates and phones (10–13 digits) |
| 3b NER | `src/detect_ner.py` | `dslim/bert-base-NER` (PER→PERSON, LOC→LOCATION, ORG→ORG; MISC ignored), confidence threshold **0.5** chosen on the dev set |
| 3c Combined | `src/combine.py` | Regex + NER spans merged; on overlap the longer span wins, then regex types |
| 4 Anonymise | `src/anonymise.py` | Replaces each span with `[TYPE]` |
| 5 Evaluate | `src/evaluate.py`, `src/utility.py` | Privacy: precision, recall, F1, document leak rate (overlap matching, type-agnostic and type-aware). Utility: sentiment agreement (`distilbert-base-uncased-finetuned-sst-2-english`) and cosine similarity (`all-MiniLM-L6-v2`) |
| 6 Store | `run_pipeline.py` | Saves anonymised text, spans, metric tables and run times |
 
## Results (test set, 750 documents, 1,328 gold PII items)
 
| System | Precision | Recall | F1 | Doc leak rate |
|---|---|---|---|---|
| Regex baseline | 0.912 | 0.392 | 0.549 | 0.70 |
| HF NER | 0.681 | 0.401 | 0.505 | 0.74 |
| **Regex + NER** | **0.764** | **0.767** | **0.765** | **0.33** |
 
Regex finds structured PII (EMAIL and PHONE 1.00, ID 0.75) but no names, places or
companies; NER is the opposite (PERSON 0.95, ORG 1.00). Combined, recall almost
doubles and the share of documents that still leak PII falls from 70% to 33%.
 
| Utility (test set) | Regex baseline | Regex + NER |
|---|---|---|
| Sentiment label unchanged | 0.969 | 0.941 |
| Mean cosine similarity | 0.956 | 0.861 |
 
More masking costs some meaning: the privacy–utility trade-off.
 
## Outputs
 
| File | Contents |
|---|---|
| `outputs/anonymised.csv` | original text, regex-anonymised and combined-anonymised text |
| `outputs/spans.csv` | gold, regex, NER and combined spans per document |
| `outputs/metrics/data_profile.csv`, `pii_type_counts.csv` | document, token and PII counts |
| `outputs/metrics/privacy_dev.csv`, `privacy_test.csv` | Table A: precision, recall, F1, leak rate per system |
| `outputs/metrics/recall_per_type_dev.csv`, `_test.csv` | Table B: recall per PII type |
| `outputs/metrics/utility_test.csv` | Table C: classification agreement, cosine similarity |
| `outputs/metrics/efficiency.csv` | Table D: seconds and documents/second per stage |
| `outputs/metrics/threshold_tuning_dev.csv` | NER threshold experiment (0.5 / 0.7 / 0.9) |
| `outputs/figures/pii_types.png` | gold PII items per type |
| `report/` | manual check of 50 gold labels |
 
## Project structure
 
```
run_pipeline.py      single entry point
config.yaml          all settings
src/ingest.py        load, sample, map labels, dev/test split
src/clean.py         offset-preserving cleaning and data profile
src/detect_rules.py  regex baseline
src/detect_ner.py    Hugging Face NER
src/combine.py       overlap handling and the combined system
src/anonymise.py     placeholder replacement
src/evaluate.py      privacy metrics
src/utility.py       utility metrics
tests/test_rules.py  unit tests
try_ner.py           first NER experiment (exploration)
inspect_phone.py     phone-rule check on the dev set (exploration)
```
 
## Versions
 
- Tag **`v1`** – the version reported above, following the project proposal.
- Branch **`v2-work`** / tag **`v2`** – later improvements made after the error
  analysis (extra regex patterns, password rule, NER stop-list, check on a fresh
  sample). Kept separate from the reported results.
 
## Limitations
 
Synthetic, template-based English data; one NER model; passwords and usernames are
outside the label scope and therefore not measured; overlap matching counts a
partly masked item as found.
 