# PrivacyLens

An NLP pipeline that detects and anonymises personal data (PII) in English text, and
measures how much of the personal data was removed and how much of the text's usefulness
was lost.

Term project for the **Natural Language Processing** course

## What it does

`Ingest → Clean → Detect → Anonymise → Evaluate → Store & Report`

| Stage | Module | What happens |
|---|---|---|
| 1 Ingest | `src/ingest.py` | Loads `ai4privacy/pii-masking-200k`, keeps English rows, samples 800 documents (seed 42), maps the dataset labels to 7 PII types and splits 50 dev / 750 test documents |
| 2 Clean & profile | `src/clean.py` | Normalises whitespace and Unicode, removes HTML/markup (no lower-casing), moves the gold spans with the text, writes a data profile and a chart |
| 3a Rule-based detector | `src/detect_rules.py` | 14 regular expressions for e-mails, phone numbers, dates, URLs/IPs and ID-like numbers |
| 3b Transformer NER | `src/detect_ner.py`, `src/tune_threshold.py` | `dslim/bert-base-NER` (PER, ORG, LOC); confidence-threshold experiment on the dev set |
| 3c Combined detector | `src/detect_combined.py` | Merges regex and NER spans; on overlap the longer span is kept |
| 4 Anonymise | `src/anonymise.py` | Replaces every detected span with `[PERSON]`, `[EMAIL]`, `[PHONE]`, `[LOCATION]`, `[ORG]`, `[DATE]` or `[ID]` |
| 5 Evaluate | `src/evaluate.py`, `src/utility.py` | Privacy: precision, recall, F1, document leak rate (overall and per PII type). Utility: classification agreement and semantic similarity. Error table for the error analysis |
| 6 Store & report | `run_pipeline.py` | Saves anonymised texts, detected spans, metric tables, charts and run times |

PII types: `PERSON`, `EMAIL`, `PHONE`, `LOCATION`, `ORG`, `DATE`, `ID`.

## Setup

Requires Python 3.10+.

```bash
git clone <repository-link>
cd PrivacyLens
python -m venv .venv
```

Activate the environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

Install the pinned libraries:

```bash
pip install -r requirements.txt
```

Library versions are pinned in `requirements.txt`. The project was developed with
`torch 2.11.0+cu128` (GPU, CUDA 12.8). The plain `torch` build in `requirements.txt` also
works on CPU, only slower. For the GPU build, uncomment the `--extra-index-url` line in
`requirements.txt` before installing.

The dataset and the models are downloaded from Hugging Face automatically on the first run.

## Run

```bash
python run_pipeline.py                      # full run with config.yaml
python run_pipeline.py --config other.yaml  # run with another configuration
```

A full run takes about 30 seconds on a laptop GPU (NVIDIA RTX 4050). All settings
(seed, sample size, dev size, models, NER threshold) are in `config.yaml`, not in the code.

## Outputs

`data/` (not committed):
- `documents.jsonl` – the cleaned document table (`doc_id`, `text`, `gold_spans`, `split`)

`outputs/`:

| File | Content |
|---|---|
| `anonymised.csv` | Original text, regex-anonymised text and combined-anonymised text |
| `spans.csv` | Gold spans and the spans found by each detector |
| `cleaning_before_after.csv` | Every document before and after cleaning, and what was changed |
| `errors_test.csv` | Every missed item, false alarm and wrong type on the test set (error analysis) |
| `metrics/data_profile.csv` | Documents, tokens, types, average length, gold PII items |
| `metrics/pii_type_counts.csv` | Gold PII items per type |
| `metrics/privacy_dev.csv`, `metrics/privacy_test.csv` | Precision, recall, F1, document leak rate per system (type-agnostic and type-aware) |
| `metrics/recall_per_type_dev.csv`, `metrics/recall_per_type_test.csv` | Recall per PII type per system |
| `metrics/threshold_tuning_dev.csv` | NER threshold experiment (dev set) |
| `metrics/utility_test.csv` | Classification agreement and mean cosine similarity |
| `metrics/overlaps.csv` | How often regex and NER spans overlap |
| `metrics/efficiency.csv` | Run time and documents per second for each stage |
| `figures/pii_types.png` | Gold PII items per type |
| `figures/threshold_tuning_dev.png` | Precision, recall and F1 against the NER threshold |

Final numbers are reported on the **test** set. The dev set (50 documents) was used only
to tune the regex patterns and the NER threshold.

## Helper scripts

| Script | Purpose |
|---|---|
| `check_rules_dev.py` | Regex error analysis on the dev set; logs each tuning step to `outputs/metrics/rules_tuning_dev.csv` (`python check_rules_dev.py --note "what changed"`) |
| `export_manual_check.py` | Exports the 50 dev documents with their gold spans for the manual check of the gold labels |

Both read `data/documents.jsonl`, so run `run_pipeline.py` first.

## Project structure

```
PrivacyLens/
├── run_pipeline.py          # single entry point
├── config.yaml              # all settings
├── requirements.txt
├── check_rules_dev.py
├── export_manual_check.py
├── src/
│   ├── ingest.py
│   ├── clean.py
│   ├── detect_rules.py
│   ├── detect_ner.py
│   ├── tune_threshold.py
│   ├── detect_combined.py
│   ├── anonymise.py
│   ├── evaluate.py
│   └── utility.py
├── data/                    # created by the pipeline (not committed)
└── outputs/                 # metric tables, charts, anonymised data
```

## Data and privacy

All data is synthetic (`ai4privacy/pii-masking-200k`). No real personal data is used
anywhere in this project.

## AI usage
