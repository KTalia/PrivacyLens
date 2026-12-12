# PrivacyLens

An NLP pipeline that detects and anonymises personal data (PII) in text, and measures
what is lost. Term project for the Natural Language Processing course, International
Balkan University (Assoc. Prof. Ervin Domazet).

**Pipeline:** Ingest → Clean → Detect (regex · Hugging Face NER · combined) → Anonymise → Evaluate → Store & Report

**Dataset:** [ai4privacy/pii-masking-200k](https://huggingface.co/datasets/ai4privacy/pii-masking-200k)
(synthetic, English rows only, 800-document sample, seed 42). No real personal data is used.

## Installation

Requires Python 3.10–3.12.

```bash
python -m venv .venv            # or any folder outside the repo
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
python run_pipeline.py
```

The first run downloads the dataset and models from Hugging Face (internet needed).
All settings (seed, sample size, model, NER threshold) are in `config.yaml`.

Run the tests with `python tests/test_rules.py`.

## Outputs

| File | Contents |
|---|---|
| `outputs/metrics/data_profile.csv` | document/token counts, vocabulary size, PII counts |
| `outputs/metrics/pii_type_counts.csv` | gold PII items per type |
| `outputs/metrics/privacy_dev.csv`, `privacy_test.csv` | precision, recall, F1, document leak rate per system |
| `outputs/metrics/recall_per_type_*.csv` | recall per PII type |
| `outputs/metrics/efficiency.csv` | run time and documents/second per stage |
| `outputs/figures/` | charts |
| `outputs/anonymised.csv` | original and anonymised text |
| `outputs/spans.csv` | gold and detected spans |

## Project structure

```
run_pipeline.py      single entry point
config.yaml          all settings
src/ingest.py        load, sample, map labels, dev/test split
src/clean.py         cleaning (offset-preserving) and data profile
src/detect_rules.py  regex baseline
src/detect_ner.py    Hugging Face NER            (in progress)
src/combine.py       overlap handling / combined system
src/anonymise.py     placeholder replacement
src/evaluate.py      privacy metrics
src/utility.py       utility metrics             (in progress)
tests/               unit tests
```
