"""Stage 1 – Ingest.

Loads the ai4privacy/pii-masking-200k dataset, keeps English rows, takes a
reproducible random sample, maps the dataset's fine-grained PII labels to the
project's seven placeholder types and splits the sample into dev and test sets.

Output: a DataFrame with columns doc_id, text, gold_spans, split
where gold_spans is a list of [start, end, type] (character offsets).
The table is stored in data/documents.jsonl (one document per line).
"""
import ast
import json
import os

import pandas as pd

# Dataset label -> project type. Labels not listed here (e.g. JOBTITLE, GENDER,
# AMOUNT, CURRENCY) are out of scope for this project and are ignored.
# Check the full label list on the dataset card and extend if needed.
LABEL_MAP = {
    # PERSON
    "FIRSTNAME": "PERSON", "MIDDLENAME": "PERSON", "LASTNAME": "PERSON",
    # EMAIL
    "EMAIL": "EMAIL",
    # PHONE
    "PHONENUMBER": "PHONE",
    # LOCATION / address
    "STREET": "LOCATION", "BUILDINGNUMBER": "LOCATION", "SECONDARYADDRESS": "LOCATION",
    "CITY": "LOCATION", "STATE": "LOCATION", "COUNTY": "LOCATION",
    "ZIPCODE": "LOCATION", "NEARBYGPSCOORDINATE": "LOCATION",
    # ORG
    "COMPANYNAME": "ORG",
    # DATE
    "DATE": "DATE", "DOB": "DATE",
    # ID-like identifiers (incl. URLs and IP addresses)
    "SSN": "ID", "IBAN": "ID", "CREDITCARDNUMBER": "ID", "ACCOUNTNUMBER": "ID",
    "PHONEIMEI": "ID", "VEHICLEVIN": "ID", "BITCOINADDRESS": "ID",
    "LITECOINADDRESS": "ID", "ETHEREUMADDRESS": "ID", "MAC": "ID",
    "IP": "ID", "IPV4": "ID", "IPV6": "ID", "URL": "ID",
}


def _parse_mask(mask):
    """privacy_mask may arrive as a list or as a string (JSON or Python repr)."""
    if isinstance(mask, str):
        try:
            return json.loads(mask)
        except json.JSONDecodeError:
            return ast.literal_eval(mask)
    return list(mask)


def _merge_adjacent(spans, text):
    """Merge neighbouring gold spans of the same type separated only by
    whitespace, e.g. FIRSTNAME 'Ana' + LASTNAME 'Petrovska' -> one PERSON span.
    This makes gold spans comparable with NER spans, which cover full names."""
    merged = []
    for start, end, label in sorted(spans):
        if merged and merged[-1][2] == label and text[merged[-1][1]:start].strip() == "":
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end, label])
    return merged


def map_gold_spans(mask, text):
    spans = []
    for item in _parse_mask(mask):
        label = LABEL_MAP.get(item["label"])
        if label is not None:
            spans.append([int(item["start"]), int(item["end"]), label])
    return _merge_adjacent(spans, text)


def ingest(cfg):
    from datasets import load_dataset  # imported here so the module loads without it

    ds_cfg = cfg["dataset"]
    raw = load_dataset(ds_cfg["name"], split="train").to_pandas()

    # keep English only (the column may hold codes like 'en' or names like 'English')
    lang = ds_cfg["language"].lower()
    raw = raw[raw["language"].astype(str).str.lower().str.startswith(lang)]

    sample = raw.sample(n=ds_cfg["sample_size"], random_state=cfg["seed"]).reset_index(drop=True)
    return build_documents(sample, cfg)


def build_documents(sample, cfg):
    """Turn raw rows (source_text, privacy_mask) into the project's document table."""
    docs = pd.DataFrame({
        "doc_id": [f"doc_{i:04d}" for i in range(len(sample))],
        "text": sample["source_text"].astype(str),
    })
    docs["gold_spans"] = [map_gold_spans(m, t) for m, t in zip(sample["privacy_mask"], docs["text"])]

    # fixed-seed dev/test split
    dev_ids = docs.sample(n=cfg["dataset"]["dev_size"], random_state=cfg["seed"])["doc_id"]
    docs["split"] = docs["doc_id"].isin(set(dev_ids)).map({True: "dev", False: "test"})
    return docs


def save_documents(docs, cfg):
    """Store the document table in data/ as JSONL (one document per line).
    JSONL is used instead of Parquet because each gold span mixes numbers and
    text ([start, end, type]), which Parquet cannot store in one column."""
    os.makedirs(cfg["paths"]["data_dir"], exist_ok=True)
    path = f"{cfg['paths']['data_dir']}/documents.jsonl"
    docs.to_json(path, orient="records", lines=True, force_ascii=False)
    return path