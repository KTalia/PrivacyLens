import pandas as pd
from src.detect_rules import regex_spans

docs = pd.read_json("data/documents.jsonl", lines=True)
dev = docs[docs["split"] == "dev"]          # only the dev set – never tune on test!

for text, gold in zip(dev["text"], dev["gold_spans"]):
    for start, end, label in regex_spans(text):
        if label != "PHONE":
            continue
        found = text[start:end]
        gold_types = [g[2] for g in gold if start < g[1] and g[0] < end]
        result = "OK   " if gold_types == ["PHONE"] else "WRONG"
        digits = sum(c.isdigit() for c in found)
        print(f"{result} {found!r:35} digits: {digits:2}  real type: {gold_types or 'not PII'}")