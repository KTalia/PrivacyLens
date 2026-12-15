"""Error analysis + tuning log for the regex baseline (Stage 3a), DEV set only.

    python check_rules_dev.py --note "v1: original patterns"

Reads data/documents.jsonl (written by run_pipeline.py) and writes:
  outputs/rules_errors_dev.csv          every missed gold item and false alarm (this run)
  outputs/metrics/rules_tuning_dev.csv  one row per run, appended, so every
                                        tuning step stays visible for the report
"""
import argparse
import os
from datetime import datetime

import pandas as pd
import yaml

from src.detect_rules import PATTERNS, regex_spans

STRUCTURED = ["EMAIL", "PHONE", "DATE", "ID"]   # the types regex is meant to find

parser = argparse.ArgumentParser()
parser.add_argument("--note", default="", help="what you changed since the last run")
args = parser.parse_args()

with open("config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
out_dir = cfg["paths"]["outputs_dir"]
docs = pd.read_json(f"{cfg['paths']['data_dir']}/documents.jsonl", lines=True)
dev = docs[docs["split"] == "dev"]


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


rows = []
found = {t: 0 for t in STRUCTURED}
total = {t: 0 for t in STRUCTURED}
n_pred = n_correct = 0
for doc_id, text, gold in zip(dev["doc_id"], dev["text"], dev["gold_spans"]):
    pred = regex_spans(text)
    for g in gold:                                   # missed gold items
        if g[2] not in STRUCTURED:
            continue
        total[g[2]] += 1
        if any(overlaps(g, p) for p in pred):
            found[g[2]] += 1
        else:
            rows.append({"doc_id": doc_id, "error": "missed", "type": g[2],
                         "text": text[g[0]:g[1]], "context": text[max(0, g[0] - 40):g[1] + 40]})
    for p in pred:                                   # false alarms
        n_pred += 1
        if any(overlaps(p, g) for g in gold):
            n_correct += 1
        else:
            rows.append({"doc_id": doc_id, "error": "false alarm", "type": p[2],
                         "text": text[p[0]:p[1]], "context": text[max(0, p[0] - 40):p[1] + 40]})

# ---- this run's errors ----
errors = pd.DataFrame(rows, columns=["doc_id", "error", "type", "text", "context"])
errors.to_csv(f"{out_dir}/rules_errors_dev.csv", index=False, encoding="utf-8-sig")

# ---- tuning log: one row per run, appended ----
log_row = {"run_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "note": args.note,
           "n_patterns": len(PATTERNS),
           "precision": round(n_correct / n_pred, 3) if n_pred else 0.0,
           **{f"recall_{t}": round(found[t] / total[t], 3) if total[t] else None for t in STRUCTURED},
           "missed": int((errors["error"] == "missed").sum()),
           "false_alarms": int((errors["error"] == "false alarm").sum())}
log_path = f"{out_dir}/metrics/rules_tuning_dev.csv"
os.makedirs(os.path.dirname(log_path), exist_ok=True)
pd.DataFrame([log_row]).to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)

print(errors.groupby(["error", "type"]).size().to_string())
print("\nExamples:")
print(errors[["error", "type", "text"]].head(25).to_string(index=False))
print("\nTuning log so far:")
print(pd.read_csv(log_path).to_string(index=False))