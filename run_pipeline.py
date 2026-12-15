"""PrivacyLens – single entry point.

    python run_pipeline.py                 # full run with config.yaml
    python run_pipeline.py --config other.yaml

Stages: Ingest -> Clean -> Detect -> Anonymise -> Evaluate -> Store & Report
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import yaml

from src.anonymise import anonymise
from src.clean import clean, profile, save_cleaning_report
from src.detect_ner import detect_ner
from src.detect_combined import combine, overlap_stats
from src.detect_rules import detect_rules
from src.evaluate import evaluate_systems
from src.ingest import ingest, save_documents
from src.utility import classification_agreement, semantic_similarity
from src.tune_threshold import threshold_experiment

TIMINGS = []


def timed(stage, func, *args, n_docs=None):
    t0 = time.perf_counter()
    result = func(*args)
    secs = time.perf_counter() - t0
    TIMINGS.append({"stage": stage, "seconds": round(secs, 2),
                    "docs_per_second": round(n_docs / secs, 1) if n_docs and secs > 0 else None})
    print(f"  {stage:<22} {secs:7.2f}s")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    data_dir, out_dir = cfg["paths"]["data_dir"], cfg["paths"]["outputs_dir"]
    for d in (data_dir, f"{out_dir}/metrics", f"{out_dir}/figures"):
        os.makedirs(d, exist_ok=True)

    print("PrivacyLens pipeline")
    t_start = time.perf_counter()

    # 1. Ingest
    docs = timed("1 ingest", ingest, cfg)
    n = len(docs)
    # 2. Clean & profile
    raw_docs = docs
    docs = timed("2 clean", clean, docs, n_docs=n)
    timed("2 profile", profile, docs, out_dir)
    save_cleaning_report(raw_docs, docs, out_dir)
    save_documents(docs, cfg)

    # 3a. Rule-based detection
    docs["spans_rules"] = timed("3a regex detection", detect_rules, docs, n_docs=n)
    # 3b (tuning). Threshold experiment – dev set only; the final threshold is set in config.yaml
    timed("3b threshold tuning", threshold_experiment, docs, docs["spans_rules"],
          cfg["ner"]["model"], cfg["ner"]["thresholds_to_test"], out_dir)
    docs["spans_ner"] = timed("3b HF NER", detect_ner, docs,
                              cfg["ner"]["model"], cfg["ner"]["threshold"], n_docs=n)
    # 3c. Combined system (regex + NER)
    docs["spans_combined"] = timed("3c combine", combine,
                                   docs["spans_rules"], docs["spans_ner"], n_docs=n)
    stats = overlap_stats(docs["spans_rules"], docs["spans_ner"])
    pd.DataFrame([stats]).to_csv(f"{out_dir}/metrics/overlaps.csv", index=False)
    print(f"  3c overlaps: {stats['overlapping_pairs']} overlapping pairs, "
          f"{stats['partial_overlaps']} partial")

    # 4. Anonymise – regex only (baseline) and the combined system (final)
    docs["anonymised_rules"] = timed("4 anonymise (regex)", lambda: [anonymise(t, s) for t, s in zip(docs["text"], docs["spans_rules"])], n_docs=n)
    docs["anonymised_combined"] = timed("4 anonymise (combined)", lambda: [anonymise(t, s) for t, s in zip(docs["text"], docs["spans_combined"])], n_docs=n)

    # 5. Evaluate – dev set while developing; the test set gives the final numbers
    systems = {"Regex baseline": docs["spans_rules"],
               "HF NER": docs["spans_ner"],
               "Regex + NER": docs["spans_combined"]}
    for split in ("dev", "test"):
        table_a, table_b = evaluate_systems(docs, systems, split=split)
        table_a.to_csv(f"{out_dir}/metrics/privacy_{split}.csv", index=False)
        table_b.to_csv(f"{out_dir}/metrics/recall_per_type_{split}.csv")
    # 5b. Utility (brief 7.2) – test set, regex baseline vs combined system
    test = docs[docs["split"] == "test"]
    rows = []
    for name, col in (("Regex baseline", "anonymised_rules"),
                      ("Regex + NER", "anonymised_combined")):
        agree = timed(f"5 utility clf ({name})", classification_agreement,
                      test["text"], test[col], cfg["utility"]["classifier"], n_docs=len(test))
        sim = timed(f"5 similarity ({name})", semantic_similarity,
                    test["text"], test[col], cfg["utility"]["embedder"], n_docs=len(test))
        rows.append({"system": name, "classification_agreement": agree,
                     "mean_cosine_similarity": sim})
    pd.DataFrame(rows).to_csv(f"{out_dir}/metrics/utility_test.csv", index=False)

    # 6. Store
    store_cols = ["doc_id", "split", "text", "anonymised_rules", "anonymised_combined"]
    docs[store_cols].to_csv(f"{out_dir}/anonymised.csv", index=False)
    spans = docs[["doc_id", "split", "gold_spans", "spans_rules", "spans_ner", "spans_combined"]].copy()
    for col in ("gold_spans", "spans_rules", "spans_ner", "spans_combined"):
        spans[col] = spans[col].map(json.dumps)
    spans.to_csv(f"{out_dir}/spans.csv", index=False)

    total = time.perf_counter() - t_start
    TIMINGS.append({"stage": "full pipeline", "seconds": round(total, 2),
                    "docs_per_second": round(n / total, 1)})
    pd.DataFrame(TIMINGS).to_csv(f"{out_dir}/metrics/efficiency.csv", index=False)

    print("\nPrivacy results (dev set):")
    print(pd.read_csv(f"{out_dir}/metrics/privacy_dev.csv").to_string(index=False))

    print("\nUtility results (test set):")
    print(pd.read_csv(f"{out_dir}/metrics/utility_test.csv").to_string(index=False))

    print(f"\nDone in {total:.1f}s. Outputs are in '{out_dir}/'.")


if __name__ == "__main__":
    main()
