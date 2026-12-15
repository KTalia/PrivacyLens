"""Stage 3b – NER confidence-threshold experiment on the DEV set only.

Runs the NER model once per threshold on the dev documents, scores the NER
and combined systems, and saves a table and a chart. The final threshold is
NOT chosen automatically: read the results and set it in config.yaml.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.detect_combined import combine
from src.detect_ner import detect_ner
from src.evaluate import evaluate_systems


def threshold_experiment(docs, spans_rules, model_name, thresholds, outputs_dir):
    """docs: full document table; spans_rules: regex spans aligned with docs."""
    mask = (docs["split"] == "dev").to_numpy()
    dev = docs[mask].reset_index(drop=True)
    rules = [s for s, m in zip(spans_rules, mask) if m]   # regex does not depend on the threshold

    tables = []
    for t in thresholds:
        ner = detect_ner(dev, model_name, t)
        systems = {"HF NER": ner, "Regex + NER": combine(rules, ner)}
        table_a, _ = evaluate_systems(dev, systems, split="dev")
        table_a.insert(0, "threshold", t)
        tables.append(table_a)
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(f"{outputs_dir}/metrics/threshold_tuning_dev.csv", index=False)

    # chart: precision, recall and F1 vs threshold (type-agnostic)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, system in zip(axes, ["HF NER", "Regex + NER"]):
        rows = result[(result["system"] == system) & (result["match"] == "type-agnostic")]
        for metric in ("precision", "recall", "f1"):
            ax.plot(rows["threshold"], rows[metric], marker="o", label=metric)
        ax.set_title(f"{system} (dev set)")
        ax.set_xlabel("NER confidence threshold")
        ax.set_xticks(thresholds)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("score")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(f"{outputs_dir}/figures/threshold_tuning_dev.png", dpi=150)
    plt.close(fig)
    return result