"""Stage 7 – Figures for the report and slides.

Reads the saved metric tables (it does not rerun anything) and draws:
  1. v1_vs_v2.png        – the combined system: v1, v2, and v2 on a fresh sample
  2. recall_per_type.png – recall per PII type for the three detectors (v2, test set)

Run on its own:  python -m src.report_figures
"""
import os

import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import pandas as pd

# Colours: the first three slots of a colour-blind-safe categorical palette
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"


def _style(ax):
    """Quiet axes: light grid behind the bars, no box."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=TEXT, length=0)


def _combined_row(folder):
    """The type-agnostic row of the combined system from a privacy_test.csv."""
    df = pd.read_csv(f"{folder}/privacy_test.csv")
    return df[(df["system"] == "Regex + NER") & (df["match"] == "type-agnostic")].iloc[0]


def plot_v1_vs_v2(out_dir, v1_dir, v2_dir, fresh_dir=None):
    runs = [("v1 (test set)", v1_dir, MUTED), ("v2 (test set)", v2_dir, BLUE)]
    if fresh_dir and os.path.exists(f"{fresh_dir}/privacy_test.csv"):
        runs.append(("v2 (fresh unseen sample)", fresh_dir, ORANGE))

    metrics = [("recall", "Recall"), ("precision", "Precision"), ("f1", "F1"),
               ("doc_leak_rate", "Doc leak rate\n(lower is better)")]
    width = 0.8 / len(runs)

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for i, (name, folder, colour) in enumerate(runs):
        row = _combined_row(folder)
        xs = [m + (i - (len(runs) - 1) / 2) * width for m in range(len(metrics))]
        values = [row[key] for key, _ in metrics]
        ax.bar(xs, values, width=width, color=colour, edgecolor="white", linewidth=2, label=name)
        for x, v in zip(xs, values):
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)

    ax.set_xticks(range(len(metrics)), [label for _, label in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_title("Combined system (Regex + NER): v1 vs v2", loc="left", color=TEXT, fontsize=12)
    ax.legend(frameon=False, loc="upper right", ncol=len(runs), fontsize=8,
              bbox_to_anchor=(1, 1.02), labelcolor=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/v1_vs_v2.png")
    plt.close(fig)

def plot_recall_per_type(out_dir, metrics_dir):
    df = pd.read_csv(f"{metrics_dir}/recall_per_type_test.csv")
    df = df.sort_values("gold_items")  # largest type at the top
    systems = [("Regex baseline", MUTED), ("HF NER", ORANGE), ("Regex + NER", BLUE)]
    height = 0.8 / len(systems)

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    for i, (name, colour) in enumerate(systems):
        ys = [y + (i - 1) * height for y in range(len(df))]
        ax.barh(ys, df[name], height=height, color=colour, edgecolor="white", linewidth=2, label=name)

    labels = [f"{t}  (n={n})" for t, n in zip(df["pii_type"], df["gold_items"])]
    ax.set_yticks(range(len(df)), labels)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(df) - 0.4)
    ax.set_xlabel("Recall (share of gold items found)", color=MUTED)
    ax.set_title("Recall per PII type, test set (v2)", loc="left", color=TEXT, fontsize=12)
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], frameon=False, loc="lower right", ncol=3, fontsize=8,
              bbox_to_anchor=(1, 1.0), labelcolor=TEXT)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=1)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/recall_per_type.png")
    plt.close(fig)

def make_figures(out_dir="outputs", fresh_dir="outputs_fresh/metrics"):
    fig_dir = f"{out_dir}/figures"
    os.makedirs(fig_dir, exist_ok=True)
    plot_v1_vs_v2(fig_dir, f"{out_dir}/v1_metrics", f"{out_dir}/metrics", fresh_dir)
    plot_recall_per_type(fig_dir, f"{out_dir}/metrics")


if __name__ == "__main__":
    make_figures()
    print("Figures saved in outputs/figures/")