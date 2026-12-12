"""Stage 2 – Clean & profile.

Cleaning changes the text, which would break the gold span offsets. Every
cleaning step therefore also returns a character offset map, and the gold
spans are moved to their new positions. Text is NOT lower-cased: capital
letters are an important clue for NER.
"""
import html
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

TOKEN_RE = re.compile(r"\w+|[^\w\s]")

# (pattern, replacement) – applied in this order
CLEANING_STEPS = [
    (re.compile(r"<[^>]+>"), " "),                  # HTML / markup tags
    (re.compile(r"[​‌‍﻿]"), ""),  # zero-width characters
    (re.compile(r"[   ]"), " "),     # non-breaking spaces
    (re.compile(r"[‘’]"), "'"),           # curly single quotes
    (re.compile(r"[“”]"), '"'),           # curly double quotes
    (re.compile(r"[ \t]+"), " "),                   # repeated spaces/tabs
    (re.compile(r"\n{3,}"), "\n\n"),                # many empty lines
]


def _sub_with_map(pattern, repl, text):
    """re.sub that also returns old_index -> new_index (length len(text)+1)."""
    out, mapping, pos = [], [], 0
    for m in pattern.finditer(text):
        for i in range(pos, m.start()):
            mapping.append(len("".join(out)) + (i - pos))
        out.append(text[pos:m.start()])
        new_start = len("".join(out))
        for _ in range(m.start(), m.end()):
            mapping.append(new_start)
        out.append(repl)
        pos = m.end()
    base = len("".join(out))
    for i in range(pos, len(text) + 1):
        mapping.append(base + (i - pos))
    out.append(text[pos:])
    return "".join(out), mapping


def clean_text(text, spans=()):
    """Return (clean_text, spans moved to the clean text)."""
    spans = [list(s) for s in spans]
    text = html.unescape(text) if "&" in text and ";" in text else text  # (rare) entities
    for pattern, repl in CLEANING_STEPS:
        new_text, mapping = _sub_with_map(pattern, repl, text)
        spans = [[mapping[s], mapping[e], lab] for s, e, lab in spans]
        text = new_text
    # strip leading/trailing whitespace
    lead = len(text) - len(text.lstrip())
    text = text.strip()
    spans = [[max(0, s - lead), min(len(text), e - lead), lab] for s, e, lab in spans]
    return text, [s for s in spans if s[1] > s[0]]


def clean(docs):
    docs = docs.copy()
    results = [clean_text(t, g) for t, g in zip(docs["text"], docs["gold_spans"])]
    docs["changed_by_cleaning"] = [r[0] != t for r, t in zip(results, docs["text"])]
    docs["text"] = [r[0] for r in results]
    docs["gold_spans"] = [r[1] for r in results]
    return docs


def profile(docs, outputs_dir):
    """Data profile table + PII-type chart, saved to outputs/."""
    tokens = [TOKEN_RE.findall(t) for t in docs["text"]]
    all_tokens = [tok for doc in tokens for tok in doc]
    type_counts = Counter(lab for spans in docs["gold_spans"] for _, _, lab in spans)

    prof = pd.DataFrame([
        ("documents", len(docs)),
        ("dev documents", int((docs["split"] == "dev").sum())),
        ("test documents", int((docs["split"] == "test").sum())),
        ("tokens", len(all_tokens)),
        ("types (vocabulary size)", len(set(all_tokens))),
        ("avg tokens per document", round(len(all_tokens) / len(docs), 1)),
        ("avg characters per document", round(docs["text"].str.len().mean(), 1)),
        ("gold PII items", sum(type_counts.values())),
        ("documents changed by cleaning", int(docs["changed_by_cleaning"].sum())),
    ], columns=["measure", "value"], dtype=object)
    prof.to_csv(f"{outputs_dir}/metrics/data_profile.csv", index=False)

    pii = pd.DataFrame(sorted(type_counts.items(), key=lambda x: -x[1]), columns=["pii_type", "gold_items"])
    pii.to_csv(f"{outputs_dir}/metrics/pii_type_counts.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(pii["pii_type"], pii["gold_items"], color="#4C72B0")
    ax.set_title("Gold PII items per type")
    ax.set_ylabel("Number of items")
    fig.tight_layout()
    fig.savefig(f"{outputs_dir}/figures/pii_types.png", dpi=150)
    plt.close(fig)
    return prof, pii
