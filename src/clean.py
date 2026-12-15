"""Stage 2 – Clean & profile.

Cleaning changes the text, which would break the gold span offsets. Every
cleaning step therefore also returns a character offset map, and the gold
spans are moved to their new positions. Text is NOT lower-cased: capital
letters are an important clue for NER.
"""
import html, os, re, unicodedata

from collections import Counter

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

TOKEN_RE = re.compile(r"\w+|[^\w\s]")

# (pattern, replacement) – applied in this order
CLEANING_STEPS = [
    (re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(\s[^<>]*)?/?>"), " "),   # real tags only
    (re.compile(r"&(#\d+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);"),
     lambda m: html.unescape(m.group(0))),                           # entities
    (re.compile(r"[^\x00-\x7f]"),
     lambda m: m.group(0) if unicodedata.category(m.group(0)) == "Sc"
     else unicodedata.normalize("NFKC", m.group(0))),                # Unicode NFKC (keeps currency signs)
    (re.compile("[\u200b\u200c\u200d\ufeff]"), ""),                  # zero-width
    (re.compile("[\u00a0\u2007\u202f]"), " "),                       # non-breaking spaces
    (re.compile("[\u2018\u2019]"), "'"),
    (re.compile("[\u201c\u201d]"), '"'),
    (re.compile(r"\r\n?"), "\n"),                                    # Windows line endings
    (re.compile(r"[ \t]+"), " "),
    (re.compile(r"\n{3,}"), "\n\n"),
]


def _sub_with_map(pattern, repl, text):
    """re.sub that also returns old_index -> new_index. repl may be a str or a function(match)."""
    out, mapping, pos, n = [], [], 0, 0
    for m in pattern.finditer(text):
        chunk = text[pos:m.start()]
        mapping.extend(range(n, n + len(chunk))); out.append(chunk); n += len(chunk)
        mapping.extend([n] * (m.end() - m.start()))
        r = repl(m) if callable(repl) else repl
        out.append(r); n += len(r); pos = m.end()
    chunk = text[pos:]
    mapping.extend(range(n, n + len(chunk) + 1)); out.append(chunk)
    return "".join(out), mapping

def clean_text(text, spans=()):
    """Return (clean_text, spans moved to the clean text)."""
    spans = [list(s) for s in spans]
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
    os.makedirs(f"{outputs_dir}/metrics", exist_ok=True)
    os.makedirs(f"{outputs_dir}/figures", exist_ok=True)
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


def describe_changes(text):
    """Replay the cleaning steps and list what each one changed,
    e.g. "'’' → \"'\" (x2); '&amp;' → '&'"."""
    changes = Counter()
    for pattern, repl in CLEANING_STEPS:
        for m in pattern.finditer(text):
            new = repl(m) if callable(repl) else repl
            if new != m.group(0):
                changes[(m.group(0), new)] += 1
        text = pattern.sub(repl, text)
    if text != text.strip():
        changes[("leading/trailing whitespace", "removed")] += 1
    return "; ".join(f"{old!r} → {new!r}" + (f" (x{n})" if n > 1 else "")
                     for (old, new), n in changes.items())


def save_cleaning_report(before, after, outputs_dir):
    """Save outputs/cleaning_before_after.csv: original and cleaned text side by
    side, whether cleaning changed the document, and what exactly it changed."""
    os.makedirs(outputs_dir, exist_ok=True)
    path = f"{outputs_dir}/cleaning_before_after.csv"
    pd.DataFrame({"doc_id": before["doc_id"],
                  "before": before["text"],
                  "after": after["text"],
                  "changed": after["changed_by_cleaning"],
                  "what_changed": [describe_changes(t) for t in before["text"]]}).to_csv(
        path, index=False, encoding="utf-8-sig")
    return path
