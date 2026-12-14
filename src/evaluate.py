"""Stage 5 – Evaluation (privacy part).

Matching rule (brief, Section 7.1): a predicted span is correct if it
OVERLAPS a gold span.
  precision = predicted spans that overlap any gold span / all predicted spans
  recall    = gold spans overlapped by any prediction   / all gold spans
  doc leak rate = % of documents with at least one gold span left unmasked
Type-aware scores additionally require the labels to match.
"""
import pandas as pd

# Types a detector may mask but that are outside the gold labels
# (passwords, usernames). They are left out of the scores.
NOT_SCORED = {"SECRET"}

def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _hit(span, others, typed):
    return any(_overlaps(span, o) and (not typed or span[2] == o[2]) for o in others)


def privacy_scores(gold_lists, pred_lists, typed=False):
    tp_pred = n_pred = tp_gold = n_gold = leaked_docs = 0
    for gold, pred in zip(gold_lists, pred_lists):
        n_pred += len(pred)
        n_gold += len(gold)
        tp_pred += sum(_hit(p, gold, typed) for p in pred)
        found = [_hit(g, pred, typed) for g in gold]
        tp_gold += sum(found)
        leaked_docs += not all(found)
    p = tp_pred / n_pred if n_pred else 0.0
    r = tp_gold / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "doc_leak_rate": round(leaked_docs / len(gold_lists), 3),
            "predicted_spans": n_pred, "gold_spans": n_gold}


def recall_per_type(gold_lists, pred_lists):
    """Type-agnostic recall for each gold PII type (Table B)."""
    found, total = {}, {}
    for gold, pred in zip(gold_lists, pred_lists):
        for g in gold:
            total[g[2]] = total.get(g[2], 0) + 1
            found[g[2]] = found.get(g[2], 0) + _hit(g, pred, typed=False)
    return {t: round(found[t] / total[t], 3) for t in total}, total


def evaluate_systems(docs, systems, split="test"):
    """systems: {"Regex baseline": list_of_span_lists, ...} aligned with docs."""
    mask = (docs["split"] == split).to_numpy()
    gold = [g for g, m in zip(docs["gold_spans"], mask) if m]
    rows, per_type = [], {}
    for name, preds in systems.items():
        preds = [[s for s in p if s[2] not in NOT_SCORED] for p, m in zip(preds, mask) if m]
        rows.append({"system": name, "match": "type-agnostic", **privacy_scores(gold, preds)})
        rows.append({"system": name, "match": "type-aware", **privacy_scores(gold, preds, typed=True)})
        per_type[name], counts = recall_per_type(gold, preds)
    table_a = pd.DataFrame(rows)
    table_b = pd.DataFrame(per_type)
    table_b.insert(0, "gold_items", pd.Series(counts))
    table_b.index.name = "pii_type"
    return table_a, table_b.sort_values("gold_items", ascending=False)
