"""Stage 3b – Hugging Face NER.

Good at names, places and organisations (uses context), by design bad at
structured IDs – the opposite of the regex baseline.
"""
import torch
from transformers import pipeline

# Model labels -> project types. Must match the gold types (see Step 1)!
LABEL_MAP = {"PER": "PERSON", "LOC": "LOCATION", "ORG": "ORG"}


def detect_ner(docs, model_name, threshold):
    device = 0 if torch.cuda.is_available() else -1
    ner = pipeline("token-classification", model=model_name,
                   aggregation_strategy="first", device=device)

    results = ner(list(docs["text"]), batch_size=16)

    all_spans = []
    for entities in results:
        spans = []
        for e in entities:
            label = LABEL_MAP.get(e["entity_group"])
            if label is None or e["score"] < threshold:
                continue
            spans.append([int(e["start"]), int(e["end"]), label])
        all_spans.append(spans)
    return all_spans
