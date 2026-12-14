"""Stage 3b – Hugging Face NER.

Good at names, places and organisations (uses context), by design bad at
structured IDs – the opposite of the regex baseline.

v2: a small stop-list drops words that the v1 error analysis showed are never
PII here but were often tagged (compass directions, gender terms).
"""

import torch
from transformers import pipeline

# Model labels -> project types. Must match the gold types (see Step 1)!
LABEL_MAP = {"PER": "PERSON", "LOC": "LOCATION", "ORG": "ORG"}

# v2: entities with exactly this text are skipped (compared in lower case)
STOP_WORDS = {
    "north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest",
    "male", "female", "intersex", "transgender", "cisgender", "neutrois", "bigender",
    "multigender", "agender", "genderqueer", "non-binary",
}


def detect_ner(docs, model_name, threshold):
    device = 0 if torch.cuda.is_available() else -1
    ner = pipeline("token-classification", model=model_name,
                   aggregation_strategy="first", device=device)

    results = ner(list(docs["text"]), batch_size=16)

    all_spans = []
    for text, entities in zip(docs["text"], results):
        spans = []
        for e in entities:
            label = LABEL_MAP.get(e["entity_group"])
            if label is None or e["score"] < threshold:
                continue
            if text[e["start"]:e["end"]].strip().lower() in STOP_WORDS:
                continue
            spans.append([int(e["start"]), int(e["end"]), label])
        all_spans.append(spans)
    return all_spans
