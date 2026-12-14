"""Stage 5b – Utility: is the anonymised text still useful? (brief, Section 7.2)

Two required measures, each comparing the original and the anonymised text:
  classification agreement = % of documents that get the same sentiment label
                             before and after anonymisation
  semantic similarity      = mean cosine similarity of the sentence embeddings
                             (1.0 = meaning fully preserved)
"""
import torch
from sentence_transformers import SentenceTransformer
from transformers import pipeline


def classification_agreement(originals, anonymised, model_name):
    device = 0 if torch.cuda.is_available() else -1
    clf = pipeline("text-classification", model=model_name, device=device)

    # truncation=True: texts longer than the model's limit are cut instead of crashing
    before = [r["label"] for r in clf(list(originals), batch_size=32, truncation=True)]
    after = [r["label"] for r in clf(list(anonymised), batch_size=32, truncation=True)]

    same = sum(b == a for b, a in zip(before, after))
    return round(same / len(before), 3)


def semantic_similarity(originals, anonymised, model_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)

    # normalize_embeddings=True makes every vector length 1,
    # so the dot product of two vectors IS their cosine similarity
    emb_orig = model.encode(list(originals), batch_size=64, convert_to_tensor=True,
                            normalize_embeddings=True)
    emb_anon = model.encode(list(anonymised), batch_size=64, convert_to_tensor=True,
                            normalize_embeddings=True)

    sims = (emb_orig * emb_anon).sum(dim=1)   # one similarity per document
    return round(float(sims.mean()), 3)
