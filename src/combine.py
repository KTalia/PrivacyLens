"""Overlap handling, shared by the rule detector (Stage 3a) and the combined
system (Stage 3c). Rule: when spans overlap, keep the longer one; on a tie,
keep the one with the higher priority (lower number)."""


def resolve_overlaps(spans, priority=None):
    """spans: list of (start, end, label). Returns non-overlapping spans, sorted."""
    priority = priority or {}
    ranked = sorted(spans, key=lambda s: (-(s[1] - s[0]), priority.get(s[2], 99), s[0]))
    kept = []
    for s in ranked:
        if all(s[1] <= k[0] or s[0] >= k[1] for k in kept):
            kept.append(s)
    return sorted(kept)


COMBINED_PRIORITY = {"EMAIL": 0, "ID": 1, "DATE": 2, "PHONE": 3,
                     "PERSON": 4, "ORG": 5, "LOCATION": 6, "SECRET": 7}


def combine(rule_lists, ner_lists):
    """Stage 3c – merge regex and NER spans per document."""
    return [[list(s) for s in resolve_overlaps(r + n, COMBINED_PRIORITY)]
            for r, n in zip(rule_lists, ner_lists)]