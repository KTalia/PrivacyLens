"""Stage 3c – Combined detector, plus the overlap handling shared with the rule
detector (Stage 3a). Rule: when spans overlap, keep the longer one; on a tie,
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
                     "PERSON": 4, "ORG": 5, "LOCATION": 6}


def combine(rule_lists, ner_lists):
    """Stage 3c – merge regex and NER spans per document."""
    return [[list(s) for s in resolve_overlaps(r + n, COMBINED_PRIORITY)]
            for r, n in zip(rule_lists, ner_lists)]




def overlap_stats(rule_lists, ner_lists):
    """How often regex and NER spans overlap. A *partial* overlap (the spans
    overlap but neither contains the other) is the case where keeping only the
    longer span could leave a fragment of PII unmasked."""
    any_overlap = partial = 0
    for r, n in zip(rule_lists, ner_lists):
        spans = list(r) + list(n)
        for i, a in enumerate(spans):
            for b in spans[i + 1:]:
                if a[0] < b[1] and b[0] < a[1]:
                    any_overlap += 1
                    contained = (a[0] <= b[0] and b[1] <= a[1]) or (b[0] <= a[0] and a[1] <= b[1])
                    partial += not contained
    return {"overlapping_pairs": any_overlap, "partial_overlaps": partial}