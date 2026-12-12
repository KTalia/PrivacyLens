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
