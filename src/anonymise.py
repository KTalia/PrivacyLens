"""Stage 4 – Anonymisation: replace each detected span with [TYPE]."""


def anonymise(text, spans):
    # replace from right to left so earlier character positions stay valid
    for start, end, label in sorted(spans, reverse=True):
        text = text[:start] + f"[{label}]" + text[end:]
    return text
