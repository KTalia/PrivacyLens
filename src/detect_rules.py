"""Stage 3a – Rule-based baseline (regular expressions).

Good at structured PII (e-mails, phones, dates, URLs/IPs, ID numbers), and by
design bad at names and addresses – the results should show this.
Tune the patterns on the DEV set only.
"""
import re

from src.detect_combined import resolve_overlaps

MONTHS = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
          r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")

# (name, project type, compiled pattern)
PATTERNS = [
    ("email", "EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("url", "ID", re.compile(r"\bhttps?://[^\s<>\"']*[^\s<>\"'.,;:!?)]|\bwww\.[^\s<>\"']*[^\s<>\"'.,;:!?)]")),
    ("ipv4", "ID", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("ipv6", "ID", re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b")),
    ("iban", "ID", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")),
    ("credit_card", "ID", re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b|\b\d{4}[ -]?\d{6}[ -]?\d{5}\b")),
    ("ssn", "ID", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("account_number", "ID", re.compile(r"\b\d{8}\b")),
    ("imei_like", "ID", re.compile(r"\b\d{2}-\d{6}-\d{6}(?:-\d)?\b")),
    ("mac", "ID", re.compile(r"\b(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}\b")),
    ("crypto", "ID", re.compile(r"\b(?=\w*\d)(?:[13LM][a-km-zA-HJ-NP-Z1-9]{25,39}|bc1[a-z0-9]{25,59}|0x[0-9a-fA-F]{40})\b")),
    ("date_numeric", "DATE", re.compile(
        r"\b\d{1,2}[/.-]\d{1,2}[/.-](?:\d{4}|\d{2})\b"
        r"|\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?Z?)?\b")),
    ("date_text", "DATE", re.compile(
        rf"\b\d{{1,2}}(?:st|nd|rd|th)? {MONTHS}\b(?:,? \d{{4}}\b)?"
        rf"|\b{MONTHS} \d{{1,2}}(?:st|nd|rd|th)?\b(?:,? \d{{4}}\b)?")),    
    ("phone", "PHONE", re.compile(r"(?<![\w.])\+?\(?\d{1,4}\)?(?:[ .-]?\(?\d{2,4}\)?){2,5}(?!\w)(?!\.\d)")),
]

# On equal length, prefer the more specific pattern types.
PRIORITY = {"EMAIL": 0, "ID": 1, "DATE": 2, "PHONE": 3}


def _looks_like_phone(value):
    digits = sum(c.isdigit() for c in value)
    return 10 <= digits <= 13


def regex_spans(text):
    spans = []
    for name, label, rx in PATTERNS:
        for m in rx.finditer(text):
            if name == "phone" and not _looks_like_phone(m.group()):
                continue
            spans.append((m.start(), m.end(), label))
    return [list(s) for s in resolve_overlaps(spans, PRIORITY)]


def detect_rules(docs):
    return [regex_spans(t) for t in docs["text"]]
