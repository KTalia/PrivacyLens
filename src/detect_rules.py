"""Stage 3a – Rule-based baseline (regular expressions).

Good at structured PII (e-mails, phones, dates, URLs/IPs, ID numbers), and by
design bad at names and addresses – the results should show this.
Tune the patterns on the DEV set only.

v2 (after the v1 error analysis): new ID formats (crypto, VIN, MAC), location
formats (GPS, Suite/Apt, zip codes), ISO timestamps and dates without a year,
IPv4 with real octets only, and SECRET for passwords/usernames (not scored).
"""
import re

from src.combine import resolve_overlaps

MONTHS = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
          r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")

OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"

# (name, project type, compiled pattern)
PATTERNS = [
    ("email", "EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("url", "ID", re.compile(r"\bhttps?://[^\s<>\"')]+|\bwww\.[^\s<>\"')]+")),
    ("ipv4", "ID", re.compile(rf"(?<![\w./]){OCTET}(?:\.{OCTET}){{3}}(?![\w.]*\d)")),
    ("ipv6", "ID", re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b")),
    ("iban", "ID", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")),
    ("credit_card", "ID", re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b|\b\d{4}[ -]?\d{6}[ -]?\d{5}\b")),
    ("ssn", "ID", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("account_number", "ID", re.compile(r"\b\d{8}\b")),
    ("imei_like", "ID", re.compile(r"\b\d{2}-\d{6}-\d{6}(?:-\d)?\b")),
    ("ethereum", "ID", re.compile(r"\b0x[0-9a-fA-F]{40}\b")),
    ("crypto_base58", "ID", re.compile(r"\b[13LM][A-Za-z0-9]{25,41}\b")),
    ("vin", "ID", re.compile(r"\b[A-Z0-9]{17}\b")),
    ("mac", "ID", re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")),
    ("gps", "LOCATION", re.compile(r"\[-?\d{1,3}\.\d+,\s?-?\d{1,3}\.\d+\]")),
    ("suite_apt", "LOCATION", re.compile(r"\b(?:Suite|Apt\.?|Apartment)\s?\d+\b")),
    ("zip", "LOCATION", re.compile(r"(?<![\w.$£€-])\d{5}(?:-\d{4})?(?![\w.,]?\d)")),
    ("date_iso_time", "DATE", re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?Z?")),
    ("date_numeric", "DATE", re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-](?:\d{4}|\d{2})\b|\b\d{4}-\d{2}-\d{2}\b")),
    ("date_text", "DATE", re.compile(
        rf"\b\d{{1,2}}(?:st|nd|rd|th)? {MONTHS},? \d{{4}}\b|\b{MONTHS} \d{{1,2}}(?:st|nd|rd|th)?,? \d{{4}}\b")),
    ("phone", "PHONE", re.compile(r"(?<![\w.])\+?\(?\d{1,4}\)?(?:[ .-]?\(?\d{2,4}\)?){2,5}(?!\w)(?!\.\d)")),
    ("date_no_year", "DATE", re.compile(
        rf"\b\d{{1,2}}(?:st|nd|rd|th)? {MONTHS}\b|\b{MONTHS} \d{{1,2}}(?:st|nd|rd|th)?\b")),
]

# A password or username right after a keyword, e.g. "password w9aT524Z5ONB".
# Group 1 is the value; the keyword itself stays readable.
SECRET = re.compile(r"(?i)\b(?:password|passwd|pwd|passcode|username|user name)\b"
                    r"(?:\s+(?:is|was))?[:\s]+['\"(]?([^\s,;'\")]+?)(?=['\")]?[.,;:?!]?(?:\s|$))")

# A token that looks random (mixed case, often digits), e.g. "W4TkFsSuYahj":
# passwords and device IDs that have no keyword in front of them.
TOKEN = re.compile(r"(?<![\w@./:-])[A-Za-z0-9_]{8,20}(?![\w@/:-]|\.\w)")

# On equal length, prefer the more specific pattern types.
PRIORITY = {"EMAIL": 0, "ID": 1, "DATE": 2, "PHONE": 3, "LOCATION": 4, "SECRET": 5}


def _looks_like_phone(value):
    digits = sum(c.isdigit() for c in value)
    return 10 <= digits <= 13


def _mixed(value):
    """A real address/VIN mixes letters and digits; this filters plain words."""
    return any(c.isdigit() for c in value) and any(c.isalpha() for c in value)


def _looks_secret(value):
    """Real passwords/usernames here are 6+ characters and contain a digit,
    '_' or '.', or a capital letter after the first character."""
    return (len(value) >= 6 and "/" not in value
            and (any(c.isdigit() for c in value) or "_" in value or "." in value
                 or any(c.isupper() for c in value[1:])))


def _looks_random(value):
    """Mixed case inside the word (2+ capitals after the first letter and
    2+ small letters), and not a normal CamelCase word like 'PowerPoint'."""
    upper = sum(c.isupper() for c in value[1:])
    lower = sum(c.islower() for c in value)
    has_digit = any(c.isdigit() for c in value)
    camel_case = re.fullmatch(r"[A-Z][a-z]+(?:[A-Z][a-z]+)+", value)
    return upper >= 2 and lower >= 2 and (has_digit or not camel_case)


def regex_spans(text):
    spans = []
    for name, label, rx in PATTERNS:
        for m in rx.finditer(text):
            if name == "phone" and not _looks_like_phone(m.group()):
                continue
            if name in ("crypto_base58", "vin") and not _mixed(m.group()):
                continue
            spans.append((m.start(), m.end(), label))
    # v2: secrets – after a keyword, or random-looking tokens
    for m in SECRET.finditer(text):
        if _looks_secret(m.group(1)):
            spans.append((m.start(1), m.end(1), "SECRET"))
    for m in TOKEN.finditer(text):
        if _looks_random(m.group()):
            spans.append((m.start(), m.end(), "SECRET"))
    return [list(s) for s in resolve_overlaps(spans, PRIORITY)]


def detect_rules(docs):
    return [regex_spans(t) for t in docs["text"]]