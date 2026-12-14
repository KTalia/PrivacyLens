"""Run with:  python -m pytest tests   (or: python tests/test_rules.py)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.anonymise import anonymise
from src.clean import clean_text
from src.detect_rules import regex_spans


def labels(text):
    return [(text[s:e], lab) for s, e, lab in regex_spans(text)]


def test_email():
    assert ("ana.p@example.com", "EMAIL") in labels("Write to ana.p@example.com today")


def test_phone():
    assert ("+389 70 123 456", "PHONE") in labels("Call me at +389 70 123 456.")


def test_date_not_phone():
    assert labels("Born on 12/03/1990.") == [("12/03/1990", "DATE")]


def test_ip():
    assert ("192.168.0.1", "ID") in labels("Server 192.168.0.1 is down")


def test_name_not_found():
    # the baseline is expected to miss names
    assert labels("Hi, I am Ana Petrovska from Skopje.") == []


def test_anonymise():
    text = "Mail ana@x.com now"
    assert anonymise(text, regex_spans(text)) == "Mail [EMAIL] now"


def test_cleaning_keeps_spans_aligned():
    text = "<p>Hi   Ana</p>"
    start = text.index("Ana")
    clean, spans = clean_text(text, [[start, start + 3, "PERSON"]])
    s, e, _ = spans[0]
    assert clean[s:e] == "Ana"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
