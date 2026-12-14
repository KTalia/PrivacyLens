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


def test_version_number_is_not_ip():
    assert labels("Chrome/36.0.862.0 Safari") == []

def test_new_id_formats():
    found = labels("MAC 46:86:ea:1a:b8:93 and 0xc6af0451c0fe92ccf9dba08c0abfbab1ac452dbc")
    assert ("46:86:ea:1a:b8:93", "ID") in found
    assert ("0xc6af0451c0fe92ccf9dba08c0abfbab1ac452dbc", "ID") in found

def test_gps_and_suite():
    assert ("[-51.5089,107.7115]", "LOCATION") in labels("at [-51.5089,107.7115] or")
    assert ("Suite 709", "LOCATION") in labels("meet at Suite 709.")


def test_iso_timestamp():
    assert labels("from 2019-05-01T13:29:50.831Z.") == [("2019-05-01T13:29:50.831Z", "DATE")]

def test_password_is_secret():
    assert labels("change your password w9aT524Z5ONB now") == [("w9aT524Z5ONB", "SECRET")]


def test_ordinary_word_after_password_is_kept():
    assert labels("The documents are password protected.") == []


def test_random_token_without_keyword():
    assert labels("please change your current W4TkFsSuYahj now") == [("W4TkFsSuYahj", "SECRET")]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
