"""Tests for topic matching, topic suggestions and review helpers."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules import review
from modules.chat_parser import parse_chat_file, preprocess_chat_dataframe
from modules.preprocessing import enrich_chat_dataframe
from modules.topics import compare_topics, discover_topics, is_sensitive, match_messages, parse_terms


def make_chat(messages, gap_hours=2):
    start = pd.Timestamp("2026-01-01 00:00")
    lines = []
    for i, text in enumerate(messages):
        when = start + pd.Timedelta(hours=gap_hours * i)
        lines.append(f"{when:%d/%m/%Y, %H:%M} - Asha: {text}")
    df = enrich_chat_dataframe(preprocess_chat_dataframe(parse_chat_file("\n".join(lines))))
    df["msg_no"] = range(1, len(df) + 1)
    return df


def test_parse_terms_cleans_and_deduplicates():
    assert parse_terms(" Exam, exam,\n hostel   food ,, ") == ["exam", "hostel food"]


def test_matching_uses_whole_words_plurals_and_phrases():
    df = make_chat(["Exams start Monday", "For example this", "The hostel  food is bad",
                    "see https://site.com/exam", "<Media omitted>"])
    assert list(match_messages(df, ["exam"])["msg_no"]) == [1]
    assert list(match_messages(df, ["hostel food"])["msg_no"]) == [3]


def test_matching_treats_input_as_text_not_regex():
    df = make_chat(["I know c++ well", "nothing here"])
    assert len(match_messages(df, ["c++"])) == 1
    assert match_messages(df, [".*"]).empty
    assert match_messages(df, []).empty


def test_compare_topics_sentiment_percentages():
    df = make_chat(["exam is hard", "exam went well", "party tonight"])
    df["sentiment"] = ["Negative", "Positive", "Positive"]
    table = compare_topics(df, {"Exams": ["exam"], "Money": ["fee"]}).set_index("topic")
    assert table.loc["Exams", "messages"] == 2
    assert table.loc["Exams", "negative"] == 50.0
    assert table.loc["Money", "messages"] == 0
    assert pd.isna(table.loc["Money", "negative"])


def test_sensitive_topics_include_custom_reuse_of_words():
    assert is_sensitive("Safety and crime mentions", [])
    assert is_sensitive("My list", ["fraud"])
    assert not is_sensitive("Exams", ["exam"])


def test_discovery_finds_separate_themes():
    messages = ["exam syllabus revision chapter", "cricket match stadium wicket"] * 12
    found = discover_topics(make_chat(messages), n_topics=2)
    assert len(found) == 2
    assert any("syllabus" in t["terms"] and "wicket" not in t["terms"][:3] for t in found)
    assert all("asha" not in t["terms"] for t in found)


def test_discovery_handles_too_little_text():
    assert discover_topics(make_chat(["hi", "ok"])) == []
    assert discover_topics(make_chat(["<Media omitted>"] * 10)) == []


def test_fingerprint_and_context():
    assert review.fingerprint(b"chat") == hashlib.sha256(b"chat").hexdigest()
    df = make_chat([f"message {i}" for i in range(10)])
    assert list(review.surrounding_messages(df, 1, 2)["msg_no"]) == [1, 2, 3]
    assert list(review.surrounding_messages(df, 5, 1)["msg_no"]) == [4, 5, 6]
    assert review.surrounding_messages(df, 99).empty


def test_exports_carry_notice_and_neutralise_formulas():
    df = make_chat(['=HYPERLINK("http://bad","x") exam'])
    text = review.review_export(df, {1: "Unclear"}, "exam", "abc").decode("utf-8-sig")
    assert "'=HYPERLINK" in text and "Unclear" in text and review.NOTICE in text
    log = []
    review.log_event(log, "Search", "terms: exam", "abc")
    assert review.NOTICE in review.log_export(log).decode("utf-8-sig")
