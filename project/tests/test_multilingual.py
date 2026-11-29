"""Tests for multilingual parsing, language labels and analysis routing."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules import emotion, sentiment
from modules.activity import get_user_activity
from modules.chat_parser import load_chat_text, parse_chat_file, preprocess_chat_dataframe
from modules.language import detect_language, tokenize
from modules.preprocessing import enrich_chat_dataframe
from modules.reporting import generate_pdf_report
from modules.statistics import compute_chat_statistics
from modules.topics import match_messages
from modules.words import get_word_frequency


def chat(*messages):
    text = "\n".join(f"12/05/2026, 10:{i:02d} - आशा: {m}" for i, m in enumerate(messages))
    return enrich_chat_dataframe(preprocess_chat_dataframe(parse_chat_file(text)))


@pytest.mark.parametrize("text,expected", [
    ("Can we meet tomorrow?", "English"),
    ("yaar kal exam hai", "Hinglish"),
    ("cricket match tickets are amazing", "English"),
    ("आज परीक्षा बहुत अच्छी थी", "Hindi / Devanagari"),
    ("আজ ভালো দিন", "Bengali script"),
    ("இன்று நல்ல நாள்", "Tamil script"),
    ("mañana será difícil", "Other Latin script"),
    ("👍 123", "No words"),
])
def test_language_labels(text, expected):
    assert detect_language(text) == expected


def test_tokens_keep_vowel_signs():
    assert tokenize("पढ़ाई अच्छी है। १२३") == ["पढ़ाई", "अच्छी", "है"]


def test_native_digits_in_header_keep_message_digits():
    df = parse_chat_file("१२/०५/२०२६, १०:१५ - आशा: कमरा १२")
    assert df.iloc[0]["timestamp"].strftime("%d-%m-%Y %H:%M") == "12-05-2026 10:15"
    assert df.iloc[0]["message"] == "कमरा १२"


def test_utf16_and_localized_placeholders():
    raw = "12/05/2026, 10:15 - Ana: hola".encode("utf-16")
    assert "hola" in load_chat_text(raw)
    df = chat("<Multimedia omitido>", "यह मैसेज डिलीट कर दिया गया", "नमस्ते")
    assert list(df["is_media"]) == [True, False, False]
    assert list(df["is_deleted"]) == [False, True, False]


def test_words_and_topics_work_in_devanagari():
    df = chat("परीक्षा कठिन है", "परीक्षा कल है")
    assert get_word_frequency(df).iloc[0].to_dict() == {"word": "परीक्षा", "count": 2}
    assert len(match_messages(df, ["परीक्षा"])) == 2


@pytest.mark.parametrize("text,expected", [
    ("बहुत अच्छा", "Positive"), ("अच्छा नहीं", "Negative"),
    ("accha nahi", "Negative"), ("nahi accha", "Negative"),
    ("bahut bekar", "Negative"), ("mast hai", "Positive"),
])
def test_hindi_and_hinglish_fallback_sentiment(text, expected):
    assert sentiment._fallback_predict_sentiment(text)[0] == expected


def test_hindi_fallback_emotion():
    assert emotion._fallback_predict_emotion("बहुत गुस्सा")[0] == "Anger"
    assert emotion._fallback_predict_emotion("shukriya yaar")[0] == "Gratitude"
    assert emotion._fallback_predict_emotion("khush nahi")[0] != "Joy"


def test_fallback_leaves_unsupported_languages_blank(monkeypatch):
    monkeypatch.setattr(sentiment, "get_hf_sentiment_pipeline", lambda *a, **k: None)
    monkeypatch.setattr(emotion, "get_hf_emotion_pipeline", lambda *a, **k: None)
    df = chat("இன்று நல்ல நாள்", "बहुत अच्छा")
    assert sentiment.analyze_sentiment(df)["sentiment"].isna().tolist() == [True, False]
    assert emotion.analyze_emotion(df)["emotion"].isna().tolist()[0]


def test_messages_are_routed_by_language(monkeypatch):
    seen = {}

    def loader(label):
        def get(model_name):
            def pipe(texts):
                seen.setdefault(model_name, []).extend(texts)
                return [{"label": label, "score": 0.9} for _ in texts]
            return pipe
        return get

    df = chat("Can we meet tomorrow?", "बहुत अच्छा")
    monkeypatch.setattr(sentiment, "get_hf_sentiment_pipeline", loader("positive"))
    out = sentiment.analyze_sentiment(df)
    assert seen[sentiment.PRIMARY_MODEL_NAME] == ["Can we meet tomorrow?"]
    assert seen[sentiment.MULTILINGUAL_MODEL_NAME] == ["बहुत अच्छा"]
    assert sentiment.MULTILINGUAL_MODEL_NAME in sentiment.get_sentiment_summary(out)["model_used"]
    monkeypatch.setattr(emotion, "get_hf_emotion_pipeline", loader("joy"))
    assert emotion.analyze_emotion(df)["emotion"].tolist() == ["Joy", "Joy"]
    assert emotion.MULTILINGUAL_EMOTION_MODEL in seen


def test_pdf_report_survives_non_latin_names():
    df = chat("नमस्ते")
    pdf = generate_pdf_report(compute_chat_statistics(df), get_user_activity(df))
    assert pdf.startswith(b"%PDF-")
