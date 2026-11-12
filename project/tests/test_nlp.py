"""
test_nlp.py - Tests for sentiment analysis and emotion detection modules.
Uses mocked pipelines so tests run instantaneously without downloading weights.
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.chat_parser import parse_chat_file, preprocess_chat_dataframe
from modules.preprocessing import enrich_chat_dataframe
from modules.sentiment import (
    analyze_sentiment,
    get_sentiment_summary,
    get_sentiment_by_user,
    predict_sentiment_batch,
    _fallback_predict_sentiment,
)
from modules.emotion import (
    USER_FACING_EMOTIONS,
    analyze_emotion,
    get_emotion_summary,
    get_emotion_by_user,
    predict_emotion_batch,
    _fallback_predict_emotion,
)


TEST_CHAT_CONTENT = """\
12/05/2026, 10:15 pm - Messages and calls are end-to-end encrypted. No one outside of this chat can read them.
12/05/2026, 10:15 pm - Alice: I am so thrilled and happy with this amazing result! 😍
12/05/2026, 10:16 pm - Bob: This is terrible, frustrating and completely broken. 😠
12/05/2026, 10:17 pm - Carol: The meeting is scheduled at 4 pm in room 2.
12/05/2026, 10:18 pm - Dave: Thank you so much for your kind help, deeply grateful! 🙏
12/05/2026, 10:20 am - Alice: <Media omitted>
12/05/2026, 10:25 am - Bob: This message was deleted
"""


@pytest.fixture
def enriched_df():
    parsed = parse_chat_file(TEST_CHAT_CONTENT)
    preprocessed = preprocess_chat_dataframe(parsed)
    return enrich_chat_dataframe(preprocessed)


def test_sentiment_rules_and_scores():
    pos_label, pos_score = _fallback_predict_sentiment("I love this so much! Fantastic work 😊")
    assert pos_label == "Positive"
    assert 0.5 <= pos_score <= 1.0

    neg_label, neg_score = _fallback_predict_sentiment("This is awful, horrible and broke down.")
    assert neg_label == "Negative"
    assert 0.5 <= neg_score <= 1.0

    neu_label, neu_score = _fallback_predict_sentiment("The package arrived at 3pm.")
    assert neu_label == "Neutral"


def test_emotion_rules_and_categories():
    label, score = _fallback_predict_emotion("Thank you so much, really appreciate it!")
    assert label == "Gratitude"
    assert 0.5 <= score <= 1.0

    label, score = _fallback_predict_emotion("I am so excited and happy! 😄")
    assert label == "Joy"

    label, score = _fallback_predict_emotion("I hate this, it makes me furious! 😡")
    assert label == "Anger"


def test_analyze_sentiment_on_dataframe_fallback(enriched_df, monkeypatch):
    # Ensure offline fallback path is tested
    monkeypatch.setattr("modules.sentiment.get_hf_sentiment_pipeline", lambda *args, **kwargs: None)

    df_sent = analyze_sentiment(enriched_df)
    assert "sentiment" in df_sent.columns
    assert "sentiment_score" in df_sent.columns

    # Only text rows should have predictions
    text_rows = df_sent[df_sent["is_text"]]
    assert (text_rows["sentiment"].notna()).all()
    assert (text_rows["sentiment"].isin(["Positive", "Negative", "Neutral"])).all()

    # Media, deleted, system rows must have None
    non_text = df_sent[~df_sent["is_text"]]
    assert (non_text["sentiment"].isna()).all()

    summary = get_sentiment_summary(df_sent)
    assert summary["total_analyzed"] == len(text_rows)
    assert "Positive" in summary["percentages"]


def test_analyze_sentiment_with_mock_transformer(enriched_df, monkeypatch):
    class MockHFSentimentPipe:
        def __call__(self, texts):
            results = []
            for t in texts:
                if "happy" in t:
                    results.append({"label": "positive", "score": 0.98})
                elif "terrible" in t:
                    results.append({"label": "negative", "score": 0.96})
                else:
                    results.append({"label": "neutral", "score": 0.85})
            return results

    monkeypatch.setattr("modules.sentiment.get_hf_sentiment_pipeline", lambda *args, **kwargs: MockHFSentimentPipe())

    df_sent = analyze_sentiment(enriched_df)
    text_rows = df_sent[df_sent["is_text"]]
    assert (text_rows["sentiment"].isin(["Positive", "Negative", "Neutral"])).all()

    # Media message should be None
    media_alice = df_sent[df_sent["is_media"] & (df_sent["user"] == "Alice")].iloc[0]
    assert media_alice["sentiment"] is None

    # Text message for Alice should be Positive
    alice_text_row = df_sent[(df_sent["user"] == "Alice") & df_sent["is_text"]].iloc[0]
    assert alice_text_row["sentiment"] == "Positive"


def test_analyze_emotion_on_dataframe_fallback(enriched_df, monkeypatch):
    monkeypatch.setattr("modules.emotion.get_hf_emotion_pipeline", lambda *args, **kwargs: None)

    df_emo = analyze_emotion(enriched_df)
    assert "emotion" in df_emo.columns
    assert "emotion_score" in df_emo.columns

    text_rows = df_emo[df_emo["is_text"]]
    assert (text_rows["emotion"].notna()).all()
    assert (text_rows["emotion"].isin(USER_FACING_EMOTIONS)).all()

    # Non-text rows remain None
    non_text = df_emo[~df_emo["is_text"]]
    assert (non_text["emotion"].isna()).all()

    summary = get_emotion_summary(df_emo)
    assert summary["total_analyzed"] == len(text_rows)
    assert summary["most_common_emotion"] in USER_FACING_EMOTIONS


def test_analyze_emotion_with_mock_transformer(enriched_df, monkeypatch):
    class MockHFEmotionPipe:
        def __call__(self, texts):
            results = []
            for t in texts:
                if "happy" in t:
                    results.append({"label": "joy", "score": 0.95})
                elif "terrible" in t:
                    results.append({"label": "anger", "score": 0.91})
                else:
                    results.append({"label": "neutral", "score": 0.80})
            return results

    monkeypatch.setattr("modules.emotion.get_hf_emotion_pipeline", lambda *args, **kwargs: MockHFEmotionPipe())

    df_emo = analyze_emotion(enriched_df)
    text_rows = df_emo[df_emo["is_text"]]
    assert (text_rows["emotion"].isin(USER_FACING_EMOTIONS)).all()

    # Media message should be None
    media_alice = df_emo[df_emo["is_media"] & (df_emo["user"] == "Alice")].iloc[0]
    assert media_alice["emotion"] is None

    # Text message for Alice should be Joy
    alice_text_row = df_emo[(df_emo["user"] == "Alice") & df_emo["is_text"]].iloc[0]
    assert alice_text_row["emotion"] == "Joy"


def test_empty_dataframe_nlp_handling():
    empty_df = pd.DataFrame()
    sent_res = analyze_sentiment(empty_df)
    assert sent_res.empty

    emo_res = analyze_emotion(empty_df)
    assert emo_res.empty
