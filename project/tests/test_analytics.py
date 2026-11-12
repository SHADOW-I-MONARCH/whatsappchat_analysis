"""
test_analytics.py - Unit tests for preprocessing, statistics, activity, words, and emojis.
"""
from __future__ import annotations

import datetime
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.chat_parser import parse_chat_file, preprocess_chat_dataframe
from modules.preprocessing import enrich_chat_dataframe, filter_chat, get_nlp_eligible_messages
from modules.statistics import compute_chat_statistics
from modules.activity import (
    get_user_activity,
    get_daily_activity,
    get_monthly_activity,
    get_hourly_activity,
    get_weekday_activity,
    get_activity_heatmap_matrix,
)
from modules.words import extract_words, get_word_frequency
from modules.emojis import extract_emojis, get_emoji_summary, get_emojis_by_user


TEST_CHAT_CONTENT = """\
12/05/2026, 10:15 pm - Messages and calls are end-to-end encrypted. No one outside of this chat can read them.
12/05/2026, 10:15 pm - Alice: Good morning team! Excited for the project demo today 🎉
12/05/2026, 10:16 pm - Bob: Morning Alice! Yes, everything is ready on my side 👍
12/05/2026, 10:17 pm - Carol: Great job Bob! Check the documentation at https://github.com/project
12/05/2026, 10:18 pm - Dave: I am slightly worried about the latency test though.
12/05/2026, 10:20 am - Alice: Don't worry Dave, we optimized the batch sizes yesterday.
12/05/2026, 10:25 am - Bob: <Media omitted>
13/05/2026, 02:15 pm - Alice: The presentation went brilliantly! All stakeholders loved it 🚀
13/05/2026, 02:20 pm - Alice: This message was deleted
13/05/2026, 02:25 pm - Carol: Let's celebrate today! 🥳
"""


@pytest.fixture
def enriched_df():
    parsed = parse_chat_file(TEST_CHAT_CONTENT)
    preprocessed = preprocess_chat_dataframe(parsed)
    return enrich_chat_dataframe(preprocessed)


def test_enrich_chat_dataframe_schema(enriched_df):
    for col in ["datetime", "is_system", "is_text", "word_count", "char_count"]:
        assert col in enriched_df.columns

    # Verify system messages correctly flagged
    system_rows = enriched_df[enriched_df["user"] == "System"]
    assert len(system_rows) == 1
    assert (system_rows["is_system"]).all()
    assert (system_rows["is_text"] == False).all()

    # Verify media and deleted rows are not text
    media_rows = enriched_df[enriched_df["is_media"]]
    assert len(media_rows) == 1
    assert (media_rows["is_text"] == False).all()

    deleted_rows = enriched_df[enriched_df["is_deleted"]]
    assert len(deleted_rows) == 1
    assert (deleted_rows["is_text"] == False).all()


def test_filter_chat_by_sender(enriched_df):
    filtered = filter_chat(enriched_df, senders=["Alice"])
    assert set(filtered["user"].unique()) == {"Alice"}
    assert len(filtered) > 0


def test_filter_chat_by_date(enriched_df):
    target_date = datetime.date(2026, 5, 12)
    filtered = filter_chat(enriched_df, date_range=(target_date, target_date))
    assert (filtered["date"] == target_date).all()


def test_compute_chat_statistics(enriched_df):
    stats = compute_chat_statistics(enriched_df)
    assert stats["total_messages"] == 10
    assert stats["total_human_messages"] == 9
    assert stats["total_participants"] == 4  # Alice, Bob, Carol, Dave
    assert stats["total_media"] == 1
    assert stats["total_deleted"] == 1
    assert stats["total_links"] == 1
    assert stats["total_words"] > 0
    assert stats["avg_words_per_message"] > 0
    assert stats["most_active_user"] == "Alice"


def test_get_user_activity(enriched_df):
    user_act = get_user_activity(enriched_df)
    assert not user_act.empty
    assert "Alice" in user_act["user"].values
    assert abs(user_act["percentage"].sum() - 100.0) < 0.1
    # System should NOT be in user activity
    assert "System" not in user_act["user"].values


def test_activity_dimensions(enriched_df):
    hourly = get_hourly_activity(enriched_df)
    assert len(hourly) == 24

    weekday = get_weekday_activity(enriched_df)
    assert len(weekday) == 7

    matrix = get_activity_heatmap_matrix(enriched_df)
    assert matrix.shape == (7, 24)


def test_word_frequency(enriched_df):
    words_df = get_word_frequency(enriched_df, top_n=10)
    assert not words_df.empty
    # Common stopwords like 'and', 'the', 'is' should be absent
    assert "the" not in words_df["word"].values
    assert "is" not in words_df["word"].values


def test_emoji_analysis(enriched_df):
    summary = get_emoji_summary(enriched_df)
    assert summary["total_emojis"] >= 4
    assert summary["distinct_emojis"] >= 3

    user_emojis = get_emojis_by_user(enriched_df)
    assert not user_emojis.empty
    assert "Alice" in user_emojis["user"].values

