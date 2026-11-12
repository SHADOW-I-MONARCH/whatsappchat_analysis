"""
statistics.py

Computes high-level descriptive and summary statistics from WhatsApp chat data.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from .preprocessing import enrich_chat_dataframe


def compute_chat_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute overall descriptive metrics for a chat conversation.

    Args:
        df: Enriched chat DataFrame (or raw parsed DataFrame).

    Returns:
        Dictionary of summary metrics conforming to project requirements.
    """
    if df.empty:
        return {
            "total_messages": 0,
            "total_human_messages": 0,
            "total_participants": 0,
            "participants_list": [],
            "total_text_messages": 0,
            "total_words": 0,
            "total_media": 0,
            "total_deleted": 0,
            "total_links": 0,
            "first_timestamp": None,
            "last_timestamp": None,
            "total_days": 0,
            "active_days_count": 0,
            "avg_messages_per_day": 0.0,
            "avg_words_per_message": 0.0,
            "most_active_user": "N/A",
            "most_active_user_msg_count": 0,
            "most_active_date": "N/A",
            "most_active_date_msg_count": 0,
            "most_active_hour": "N/A",
            "most_active_hour_msg_count": 0,
            "most_active_weekday": "N/A",
            "most_active_weekday_msg_count": 0,
        }

    if "is_text" not in df.columns or "datetime" not in df.columns:
        df = enrich_chat_dataframe(df)

    human_df = df[~df["is_system"]]
    text_df = df[df["is_text"]]

    total_messages = int(len(df))
    total_human_messages = int(len(human_df))
    participants = sorted(human_df["user"].unique().tolist())
    total_participants = len(participants)

    total_text_messages = int(len(text_df))
    total_words = int(text_df["word_count"].sum())
    total_media = int(df["is_media"].sum())
    total_deleted = int(df["is_deleted"].sum())
    total_links = int(df["has_link"].sum())

    # Time bounds
    dts = df["datetime"].dropna()
    first_timestamp = dts.min() if not dts.empty else None
    last_timestamp = dts.max() if not dts.empty else None

    if first_timestamp and last_timestamp:
        total_days = max(1, (last_timestamp.date() - first_timestamp.date()).days + 1)
    else:
        total_days = 1

    active_days_count = int(df["date"].nunique())
    avg_messages_per_day = round(total_human_messages / total_days, 2)
    avg_words_per_message = (
        round(total_words / total_text_messages, 2) if total_text_messages > 0 else 0.0
    )

    # Most active user
    if not human_df.empty:
        user_counts = human_df["user"].value_counts()
        most_active_user = str(user_counts.index[0])
        most_active_user_msg_count = int(user_counts.iloc[0])
    else:
        most_active_user = "N/A"
        most_active_user_msg_count = 0

    # Most active date
    if not df.empty and "date" in df.columns:
        date_counts = df["date"].value_counts()
        most_active_date = str(date_counts.index[0])
        most_active_date_msg_count = int(date_counts.iloc[0])
    else:
        most_active_date = "N/A"
        most_active_date_msg_count = 0

    # Most active hour
    if not df.empty and "hour" in df.columns:
        hour_counts = df["hour"].value_counts()
        most_active_hour = int(hour_counts.index[0])
        most_active_hour_msg_count = int(hour_counts.iloc[0])
    else:
        most_active_hour = "N/A"
        most_active_hour_msg_count = 0

    # Most active weekday
    if not df.empty and "day_name" in df.columns:
        day_counts = df["day_name"].value_counts()
        most_active_weekday = str(day_counts.index[0])
        most_active_weekday_msg_count = int(day_counts.iloc[0])
    else:
        most_active_weekday = "N/A"
        most_active_weekday_msg_count = 0

    return {
        "total_messages": total_messages,
        "total_human_messages": total_human_messages,
        "total_participants": total_participants,
        "participants_list": participants,
        "total_text_messages": total_text_messages,
        "total_words": total_words,
        "total_media": total_media,
        "total_deleted": total_deleted,
        "total_links": total_links,
        "first_timestamp": first_timestamp,
        "last_timestamp": last_timestamp,
        "total_days": total_days,
        "active_days_count": active_days_count,
        "avg_messages_per_day": avg_messages_per_day,
        "avg_words_per_message": avg_words_per_message,
        "most_active_user": most_active_user,
        "most_active_user_msg_count": most_active_user_msg_count,
        "most_active_date": most_active_date,
        "most_active_date_msg_count": most_active_date_msg_count,
        "most_active_hour": most_active_hour,
        "most_active_hour_msg_count": most_active_hour_msg_count,
        "most_active_weekday": most_active_weekday,
        "most_active_weekday_msg_count": most_active_weekday_msg_count,
    }

