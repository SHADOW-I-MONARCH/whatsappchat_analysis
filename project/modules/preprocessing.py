"""
preprocessing.py

Data enrichment, validation, normalization, and filtering for WhatsApp chat analysis.
Works directly on the DataFrame produced by chat_parser.py.
"""
from __future__ import annotations

import datetime
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .language import NO_WORDS, detect_language


REQUIRED_COLUMNS = {
    "date", "time", "year", "month", "day", "day_name", "hour",
    "user", "message", "clean_text", "is_media", "has_link", "is_deleted"
}


def enrich_chat_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and enrich a parsed chat DataFrame with analytical columns.

    Adds:
    - datetime: Combined timestamp for exact time-series aggregations
    - is_system: Flag indicating system-generated messages
    - is_text: Flag indicating valid human textual messages (eligible for NLP)
    - word_count: Number of words in clean_text
    - char_count: Number of characters in clean_text

    Args:
        df: DataFrame output from `parse_chat_file()` + `preprocess_chat_dataframe()`
            or `process_chat()`.

    Returns:
        Enriched copy of the DataFrame.
    """
    if df.empty:
        empty = df.copy()
        for col in ["datetime", "is_system", "is_text", "word_count", "char_count", "language"]:
            if col not in empty.columns:
                empty[col] = pd.Series(dtype="object")
        return empty

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required parser columns: {sorted(missing)}")

    out = df.copy()

    # Ensure correct string types
    out["user"] = out["user"].fillna("System").astype(str).str.strip()
    out["message"] = out["message"].fillna("").astype(str)
    out["clean_text"] = out["clean_text"].fillna("").astype(str).str.strip()

    # Combined datetime timestamp for precise time-series plots
    date_str = out["date"].astype(str)
    time_str = out["time"].astype(str)
    out["datetime"] = pd.to_datetime(date_str + " " + time_str, errors="coerce")

    # Flags
    out["is_system"] = out["user"].str.lower() == "system"
    out["is_media"] = out["is_media"].astype(bool)
    out["is_deleted"] = out["is_deleted"].astype(bool)
    out["has_link"] = out["has_link"].astype(bool)

    # A valid textual message is not media, not deleted, not system, and has non-empty clean_text
    out["is_text"] = (
        (~out["is_media"])
        & (~out["is_deleted"])
        & (~out["is_system"])
        & (out["clean_text"] != "")
    )

    # Word count and character count for text messages
    out["word_count"] = [
        len(text.split()) if is_txt else 0
        for text, is_txt in zip(out["clean_text"], out["is_text"])
    ]
    out["char_count"] = [
        len(text) if is_txt else 0
        for text, is_txt in zip(out["clean_text"], out["is_text"])
    ]

    out["language"] = [
        detect_language(text) if is_txt else NO_WORDS
        for text, is_txt in zip(out["clean_text"], out["is_text"])
    ]

    return out


def filter_chat(
    df: pd.DataFrame,
    senders: Optional[List[str]] = None,
    date_range: Optional[Tuple[Union[datetime.date, str], Union[datetime.date, str]]] = None,
    sentiment: Optional[List[str]] = None,
    emotion: Optional[List[str]] = None,
    include_system: bool = False,
) -> pd.DataFrame:
    """Filter chat DataFrame by sender, date range, sentiment, and emotion.

    Args:
        df: Enriched chat DataFrame.
        senders: List of sender names to retain. If None or empty, all are kept.
        date_range: Tuple of (start_date, end_date) as datetime.date or 'YYYY-MM-DD'.
        sentiment: List of sentiment labels to retain (e.g. ['Positive', 'Negative']).
        emotion: List of emotion labels to retain.
        include_system: Whether to include messages where user == 'System'.

    Returns:
        Filtered copy of DataFrame.
    """
    if df.empty:
        return df.copy()

    filtered = df.copy()

    # System messages filter
    if not include_system:
        filtered = filtered[~filtered["user"].str.lower().eq("system")]

    # Sender filter
    if senders:
        filtered = filtered[filtered["user"].isin(senders)]

    # Date range filter
    if date_range and len(date_range) == 2 and date_range[0] and date_range[1]:
        start, end = date_range
        if isinstance(start, str):
            start = pd.to_datetime(start).date()
        if isinstance(end, str):
            end = pd.to_datetime(end).date()
        filtered = filtered[(filtered["date"] >= start) & (filtered["date"] <= end)]

    # Sentiment filter (if column exists)
    if sentiment and "sentiment" in filtered.columns:
        filtered = filtered[filtered["sentiment"].isin(sentiment)]

    # Emotion filter (if column exists)
    if emotion and "emotion" in filtered.columns:
        filtered = filtered[filtered["emotion"].isin(emotion)]

    return filtered.reset_index(drop=True)


def get_nlp_eligible_messages(df: pd.DataFrame) -> pd.DataFrame:
    """Extract rows that are valid text messages suitable for NLP inference."""
    if df.empty:
        return df.copy()
    if "is_text" not in df.columns:
        df = enrich_chat_dataframe(df)
    return df[df["is_text"] & (df["clean_text"] != "")].copy()

