"""
activity.py

Temporal, sender-level, and participation analytics for WhatsApp conversations.
"""
from __future__ import annotations

import pandas as pd

from .preprocessing import enrich_chat_dataframe


WEEKDAYS_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
HOURS_ORDER = list(range(24))


def get_user_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate message counts, word counts, and contribution percentage per user.

    Args:
        df: Enriched chat DataFrame.

    Returns:
        DataFrame with columns:
        ['user', 'message_count', 'percentage', 'word_count', 'avg_words_per_message',
         'media_count', 'link_count']
    """
    if df.empty:
        return pd.DataFrame(columns=[
            "user", "message_count", "percentage", "word_count",
            "avg_words_per_message", "media_count", "link_count"
        ])

    if "is_system" not in df.columns:
        df = enrich_chat_dataframe(df)

    # Exclude system notifications from participant statistics
    human_df = df[~df["is_system"]].copy()
    if human_df.empty:
        return pd.DataFrame(columns=[
            "user", "message_count", "percentage", "word_count",
            "avg_words_per_message", "media_count", "link_count"
        ])

    total_msgs = len(human_df)

    user_groups = human_df.groupby("user")
    msg_counts = user_groups.size()
    word_counts = user_groups["word_count"].sum()
    text_counts = user_groups["is_text"].sum()
    media_counts = user_groups["is_media"].sum()
    link_counts = user_groups["has_link"].sum()

    records = []
    for user in msg_counts.index:
        count = int(msg_counts[user])
        words = int(word_counts[user])
        texts = int(text_counts[user])
        pct = round((count / total_msgs) * 100, 2) if total_msgs > 0 else 0.0
        avg_words = round(words / texts, 2) if texts > 0 else 0.0
        records.append({
            "user": user,
            "message_count": count,
            "percentage": pct,
            "word_count": words,
            "avg_words_per_message": avg_words,
            "media_count": int(media_counts[user]),
            "link_count": int(link_counts[user]),
        })

    res_df = pd.DataFrame(records).sort_values(by="message_count", ascending=False).reset_index(drop=True)
    return res_df


def get_daily_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate message frequency per calendar date.

    Returns:
        DataFrame with ['date', 'message_count', 'cumulative_count']
    """
    if df.empty or "date" not in df.columns:
        return pd.DataFrame(columns=["date", "message_count", "cumulative_count"])

    daily = df.groupby("date").size().reset_index(name="message_count")
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["cumulative_count"] = daily["message_count"].cumsum()
    return daily


def get_monthly_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate message frequency per year-month.

    Returns:
        DataFrame with ['year_month', 'message_count']
    """
    if df.empty or "datetime" not in df.columns:
        return pd.DataFrame(columns=["year_month", "message_count"])

    dt_series = pd.to_datetime(df["datetime"]).dropna()
    if dt_series.empty:
        return pd.DataFrame(columns=["year_month", "message_count"])

    monthly = dt_series.dt.to_period("M").value_counts().sort_index()
    return pd.DataFrame({
        "year_month": monthly.index.astype(str),
        "message_count": monthly.values
    })


def get_hourly_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate message distribution across the 24 hours of the day.

    Returns:
        DataFrame with ['hour', 'message_count'] with all 24 hours present.
    """
    if df.empty or "hour" not in df.columns:
        return pd.DataFrame({"hour": HOURS_ORDER, "message_count": [0] * 24})

    counts = df["hour"].value_counts().to_dict()
    records = [{"hour": h, "message_count": counts.get(h, 0)} for h in HOURS_ORDER]
    return pd.DataFrame(records)


def get_weekday_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate message distribution across days of the week (Monday-Sunday).

    Returns:
        DataFrame with ['day_name', 'message_count'] ordered from Monday to Sunday.
    """
    if df.empty or "day_name" not in df.columns:
        return pd.DataFrame({"day_name": WEEKDAYS_ORDER, "message_count": [0] * 7})

    counts = df["day_name"].value_counts().to_dict()
    records = [{"day_name": d, "message_count": counts.get(d, 0)} for d in WEEKDAYS_ORDER]
    return pd.DataFrame(records)


def get_activity_heatmap_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a Day-of-Week vs Hour-of-Day cross-tabulated message count matrix.

    Returns:
        2D DataFrame with index=WEEKDAYS_ORDER and columns=0..23.
    """
    if df.empty or "day_name" not in df.columns or "hour" not in df.columns:
        return pd.DataFrame(0, index=WEEKDAYS_ORDER, columns=HOURS_ORDER)

    matrix = (
        df.groupby(["day_name", "hour"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=WEEKDAYS_ORDER, columns=HOURS_ORDER)
        .fillna(0)
        .astype(int)
    )
    return matrix

