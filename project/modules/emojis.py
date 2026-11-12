"""
emojis.py

Unicode-aware emoji extraction, counting, categorization, and sender analytics.
Uses the official `emoji` library to accurately capture ZWJ sequences, skin tones, and compound emojis.
"""
from __future__ import annotations

import collections
from typing import Any, Dict, List, Optional

import pandas as pd

from .preprocessing import enrich_chat_dataframe

try:
    import emoji
except ImportError:
    emoji = None


def extract_emojis(text: str) -> List[str]:
    """Extract all Unicode emojis from a text string without double-counting compound emojis.

    Handles ZWJ sequences (e.g. 👨‍👩‍👧), skin tones, and regional flags.

    Args:
        text: String containing message text.

    Returns:
        List of individual emoji strings.
    """
    if not text or not isinstance(text, str):
        return []

    if emoji is not None:
        # emoji.emoji_list extracts discrete emoji occurrences accurately
        extracted = emoji.emoji_list(text)
        return [item["emoji"] for item in extracted]

    # Minimal fallback in case emoji library isn't available
    import re
    # Match emoji ranges (BMP and supplementary planes)
    pattern = re.compile(
        r"[\U0001F600-\U0001F64F"  # emoticons
        r"\U0001F300-\U0001F5FF"  # symbols & pictographs
        r"\U0001F680-\U0001F6FF"  # transport & map
        r"\U0001F1E0-\U0001F1FF"  # flags
        r"\U00002702-\U000027B0"
        r"\U000024C2-\U0001F251]+",
        flags=re.UNICODE,
    )
    return pattern.findall(text)


def get_emoji_description(emoji_char: str) -> str:
    """Return a clean human-readable name for an emoji character."""
    if emoji is not None:
        raw_name = emoji.demojize(emoji_char)
        clean = raw_name.replace(":", "").replace("_", " ").title()
        return clean
    return "Emoji"


def get_emoji_summary(
    df: pd.DataFrame,
    user: Optional[str] = None,
    top_n: int = 20,
) -> Dict[str, Any]:
    """Calculate total emojis, distinct emojis, and top emoji distribution.

    Args:
        df: Enriched chat DataFrame.
        user: Optional sender name filter.
        top_n: Number of top emojis to return in ranked table.

    Returns:
        Dictionary containing:
        - total_emojis: Total emoji count
        - distinct_emojis: Number of unique emojis used
        - top_emojis_df: DataFrame with ['emoji', 'description', 'count', 'percentage']
    """
    if df.empty:
        return {
            "total_emojis": 0,
            "distinct_emojis": 0,
            "top_emojis_df": pd.DataFrame(columns=["emoji", "description", "count", "percentage"]),
        }

    if "is_text" not in df.columns:
        df = enrich_chat_dataframe(df)

    subset = df[df["is_text"]]
    if user and user != "All":
        subset = subset[subset["user"] == user]

    if subset.empty:
        return {
            "total_emojis": 0,
            "distinct_emojis": 0,
            "top_emojis_df": pd.DataFrame(columns=["emoji", "description", "count", "percentage"]),
        }

    counter: collections.Counter = collections.Counter()
    for text in subset["clean_text"]:
        emojis_found = extract_emojis(text)
        counter.update(emojis_found)

    total_emojis = sum(counter.values())
    distinct_emojis = len(counter)

    if total_emojis == 0:
        return {
            "total_emojis": 0,
            "distinct_emojis": 0,
            "top_emojis_df": pd.DataFrame(columns=["emoji", "description", "count", "percentage"]),
        }

    most_common = counter.most_common(top_n)
    records = []
    for char, count in most_common:
        pct = round((count / total_emojis) * 100, 2)
        records.append({
            "emoji": char,
            "description": get_emoji_description(char),
            "count": count,
            "percentage": pct,
        })

    top_df = pd.DataFrame(records)
    return {
        "total_emojis": total_emojis,
        "distinct_emojis": distinct_emojis,
        "top_emojis_df": top_df,
    }


def get_emojis_by_user(df: pd.DataFrame, top_n_per_user: int = 3) -> pd.DataFrame:
    """Calculate emoji counts and favorite emojis for each participant.

    Args:
        df: Enriched chat DataFrame.
        top_n_per_user: Number of top emojis to list in favorite string.

    Returns:
        DataFrame with ['user', 'total_emojis', 'distinct_emojis', 'top_emojis']
    """
    if df.empty:
        return pd.DataFrame(columns=["user", "total_emojis", "distinct_emojis", "top_emojis"])

    if "is_system" not in df.columns or "is_text" not in df.columns:
        df = enrich_chat_dataframe(df)

    human_df = df[~df["is_system"] & df["is_text"]]
    if human_df.empty:
        return pd.DataFrame(columns=["user", "total_emojis", "distinct_emojis", "top_emojis"])

    records = []
    for user, group in human_df.groupby("user"):
        counter: collections.Counter = collections.Counter()
        for text in group["clean_text"]:
            counter.update(extract_emojis(text))

        total = sum(counter.values())
        distinct = len(counter)
        favs = [char for char, _ in counter.most_common(top_n_per_user)]
        records.append({
            "user": user,
            "total_emojis": total,
            "distinct_emojis": distinct,
            "top_emojis": " ".join(favs) if favs else "None",
        })

    return pd.DataFrame(records).sort_values("total_emojis", ascending=False).reset_index(drop=True)


def get_emoji_timeline(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Track the frequency of the top emojis across time (monthly).

    Returns:
        DataFrame with columns ['year_month'] + [top emojis]
    """
    if df.empty or "datetime" not in df.columns:
        return pd.DataFrame()

    if "is_text" not in df.columns:
        df = enrich_chat_dataframe(df)

    subset = df[df["is_text"]].copy()
    if subset.empty:
        return pd.DataFrame()

    # Find overall top N emojis
    counter: collections.Counter = collections.Counter()
    for text in subset["clean_text"]:
        counter.update(extract_emojis(text))

    top_emojis = [e for e, _ in counter.most_common(top_n)]
    if not top_emojis:
        return pd.DataFrame()

    subset["year_month"] = pd.to_datetime(subset["datetime"]).dt.to_period("M").astype(str)

    monthly_records = collections.defaultdict(lambda: collections.Counter())
    for ym, text in zip(subset["year_month"], subset["clean_text"]):
        for char in extract_emojis(text):
            if char in top_emojis:
                monthly_records[ym][char] += 1

    all_yms = sorted(subset["year_month"].unique())
    rows = []
    for ym in all_yms:
        row = {"year_month": ym}
        for e in top_emojis:
            row[e] = monthly_records[ym][e]
        rows.append(row)

    return pd.DataFrame(rows)

