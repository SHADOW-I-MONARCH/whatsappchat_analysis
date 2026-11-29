"""
words.py

Word extraction, stopword filtering, word-frequency analysis, and word-cloud generation.
"""
from __future__ import annotations

import random

import collections
import re
from typing import Dict, List, Optional, Set

import pandas as pd

from .preprocessing import enrich_chat_dataframe


DEFAULT_STOPWORDS: Set[str] = {
    # Pronouns & Articles
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "a", "an", "the",
    # Verbs & Prepositions
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "would", "should", "could",
    "ought", "i'm", "you're", "he's", "she's", "it's", "we're", "they're",
    "i've", "you've", "we've", "they've", "i'd", "you'd", "he'd", "she'd",
    "we'd", "they'd", "i'll", "you'll", "he'll", "she'll", "we'll", "they'll",
    "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't",
    "doesn't", "don't", "didn't", "won't", "wouldn't", "shan't", "shouldn't",
    "can't", "cannot", "couldn't", "mustn't", "let's", "that's", "who's",
    "what's", "here's", "there's", "when's", "where's", "why's", "how's",
    # Conjunctions & Adverbs
    "and", "but", "if", "or", "because", "as", "until", "while", "of", "at",
    "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "can", "will", "just", "don", "should", "now",
    # WhatsApp specific & Chat abbreviations
    "media", "omitted", "message", "deleted", "ok", "okay", "yeah", "yes",
    "nope", "nah", "k", "kk", "lol", "haha", "hahaha", "lmao", "rofl", "bro",
    "dude", "guy", "guys", "hi", "hey", "hello", "pls", "please", "thx",
    "thanks", "thank", "u", "ur", "r", "bcoz", "bcuz", "btw", "idk", "tbh",
}

_WORD_PATTERN = re.compile(r"\b[a-zA-Z]{2,}\b")


def extract_words(text: str, custom_stopwords: Optional[Set[str]] = None) -> List[str]:
    """Tokenize and normalize text into clean words, excluding stopwords.

    Preserves original text in caller. Converts to lowercase for analytical counting.

    Args:
        text: String of text.
        custom_stopwords: Optional set of additional words to exclude.

    Returns:
        List of filtered word strings.
    """
    if not text or not isinstance(text, str):
        return []

    stopwords = DEFAULT_STOPWORDS.union(custom_stopwords or set())
    tokens = _WORD_PATTERN.findall(text.lower())
    return [t for t in tokens if t not in stopwords]


def get_word_frequency(
    df: pd.DataFrame,
    user: Optional[str] = None,
    top_n: int = 25,
    custom_stopwords: Optional[Set[str]] = None,
) -> pd.DataFrame:
    """Calculate the most frequently used words across valid text messages.

    Args:
        df: Enriched chat DataFrame.
        user: Optional sender name to filter by.
        top_n: Maximum number of ranked words to return.
        custom_stopwords: Optional set of additional words to exclude.

    Returns:
        DataFrame with columns ['word', 'count'] sorted descending.
    """
    if df.empty:
        return pd.DataFrame(columns=["word", "count"])

    if "is_text" not in df.columns:
        df = enrich_chat_dataframe(df)

    subset = df[df["is_text"]]
    if user and user != "All":
        subset = subset[subset["user"] == user]

    if subset.empty:
        return pd.DataFrame(columns=["word", "count"])

    stopwords = DEFAULT_STOPWORDS.union(custom_stopwords or set())
    counter: collections.Counter = collections.Counter()

    for text in subset["clean_text"]:
        words = _WORD_PATTERN.findall(text.lower())
        counter.update([w for w in words if w not in stopwords])

    most_common = counter.most_common(top_n)
    if not most_common:
        return pd.DataFrame(columns=["word", "count"])

    words, counts = zip(*most_common)
    return pd.DataFrame({"word": list(words), "count": list(counts)})


def get_wordcloud_image(
    df: pd.DataFrame,
    user: Optional[str] = None,
    custom_stopwords: Optional[Set[str]] = None,
    width: int = 800,
    height: int = 400,
    background_color: str = "white",
):
    """Generate a WordCloud image from valid text messages.

    Returns:
        PIL Image or WordCloud object, or None if wordcloud is not installed or text is empty.
    """
    try:
        from wordcloud import WordCloud
    except ImportError:
        return None

    if df.empty:
        return None

    if "is_text" not in df.columns:
        df = enrich_chat_dataframe(df)

    subset = df[df["is_text"]]
    if user and user != "All":
        subset = subset[subset["user"] == user]

    if subset.empty:
        return None

    stopwords = DEFAULT_STOPWORDS.union(custom_stopwords or set())
    all_text = " ".join(subset["clean_text"].dropna())
    words = [w for w in _WORD_PATTERN.findall(all_text.lower()) if w not in stopwords]

    if not words:
        return None

    combined_text = " ".join(words)
    wc = WordCloud(
        width=width,
        height=height,
        background_color=background_color,
        max_words=100,
        color_func=lambda *_args, **_kw: random.choice(("#02542d", "#14ae5c", "#008043", "#1e1e1e")),
        collocations=False,
    ).generate(combined_text)

    return wc.to_image()

