"""
topics.py - Topic search, topic-wise sentiment and automatic topic suggestions.

A topic is a name plus a list of words or phrases. Matching is literal and easy to
check: it cannot tell what a message means, so a match only shows that a word was used.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List

import pandas as pd

from .language import tokenize
from .words import DEFAULT_STOPWORDS

SENTIMENTS = ["Positive", "Neutral", "Negative"]

# Starting points, including some Hindi written in English letters. Edit freely.
PRESET_TOPICS: Dict[str, List[str]] = {
    "Exams and studies": [
        "exam", "test", "quiz", "viva", "syllabus", "assignment", "marks", "result",
        "lecture", "study", "notes", "semester", "pariksha", "padhai", "परीक्षा", "पढ़ाई",
    ],
    "Projects and deadlines": [
        "project", "deadline", "submission", "demo", "presentation", "report", "bug", "code",
    ],
    "Money and payments": [
        "payment", "paid", "fee", "fees", "money", "refund", "upi", "rupees", "paisa",
    ],
    "Events and plans": ["meet", "meeting", "event", "party", "trip", "ticket", "venue"],
    "Safety and crime mentions": [
        "theft", "stolen", "robbery", "fraud", "scam", "threat", "assault", "harassment",
        "police", "crime", "chori", "dhamki", "चोरी", "धमकी", "पुलिस",
    ],
}
SENSITIVE_TOPICS = {"Safety and crime mentions"}

# Common chat filler that would otherwise be suggested as a topic.
_CHAT_FILLER = {
    "ok", "okay", "yes", "no", "yeah", "haha", "hahaha", "lol", "thanks", "thank", "pls",
    "please", "bro", "sir", "hai", "hain", "nahi", "nhi", "kya", "toh", "bhi", "kar", "karo",
    "haan", "acha", "accha", "mein", "aur", "se", "ka", "ki", "ke", "ko", "ho", "tha",
    "good", "morning", "night", "today", "tomorrow", "guys", "just", "will", "message", "deleted",
}

_WORD_CHARS = r"\wऀ-ॿ"
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)


def parse_terms(text: str) -> List[str]:
    """Split comma or newline separated input into unique, lower-case terms."""
    seen: Dict[str, None] = {}
    for part in re.split(r"[,\n]", text or ""):
        term = " ".join(part.lower().split())
        if term:
            seen[term] = None
    return list(seen)


def compile_terms(terms: Iterable[str]):
    """Whole-word pattern for the terms, also accepting a simple plural. None if empty."""
    parts = []
    for term in sorted({t.strip().lower() for t in terms if t and t.strip()}, key=len, reverse=True):
        body = r"\s+".join(re.escape(piece) for piece in term.split())
        if term[-1].isascii() and term[-1].isalpha() and len(term) >= 3:
            body += r"(?:s|es)?"
        parts.append(body)
    if not parts:
        return None
    return re.compile(
        rf"(?<![{_WORD_CHARS}])(?:{'|'.join(parts)})(?![{_WORD_CHARS}])", re.IGNORECASE
    )


def match_messages(df: pd.DataFrame, terms: Iterable[str]) -> pd.DataFrame:
    """Text messages that use any of the terms. Links are ignored."""
    pattern = compile_terms(terms)
    if df.empty or pattern is None:
        return df.iloc[0:0].copy()
    text_rows = df[df["is_text"]]
    mask = [bool(pattern.search(_URL.sub(" ", str(t)))) for t in text_rows["clean_text"]]
    return text_rows[pd.Series(mask, index=text_rows.index, dtype=bool)].copy()


def is_sensitive(name: str, terms: Iterable[str]) -> bool:
    """True for sensitive presets and for custom topics that reuse their words."""
    sensitive_words = {w for topic in SENSITIVE_TOPICS for w in PRESET_TOPICS[topic]}
    return name in SENSITIVE_TOPICS or bool(sensitive_words & {t.lower() for t in terms})


def compare_topics(df: pd.DataFrame, topics: Dict[str, List[str]]) -> pd.DataFrame:
    """One row per topic: match count, share of text messages and sentiment percentages.

    Sentiment columns are empty when sentiment has not been analysed or nothing matches.
    A message can belong to more than one topic.
    """
    total = int(df["is_text"].sum()) if not df.empty else 0
    rows = []
    for name, terms in topics.items():
        hits = match_messages(df, terms)
        row = {"topic": name, "messages": len(hits),
               "share": round(100 * len(hits) / total, 1) if total else 0.0}
        scored = hits["sentiment"].dropna() if "sentiment" in hits.columns else pd.Series(dtype=object)
        for label in SENTIMENTS:
            row[label.lower()] = round(100 * (scored == label).mean(), 1) if len(scored) else None
        rows.append(row)
    return pd.DataFrame(rows, columns=["topic", "messages", "share", "positive", "neutral", "negative"])


def _conversation_blocks(df: pd.DataFrame, gap_minutes: int, max_size: int) -> List[List[int]]:
    """Group nearby messages: single chat messages are too short to find themes in."""
    blocks: List[List[int]] = []
    previous = None
    for index, when in df["datetime"].items():
        new_block = (
            not blocks
            or len(blocks[-1]) >= max_size
            or (pd.notna(when) and previous is not None and pd.notna(previous)
                and (when - previous).total_seconds() > gap_minutes * 60)
        )
        if new_block:
            blocks.append([])
        blocks[-1].append(index)
        previous = when
    return blocks


def discover_topics(
    df: pd.DataFrame, n_topics: int = 5, gap_minutes: int = 30, max_block: int = 12
) -> List[dict]:
    """Suggest themes with TF-IDF and NMF. Runs locally and downloads nothing.

    Returns a list of {"label", "terms", "messages"}, or an empty list when the chat
    has too little text. Suggestions need human review and may be mixed or meaningless.
    """
    if df.empty:
        return []
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer

    text_rows = df[df["is_text"]].sort_values("datetime", kind="stable")
    blocks = _conversation_blocks(text_rows, gap_minutes, max_block)
    if len(blocks) < 4:
        return []
    documents = [
        _URL.sub(" ", " ".join(text_rows.loc[block, "clean_text"].astype(str))) for block in blocks
    ]
    # Names are left out so that people are not suggested as topics.
    names = {piece for user in df["user"].astype(str) for piece in re.findall(r"\w+", user.lower())}
    blocked = {w.lower() for w in DEFAULT_STOPWORDS} | _CHAT_FILLER | names
    vectorizer = TfidfVectorizer(
        analyzer=lambda doc: [t for t in tokenize(doc) if len(t) >= 3 and t not in blocked],
        min_df=2, max_df=0.8, max_features=3000,
    )
    try:
        matrix = vectorizer.fit_transform(documents)
    except ValueError:  # nothing left after filtering
        return []
    count = min(n_topics, matrix.shape[0] - 1, matrix.shape[1] - 1)
    if count < 2:
        return []
    model = NMF(n_components=count, init="nndsvda", random_state=0, max_iter=600)
    weights = model.fit_transform(matrix)
    vocabulary = vectorizer.get_feature_names_out()

    suggestions, seen = [], set()
    for number, component in enumerate(model.components_):
        terms = [str(vocabulary[i]) for i in component.argsort()[::-1][:6] if component[i] > 1e-6]
        if not terms or tuple(terms[:3]) in seen:
            continue
        seen.add(tuple(terms[:3]))
        hits = len(match_messages(df, terms))
        if hits and weights[:, number].max() > 0:
            suggestions.append({"label": ", ".join(terms[:3]), "terms": terms, "messages": hits})
    return sorted(suggestions, key=lambda s: s["messages"], reverse=True)
