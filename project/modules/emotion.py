"""
emotion.py

Pretrained Hugging Face emotion detection module with transparent taxonomy mapping.
Detects message-level emotions mapped into the project's user-facing categories:
Joy, Sadness, Anger, Fear, Surprise, Love, Gratitude, Neutral.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from .language import ENGLISH, FALLBACK_COVERED, detect_language, tokenize
from .preprocessing import enrich_chat_dataframe

logger = logging.getLogger(__name__)

PRIMARY_EMOTION_MODEL = "bhadresh-psavani/distilbert-base-uncased-emotion"
GO_EMOTIONS_MODEL = "SamLowe/roberta-base-go_emotions"
# Research model for non-English text. It has few classes and no neutral one.
MULTILINGUAL_EMOTION_MODEL = "MilaNLProc/xlm-emo-t"
MULTILINGUAL_MAP = {"anger": "Anger", "fear": "Fear", "joy": "Joy", "sadness": "Sadness"}
# Below this confidence a multilingual prediction is shown as Neutral (not calibrated).
MULTILINGUAL_MIN_SCORE = 0.6
FALLBACK_ENGINE = "lexicon-emotion-fallback"

USER_FACING_EMOTIONS = [
    "Joy", "Sadness", "Anger", "Fear", "Surprise", "Love", "Gratitude", "Neutral"
]

# Explicit, documented mapping from GoEmotions 28 labels to the 8 required categories
GO_EMOTIONS_MAP = {
    # Joy
    "joy": "Joy", "amusement": "Joy", "excitement": "Joy", "optimism": "Joy",
    "pride": "Joy", "relief": "Joy",
    # Sadness
    "sadness": "Sadness", "disappointment": "Sadness", "grief": "Sadness", "remorse": "Sadness",
    # Anger
    "anger": "Anger", "annoyance": "Anger", "disapproval": "Anger", "disgust": "Anger",
    # Fear
    "fear": "Fear", "nervousness": "Fear",
    # Surprise
    "surprise": "Surprise", "realization": "Surprise", "confusion": "Surprise", "curiosity": "Surprise",
    # Love
    "love": "Love", "caring": "Love", "desire": "Love",
    # Gratitude
    "gratitude": "Gratitude", "admiration": "Gratitude", "approval": "Gratitude",
    # Neutral
    "neutral": "Neutral",
}

# Standard DistilBERT-Emotion mapping
DISTILBERT_EMOTION_MAP = {
    "joy": "Joy",
    "love": "Love",
    "sadness": "Sadness",
    "anger": "Anger",
    "fear": "Fear",
    "surprise": "Surprise",
}

# Lexicon for local fallback
_EMOTION_KEYWORDS = {
    "Gratitude": {"thanks", "thank", "thankyou", "thx", "grateful", "gratitude", "appreciate", "appreciated", "blessed"},
    "Joy": {"happy", "glad", "awesome", "great", "yay", "haha", "hahaha", "lol", "fun", "celebrate", "congrats", "enjoy", "smile", "super"},
    "Love": {"love", "adore", "dearest", "darling", "sweetheart", "babe", "baby", "kiss", "hug", "hugs", "heart"},
    "Sadness": {"sad", "unhappy", "depressed", "cry", "crying", "tears", "miss", "lost", "grief", "lonely", "hopeless", "sorry"},
    "Anger": {"angry", "mad", "furious", "hate", "irritated", "annoyed", "pissed", "rage", "stupid", "idiot"},
    "Fear": {"afraid", "scared", "fear", "terrified", "panic", "anxious", "worried", "nervous", "dread"},
    "Surprise": {"wow", "omg", "shocked", "surprised", "whoa", "unexpected", "unbelievable", "really?", "what?!"},
}

_EMOJI_EMOTIONS = {
    "Gratitude": {"🙏", "🤝", "💐"},
    "Joy": {"😄", "😃", "😀", "😁", "😆", "😂", "🤣", "🥳", "🎉", "✨"},
    "Love": {"❤️", "💕", "💖", "💗", "💓", "💞", "🥰", "😍", "😘", "😻"},
    "Sadness": {"😢", "😭", "😞", "😔", "😿", "💔", "🥺"},
    "Anger": {"😠", "😡", "🤬", "👿", "😤"},
    "Fear": {"😨", "😰", "😱", "😬", "🥶"},
    "Surprise": {"😮", "😲", "😯", "🤯", "😳"},
}

_emotion_pipelines: Dict[str, Any] = {}

# Hindi (Devanagari) and Hinglish keywords for the offline fallback
for _emotion, _words in {
    "Gratitude": "dhanyavad dhanyawad shukriya धन्यवाद शुक्रिया आभार",
    "Joy": "khush khushi mast maza mazaa badhai खुश खुशी मज़ा मजा बधाई",
    "Love": "pyar pyaar ishq प्यार इश्क़ इश्क",
    "Sadness": "dukh dukhi udaas udas rona दुख दुखी उदास रोना अफसोस",
    "Anger": "gussa naraz naraaz nafrat गुस्सा नाराज़ नाराज नफरत",
    "Fear": "darr dar ghabrahat chinta डर घबराहट चिंता",
    "Surprise": "hairan arre हैरान अरे",
}.items():
    _EMOTION_KEYWORDS[_emotion] |= set(_words.split())
_NEGATED_NEXT = {"nahi", "nahin", "nhi", "नहीं", "नही"}


def get_hf_emotion_pipeline(model_name: str = PRIMARY_EMOTION_MODEL):
    """Load and cache the Hugging Face emotion classification pipeline."""
    if model_name in _emotion_pipelines:
        return _emotion_pipelines[model_name]

    try:
        from transformers import pipeline
        import torch

        device = 0 if torch.cuda.is_available() else -1
        pipe = pipeline(
            "text-classification",
            model=model_name,
            tokenizer=model_name,
            device=device,
            truncation=True,
            max_length=128,
        )
        _emotion_pipelines[model_name] = pipe
        return pipe
    except Exception as e:
        logger.warning("Could not load Hugging Face emotion pipeline (%s): %s", model_name, e)
        return None


def _fallback_predict_emotion(text: str) -> Tuple[str, float]:
    """Rule-based emotion detection for offline/fallback use."""
    if not text or not text.strip():
        return "Neutral", 0.5

    clean_lower = text.lower()
    words = tokenize(clean_lower)
    # "khush nahi" should not count as joy
    tokens = {w for i, w in enumerate(words) if (words[i + 1] if i + 1 < len(words) else "") not in _NEGATED_NEXT}

    scores = {emo: 0 for emo in USER_FACING_EMOTIONS}

    # Keyword matching
    for emo, keywords in _EMOTION_KEYWORDS.items():
        matches = tokens.intersection(keywords)
        scores[emo] += len(matches) * 2

    # Emoji matching
    for emo, emojis_set in _EMOJI_EMOTIONS.items():
        for char in text:
            if char in emojis_set:
                scores[emo] += 3

    best_emo = max(scores, key=scores.get)
    best_score = scores[best_emo]

    if best_score == 0:
        return "Neutral", 0.60

    confidence = round(min(0.98, 0.55 + best_score * 0.1), 4)
    return best_emo, confidence


def predict_emotion_batch(
    texts: List[str],
    model_name: str = PRIMARY_EMOTION_MODEL,
    batch_size: int = 32,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Tuple[List[str], List[float], str]:
    """Run batched emotion classification on a list of texts."""
    if not texts:
        return [], [], "none"

    pipe = get_hf_emotion_pipeline(model_name)

    if pipe is not None:
        try:
            labels = []
            scores = []
            total = len(texts)

            for i in range(0, total, batch_size):
                batch = texts[i : i + batch_size]
                batch_cleaned = [t[:500] if len(t) > 500 else t for t in batch]
                results = pipe(batch_cleaned)

                for orig_text, res in zip(batch, results):
                    raw_label = str(res["label"]).lower()
                    score = float(res["score"])

                    # If the message contains explicit gratitude words (e.g. 'thank you', 'thanks'),
                    # prioritize Gratitude if model doesn't support gratitude natively
                    if any(w in orig_text.lower() for w in [
                            "thank you", "thanks", "thx", "appreciate",
                            "dhanyavad", "shukriya", "धन्यवाद", "शुक्रिया"]):
                        mapped_label = "Gratitude"
                    elif "go_emotions" in model_name:
                        mapped_label = GO_EMOTIONS_MAP.get(raw_label, "Neutral")
                    elif model_name == MULTILINGUAL_EMOTION_MODEL:
                        if raw_label not in MULTILINGUAL_MAP:
                            raise ValueError(f"Unexpected label from {model_name}: {raw_label}")
                        mapped_label = MULTILINGUAL_MAP[raw_label] if score >= MULTILINGUAL_MIN_SCORE else "Neutral"
                    else:
                        mapped_label = DISTILBERT_EMOTION_MAP.get(raw_label, "Neutral")

                    labels.append(mapped_label)
                    scores.append(round(score, 4))

                if progress_callback:
                    progress_callback(min(1.0, (i + len(batch)) / total))

            return labels, scores, model_name
        except Exception as err:
            logger.error("Error in transformer emotion inference, falling back: %s", err)

    # Fallback path
    labels = []
    scores = []
    total = len(texts)
    for idx, text in enumerate(texts):
        lbl, scr = _fallback_predict_emotion(text)
        labels.append(lbl)
        scores.append(scr)
        if progress_callback and (idx % batch_size == 0 or idx == total - 1):
            progress_callback((idx + 1) / total)

    return labels, scores, FALLBACK_ENGINE


def analyze_emotion(
    df: pd.DataFrame,
    batch_size: int = 32,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> pd.DataFrame:
    """Predict and append emotion, emotion_score, and emotion_model to eligible text messages."""
    if df.empty:
        out = df.copy()
        out["emotion"] = pd.Series(dtype="object")
        out["emotion_score"] = pd.Series(dtype="float")
        out["emotion_model"] = pd.Series(dtype="object")
        return out

    if "is_text" not in df.columns:
        df = enrich_chat_dataframe(df)

    out = df.copy()
    out["emotion"] = None
    out["emotion_score"] = None
    out["emotion_model"] = None

    eligible_mask = out["is_text"] & (out["clean_text"] != "")
    eligible_indices = out[eligible_mask].index.tolist()
    texts_to_analyze = out.loc[eligible_indices, "clean_text"].tolist()

    if not texts_to_analyze:
        return out

    languages = [detect_language(text) for text in texts_to_analyze]
    groups = [
        (PRIMARY_EMOTION_MODEL, [i for i, lang in enumerate(languages) if lang == ENGLISH]),
        (MULTILINGUAL_EMOTION_MODEL, [i for i, lang in enumerate(languages) if lang != ENGLISH]),
    ]
    done = 0
    for model_name, positions in groups:
        if not positions:
            continue

        def report(fraction, start=done, size=len(positions)):
            if progress_callback:
                progress_callback(min(1.0, (start + fraction * size) / len(texts_to_analyze)))

        texts = [texts_to_analyze[i] for i in positions]
        labels, scores, model_used = predict_emotion_batch(
            texts, model_name=model_name, batch_size=batch_size, progress_callback=report,
        )
        for position, label, score in zip(positions, labels, scores):
            if (model_used == FALLBACK_ENGINE and label == "Neutral"
                    and languages[position] not in FALLBACK_COVERED):
                continue
            row = eligible_indices[position]
            out.loc[row, "emotion"] = label
            out.loc[row, "emotion_score"] = score
            out.loc[row, "emotion_model"] = model_used
        done += len(positions)

    out["emotion_score"] = pd.to_numeric(out["emotion_score"])
    return out


def get_emotion_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate overall emotion frequency distribution and average model confidence."""
    if df.empty or "emotion" not in df.columns:
        return {
            "total_analyzed": 0,
            "counts": pd.DataFrame(columns=["emotion", "count", "percentage"]),
            "most_common_emotion": "N/A",
            "avg_confidence": 0.0,
            "model_used": "None",
        }

    analyzed = df[df["emotion"].notna()]
    total = len(analyzed)
    if total == 0:
        return {
            "total_analyzed": 0,
            "counts": pd.DataFrame(columns=["emotion", "count", "percentage"]),
            "most_common_emotion": "N/A",
            "avg_confidence": 0.0,
            "model_used": "None",
        }

    counts = analyzed["emotion"].value_counts()
    records = []
    for emo in USER_FACING_EMOTIONS:
        c = int(counts.get(emo, 0))
        pct = round((c / total) * 100, 2)
        records.append({"emotion": emo, "count": c, "percentage": pct})

    counts_df = pd.DataFrame(records).sort_values("count", ascending=False).reset_index(drop=True)
    most_common = counts_df.iloc[0]["emotion"] if not counts_df.empty else "N/A"

    avg_conf = (
        round(float(analyzed["emotion_score"].mean()) * 100, 2)
        if "emotion_score" in analyzed.columns
        else 0.0
    )

    model_used = ", ".join(sorted(analyzed["emotion_model"].astype(str).unique())) if "emotion_model" in analyzed.columns else "N/A"

    return {
        "total_analyzed": total,
        "counts": counts_df,
        "most_common_emotion": most_common,
        "avg_confidence": avg_conf,
        "model_used": model_used,
    }


def get_emotion_by_user(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulate emotion distributions per participant."""
    if df.empty or "emotion" not in df.columns:
        return pd.DataFrame(columns=["user", "emotion", "count"])

    analyzed = df[df["emotion"].notna() & (~df.get("is_system", False))]
    if analyzed.empty:
        return pd.DataFrame(columns=["user", "emotion", "count"])

    cross = (
        analyzed.groupby(["user", "emotion"])
        .size()
        .reset_index(name="count")
    )
    return cross


def get_emotion_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily emotion volume trends."""
    if df.empty or "emotion" not in df.columns or "date" not in df.columns:
        return pd.DataFrame(columns=["date", "emotion", "count"])

    analyzed = df[df["emotion"].notna()]
    if analyzed.empty:
        return pd.DataFrame(columns=["date", "emotion", "count"])

    timeline = (
        analyzed.groupby(["date", "emotion"])
        .size()
        .reset_index(name="count")
    )
    timeline["date"] = pd.to_datetime(timeline["date"])
    return timeline.sort_values("date").reset_index(drop=True)

