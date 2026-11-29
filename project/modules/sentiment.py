"""
sentiment.py

Pretrained Hugging Face sentiment analysis module with fallback capability.
Categorizes text into Positive, Negative, or Neutral with confidence scores.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from .language import ENGLISH, FALLBACK_COVERED, detect_language, tokenize
from .preprocessing import enrich_chat_dataframe

logger = logging.getLogger(__name__)

PRIMARY_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Fine-tuned on Arabic, English, French, German, Hindi, Italian, Spanish and Portuguese.
MULTILINGUAL_MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
FALLBACK_ENGINE = "rule-based-vader-fallback"

_pipelines: Dict[str, Any] = {}

# Lexicon for robust local fallback when offline or before model download
_POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "wonderful", "fantastic", "awesome",
    "love", "loved", "lovely", "like", "liked", "best", "happy", "happiness",
    "glad", "joy", "excited", "congrats", "congratulations", "thanks", "thank",
    "appreciate", "helpful", "super", "brilliant", "perfect", "nice", "cool",
    "sweet", "beautiful", "blessed", "win", "winner", "enjoy", "enjoyed",
}

_NEGATIVE_WORDS = {
    "bad", "terrible", "horrible", "awful", "worst", "hate", "hated", "poor",
    "sad", "unhappy", "angry", "annoyed", "annoying", "disappointed", "upset",
    "sorry", "wrong", "fail", "failed", "failure", "stupid", "idiot", "useless",
    "waste", "broken", "pain", "hurt", "boring", "sick", "problem", "issue",
}

_INTENSIFIERS = {"very", "really", "extremely", "super", "so", "totally", "absolutely"}
_NEGATIONS = {"not", "no", "never", "hardly", "barely", "scarcely", "isn't", "aren't", "wasn't", "don't", "doesn't", "didn't", "can't"}

# Hindi (Devanagari) and Hinglish words for the offline fallback
_POSITIVE_WORDS |= set("""
accha acha achha acchi achi badhiya mast sahi zabardast shandar shaandar khush khushi pyar
pyaar dhanyavad dhanyawad shukriya badhai maza mazaa sundar
अच्छा अच्छी अच्छे बढ़िया शानदार खुश खुशी प्यार धन्यवाद शुक्रिया बधाई मज़ा मजा सुंदर बेहतरीन
""".split())
_NEGATIVE_WORDS |= set("""
bura buri kharab bekar bakwas ganda dukh dukhi gussa pareshan pareshani dikkat mushkil
ghatiya nafrat tension
बुरा बुरी खराब ख़राब बेकार बकवास गंदा दुख दुखी गुस्सा परेशान परेशानी दिक्कत मुश्किल घटिया नफरत
""".split())
_INTENSIFIERS |= {"bahut", "bohot", "bahot", "ekdum", "बहुत", "एकदम"}
# Hindi usually puts the negation next to, and often after, the word it negates
_HINDI_NEGATIONS = {"nahi", "nahin", "nhi", "mat", "नहीं", "नही", "मत", "ना"}
_NEGATIONS |= _HINDI_NEGATIONS

# Emojis valence
_POS_EMOJIS = {"😊", "😄", "😃", "😁", "🥰", "😍", "🤩", "❤️", "💕", "💖", "👍", "🙌", "🎉", "✨", "🔥"}
_NEG_EMOJIS = {"😞", "😔", "😢", "😭", "😠", "😡", "🤬", "💔", "👎", "🤮", "🤢", "🤦", "🙄", "💀"}


def get_hf_sentiment_pipeline(model_name: str = PRIMARY_MODEL_NAME):
    """Load and cache the Hugging Face sentiment classification pipeline."""
    if model_name in _pipelines:
        return _pipelines[model_name]

    try:
        from transformers import pipeline
        import torch

        device = 0 if torch.cuda.is_available() else -1
        pipe = pipeline(
            "sentiment-analysis",
            model=model_name,
            tokenizer=model_name,
            device=device,
            truncation=True,
            max_length=128,
        )
        _pipelines[model_name] = pipe
        return pipe
    except Exception as e:
        logger.warning("Could not load Hugging Face pipeline (%s): %s", model_name, e)
        return None


def _fallback_predict_sentiment(text: str) -> Tuple[str, float]:
    """Rule-based sentiment prediction with confidence score.

    Used when offline or when Transformers is unavailable.
    """
    if not text or not text.strip():
        return "Neutral", 0.5

    tokens = tokenize(text)
    score = 0.0

    negated = False
    for i, token in enumerate(tokens):
        if token in _NEGATIONS:
            # "accha nahi": the earlier word was already flipped below
            if token in _HINDI_NEGATIONS and i > 0 and tokens[i - 1] in (_POSITIVE_WORDS | _NEGATIVE_WORDS):
                continue
            negated = True
            continue

        weight = 1.5 if (i > 0 and tokens[i - 1] in _INTENSIFIERS) else 1.0

        following = tokens[i + 1] if i + 1 < len(tokens) else ""
        if following in _HINDI_NEGATIONS:
            negated = True

        if token in _POSITIVE_WORDS:
            score += -weight if negated else weight
        elif token in _NEGATIVE_WORDS:
            score += weight if negated else -weight

        negated = False

    # Emoji influence
    for char in text:
        if char in _POS_EMOJIS:
            score += 1.5
        elif char in _NEG_EMOJIS:
            score -= 1.5

    # Exclamation amplifier
    if "!" in text:
        score *= 1.15

    confidence = round(min(0.99, max(0.51, 0.5 + abs(score) * 0.15)), 4)
    if score > 0.3:
        return "Positive", confidence
    elif score < -0.3:
        return "Negative", confidence
    else:
        return "Neutral", 0.65


def predict_sentiment_batch(
    texts: List[str],
    model_name: str = PRIMARY_MODEL_NAME,
    batch_size: int = 32,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Tuple[List[str], List[float], str]:
    """Run batched sentiment inference on a list of texts.

    Returns:
        Tuple of (labels_list, confidence_scores_list, model_identifier)
    """
    if not texts:
        return [], [], "none"

    pipe = get_hf_sentiment_pipeline(model_name)

    if pipe is not None:
        try:
            labels = []
            scores = []
            total = len(texts)

            for i in range(0, total, batch_size):
                batch = texts[i : i + batch_size]
                # Truncate long messages before passing to pipeline
                batch_cleaned = [t[:500] if len(t) > 500 else t for t in batch]
                results = pipe(batch_cleaned)

                for res in results:
                    raw_label = str(res["label"]).lower()
                    score = float(res["score"])

                    # Map model labels to standard Positive / Negative / Neutral
                    if "pos" in raw_label or raw_label == "label_2":
                        label = "Positive"
                    elif "neg" in raw_label or raw_label == "label_0":
                        label = "Negative"
                    else:
                        label = "Neutral"

                    labels.append(label)
                    scores.append(round(score, 4))

                if progress_callback:
                    progress_callback(min(1.0, (i + len(batch)) / total))

            return labels, scores, model_name
        except Exception as err:
            logger.error("Error during transformer inference, falling back to rule-based: %s", err)

    # Fallback path
    labels = []
    scores = []
    total = len(texts)
    for idx, text in enumerate(texts):
        lbl, scr = _fallback_predict_sentiment(text)
        labels.append(lbl)
        scores.append(scr)
        if progress_callback and (idx % batch_size == 0 or idx == total - 1):
            progress_callback((idx + 1) / total)

    return labels, scores, FALLBACK_ENGINE


def analyze_sentiment(
    df: pd.DataFrame,
    batch_size: int = 32,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> pd.DataFrame:
    """Add sentiment, sentiment_score, and sentiment_model to eligible text messages.

    Non-text messages (media, deleted, system notifications) retain None.

    Args:
        df: Enriched chat DataFrame.
        batch_size: Batch size for model inference.
        progress_callback: Optional progress reporter (0.0 to 1.0).

    Returns:
        DataFrame copy with sentiment prediction columns.
    """
    if df.empty:
        out = df.copy()
        out["sentiment"] = pd.Series(dtype="object")
        out["sentiment_score"] = pd.Series(dtype="float")
        out["sentiment_model"] = pd.Series(dtype="object")
        return out

    if "is_text" not in df.columns:
        df = enrich_chat_dataframe(df)

    out = df.copy()
    out["sentiment"] = None
    out["sentiment_score"] = None
    out["sentiment_model"] = None

    eligible_mask = out["is_text"] & (out["clean_text"] != "")
    eligible_indices = out[eligible_mask].index.tolist()
    texts_to_analyze = out.loc[eligible_indices, "clean_text"].tolist()

    if not texts_to_analyze:
        return out

    languages = [detect_language(text) for text in texts_to_analyze]
    # English goes to the English model, everything else to the multilingual one
    groups = [
        (PRIMARY_MODEL_NAME, [i for i, lang in enumerate(languages) if lang == ENGLISH]),
        (MULTILINGUAL_MODEL_NAME, [i for i, lang in enumerate(languages) if lang != ENGLISH]),
    ]
    done = 0
    for model_name, positions in groups:
        if not positions:
            continue

        def report(fraction, start=done, size=len(positions)):
            if progress_callback:
                progress_callback(min(1.0, (start + fraction * size) / len(texts_to_analyze)))

        texts = [texts_to_analyze[i] for i in positions]
        labels, scores, model_used = predict_sentiment_batch(
            texts, model_name=model_name, batch_size=batch_size, progress_callback=report,
        )
        for position, text, label, score in zip(positions, texts, labels, scores):
            # The word lists cannot judge other languages: leave blank, not "Neutral"
            if (model_used == FALLBACK_ENGINE and label == "Neutral"
                    and languages[position] not in FALLBACK_COVERED):
                continue
            row = eligible_indices[position]
            out.loc[row, "sentiment"] = label
            out.loc[row, "sentiment_score"] = score
            out.loc[row, "sentiment_model"] = model_used
        done += len(positions)

    out["sentiment_score"] = pd.to_numeric(out["sentiment_score"])
    return out


def get_sentiment_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate overall sentiment distributions and average confidence."""
    if df.empty or "sentiment" not in df.columns:
        return {
            "total_analyzed": 0,
            "counts": pd.DataFrame(columns=["sentiment", "count", "percentage"]),
            "percentages": {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0},
            "avg_confidence": 0.0,
            "model_used": "None",
        }

    analyzed = df[df["sentiment"].notna()]
    total = len(analyzed)
    if total == 0:
        return {
            "total_analyzed": 0,
            "counts": pd.DataFrame(columns=["sentiment", "count", "percentage"]),
            "percentages": {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0},
            "avg_confidence": 0.0,
            "model_used": "None",
        }

    counts = analyzed["sentiment"].value_counts()
    records = []
    pct_dict = {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0}

    for label in ["Positive", "Neutral", "Negative"]:
        c = int(counts.get(label, 0))
        pct = round((c / total) * 100, 2)
        pct_dict[label] = pct
        records.append({"sentiment": label, "count": c, "percentage": pct})

    avg_conf = (
        round(float(analyzed["sentiment_score"].mean()) * 100, 2)
        if "sentiment_score" in analyzed.columns
        else 0.0
    )

    model_used = ", ".join(sorted(analyzed["sentiment_model"].astype(str).unique())) if "sentiment_model" in analyzed.columns else "N/A"

    return {
        "total_analyzed": total,
        "counts": pd.DataFrame(records),
        "percentages": pct_dict,
        "avg_confidence": avg_conf,
        "model_used": model_used,
    }


def get_sentiment_by_user(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulate sentiment counts per participant."""
    if df.empty or "sentiment" not in df.columns:
        return pd.DataFrame(columns=["user", "sentiment", "count"])

    analyzed = df[df["sentiment"].notna() & (~df.get("is_system", False))]
    if analyzed.empty:
        return pd.DataFrame(columns=["user", "sentiment", "count"])

    cross = (
        analyzed.groupby(["user", "sentiment"])
        .size()
        .reset_index(name="count")
    )
    return cross


def get_sentiment_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate sentiment count progression over daily dates."""
    if df.empty or "sentiment" not in df.columns or "date" not in df.columns:
        return pd.DataFrame(columns=["date", "sentiment", "count"])

    analyzed = df[df["sentiment"].notna()]
    if analyzed.empty:
        return pd.DataFrame(columns=["date", "sentiment", "count"])

    timeline = (
        analyzed.groupby(["date", "sentiment"])
        .size()
        .reset_index(name="count")
    )
    timeline["date"] = pd.to_datetime(timeline["date"])
    return timeline.sort_values("date").reset_index(drop=True)

