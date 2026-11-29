"""
language.py - Lightweight language labels and Unicode-aware tokenising.

Detection uses the writing system plus short word lists. It runs offline and is a
rough estimate: short, mixed or romanised messages are often impossible to place.
A script is not always one language (Devanagari is also used for Marathi and Nepali).
"""
from __future__ import annotations

import re
import unicodedata
from typing import List

ENGLISH = "English"
HINGLISH = "Hinglish"
DEVANAGARI = "Hindi / Devanagari"
MIXED = "Mixed scripts"
LATIN_UNSURE = "Latin script, unsure"
LATIN_OTHER = "Other Latin script"
NO_WORDS = "No words"

_SCRIPTS = [
    (DEVANAGARI, 0x0900, 0x097F), ("Bengali script", 0x0980, 0x09FF),
    ("Gurmukhi script", 0x0A00, 0x0A7F), ("Gujarati script", 0x0A80, 0x0AFF),
    ("Odia script", 0x0B00, 0x0B7F), ("Tamil script", 0x0B80, 0x0BFF),
    ("Telugu script", 0x0C00, 0x0C7F), ("Kannada script", 0x0C80, 0x0CFF),
    ("Malayalam script", 0x0D00, 0x0D7F), ("Arabic script", 0x0600, 0x06FF),
    ("Cyrillic script", 0x0400, 0x04FF), ("Thai script", 0x0E00, 0x0E7F),
    ("Chinese or Japanese", 0x3040, 0x30FF), ("Chinese or Japanese", 0x4E00, 0x9FFF),
    ("Korean script", 0xAC00, 0xD7AF),
]

# Words that are distinctive of Hindi written in English letters.
_HINGLISH_WORDS = set("""
hai hain nahi nahin nhi kya kyu kyun kyunki kaise kaisa kaha kahan kab mujhe mujhko tum
tumhe aap apna apne mera meri mere tera teri hum humko yaar bhai accha acha achha theek thik
bahut bohot bahot kuch koi abhi phir fir lekin magar aur matlab samajh karna karo karenge
raha rahi rahe hoga hogi gaya gayi chal chalo dekh dekho bata batao mat bilkul sahi galat
mast bekar bakwas pata wala wali liye saath sab kal aaj
""".split())

_ENGLISH_WORDS = set("""
the is are was were and you your this that with for have has had will would can could not
but what when where how why who its our they them there here from been being just about
all any some get got going need want know think see good great morning thanks thank please
everyone today tomorrow yes we it of to in on at be do did does my me so if or an as am
meet work done sorry love like very much more now then than also
""".split())

_TOKEN = re.compile(
    r"[ऀ-ॣॱ-෿‌‍]+"        # Indic letters and vowel signs
    r"|[ؠ-ٟٮ-ۓ]+"                     # Arabic letters and marks
    r"|[^\W\d_؀-ۿऀ-෿]+(?:'[^\W\d_]+)*"  # other letters
)
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    """Lower-case words in any script, keeping vowel signs attached."""
    if not isinstance(text, str):
        return []
    tokens = _TOKEN.findall(unicodedata.normalize("NFC", text).lower())
    return [t for t in (token.strip("‌‍") for token in tokens) if t]


def _script_of(token: str) -> str:
    code = ord(token[0])
    for name, start, end in _SCRIPTS:
        if start <= code <= end:
            return name
    return "Latin" if unicodedata.name(token[0], "").startswith("LATIN") else "Other script"


def detect_language(text: str) -> str:
    """Best-effort label for one message."""
    tokens = tokenize(_URL.sub(" ", text or ""))
    if not tokens:
        return NO_WORDS
    counts: dict = {}
    for token in tokens:
        script = _script_of(token)
        counts[script] = counts.get(script, 0) + 1
    main = max(counts, key=counts.get)
    if counts[main] / len(tokens) < 0.7:
        return MIXED
    if main != "Latin":
        return main

    hindi = sum(t in _HINGLISH_WORDS for t in tokens)
    english = sum(t in _ENGLISH_WORDS for t in tokens)
    if hindi >= 2 or (hindi == 1 and english == 0 and len(tokens) <= 4):
        return HINGLISH
    if any(ord(ch) > 127 and ch.isalpha() for t in tokens for ch in t):
        return LATIN_OTHER
    clear_english = hindi == 0 and any(t in {"the", "are", "is", "was", "and"} for t in tokens)
    if english >= 2 or clear_english or (english == 1 and len(tokens) <= 4):
        return ENGLISH
    return LATIN_UNSURE


# Languages the small built-in word lists have some coverage of.
FALLBACK_COVERED = {ENGLISH, HINGLISH, DEVANAGARI, MIXED, LATIN_UNSURE, NO_WORDS}
