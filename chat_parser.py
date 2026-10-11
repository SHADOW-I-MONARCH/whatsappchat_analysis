"""WhatsApp chat parser (Steps 2-4: parsing, preprocessing, structuring).

Turns the text of an exported WhatsApp chat into a pandas DataFrame with the
schema expected by the analytics, sentiment and emotion-detection modules.

Supported export styles
-----------------------
* Android:  ``12/05/2026, 10:15 pm - Alice: text``  (12h or 24h, 2/4-digit year)
* iOS:      ``[12/05/2026, 22:15:00] Alice: text``  (bracketed, optional AM/PM)
* Multi-line messages (continuation lines have no timestamp prefix).

Typical use::

    from modules.chat_parser import parse_chat_file, preprocess_chat_dataframe
    df = preprocess_chat_dataframe(parse_chat_file(text))
"""
from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "detect_chat_format",
    "parse_chat_file",
    "preprocess_chat_dataframe",
    "OUTPUT_COLUMNS",
]

OUTPUT_COLUMNS = [
    "date", "time", "year", "month", "day", "day_name", "hour",
    "user", "message", "clean_text", "is_media", "has_link",
]

# --------------------------------------------------------------------------- #
# Regular expressions
# --------------------------------------------------------------------------- #
# Invisible characters WhatsApp sprinkles into exports (LRM, RLM, BOM, narrow nbsp ...)
_INVISIBLE = re.compile("[‎‏‪-‮﻿]")
_SPACE_VARIANTS = re.compile("[  ]")

_DATE = r"\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}"
_TIME = r"\d{1,2}[:.]\d{2}(?:[:.]\d{2})?(?:\s?[AaPp]\.?\s?[Mm]\.?)?"

# Android style:  "12/05/2026, 10:15 pm - Sender: msg"  (comma after date optional)
_ANDROID = re.compile(
    rf"^(?P<date>{_DATE}),?\s+(?P<time>{_TIME})\s+-\s+(?P<rest>.*)$"
)
# iOS style:      "[12/05/2026, 22:15:00] Sender: msg"
_IOS = re.compile(
    rf"^\[(?P<date>{_DATE}),?\s+(?P<time>{_TIME})\]\s+(?P<rest>.*)$"
)

_FORMAT_PATTERNS = {"android": _ANDROID, "ios": _IOS}

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

_MEDIA = re.compile(
    r"^\s*(?:<media omitted>|(?:image|video|audio|document|sticker|gif|"
    r"contact card|voice call|video call)\s+omitted|<attached:.*?>|"
    r".*\(file attached\))\s*$",
    re.IGNORECASE,
)

_DELETED = re.compile(
    r"^\s*(?:this message was deleted|you deleted this message)\.?\s*$",
    re.IGNORECASE,
)

_SYSTEM_PHRASES = re.compile(
    r"end-to-end encrypted|was added|were added|\badded you\b|\badded\s|\bleft$|"
    r"\bjoined\b|\bremoved\b|changed the group|changed this group|"
    r"changed the subject|changed the group description|changed their phone number|"
    r"changed the group icon|created group|created this group|security code changed|"
    r"you're now an admin|you are now an admin|now an admin|"
    r"missed (?:voice|video) call|disappearing messages|pinned a message|"
    r"message timer|cleared this chat",
    re.IGNORECASE,
)

_MULTISPACE = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _normalise_line(line: str) -> str:
    """Strip invisible marks, normalise exotic spaces and trailing newline."""
    line = _INVISIBLE.sub("", line)
    line = _SPACE_VARIANTS.sub(" ", line)
    return line.rstrip("\r\n")


def detect_chat_format(sample_lines: list[str]) -> str:
    """Detect the export style from a sample of lines.

    Args:
        sample_lines: Lines taken from the chat (the first few hundred is plenty).

    Returns:
        The regex pattern string of the best matching style (Android or
        iOS bracketed). The pattern exposes the named groups ``date``,
        ``time`` and ``rest``.

    Raises:
        ValueError: if no line matches any known WhatsApp timestamp format.
    """
    scores = {name: 0 for name in _FORMAT_PATTERNS}
    for raw in sample_lines:
        line = _normalise_line(raw)
        for name, pat in _FORMAT_PATTERNS.items():
            if pat.match(line):
                scores[name] += 1
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        raise ValueError(
            "Unrecognised chat format: no line matches a known WhatsApp "
            "timestamp pattern."
        )
    return _FORMAT_PATTERNS[best].pattern


def _split_sender(rest: str) -> Tuple[str, str]:
    """Split ``"Sender: body"``; return ``("System", rest)`` for notifications."""
    if ": " in rest:
        sender, body = rest.split(": ", 1)
        # A "sender" containing system wording (e.g. "You changed the subject
        # from x") is not a real author name -> treated below.
        if not _SYSTEM_PHRASES.search(sender):
            return sender.strip(), body
    elif rest.endswith(":"):
        return rest[:-1].strip(), ""
    return "System", rest


def _parse_timestamp(date_str: str, time_str: str,
                     dayfirst: bool) -> Optional[datetime]:
    """Parse a date + time string pair, returning ``None`` on failure."""
    # Normalise "10.15 p.m." / "10:15 pm" -> "10:15pm"; dots between digits -> colons.
    time_clean = re.sub(r"(?<=\d)\.(?=\d)", ":", time_str)
    time_clean = re.sub(r"\s?([AaPp])\.?\s?([Mm])\.?$", r"\1\2", time_clean).strip()
    sep = re.search(r"[/.\-]", date_str).group(0)
    parts = date_str.split(sep)
    if len(parts[0]) == 4:  # yyyy-mm-dd
        order = ["%Y", "%m", "%d"]
    else:
        order = ["%d", "%m", "%y" if len(parts[2]) == 2 else "%Y"] if dayfirst \
            else ["%m", "%d", "%y" if len(parts[2]) == 2 else "%Y"]
    date_fmt = sep.join(order)

    time_formats = []
    has_ampm = bool(re.search(r"[AaPp][Mm]$", time_clean))
    n_colons = time_clean.count(":")
    if has_ampm:
        time_formats = ["%I:%M:%S%p", "%I:%M%p"] if n_colons == 2 else ["%I:%M%p"]
    else:
        time_formats = ["%H:%M:%S"] if n_colons == 2 else ["%H:%M"]
    for tf in time_formats:
        try:
            return datetime.strptime(f"{date_str} {time_clean}", f"{date_fmt} {tf}")
        except ValueError:
            continue
    return None


def _infer_dayfirst(dates: list[str]) -> bool:
    """Guess day-first vs month-first from the dates in a chat.

    A first field > 12 means day-first; a second field > 12 means month-first.
    When ambiguous, day-first (the most common WhatsApp locale) is used.
    """
    for d in dates:
        parts = re.split(r"[/.\-]", d)
        if len(parts) != 3 or len(parts[0]) == 4:
            continue
        a, b = int(parts[0]), int(parts[1])
        if a > 12:
            return True
        if b > 12:
            return False
    return True


# --------------------------------------------------------------------------- #
# Step 2: parsing
# --------------------------------------------------------------------------- #
def parse_chat_file(file_content: str) -> pd.DataFrame:
    """Parse the raw text of a WhatsApp export into a raw DataFrame.

    Handles multi-line messages and skips lines whose timestamp cannot be
    interpreted (logged as warnings) instead of failing.

    Args:
        file_content: Full text of the exported ``.txt`` file.

    Returns:
        DataFrame with columns ``timestamp`` (datetime64), ``user`` and
        ``message``. Pass it to :func:`preprocess_chat_dataframe` for the
        full schema. An empty chat yields an empty frame with those columns.

    Raises:
        TypeError: if ``file_content`` is not a string.
        ValueError: if the content is non-empty but matches no known format.
    """
    if not isinstance(file_content, str):
        raise TypeError("file_content must be a str")

    lines = [_normalise_line(l) for l in file_content.splitlines()]
    empty = pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]"),
                          "user": pd.Series(dtype="object"),
                          "message": pd.Series(dtype="object")})
    if not any(l.strip() for l in lines):
        return empty

    pattern = re.compile(detect_chat_format(lines[:500]))
    # Pass 1: group physical lines into logical messages.
    records: list[list[str]] = []  # [date, time, rest]
    for line in lines:
        m = pattern.match(line)
        if m:
            records.append([m.group("date"), m.group("time"), m.group("rest")])
        elif records:
            records[-1][2] += "\n" + line
        # lines before the first timestamp are discarded

    dayfirst = _infer_dayfirst([r[0] for r in records])

    # Pass 2: split sender / body and parse timestamps.
    rows = []
    for date_s, time_s, rest in records:
        ts = _parse_timestamp(date_s, time_s, dayfirst)
        if ts is None:
            logger.warning("Skipping message with unparseable timestamp: %r %r",
                           date_s, time_s)
            continue
        user, body = _split_sender(rest)
        rows.append((ts, user, body.strip()))

    if not rows:
        return empty
    return pd.DataFrame(rows, columns=["timestamp", "user", "message"])


# --------------------------------------------------------------------------- #
# Step 3 + 4: preprocessing and structuring
# --------------------------------------------------------------------------- #
def _make_clean_text(message: str, is_media: bool, is_deleted: bool,
                     is_system: bool) -> str:
    """Return NLP-ready text: no URLs/placeholders, punctuation and case kept."""
    if is_media or is_deleted or is_system:
        return ""
    text = _URL.sub(" ", message)
    return _MULTISPACE.sub(" ", text).strip()


def preprocess_chat_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich a raw parsed DataFrame into the final analysis schema.

    Adds temporal attributes, media/link flags and ``clean_text``. Messages
    that are system notifications get ``user = "System"``; deleted messages
    are flagged via ``is_deleted``.

    Args:
        df: Output of :func:`parse_chat_file` (needs ``timestamp``, ``user``,
            ``message``).

    Returns:
        DataFrame with the columns in :data:`OUTPUT_COLUMNS` plus
        ``is_deleted``.

    Raises:
        ValueError: if required columns are missing.
    """
    missing = {"timestamp", "user", "message"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.loc[ts.notna()].copy()
    ts = ts.loc[out.index]

    out["message"] = out["message"].fillna("").astype(str).str.strip()
    out["user"] = out["user"].fillna("System").astype(str)

    # System detection: parser already tags some; also catch bodies without a sender.
    is_system = out["user"] == "System"

    out["date"] = ts.dt.date
    out["time"] = ts.dt.time
    out["year"] = ts.dt.year.astype(int)
    out["month"] = ts.dt.month_name()
    out["day"] = ts.dt.day.astype(int)
    out["day_name"] = ts.dt.day_name()
    out["hour"] = ts.dt.hour.astype(int)

    out["is_media"] = out["message"].apply(lambda m: bool(_MEDIA.match(m)))
    out["is_deleted"] = out["message"].apply(lambda m: bool(_DELETED.match(m)))
    out["has_link"] = out["message"].apply(lambda m: bool(_URL.search(m)))

    out["clean_text"] = [
        _make_clean_text(m, med, dele, sysm)
        for m, med, dele, sysm in zip(out["message"], out["is_media"],
                                      out["is_deleted"], is_system)
    ]

    out = out.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return out[OUTPUT_COLUMNS + ["is_deleted"]]
