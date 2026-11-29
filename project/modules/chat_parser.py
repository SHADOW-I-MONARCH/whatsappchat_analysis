"""
chat_parser.py

Steps 1-4 of the project (WhatsApp Chat Analysis with Sentiment Analysis and
Emotion Detection):

    Step 1  load the exported .txt file          -> load_chat_text()
    Step 2  parse it with regex                  -> parse_chat_file()
    Step 3  preprocess (media, links, system..)  -> preprocess_chat_dataframe()
    Step 4  structure everything in a DataFrame  -> same function, final columns

Quick usage:

    from modules.chat_parser import load_chat_text, parse_chat_file, preprocess_chat_dataframe
    text = load_chat_text("data/raw/my_chat.txt")
    df = preprocess_chat_dataframe(parse_chat_file(text))
"""
from __future__ import annotations

import io
import logging
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)

# the 12 columns the sentiment / emotion modules expect, in this order
OUTPUT_COLUMNS = [
    "date", "time", "year", "month", "day", "day_name", "hour",
    "user", "message", "clean_text", "is_media", "has_link",
]


# ---------------------------------------------------------------------------
# Regex patterns. I compile them once up here instead of inside the functions,
# otherwise python recompiles them for every single line of the chat.
# ---------------------------------------------------------------------------

# WhatsApp sneaks invisible characters into the export (left-to-right mark, BOM etc).
# They look like nothing on screen but they break the ^ anchor, so we strip them.
_INVISIBLE = re.compile("[‎‏‪-‮﻿]")
# newer iPhones put a "narrow no-break space" before AM/PM, turn it into a normal space
_ODD_SPACES = re.compile("[  ]")

# building blocks: a date like 12/05/2026 (or 12.05.26, 2026-05-12) and a time like 10:15 pm
_DATE = r"\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}"
_TIME = r"\d{1,2}[:.]\d{2}(?:[:.]\d{2})?(?:\s?[AaPp]\.?\s?[Mm]\.?)?"

# Android:  12/05/2026, 10:15 pm - Alice: hello
_ANDROID = re.compile(rf"^(?P<date>{_DATE}),?\s+(?P<time>{_TIME})\s+-\s+(?P<rest>.*)$")
# iPhone:   [12/05/2026, 22:15:00] Alice: hello
_IOS = re.compile(rf"^\[(?P<date>{_DATE}),?\s+(?P<time>{_TIME})\]\s+(?P<rest>.*)$")

_FORMATS = {"android": _ANDROID, "ios": _IOS}

# Native digits (Devanagari, Bengali, Arabic and Persian) -> 0-9, one character each
_DIGITS = str.maketrans(
    "".join(chr(start + i) for start in (0x0966, 0x09E6, 0x0660, 0x06F0) for i in range(10)),
    "0123456789" * 4,
)


def _match_header(pattern: re.Pattern, line: str):
    """Match a message header, also when its date and time use native digits.

    Returns (date, time, rest) or None. `rest` keeps the original characters.
    """
    m = pattern.match(line.translate(_DIGITS))
    if not m:
        return None
    return m.group("date"), m.group("time"), line[m.start("rest"):m.end("rest")]

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

# whole message must be a placeholder, that's why the pattern is anchored with ^ and $
_MEDIA = re.compile(
    r"^\s*(?:<media omitted>|"
    r"(?:image|video|audio|document|sticker|gif|contact card|voice call|video call)\s+omitted|"
    r"<attached:.*?>|.*\(file attached\)|"
    # common non-English placeholders (wording varies between app versions)
    r"<multimedia omitido>|<arquivo de m[ií]dia oculto>|<m[ií]dia (?:oculta|omitida)>|"
    r"<m[ée]dias omis>|<medien ausgeschlossen>|<मीडिया के बिना>)\s*$",
    re.IGNORECASE,
)

_DELETED = re.compile(
    r"^\s*(?:this message was deleted|you deleted this message|"
    r"se elimin[óo] este mensaje|este mensaje fue eliminado|"
    r"(?:esta )?mensagem (?:foi )?apagada|ce message a [ée]t[ée] supprim[ée]|"
    r"diese nachricht wurde gel[öo]scht|यह (?:मैसेज|संदेश) (?:डिलीट कर|हटा) दिया गया(?: था| है)?)[.।]?\s*$",
    re.IGNORECASE,
)

# words that only show up in system notifications, never in a normal sender name.
# (english only! other languages would need their own list)
_SYSTEM_PHRASES = re.compile(
    r"end-to-end encrypted|was added|were added|\badded you\b|\badded\s|\bleft$|"
    r"\bjoined\b|\bremoved\b|changed the group|changed this group|"
    r"changed the subject|changed their phone number|"
    r"created group|created this group|security code changed|"
    r"now an admin|missed (?:voice|video) call|disappearing messages|"
    r"pinned a message|message timer|cleared this chat",
    re.IGNORECASE,
)

_MULTISPACE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Step 1: getting the file in
# ---------------------------------------------------------------------------
def load_chat_text(source: Union[str, Path, bytes]) -> str:
    """Read an exported chat and return it as one string.

    `source` can be a file path or raw bytes (what streamlit's uploader gives you).
    Supports .txt files, directories containing chat exports, and .zip archives
    (exported by iOS WhatsApp).
    If a file path lacks an extension (e.g. user omitted .txt), it automatically
    checks for .txt and .zip variants.
    Exports are usually utf-8, sometimes with a BOM at the start, so we try
    utf-8-sig first and only then fall back to latin-1 (which never fails).
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            if path.with_suffix(".txt").is_file():
                path = path.with_suffix(".txt")
            elif path.with_suffix(".zip").is_file():
                path = path.with_suffix(".zip")

        if not path.exists():
            raise FileNotFoundError(f"Chat file not found: {path}")

        if path.is_dir():
            txt_files = list(path.glob("*.txt"))
            if not txt_files:
                raise FileNotFoundError(f"No .txt chat file found inside directory: {path}")
            chat_txt = next((f for f in txt_files if f.name == "_chat.txt"), txt_files[0])
            raw = chat_txt.read_bytes()
        elif zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                txt_names = [n for n in z.namelist() if n.lower().endswith(".txt")]
                if not txt_names:
                    raise FileNotFoundError(f"No .txt file found inside zip archive: {path}")
                chat_name = next((n for n in txt_names if n.endswith("_chat.txt")), txt_names[0])
                raw = z.read(chat_name)
        elif path.is_file():
            raw = path.read_bytes()
        else:
            raise FileNotFoundError(f"Chat file not found: {path}")

    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        if raw.startswith(b"PK"):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                txt_names = [n for n in z.namelist() if n.lower().endswith(".txt")]
                if not txt_names:
                    raise FileNotFoundError("No .txt file found inside uploaded zip archive.")
                chat_name = next((n for n in txt_names if n.endswith("_chat.txt")), txt_names[0])
                raw = z.read(chat_name)
    else:
        raise TypeError("source must be a path or bytes")

    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):  # UTF-16, e.g. re-saved in an editor
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        logger.warning("File is not valid utf-8, falling back to latin-1")
        return raw.decode("latin-1")


# ---------------------------------------------------------------------------
# Step 2: parsing
# ---------------------------------------------------------------------------
def _clean_line(line: str) -> str:
    line = _INVISIBLE.sub("", line)
    line = _ODD_SPACES.sub(" ", line)
    return line.rstrip("\r\n")


def detect_chat_format(sample_lines: list[str]) -> str:
    """Figure out which export style the chat uses.

    Tries every known pattern on the sample lines and picks the one that
    matches the most lines. Returns that regex as a string.
    Raises ValueError when nothing matches (probably not a WhatsApp export).
    """
    scores = {name: 0 for name in _FORMATS}
    for raw in sample_lines:
        line = _clean_line(raw)
        for name, pattern in _FORMATS.items():
            if _match_header(pattern, line):
                scores[name] += 1

    best = max(scores, key=scores.get)
    if scores[best] == 0:
        raise ValueError(
            "Couldn't recognise this file as a WhatsApp export "
            "(no line starts with a date and time)."
        )
    return _FORMATS[best].pattern


def _split_sender(rest: str) -> Tuple[str, str]:
    """'Alice: hi there' -> ('Alice', 'hi there'). No sender -> ('System', rest)."""
    if ": " in rest:
        # split only on the FIRST ': ' because the message itself can contain colons
        sender, body = rest.split(": ", 1)
        # e.g. 'You changed the subject from "Trip: 2026" to "Goa"' also has a ': '
        # but the part before it is not a person, so skip those
        if not _SYSTEM_PHRASES.search(sender):
            return sender.strip(), body
    elif rest.endswith(":"):
        return rest[:-1].strip(), ""   # sender sent an empty message
    return "System", rest


def _guess_dayfirst(dates: list[str]) -> bool:
    """Is the file dd/mm or mm/dd?

    One date can't tell you (05/12 is either May 12 or 5 December) but a whole
    chat usually has something like 25/05 which can only be day-first.
    If every date is ambiguous we just assume day-first, it's the most common.
    """
    for d in dates:
        parts = re.split(r"[/.\-]", d)
        if len(parts) != 3 or len(parts[0]) == 4:   # yyyy-mm-dd is never ambiguous
            continue
        first, second = int(parts[0]), int(parts[1])
        if first > 12:
            return True
        if second > 12:
            return False
    return True


def _to_datetime(date_str: str, time_str: str, dayfirst: bool) -> Optional[datetime]:
    """Convert the two raw strings into a datetime, or None if they make no sense."""
    # '10.15 p.m.' / '10:15 PM' -> '10:15pm'
    time_str = re.sub(r"(?<=\d)\.(?=\d)", ":", time_str)
    time_str = re.sub(r"\s?([AaPp])\.?\s?([Mm])\.?$", r"\1\2", time_str).strip()

    sep = re.search(r"[/.\-]", date_str).group(0)
    parts = date_str.split(sep)
    if len(parts[0]) == 4:
        order = ["%Y", "%m", "%d"]
    else:
        year_code = "%y" if len(parts[2]) == 2 else "%Y"
        order = ["%d", "%m", year_code] if dayfirst else ["%m", "%d", year_code]
    date_fmt = sep.join(order)

    has_ampm = bool(re.search(r"[AaPp][Mm]$", time_str))
    has_seconds = time_str.count(":") == 2
    if has_ampm:
        time_fmt = "%I:%M:%S%p" if has_seconds else "%I:%M%p"
    else:
        time_fmt = "%H:%M:%S" if has_seconds else "%H:%M"

    try:
        return datetime.strptime(f"{date_str} {time_str}", f"{date_fmt} {time_fmt}")
    except ValueError:
        return None


def parse_chat_file(file_content: str) -> pd.DataFrame:
    """Turn the raw text of a chat into a DataFrame with timestamp, user, message.

    Messages that span several lines are joined back together. A line with a
    timestamp we can't read (like 99/99/2026) is skipped with a warning,
    the rest of the chat still gets parsed.

    Raises TypeError for non-string input and ValueError if the text doesn't
    look like a WhatsApp export at all. Empty text gives an empty DataFrame.
    """
    if not isinstance(file_content, str):
        raise TypeError("file_content must be a string")

    empty = pd.DataFrame({
        "timestamp": pd.Series(dtype="datetime64[ns]"),
        "user": pd.Series(dtype="object"),
        "message": pd.Series(dtype="object"),
    })

    lines = [_clean_line(l) for l in file_content.splitlines()]
    if not any(l.strip() for l in lines):
        return empty

    # only the first 500 lines are enough to work out the format
    pattern = re.compile(detect_chat_format(lines[:500]))

    # pass 1: group the lines into messages
    records = []   # each item: [date, time, rest]
    for line in lines:
        header = _match_header(pattern, line)
        if header:
            records.append(list(header))
        elif records:
            # no timestamp -> it's the next line of the previous message
            records[-1][2] += "\n" + line
        # anything before the very first timestamp is thrown away

    # pass 2 needs every date to decide dd/mm vs mm/dd, so it has to come after pass 1
    dayfirst = _guess_dayfirst([r[0] for r in records])

    rows = []
    for date_str, time_str, rest in records:
        ts = _to_datetime(date_str, time_str, dayfirst)
        if ts is None:
            logger.warning("Skipping message, bad timestamp: %s %s", date_str, time_str)
            continue
        user, body = _split_sender(rest)
        rows.append((ts, user, body.strip()))

    if not rows:
        return empty
    return pd.DataFrame(rows, columns=["timestamp", "user", "message"])


# ---------------------------------------------------------------------------
# Steps 3 and 4: preprocessing + final structure
# ---------------------------------------------------------------------------
def _make_clean_text(message: str, skip: bool) -> str:
    """Text for the sentiment / emotion models.

    Removes links and extra whitespace but keeps capital letters, punctuation
    and emojis on purpose, the transformer models use those to judge emotion.
    Media, deleted and system rows have nothing to analyse so they become "".
    """
    if skip:
        return ""
    return _MULTISPACE.sub(" ", _URL.sub(" ", message)).strip()


def preprocess_chat_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add the date parts, the media/link/deleted flags and clean_text.

    Expects the output of parse_chat_file(). Returns the 12 columns in
    OUTPUT_COLUMNS plus an extra is_deleted column.
    """
    missing = {"timestamp", "user", "message"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out[ts.notna()].copy()
    ts = ts[ts.notna()]

    out["message"] = out["message"].fillna("").astype(str).str.strip()
    out["user"] = out["user"].fillna("System").astype(str)

    # date parts, pandas does the calendar maths for us
    out["date"] = ts.dt.date
    out["time"] = ts.dt.time
    out["year"] = ts.dt.year.astype(int)
    out["month"] = ts.dt.month_name()
    out["day"] = ts.dt.day.astype(int)
    out["day_name"] = ts.dt.day_name()
    out["hour"] = ts.dt.hour.astype(int)

    # explicit dtype=bool, otherwise an empty chat gives string columns and the
    # '|' below blows up (found this one with the empty-input test)
    def flag(pattern_func):
        return pd.Series([bool(pattern_func(m)) for m in out["message"]],
                         index=out.index, dtype=bool)

    out["is_media"] = flag(_MEDIA.match)
    out["is_deleted"] = flag(_DELETED.match)
    out["has_link"] = flag(_URL.search)

    is_system = out["user"] == "System"
    skip = out["is_media"] | out["is_deleted"] | is_system
    out["clean_text"] = [_make_clean_text(m, s) for m, s in zip(out["message"], skip)]

    # keep the chat in time order, 'stable' so same-minute messages stay in file order
    out = out.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return out[OUTPUT_COLUMNS + ["is_deleted"]]


def process_chat(source: Union[str, Path, bytes]) -> pd.DataFrame:
    """Shortcut for the whole pipeline: file/bytes in, finished DataFrame out."""
    return preprocess_chat_dataframe(parse_chat_file(load_chat_text(source)))
