import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.chat_parser import (  # noqa: E402
    OUTPUT_COLUMNS,
    detect_chat_format,
    parse_chat_file,
    preprocess_chat_dataframe,
)

ANDROID_12H = """\
12/05/2026, 10:15 pm - Messages and calls are end-to-end encrypted. No one outside of this chat can read them.
12/05/2026, 10:15 pm - Alice: I am very happy today!
12/05/2026, 10:16 pm - Bob: Great!
Line two of Bob's message
Line three
13/05/2026, 9:05 am - Alice: <Media omitted>
13/05/2026, 9:06 am - Bob: check https://example.com and www.test.org
13/05/2026, 9:07 am - Alice: This message was deleted
13/05/2026, 9:08 am - Alice added Carol
"""

ANDROID_24H = """\
12/05/26, 22:15 - Alice: I am very happy today!
12/05/26, 22:16 - Bob: Hello
"""

IOS = """\
[12/05/2026, 22:15:00] Alice: I am very happy today!
[12/05/2026, 22:16:30] Bob: image omitted
‎[12/05/2026, 22:17:10] Bob: multi
line
"""


def full(text):
    return preprocess_chat_dataframe(parse_chat_file(text))


def test_android_12h_basic():
    df = full(ANDROID_12H)
    assert list(df.columns[:12]) == OUTPUT_COLUMNS
    alice = df[df.user == "Alice"].iloc[0]
    assert alice.hour == 22 and alice.year == 2026 and alice.day == 12
    assert alice.month == "May" and alice.day_name == "Tuesday"
    assert alice.message == "I am very happy today!"


def test_system_messages_tagged():
    df = full(ANDROID_12H)
    system = df[df.user == "System"]
    assert len(system) == 2  # encryption notice + "Alice added Carol"
    assert (system.clean_text == "").all()


def test_multiline_message():
    df = full(ANDROID_12H)
    bob = df[(df.user == "Bob") & (df.message.str.startswith("Great"))].iloc[0]
    assert bob.message == "Great!\nLine two of Bob's message\nLine three"


def test_media_link_deleted_flags():
    df = full(ANDROID_12H)
    assert df.is_media.sum() == 1
    assert df.has_link.sum() == 1
    assert df.is_deleted.sum() == 1
    link_row = df[df.has_link].iloc[0]
    assert "http" not in link_row.clean_text
    assert link_row.clean_text == "check and"
    assert df[df.is_media].iloc[0].clean_text == ""


def test_am_pm_conversion():
    df = full(ANDROID_12H)
    assert df[df.message == "<Media omitted>"].iloc[0].hour == 9


def test_android_24h_two_digit_year():
    df = full(ANDROID_24H)
    assert len(df) == 2 and (df.year == 2026).all() and df.hour.tolist() == [22, 22]


def test_ios_bracketed_with_invisible_chars_and_multiline():
    df = full(IOS)
    assert len(df) == 3
    assert df.is_media.tolist() == [False, True, False]
    assert df.iloc[2].message == "multi\nline"


def test_detect_format_distinguishes_styles():
    assert detect_chat_format(ANDROID_24H.splitlines()) != detect_chat_format(IOS.splitlines())


def test_detect_format_raises_on_garbage():
    with pytest.raises(ValueError):
        detect_chat_format(["hello world", "not a chat"])


def test_month_first_dates_inferred():
    text = "05/25/2026, 10:15 PM - Alice: hi\n05/26/2026, 10:16 PM - Bob: yo\n"
    df = full(text)
    assert df.month.tolist() == ["May", "May"] and df.day.tolist() == [25, 26]


def test_bad_timestamp_skipped_not_fatal():
    text = "99/99/2026, 10:15 pm - Alice: bad\n12/05/2026, 10:16 pm - Bob: good\n"
    df = full(text)
    assert df.user.tolist() == ["Bob"]


def test_empty_and_invalid_input():
    assert parse_chat_file("").empty
    assert preprocess_chat_dataframe(parse_chat_file("  \n")).empty
    with pytest.raises(TypeError):
        parse_chat_file(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        parse_chat_file("just some random text")


def test_preprocess_requires_columns():
    with pytest.raises(ValueError):
        preprocess_chat_dataframe(pd.DataFrame({"user": ["a"]}))


def test_dashboard_aggregations():
    df = full(ANDROID_12H)
    assert df["user"].value_counts()["Alice"] == 3
    assert df.groupby(["day_name", "hour"]).size().sum() == len(df)


def test_emotive_punctuation_and_case_preserved():
    df = full("12/05/2026, 10:15 pm - Alice: I LOVE this!!! 😍\n")
    assert df.clean_text.iloc[0] == "I LOVE this!!! 😍"


# ---- Step 1: loading the file ----
from modules.chat_parser import load_chat_text, process_chat  # noqa: E402


def test_load_from_path_with_bom(tmp_path):
    f = tmp_path / "chat.txt"
    f.write_bytes("﻿12/05/2026, 10:15 pm - Alice: hi\n".encode("utf-8"))
    df = process_chat(str(f))
    assert df.user.tolist() == ["Alice"]


def test_load_from_bytes_and_latin1_fallback():
    assert "caf" in load_chat_text("café".encode("latin-1"))
    assert load_chat_text(b"hello") == "hello"


def test_load_missing_file_and_bad_type():
    with pytest.raises(FileNotFoundError):
        load_chat_text("does_not_exist.txt")
    with pytest.raises(TypeError):
        load_chat_text(123)  # type: ignore[arg-type]
