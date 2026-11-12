"""
test_reporting.py - Tests for CSV export and PDF reporting utilities.
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.reporting import (
    export_dataframe_to_csv_bytes,
    export_metrics_to_csv_bytes,
    generate_pdf_report,
)
from modules.statistics import compute_chat_statistics
from modules.activity import get_user_activity


def test_export_dataframe_to_csv_bytes():
    df = pd.DataFrame({"user": ["Alice", "Bob"], "message_count": [10, 20]})
    csv_bytes = export_dataframe_to_csv_bytes(df)
    assert isinstance(csv_bytes, bytes)
    assert b"Alice,10" in csv_bytes
    assert b"Bob,20" in csv_bytes


def test_export_metrics_to_csv_bytes():
    metrics = {"total_messages": 100, "total_participants": 5}
    csv_bytes = export_metrics_to_csv_bytes(metrics)
    assert isinstance(csv_bytes, bytes)
    assert b"Total Messages,100" in csv_bytes


def test_generate_pdf_report():
    stats = {
        "total_messages": 50,
        "total_human_messages": 48,
        "total_participants": 3,
        "total_words": 320,
        "total_media": 2,
        "total_links": 1,
        "first_timestamp": "2026-05-12 10:15:00",
        "last_timestamp": "2026-05-13 14:20:00",
        "total_days": 2,
        "avg_messages_per_day": 24.0,
        "avg_words_per_message": 6.67,
        "most_active_user": "Alice",
        "most_active_weekday": "Tuesday",
        "most_active_hour": 10,
    }
    user_df = pd.DataFrame({
        "user": ["Alice", "Bob"],
        "message_count": [30, 18],
        "percentage": [62.5, 37.5],
        "word_count": [200, 120],
        "avg_words_per_message": [6.67, 6.67],
    })

    pdf_bytes = generate_pdf_report(stats, user_df)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 0
    # PDF files start with %PDF-
    assert pdf_bytes.startswith(b"%PDF-")

