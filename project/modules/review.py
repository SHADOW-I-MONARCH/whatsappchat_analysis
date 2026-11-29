"""
review.py - Helpers for the human review prototype.

This is not a forensic tool. The log lives in the app session, can be lost or
altered, and does not establish a chain of custody.
"""
from __future__ import annotations

import datetime
import hashlib
from typing import Dict, List

import pandas as pd

NOTICE = "Prototype output for human review. Not verified evidence. A match does not show wrongdoing."
LABELS = ["Not reviewed", "Relevant", "Not relevant", "Unclear"]


def fingerprint(data: bytes) -> str:
    """SHA-256 of the file exactly as it was given to the app."""
    return hashlib.sha256(data).hexdigest()


def log_event(log: List[dict], action: str, detail: str, file_hash: str) -> None:
    log.append({
        "time_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "detail": detail,
        "file_sha256": file_hash,
    })


def surrounding_messages(df: pd.DataFrame, msg_no: int, window: int = 3) -> pd.DataFrame:
    """The chosen message with up to `window` messages before and after it."""
    ordered = df.sort_values("msg_no").reset_index(drop=True)
    positions = ordered.index[ordered["msg_no"] == msg_no]
    if len(positions) == 0:
        return ordered.iloc[0:0]
    at = int(positions[0])
    return ordered.iloc[max(0, at - window): at + window + 1]


def safe_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Stop spreadsheet programs running chat text as a formula."""
    def clean(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    out = df.copy()
    for column in out.columns:
        if out[column].dtype == object or pd.api.types.is_string_dtype(out[column]):
            out[column] = out[column].map(clean)
    return out


def review_export(matches: pd.DataFrame, labels: Dict[int, str], query: str, file_hash: str) -> bytes:
    table = matches[["msg_no", "datetime", "user", "message"]].copy()
    table["review_label"] = [labels.get(int(n), LABELS[0]) for n in table["msg_no"]]
    table["search_terms"] = query
    table["file_sha256"] = file_hash
    table["notice"] = NOTICE
    return safe_cells(table).to_csv(index=False).encode("utf-8-sig")


def log_export(log: List[dict]) -> bytes:
    table = pd.DataFrame(log, columns=["time_utc", "action", "detail", "file_sha256"])
    table["notice"] = NOTICE
    return safe_cells(table).to_csv(index=False).encode("utf-8-sig")
