"""
reporting.py

Analytical report and dataset export utilities (CSV and PDF formatting).
"""
from __future__ import annotations

import datetime
from typing import Any, Dict, Optional

import pandas as pd


def export_dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def export_metrics_to_csv_bytes(metrics: Dict[str, Any]) -> bytes:
    """Format a summary metrics dictionary as CSV bytes."""
    records = []
    for k, v in metrics.items():
        if isinstance(v, (list, pd.DataFrame, dict)):
            continue
        readable_key = k.replace("_", " ").title()
        records.append({"Metric": readable_key, "Value": str(v)})
    metrics_df = pd.DataFrame(records)
    return metrics_df.to_csv(index=False).encode("utf-8")


def generate_pdf_report(
    stats: Dict[str, Any],
    user_activity_df: pd.DataFrame,
    sentiment_summary: Optional[Dict[str, Any]] = None,
    emotion_summary: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Generate a clean analytical PDF report using fpdf2.

    Args:
        stats: Dictionary from compute_chat_statistics()
        user_activity_df: DataFrame from get_user_activity()
        sentiment_summary: Optional dictionary from get_sentiment_summary()
        emotion_summary: Optional dictionary from get_emotion_summary()

    Returns:
        Bytes of the generated PDF document.
    """
    try:
        from fpdf import FPDF
    except ImportError:
        summary_text = f"WhatsApp Chat Analysis Report\nGenerated: {datetime.datetime.now()}\n\n"
        for k, v in stats.items():
            if not isinstance(v, (list, pd.DataFrame, dict)):
                summary_text += f"{k}: {v}\n"
        return summary_text.encode("utf-8")

    class ChatAnalysisPDF(FPDF):
        def normalize_text(self, text):
            # The built-in PDF font is Latin only; other characters would stop the export
            return super().normalize_text(str(text).encode("latin-1", "replace").decode("latin-1"))

        def header(self):
            self.set_font("Helvetica", "B", 16)
            self.set_text_color(30, 58, 138)  # Deep blue
            self.cell(0, 10, "WhatsApp Chat Analytics & NLP Report", align="C")
            self.ln(9)
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(100, 116, 139)
            self.cell(0, 5, f"Report Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", align="C")
            self.ln(8)

        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(148, 163, 184)
            self.cell(0, 10, f"Page {self.page_no()}", align="C")

    pdf = ChatAnalysisPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Section 1: Executive Summary
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, "1. Executive Conversation Summary")
    pdf.ln(7)
    pdf.set_draw_color(203, 213, 225)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(51, 65, 85)

    kpis = [
        ("Total Messages", f"{stats.get('total_messages', 0):,}"),
        ("Human Messages", f"{stats.get('total_human_messages', 0):,}"),
        ("Total Participants", f"{stats.get('total_participants', 0):,}"),
        ("Total Words", f"{stats.get('total_words', 0):,}"),
        ("Media Shared", f"{stats.get('total_media', 0):,}"),
        ("Links Shared", f"{stats.get('total_links', 0):,}"),
        ("First Message", str(stats.get('first_timestamp', 'N/A'))[:19]),
        ("Last Message", str(stats.get('last_timestamp', 'N/A'))[:19]),
        ("Conversation Days", f"{stats.get('total_days', 0):,} days"),
        ("Avg Messages / Day", f"{stats.get('avg_messages_per_day', 0.0)}"),
        ("Avg Words / Message", f"{stats.get('avg_words_per_message', 0.0)}"),
        ("Most Active Participant", str(stats.get('most_active_user', 'N/A'))),
        ("Peak Day of Week", str(stats.get('most_active_weekday', 'N/A'))),
        ("Peak Hour of Day", f"{stats.get('most_active_hour', 'N/A')}:00"),
    ]

    row_h = 6
    for i in range(0, len(kpis), 2):
        k1, v1 = kpis[i]
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(45, row_h, k1 + ":", border=0)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(50, row_h, v1, border=0)

        if i + 1 < len(kpis):
            k2, v2 = kpis[i + 1]
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(45, row_h, k2 + ":", border=0)
            pdf.set_font("Helvetica", "", 9)
            pdf.cell(50, row_h, v2, border=0)
        pdf.ln(row_h)

    pdf.ln(6)

    # Section 2: Top Participants
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, "2. Participant Participation Breakdown")
    pdf.ln(7)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    if not user_activity_df.empty:
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(241, 245, 249)
        pdf.cell(55, 7, "Participant", border=1, fill=True)
        pdf.cell(30, 7, "Messages", border=1, fill=True, align="C")
        pdf.cell(25, 7, "% Share", border=1, fill=True, align="C")
        pdf.cell(35, 7, "Word Count", border=1, fill=True, align="C")
        pdf.cell(35, 7, "Avg Words/Msg", border=1, fill=True, align="C")
        pdf.ln(7)

        pdf.set_font("Helvetica", "", 9)
        for _, row in user_activity_df.head(10).iterrows():
            uname = str(row["user"])[:26]
            pdf.cell(55, 6, uname, border=1)
            pdf.cell(30, 6, f"{int(row['message_count']):,}", border=1, align="C")
            pdf.cell(25, 6, f"{row['percentage']}%", border=1, align="C")
            pdf.cell(35, 6, f"{int(row['word_count']):,}", border=1, align="C")
            pdf.cell(35, 6, f"{row['avg_words_per_message']}", border=1, align="C")
            pdf.ln(6)

    pdf.ln(6)

    # Section 3: Sentiment Analysis
    if sentiment_summary and sentiment_summary.get("total_analyzed", 0) > 0:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "3. Sentiment Analysis Overview")
        pdf.ln(7)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(3)

        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 5, f"Messages Analyzed: {sentiment_summary['total_analyzed']:,}  |  Avg Confidence: {sentiment_summary['avg_confidence']}%  |  Engine: {sentiment_summary.get('model_used', 'N/A')}")
        pdf.ln(6)

        counts_df = sentiment_summary.get("counts", pd.DataFrame())
        if not counts_df.empty:
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_fill_color(241, 245, 249)
            pdf.cell(60, 6, "Sentiment Label", border=1, fill=True)
            pdf.cell(45, 6, "Message Count", border=1, fill=True, align="C")
            pdf.cell(45, 6, "Percentage", border=1, fill=True, align="C")
            pdf.ln(6)

            pdf.set_font("Helvetica", "", 9)
            for _, r in counts_df.iterrows():
                pdf.cell(60, 6, str(r["sentiment"]), border=1)
                pdf.cell(45, 6, f"{int(r['count']):,}", border=1, align="C")
                pdf.cell(45, 6, f"{r['percentage']}%", border=1, align="C")
                pdf.ln(6)
        pdf.ln(6)

    # Section 4: Emotion Detection
    if emotion_summary and emotion_summary.get("total_analyzed", 0) > 0:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "4. Emotion Detection Breakdown")
        pdf.ln(7)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(3)

        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 5, f"Predominant Emotion: {emotion_summary['most_common_emotion']}  |  Avg Confidence: {emotion_summary['avg_confidence']}%  |  Engine: {emotion_summary.get('model_used', 'N/A')}")
        pdf.ln(6)

        emo_counts_df = emotion_summary.get("counts", pd.DataFrame())
        if not emo_counts_df.empty:
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_fill_color(241, 245, 249)
            pdf.cell(60, 6, "Emotion", border=1, fill=True)
            pdf.cell(45, 6, "Message Count", border=1, fill=True, align="C")
            pdf.cell(45, 6, "Percentage", border=1, fill=True, align="C")
            pdf.ln(6)

            pdf.set_font("Helvetica", "", 9)
            for _, r in emo_counts_df.iterrows():
                pdf.cell(60, 6, str(r["emotion"]), border=1)
                pdf.cell(45, 6, f"{int(r['count']):,}", border=1, align="C")
                pdf.cell(45, 6, f"{r['percentage']}%", border=1, align="C")
                pdf.ln(6)

    return bytes(pdf.output())
