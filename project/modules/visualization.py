"""
visualization.py

Reusable, interactive Plotly visualization components with a cohesive visual theme.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# Cohesive, accessible color palettes
SENTIMENT_COLORS = {
    "Positive": "#2ECC71",  # Emerald Green
    "Neutral": "#95A5A6",   # Slate Gray
    "Negative": "#E74C3C",  # Crimson Red
}

EMOTION_COLORS = {
    "Joy": "#F1C40F",       # Warm Yellow
    "Love": "#E91E63",      # Rose Pink
    "Gratitude": "#1ABC9C", # Teal
    "Surprise": "#9B59B6",  # Purple
    "Neutral": "#7F8C8D",   # Gray
    "Sadness": "#3498DB",   # Sky Blue
    "Fear": "#E67E22",      # Amber Orange
    "Anger": "#C0392B",     # Deep Red
}

THEME_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"family": "Inter, Roboto, Helvetica, Arial, sans-serif", "size": 13},
    "margin": {"l": 40, "r": 30, "t": 50, "b": 40},
}


def apply_clean_theme(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply consistent typography, background, and gridlines to a Plotly Figure."""
    fig.update_layout(
        title={"text": f"<b>{title}</b>", "x": 0.02, "xanchor": "left"} if title else None,
        **THEME_LAYOUT,
        hovermode="closest",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f2f6", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#f0f2f6", zeroline=False)
    return fig


def plot_user_message_counts(user_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Horizontal bar chart showing message count and contribution per participant."""
    if user_df.empty:
        return go.Figure()

    df_top = user_df.head(top_n).sort_values("message_count", ascending=True)
    fig = px.bar(
        df_top,
        x="message_count",
        y="user",
        orientation="h",
        text="message_count",
        color="message_count",
        color_continuous_scale="Viridis",
        labels={"message_count": "Messages", "user": "Participant"},
    )
    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Messages: %{x:,}<extra></extra>",
    )
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    return apply_clean_theme(fig, "Top Participants by Message Volume")


def plot_daily_timeline(daily_df: pd.DataFrame) -> go.Figure:
    """Line and area chart showing daily message volume over time."""
    if daily_df.empty:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily_df["date"],
        y=daily_df["message_count"],
        mode="lines",
        line={"color": "#3B82F6", "width": 2},
        fill="tozeroy",
        fillcolor="rgba(59, 130, 246, 0.15)",
        name="Daily Messages",
        hovertemplate="Date: %{x|%Y-%m-%d}<br>Messages: %{y:,}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Date", yaxis_title="Messages")
    return apply_clean_theme(fig, "Daily Conversation Activity")


def plot_monthly_timeline(monthly_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing monthly message volume."""
    if monthly_df.empty:
        return go.Figure()

    fig = px.bar(
        monthly_df,
        x="year_month",
        y="message_count",
        labels={"year_month": "Month", "message_count": "Messages"},
        color_discrete_sequence=["#2563EB"],
    )
    fig.update_traces(
        texttemplate="%{y:,}",
        textposition="outside",
        hovertemplate="Month: %{x}<br>Messages: %{y:,}<extra></extra>",
    )
    return apply_clean_theme(fig, "Monthly Message Frequency")


def plot_hourly_activity(hourly_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing messages by hour of the day (0-23)."""
    if hourly_df.empty:
        return go.Figure()

    fig = px.bar(
        hourly_df,
        x="hour",
        y="message_count",
        labels={"hour": "Hour of Day (24h)", "message_count": "Messages"},
        color_discrete_sequence=["#10B981"],
    )
    fig.update_xaxes(tickmode="linear", tick0=0, dtick=2)
    fig.update_traces(hovertemplate="Hour: %{x}:00<br>Messages: %{y:,}<extra></extra>")
    return apply_clean_theme(fig, "Activity by Hour of Day")


def plot_weekday_activity(weekday_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing message distribution across Monday to Sunday."""
    if weekday_df.empty:
        return go.Figure()

    fig = px.bar(
        weekday_df,
        x="day_name",
        y="message_count",
        labels={"day_name": "Day of Week", "message_count": "Messages"},
        color_discrete_sequence=["#6366F1"],
    )
    fig.update_traces(hovertemplate="Day: %{x}<br>Messages: %{y:,}<extra></extra>")
    return apply_clean_theme(fig, "Activity by Day of Week")


def plot_activity_heatmap(heatmap_matrix: pd.DataFrame) -> go.Figure:
    """2D interactive heatmap showing Weekday vs Hour of Day activity."""
    if heatmap_matrix.empty:
        return go.Figure()

    fig = px.imshow(
        heatmap_matrix,
        labels=dict(x="Hour of Day", y="Weekday", color="Messages"),
        x=[f"{h:02d}:00" for h in heatmap_matrix.columns],
        y=heatmap_matrix.index.tolist(),
        color_continuous_scale="Tealgrn",
        aspect="auto",
    )
    fig.update_traces(
        hovertemplate="<b>%{y} at %{x}</b><br>Messages: %{z:,}<extra></extra>"
    )
    return apply_clean_theme(fig, "Activity Heatmap (Day of Week vs Hour)")


def plot_word_frequency(word_df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    """Horizontal bar chart of most frequent words."""
    if word_df.empty:
        return go.Figure()

    df_top = word_df.head(top_n).sort_values("count", ascending=True)
    fig = px.bar(
        df_top,
        x="count",
        y="word",
        orientation="h",
        text="count",
        color="count",
        color_continuous_scale="Viridis",
        labels={"count": "Frequency", "word": "Word"},
    )
    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="Word: <b>%{y}</b><br>Frequency: %{x:,}<extra></extra>",
    )
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    return apply_clean_theme(fig, f"Top {len(df_top)} Most Frequent Words")


def plot_emoji_frequency(emoji_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Bar chart of top emojis used in the conversation."""
    if emoji_df.empty:
        return go.Figure()

    df_top = emoji_df.head(top_n).sort_values("count", ascending=True)
    fig = px.bar(
        df_top,
        x="count",
        y="emoji",
        orientation="h",
        text="count",
        hover_data=["description", "percentage"],
        labels={"count": "Usage Count", "emoji": "Emoji"},
        color_discrete_sequence=["#F59E0B"],
    )
    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="Emoji: <b>%{y}</b> (%{customdata[0]})<br>Count: %{x:,} (%{customdata[1]}%)<extra></extra>",
    )
    return apply_clean_theme(fig, "Most Frequently Used Emojis")


def plot_sentiment_donut(sentiment_counts: pd.DataFrame) -> go.Figure:
    """Donut chart showing overall sentiment distribution."""
    if sentiment_counts.empty:
        return go.Figure()

    colors = [SENTIMENT_COLORS.get(label, "#95A5A6") for label in sentiment_counts["sentiment"]]
    fig = go.Figure(data=[go.Pie(
        labels=sentiment_counts["sentiment"],
        values=sentiment_counts["count"],
        hole=0.55,
        marker=dict(colors=colors),
        textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>Messages: %{value:,} (%{percent})<extra></extra>",
    )])
    fig.update_layout(showlegend=True, legend={"orientation": "h", "y": -0.1, "x": 0.2})
    return apply_clean_theme(fig, "Overall Sentiment Distribution")


def plot_sentiment_by_user(user_sentiment_df: pd.DataFrame) -> go.Figure:
    """Stacked horizontal bar chart showing sentiment breakdown per participant."""
    if user_sentiment_df.empty:
        return go.Figure()

    fig = px.bar(
        user_sentiment_df,
        x="count",
        y="user",
        color="sentiment",
        orientation="h",
        color_discrete_map=SENTIMENT_COLORS,
        labels={"count": "Messages", "user": "Participant", "sentiment": "Sentiment"},
    )
    fig.update_layout(barmode="stack", legend={"orientation": "h", "y": 1.1, "x": 0.1})
    return apply_clean_theme(fig, "Sentiment Distribution by Participant")


def plot_sentiment_timeline(timeline_df: pd.DataFrame) -> go.Figure:
    """Multi-line timeline showing sentiment evolution over time."""
    if timeline_df.empty:
        return go.Figure()

    fig = px.line(
        timeline_df,
        x="date",
        y="count",
        color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        labels={"date": "Date", "count": "Messages", "sentiment": "Sentiment"},
    )
    fig.update_traces(mode="lines+markers", marker={"size": 4})
    return apply_clean_theme(fig, "Sentiment Trends Over Time")


def plot_emotion_bar(emotion_counts: pd.DataFrame) -> go.Figure:
    """Colored bar chart of emotion categories."""
    if emotion_counts.empty:
        return go.Figure()

    colors = [EMOTION_COLORS.get(label, "#7F8C8D") for label in emotion_counts["emotion"]]
    fig = px.bar(
        emotion_counts,
        x="emotion",
        y="count",
        color="emotion",
        color_discrete_map=EMOTION_COLORS,
        text="count",
        labels={"emotion": "Emotion", "count": "Messages"},
    )
    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="Emotion: <b>%{x}</b><br>Messages: %{y:,}<extra></extra>",
    )
    fig.update_layout(showlegend=False)
    return apply_clean_theme(fig, "Emotion Distribution")


def plot_emotion_by_user(user_emotion_df: pd.DataFrame) -> go.Figure:
    """Stacked bar chart of emotions per participant."""
    if user_emotion_df.empty:
        return go.Figure()

    fig = px.bar(
        user_emotion_df,
        x="user",
        y="count",
        color="emotion",
        color_discrete_map=EMOTION_COLORS,
        labels={"count": "Messages", "user": "Participant", "emotion": "Emotion"},
    )
    fig.update_layout(barmode="stack", legend={"orientation": "h", "y": 1.15, "x": 0.05})
    return apply_clean_theme(fig, "Emotion Distribution by Participant")

