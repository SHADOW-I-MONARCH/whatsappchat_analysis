"""
visualization.py

Reusable, interactive Plotly visualization components with a cohesive visual theme.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# Neutrals, green and status colors come from Figma's Simple Design System.
INK, MUTED, GRID = "#1e1e1e", "#666666", "#ececec"
ACCENT = "#02542d"
GREEN_SCALE = [[0.0, "#cff7d3"], [0.5, "#14ae5c"], [1.0, "#02542d"]]

SENTIMENT_COLORS = {
    "Positive": "#14ae5c",
    "Neutral": "#c4c4c4",
    "Negative": "#c00f0c",
}

EMOTION_COLORS = {
    "Joy": "#e8b931",
    "Love": "#c2417a",
    "Gratitude": "#14ae5c",
    "Surprise": "#7a52c7",
    "Neutral": "#b3b3b3",
    "Sadness": "#2f6fb5",
    "Fear": "#d9731a",
    "Anger": "#c00f0c",
}

FONT = "Instrument Sans, sans-serif"
THEME_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"family": FONT, "size": 13, "color": INK},
    "margin": {"l": 8, "r": 16, "t": 48, "b": 8},
}


def apply_clean_theme(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply consistent typography, background, and gridlines to a Plotly Figure."""
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 16, "weight": 600}},
        **THEME_LAYOUT,
        hovermode="closest",
        hoverlabel={"bgcolor": INK, "bordercolor": INK, "font": {"color": "#ffffff", "family": FONT}},
        transition={"duration": 300, "easing": "cubic-in-out"},
        barcornerradius=4,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True, tickfont={"color": MUTED})
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True, tickfont={"color": MUTED})
    return fig


def plot_rhythm_grid(heatmap_matrix: pd.DataFrame) -> go.Figure:
    """Day-by-hour grid drawn as square markers so that each block can be clicked."""
    if heatmap_matrix.empty:
        return go.Figure()

    days = list(heatmap_matrix.index)
    cells = [
        (int(hour), day, int(heatmap_matrix.loc[day, hour]))
        for day in days for hour in heatmap_matrix.columns
    ]
    peak = max(max(c[2] for c in cells), 1)
    quiet = [c for c in cells if c[2] == 0]
    busy = [c for c in cells if c[2] > 0]

    def squares(data, **marker):
        return go.Scatter(
            x=[c[0] for c in data], y=[c[1][:3] for c in data],
            mode="markers", customdata=[[c[1], c[2]] for c in data],
            marker={"symbol": "square", "size": 21, **marker},
            selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 0.35}},
            hovertemplate="%{customdata[0]}, %{x}:00<br>%{customdata[1]} messages<extra></extra>",
        )

    fig = go.Figure([
        squares(quiet, color="#f0f0f0"),
        squares(busy, color=[c[2] for c in busy], colorscale=GREEN_SCALE, cmin=1, cmax=max(peak, 2)),
    ])
    apply_clean_theme(fig)
    fig.update_layout(height=270, showlegend=False, margin={"l": 8, "r": 8, "t": 8, "b": 8},
                      dragmode=False, clickmode="event+select")
    fig.update_xaxes(range=[-0.6, 23.6], tickvals=list(range(0, 24, 3)),
                     ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)], fixedrange=True)
    fig.update_yaxes(categoryorder="array", categoryarray=[d[:3] for d in days][::-1],
                     showgrid=False, fixedrange=True)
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
        color_discrete_sequence=[ACCENT],
        labels={"message_count": "Messages", "user": "Participant"},
    )
    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Messages: %{x:,}<extra></extra>",
    )
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    return apply_clean_theme(fig, "Messages by person")


def plot_daily_timeline(daily_df: pd.DataFrame) -> go.Figure:
    """Line and area chart showing daily message volume over time."""
    if daily_df.empty:
        return go.Figure()

    fig = go.Figure(go.Bar(
        x=daily_df["date"],
        y=daily_df["message_count"],
        marker={"color": ACCENT},
        hovertemplate="%{x|%d %b %Y}<br>%{y:,} messages<extra></extra>",
    ))
    fig.update_xaxes(type="date", tickformat="%d %b")
    return apply_clean_theme(fig, "Messages per day")


def plot_monthly_timeline(monthly_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing monthly message volume."""
    if monthly_df.empty:
        return go.Figure()

    fig = px.bar(
        monthly_df,
        x="year_month",
        y="message_count",
        labels={"year_month": "Month", "message_count": "Messages"},
        color_discrete_sequence=[ACCENT],
    )
    fig.update_traces(
        texttemplate="%{y:,}",
        textposition="outside",
        hovertemplate="Month: %{x}<br>Messages: %{y:,}<extra></extra>",
    )
    return apply_clean_theme(fig, "Messages per month")


def plot_hourly_activity(hourly_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing messages by hour of the day (0-23)."""
    if hourly_df.empty:
        return go.Figure()

    fig = px.bar(
        hourly_df,
        x="hour",
        y="message_count",
        labels={"hour": "Hour of Day (24h)", "message_count": "Messages"},
        color_discrete_sequence=[ACCENT],
    )
    fig.update_xaxes(tickmode="linear", tick0=0, dtick=2)
    fig.update_traces(hovertemplate="Hour: %{x}:00<br>Messages: %{y:,}<extra></extra>")
    return apply_clean_theme(fig, "By hour of day")


def plot_weekday_activity(weekday_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing message distribution across Monday to Sunday."""
    if weekday_df.empty:
        return go.Figure()

    fig = px.bar(
        weekday_df,
        x="day_name",
        y="message_count",
        labels={"day_name": "Day of Week", "message_count": "Messages"},
        color_discrete_sequence=[ACCENT],
    )
    fig.update_traces(hovertemplate="Day: %{x}<br>Messages: %{y:,}<extra></extra>")
    return apply_clean_theme(fig, "By day of week")


def plot_activity_heatmap(heatmap_matrix: pd.DataFrame) -> go.Figure:
    """2D interactive heatmap showing Weekday vs Hour of Day activity."""
    if heatmap_matrix.empty:
        return go.Figure()

    fig = px.imshow(
        heatmap_matrix,
        labels=dict(x="Hour of Day", y="Weekday", color="Messages"),
        x=[f"{h:02d}:00" for h in heatmap_matrix.columns],
        y=heatmap_matrix.index.tolist(),
        color_continuous_scale=GREEN_SCALE,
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
        color_discrete_sequence=[ACCENT],
        labels={"count": "Frequency", "word": "Word"},
    )
    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="Word: <b>%{y}</b><br>Frequency: %{x:,}<extra></extra>",
    )
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    return apply_clean_theme(fig, "Most used words")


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
        color_discrete_sequence=[ACCENT],
    )
    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="Emoji: <b>%{y}</b> (%{customdata[0]})<br>Count: %{x:,} (%{customdata[1]}%)<extra></extra>",
    )
    return apply_clean_theme(fig, "Most used emoji")


def plot_sentiment_donut(sentiment_counts: pd.DataFrame) -> go.Figure:
    """Donut chart showing overall sentiment distribution."""
    if sentiment_counts.empty:
        return go.Figure()

    colors = [SENTIMENT_COLORS.get(label, "#c4c4c4") for label in sentiment_counts["sentiment"]]
    fig = go.Figure(data=[go.Pie(
        labels=sentiment_counts["sentiment"],
        values=sentiment_counts["count"],
        hole=0.55,
        marker=dict(colors=colors),
        textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>Messages: %{value:,} (%{percent})<extra></extra>",
    )])
    fig.update_layout(showlegend=True, legend={"orientation": "h", "y": -0.1, "x": 0.2})
    return apply_clean_theme(fig, "Overall sentiment")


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
    fig.update_layout(barmode="stack", legend={"orientation": "h", "y": -0.2, "x": 0, "title": {"text": ""}}, yaxis_title=None, xaxis_title=None)
    return apply_clean_theme(fig, "Sentiment by person")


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
    return apply_clean_theme(fig, "Sentiment over time")


def plot_emotion_bar(emotion_counts: pd.DataFrame) -> go.Figure:
    """Colored bar chart of emotion categories."""
    if emotion_counts.empty:
        return go.Figure()

    colors = [EMOTION_COLORS.get(label, "#b3b3b3") for label in emotion_counts["emotion"]]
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
    return apply_clean_theme(fig, "Emotions")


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
    fig.update_layout(barmode="stack", legend={"orientation": "h", "y": -0.2, "x": 0, "title": {"text": ""}}, yaxis_title=None, xaxis_title=None)
    return apply_clean_theme(fig, "Emotion by person")

