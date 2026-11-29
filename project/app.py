"""
app.py - WhatsApp Chat Analysis with Sentiment Analysis and Emotion Detection.

Interactive Streamlit dashboard integrating statistical, temporal, linguistic,
sentiment, and emotion analysis.
"""
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

import topic_views
import ui
from modules.review import fingerprint

from modules.activity import (
    get_activity_heatmap_matrix,
    get_daily_activity,
    get_hourly_activity,
    get_monthly_activity,
    get_user_activity,
    get_weekday_activity,
)
from modules.chat_parser import load_chat_text, parse_chat_file, preprocess_chat_dataframe
from modules.emojis import get_emoji_summary, get_emojis_by_user
from modules.emotion import (
    USER_FACING_EMOTIONS,
    analyze_emotion,
    get_emotion_by_user,
    get_emotion_summary,
    get_emotion_timeline,
)
from modules.preprocessing import enrich_chat_dataframe, filter_chat, get_nlp_eligible_messages
from modules.reporting import (
    export_dataframe_to_csv_bytes,
    export_metrics_to_csv_bytes,
    generate_pdf_report,
)
from modules.sentiment import (
    analyze_sentiment,
    get_sentiment_by_user,
    get_sentiment_summary,
    get_sentiment_timeline,
)
from modules.statistics import compute_chat_statistics
from modules.visualization import (
    plot_activity_heatmap,
    plot_daily_timeline,
    plot_emoji_frequency,
    plot_emotion_bar,
    plot_emotion_by_user,
    plot_hourly_activity,
    plot_monthly_timeline,
    plot_rhythm_grid,
    plot_sentiment_by_user,
    plot_sentiment_donut,
    plot_sentiment_timeline,
    plot_user_message_counts,
    plot_weekday_activity,
    plot_word_frequency,
)
from modules.words import get_word_frequency, get_wordcloud_image


SAMPLE_CHAT_TEXT = """\
12/05/2026, 10:15 pm - Messages and calls are end-to-end encrypted. No one outside of this chat can read them.
12/05/2026, 10:15 pm - Alice: Good morning team! Excited for the project demo today 🎉
12/05/2026, 10:16 pm - Bob: Morning Alice! Yes, everything is ready on my side 👍
12/05/2026, 10:17 pm - Carol: Great job Bob! Check the documentation at https://github.com/project
12/05/2026, 10:18 pm - Dave: I am slightly worried about the latency test though.
12/05/2026, 10:20 am - Alice: Don't worry Dave, we optimized the batch sizes yesterday. It runs super fast now!
12/05/2026, 10:22 am - Dave: Wow, that is fantastic news! Thank you so much 🙏
12/05/2026, 10:25 am - Bob: <Media omitted>
12/05/2026, 10:30 am - Carol: Loved this architecture diagram! ❤️
13/05/2026, 02:15 pm - Alice: The presentation went brilliantly! All stakeholders loved it 🚀
13/05/2026, 02:16 pm - Bob: Awesome team effort everyone!
13/05/2026, 02:18 pm - Dave: Truly grateful to work with you all. Cheers!
13/05/2026, 02:20 pm - Alice: This message was deleted
13/05/2026, 02:25 pm - Carol: Next sprint starts on Monday. Let's celebrate today! 🥳
"""

# Page setup
st.set_page_config(
    page_title="Chat analysis",
    page_icon=":material/forum:",
    layout="wide",
    initial_sidebar_state="auto",
)

ui.inject_css()


@st.cache_data(show_spinner="Parsing raw chat export...")
def parse_raw_text(raw_text: str) -> pd.DataFrame:
    raw_df = parse_chat_file(raw_text)
    structured_df = preprocess_chat_dataframe(raw_df)
    enriched = enrich_chat_dataframe(structured_df)
    enriched["msg_no"] = range(1, len(enriched) + 1)  # stable number for review
    return enriched


VIEWS = ["Overview", "People", "Activity", "Language", "Sentiment", "Emotion", "Topics", "Messages", "Review", "Export"]
SENTIMENTS = ["Positive", "Neutral", "Negative"]
PLOT_CONFIG = {"displayModeBar": False}


def chart(fig, key: str):
    st.plotly_chart(fig, key=key, config=PLOT_CONFIG, theme=None)


def run_nlp(df: pd.DataFrame, analyze, label: str) -> pd.DataFrame:
    bar = st.progress(0.0, text=label)
    df = analyze(df, progress_callback=lambda p: bar.progress(p, text=label))
    st.session_state.chat_df = df
    bar.empty()
    return df


def nlp_prompt(kind: str, analyze, key: str):
    """Empty state that lets the reader start the analysis from where they are."""
    with st.container(border=True):
        st.markdown(f"**{kind} has not been analysed yet.** It runs on this machine and can take a while for long chats.")
        if st.button(f"Analyse {kind.lower()}", type="primary", key=key):
            run_nlp(st.session_state.chat_df, analyze, f"Analysing {kind.lower()}")
            st.rerun()


def language_table(df: pd.DataFrame):
    """Message mix by language, with sentiment coverage once it has been analysed."""
    text = df[df["is_text"]]
    if text.empty:
        st.info("No text messages match these filters.")
        return
    rows = []
    for language, group in text.groupby("language"):
        row = {"Language": language, "Messages": len(group), "Share": 100 * len(group) / len(text)}
        if "sentiment" in group.columns:
            scored = group["sentiment"].dropna()
            row["With sentiment"] = len(scored)
            for label in SENTIMENTS:
                row[f"{label} %"] = round(100 * (scored == label).mean(), 1) if len(scored) else None
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("Messages", ascending=False)
    st.dataframe(table, hide_index=True, column_config={
        "Share": st.column_config.ProgressColumn("Share", format="%.1f%%", min_value=0, max_value=100)})
    st.caption("Language is estimated from the script and common words. Short or mixed messages are often "
               "unsure, and Devanagari can also be Marathi or Nepali.")


def render_filters(df_master: pd.DataFrame):
    """One filter bar above every view. Returns (filtered_df, all_senders)."""
    all_senders = sorted(df_master[~df_master["is_system"]]["user"].unique().tolist())
    min_date, max_date = df_master["date"].min(), df_master["date"].max()

    people_col, date_col, more_col = st.columns([3, 2, 1], vertical_alignment="bottom")
    selected_senders = people_col.multiselect(
        "People", options=all_senders, placeholder="Everyone", key="filter_senders",
    )
    selected_dates = date_col.date_input(
        "Dates", value=(min_date, max_date), min_value=min_date, max_value=max_date,
        key="filter_date_range",
    )

    sentiment_filter = emotion_filter = None
    with more_col.popover("More filters", width="stretch"):
        if "sentiment" in df_master.columns:
            sentiment_filter = st.multiselect(
                "Sentiment", SENTIMENTS, placeholder="Any sentiment", key="filter_sentiment")
        if "emotion" in df_master.columns:
            emotion_filter = st.multiselect(
                "Emotion", USER_FACING_EMOTIONS, placeholder="Any emotion", key="filter_emotion")
        languages = sorted(df_master.loc[df_master["is_text"], "language"].unique())
        language_filter = st.multiselect("Language", languages, placeholder="Any language", key="filter_language")
        include_system = st.toggle("Include system messages", key="filter_include_system")

    senders = selected_senders or None
    if senders and include_system:
        senders = senders + sorted(df_master[df_master["is_system"]]["user"].unique().tolist())

    # An empty selection means "no filter", so media and other unscored rows are kept.
    df_filtered = filter_chat(
        df_master,
        senders=senders,
        date_range=selected_dates if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2 else None,
        sentiment=sentiment_filter or None,
        emotion=emotion_filter or None,
        include_system=include_system,
    )
    if language_filter:
        df_filtered = df_filtered[df_filtered["language"].isin(language_filter)].reset_index(drop=True)
    return df_filtered, all_senders


@st.fragment
def rhythm_explorer(df: pd.DataFrame):
    """Click a block in the grid to read the messages sent in that hour."""
    st.subheader("When the chat is active")
    st.caption("Each square is one hour of the week. Select a square to read its messages; double-click to clear.")
    with st.container(key="rhythm"):
        event = st.plotly_chart(
            plot_rhythm_grid(get_activity_heatmap_matrix(df)),
            key="rhythm_grid", on_select="rerun", selection_mode="points",
            config=PLOT_CONFIG, theme=None,
        )
    points = event.selection.points if event and event.selection else []
    if not points:
        return
    hour = int(points[0]["x"])
    day = points[0]["customdata"][0]
    hits = df[(df["day_name"] == day) & (df["hour"] == hour)].sort_values("datetime")
    if hits.empty:
        st.info(f"No messages on {day} between {hour:02d}:00 and {hour:02d}:59.")
        return
    st.markdown(f"**{day}, {hour:02d}:00 to {hour:02d}:59** has {len(hits):,} message{'s' if len(hits) != 1 else ''}.")
    with st.container(height=min(420, 40 + 90 * len(hits)), border=False):
        ui.thread(hits.head(50))
    if len(hits) > 50:
        st.caption("Showing the first 50. Use the Messages view to search everything.")


def render_dashboard(df_master: pd.DataFrame):
    """Render the dashboard once a chat dataset is active."""
    st.sidebar.divider()
    st.sidebar.subheader("Language analysis")
    eligible = len(df_master[df_master["is_text"] & (df_master["clean_text"] != "")])
    st.sidebar.caption(f"{eligible:,} text messages can be analysed.")
    if st.sidebar.button("Analyse sentiment and emotion", type="primary", width="stretch", key="btn_run_all_nlp"):
        with st.sidebar:
            df_master = run_nlp(df_master, analyze_sentiment, "Analysing sentiment")
            df_master = run_nlp(df_master, analyze_emotion, "Analysing emotion")
        st.toast("Sentiment and emotion are ready.")

    title_slot = st.container()
    df_filtered, all_senders = render_filters(df_master)

    name = Path(st.session_state.chat_source_name).stem.replace("_", " ")
    with title_slot:
        ui.header(name[:1].upper() + name[1:], f"{len(df_filtered):,} of {len(df_master):,} messages shown")

    if df_filtered.empty:
        st.info("No messages match these filters. Widen the date range or remove a filter.")
        return

    stats = compute_chat_statistics(df_filtered)
    user_activity_df = get_user_activity(df_filtered)

    ui.stat_strip([
        (f"{stats['total_messages']:,}", "Messages", f"{stats['avg_messages_per_day']} a day"),
        (f"{stats['total_participants']:,}", "People", f"Most active: {stats['most_active_user']}"),
        (f"{stats['total_words']:,}", "Words", f"{stats['avg_words_per_message']} per text message"),
        (f"{stats['total_media']:,}", "Media", f"Deleted messages: {stats['total_deleted']:,}"),
        (f"{stats['total_links']:,}", "Messages with links", ""),
        (f"{stats['total_days']:,}", "Days covered", f"{stats['active_days_count']:,} with messages"),
    ])

    view = st.segmented_control(
        "View", VIEWS, default="Overview", required=True, key="view", label_visibility="collapsed",
    )

    if view == "Overview":
        rhythm_explorer(df_filtered)
        left, right = st.columns([3, 2], gap="large")
        with left:
            chart(plot_daily_timeline(get_daily_activity(df_filtered)), "overview_daily_timeline")
        with right:
            st.markdown("**Who is talking**")
            ui.share_bars(user_activity_df, limit=8)
        st.subheader("Highlights")
        hour = stats["most_active_hour"]
        ui.facts([
            ("Busiest date", f"{stats['most_active_date']} ({stats['most_active_date_msg_count']} messages)"),
            ("Busiest weekday", str(stats["most_active_weekday"])),
            ("Busiest hour", f"{hour:02d}:00 to {hour:02d}:59" if isinstance(hour, int) else "N/A"),
            ("First message", str(stats["first_timestamp"])),
            ("Latest message", str(stats["last_timestamp"])),
        ])

    elif view == "People":
        if user_activity_df.empty:
            st.info("No participant messages match these filters.")
        else:
            ui.share_bars(user_activity_df, limit=15)
            st.dataframe(
                user_activity_df, hide_index=True,
                column_config={
                    "user": "Person",
                    "message_count": st.column_config.NumberColumn("Messages"),
                    "percentage": st.column_config.ProgressColumn(
                        "Share", format="%.1f%%", min_value=0, max_value=100),
                    "word_count": "Words",
                    "avg_words_per_message": st.column_config.NumberColumn("Words per message", format="%.1f"),
                    "media_count": "Media",
                    "link_count": "Links",
                },
            )

    elif view == "Activity":
        span = st.segmented_control("Group by", ["Day", "Month"], default="Day", required=True, key="activity_span")
        if span == "Day":
            chart(plot_daily_timeline(get_daily_activity(df_filtered)), "activity_daily_timeline")
        else:
            chart(plot_monthly_timeline(get_monthly_activity(df_filtered)), "activity_monthly_timeline")
        left, right = st.columns(2, gap="large")
        with left:
            chart(plot_hourly_activity(get_hourly_activity(df_filtered)), "activity_hourly_chart")
        with right:
            chart(plot_weekday_activity(get_weekday_activity(df_filtered)), "activity_weekday_chart")

    elif view == "Language":
        st.subheader("Languages in this chat")
        language_table(df_filtered)
        left, right = st.columns([1, 2])
        selected_user = left.selectbox("Person", ["All"] + all_senders, key="words_user_select")
        custom = right.text_input(
            "Words to ignore", placeholder="Separate words with commas", key="words_custom_stopwords")
        custom_stopwords = {w.strip().lower() for w in custom.split(",") if w.strip()} or None

        w_col1, w_col2 = st.columns(2, gap="large")
        with w_col1:
            words = get_word_frequency(df_filtered, user=selected_user, top_n=20, custom_stopwords=custom_stopwords)
            if not words.empty:
                chart(plot_word_frequency(words), "words_freq_chart")
            else:
                st.info("No words are left after filtering.")
        with w_col2:
            st.markdown("**Word cloud**")
            cloud = get_wordcloud_image(df_filtered, user=selected_user, custom_stopwords=custom_stopwords)
            if cloud is not None:
                st.image(cloud, width="stretch")
                st.caption("The cloud shows Latin-letter words only. The chart includes other scripts.")
            else:
                st.info("A word cloud needs some text messages.")

        st.subheader("Emoji")
        emoji = get_emoji_summary(df_filtered, user=selected_user, top_n=15)
        if emoji["top_emojis_df"].empty:
            st.info("No emoji found in these messages.")
        else:
            st.caption(f"{emoji['total_emojis']:,} sent, {emoji['distinct_emojis']:,} different ones.")
            left, right = st.columns([3, 2], gap="large")
            with left:
                chart(plot_emoji_frequency(emoji["top_emojis_df"]), "emojis_freq_chart")
            with right:
                st.dataframe(emoji["top_emojis_df"][["emoji", "description", "count", "percentage"]], hide_index=True)
            by_user = get_emojis_by_user(df_filtered)
            if not by_user.empty:
                st.markdown("**By person**")
                st.dataframe(by_user, hide_index=True)

    elif view == "Sentiment":
        if "sentiment" not in df_master.columns:
            nlp_prompt("Sentiment", analyze_sentiment, "btn_run_sentiment")
        elif not df_filtered["sentiment"].notna().any():
            st.info("None of the messages shown have a sentiment score.")
        else:
            summary = get_sentiment_summary(df_filtered)
            ui.stat_strip(
                [(f"{summary['percentages'][k]}%", k, "") for k in SENTIMENTS]
                + [(f"{summary['total_analyzed']:,}", "Messages analysed", "")])
            st.caption(f"Engine: {summary['model_used']}. Average confidence: {summary['avg_confidence']}%.")
            unscored = int((df_filtered["is_text"] & df_filtered["sentiment"].isna()).sum())
            if unscored:
                st.warning(f"{unscored:,} text messages have no score and are left out of these percentages, "
                           "because the backup method cannot judge their language.")
            if "fallback" in summary["model_used"]:
                st.caption("The backup word-list method was used for some or all messages. It is much less "
                           "reliable than a language model, especially outside English.")
            st.markdown("**By language**")
            language_table(df_filtered)
            left, right = st.columns(2, gap="large")
            with left:
                chart(plot_sentiment_donut(summary["counts"]), "sent_donut_chart")
            with right:
                chart(plot_sentiment_by_user(get_sentiment_by_user(df_filtered)), "sent_by_user_chart")
            chart(plot_sentiment_timeline(get_sentiment_timeline(df_filtered)), "sent_timeline_chart")
            st.subheader("Highest-confidence messages")
            pick = st.segmented_control("Sentiment", SENTIMENTS, default="Positive", required=True, key="exemplar_pick")
            hits = df_filtered[df_filtered["sentiment"] == pick].sort_values("sentiment_score", ascending=False).head(5)
            if hits.empty:
                st.info(f"No messages are classed as {pick.lower()}.")
            else:
                ui.thread(hits, "clean_text")

    elif view == "Emotion":
        if "emotion" not in df_master.columns:
            nlp_prompt("Emotion", analyze_emotion, "btn_run_emotion")
        elif not df_filtered["emotion"].notna().any():
            st.info("None of the messages shown have an emotion label.")
        else:
            summary = get_emotion_summary(df_filtered)
            ui.stat_strip([
                (summary["most_common_emotion"], "Most common emotion", ""),
                (f"{summary['total_analyzed']:,}", "Messages analysed", ""),
                (f"{summary['avg_confidence']}%", "Average confidence", ""),
            ])
            st.caption(f"Engine: {summary['model_used']}.")
            unscored = int((df_filtered["is_text"] & df_filtered["emotion"].isna()).sum())
            if unscored:
                st.warning(f"{unscored:,} text messages have no emotion label and are left out.")
            left, right = st.columns(2, gap="large")
            with left:
                chart(plot_emotion_bar(summary["counts"]), "emotion_bar_chart")
            with right:
                chart(plot_emotion_by_user(get_emotion_by_user(df_filtered)), "emotion_by_user_chart")
            st.subheader("Messages by emotion")
            pick = st.pills("Emotion", USER_FACING_EMOTIONS, default=summary["most_common_emotion"],
                            key="emotion_category_select") or summary["most_common_emotion"]
            hits = df_filtered[df_filtered["emotion"] == pick].sort_values("emotion_score", ascending=False).head(5)
            if hits.empty:
                st.info(f"No messages are classed as {pick.lower()}.")
            else:
                ui.thread(hits, "clean_text")

    elif view == "Topics":
        topic_views.topics_view(
            df_filtered, "sentiment" in df_master.columns,
            lambda: nlp_prompt("Sentiment", analyze_sentiment, "btn_topic_sentiment"))

    elif view == "Review":
        topic_views.review_view(df_filtered, df_master, st.session_state.file_hash)

    elif view == "Messages":
        query = st.text_input("Search messages", placeholder="Type a word or phrase", key="search_keyword")
        found = df_filtered
        if query:
            found = found[found["message"].str.contains(query, case=False, na=False, regex=False)]
        cols = ["datetime", "user", "message"]
        for extra in ("sentiment", "sentiment_score", "emotion", "emotion_score"):
            if extra in found.columns:
                cols.append(extra)
        cols += ["is_media", "has_link", "is_deleted"]
        table = found[cols].sort_values("datetime", ascending=False).reset_index(drop=True)
        st.caption(f"{len(table):,} messages")
        st.dataframe(
            table, height=500, hide_index=True,
            column_config={
                "datetime": st.column_config.DatetimeColumn("Sent", format="DD MMM YYYY, HH:mm"),
                "user": "Person",
                "message": st.column_config.TextColumn("Message", width="large"),
                "is_media": "Media", "has_link": "Link", "is_deleted": "Deleted",
            },
        )
        st.download_button(
            "Download these messages (CSV)", export_dataframe_to_csv_bytes(table),
            file_name="filtered_messages.csv", mime="text/csv", key="btn_dl_filtered_msgs")

    elif view == "Export":
        st.caption("Exports follow the filters above.")

        exp_col1, exp_col2 = st.columns(2)

        with exp_col1:
            st.markdown("**Data (CSV)**")
            st.download_button(
                "Download messages",
                export_dataframe_to_csv_bytes(df_filtered),
                file_name="whatsapp_analysis_dataset.csv",
                mime="text/csv",
                width="stretch",
                key="btn_dl_full_csv",
            )
            st.download_button(
                "Download statistics by person",
                export_dataframe_to_csv_bytes(user_activity_df),
                file_name="participant_statistics.csv",
                mime="text/csv",
                width="stretch",
                key="btn_dl_user_csv",
            )
            st.download_button(
                "Download summary numbers",
                export_metrics_to_csv_bytes(stats),
                file_name="kpi_metrics_summary.csv",
                mime="text/csv",
                width="stretch",
                key="btn_dl_kpi_csv",
            )

        with exp_col2:
            st.markdown("**Report (PDF)**")
            st.write("Key numbers, a breakdown by person, and any sentiment or emotion results.")

            sent_summary = get_sentiment_summary(df_filtered) if "sentiment" in df_filtered.columns else None
            emo_summary = get_emotion_summary(df_filtered) if "emotion" in df_filtered.columns else None

            pdf_bytes = generate_pdf_report(
                stats=stats,
                user_activity_df=user_activity_df,
                sentiment_summary=sent_summary,
                emotion_summary=emo_summary,
            )

            st.download_button(
                "Download report",
                pdf_bytes,
                file_name="whatsapp_chat_analysis_report.pdf",
                mime="application/pdf",
                width="stretch",
                key="btn_dl_pdf_report",
            )


def load_chat(df: pd.DataFrame, source: str, file_hash: str = ""):
    st.session_state.chat_df = df
    st.session_state.file_hash = file_hash
    for key in [k for k in st.session_state if str(k).startswith("review_")]:
        del st.session_state[key]
    st.session_state.chat_source_name = source
    for key in ("filter_senders", "filter_date_range", "filter_sentiment", "filter_emotion", "filter_language", "rhythm_grid"):
        st.session_state.pop(key, None)


def load_sample():
    load_chat(parse_raw_text(SAMPLE_CHAT_TEXT), "sample_chat.txt",
              fingerprint(SAMPLE_CHAT_TEXT.encode("utf-8")))


def clear_chat():
    load_chat(None, "None")
    # A new widget key empties the uploader, so the old file is not loaded again.
    st.session_state.uploader_version += 1
    st.session_state.loaded_file_id = None


# Main Execution Entry Point
def main():
    st.session_state.setdefault("chat_df", None)
    st.session_state.setdefault("chat_source_name", "None")
    st.session_state.setdefault("uploader_version", 0)
    st.session_state.setdefault("loaded_file_id", None)

    st.sidebar.title("Chat analysis")
    uploaded = st.sidebar.file_uploader(
        "WhatsApp export (.txt or .zip)", type=["txt", "zip"],
        help="In WhatsApp, export the chat without media, then add the file here.",
        key=f"uploader_{st.session_state.uploader_version}",
    )
    # Load each upload once, so choosing the sample afterwards is not overwritten.
    if uploaded is not None and st.session_state.loaded_file_id != uploaded.file_id:
        try:
            parsed = parse_raw_text(load_chat_text(uploaded.getvalue()))
            load_chat(parsed, uploaded.name, fingerprint(uploaded.getvalue()))
            st.session_state.loaded_file_id = uploaded.file_id
            st.toast(f"Loaded {len(parsed):,} messages.")
        except Exception as e:
            st.sidebar.error(f"This file could not be read: {e}. Check that it is a WhatsApp chat export.")

    left, right = st.sidebar.columns(2)
    left.button("Use sample", on_click=load_sample, width="stretch", key="btn_sample")
    right.button("Clear", on_click=clear_chat, width="stretch", key="btn_clear",
                 disabled=st.session_state.chat_df is None)

    if st.session_state.chat_df is None or st.session_state.chat_df.empty:
        ui.header("See how your group chat really works",
                  "Find out who talks, when they talk, which words they use and how messages come across.")
        st.write("")
        st.button("Explore a sample chat", type="primary", on_click=load_sample, key="btn_sample_main")
        st.subheader("To use your own chat")
        st.markdown(
            "1. Open the chat in WhatsApp and choose **Export chat**, then **Without media**.\n"
            "2. Add the `.txt` or `.zip` file in the sidebar."
        )
        st.caption("The file is processed by the machine running this app.")
    else:
        render_dashboard(st.session_state.chat_df)


if __name__ == "__main__":
    main()
