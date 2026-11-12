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
    page_title="WhatsApp Chat Analytics & NLP",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom UI styling
st.markdown(
    """
    <style>
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-title {
        font-size: 0.82rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 4px;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #94A3B8;
        margin-top: 2px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 18px;
        font-weight: 600;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Parsing raw chat export...")
def parse_raw_text(raw_text: str) -> pd.DataFrame:
    raw_df = parse_chat_file(raw_text)
    structured_df = preprocess_chat_dataframe(raw_df)
    return enrich_chat_dataframe(structured_df)


def render_dashboard(df_master: pd.DataFrame):
    """Render the full interactive dashboard once a chat dataset is active."""

    # Sidebar NLP Controls
    st.sidebar.markdown("---")
    st.sidebar.subheader("🤖 NLP Engine Controls")

    nlp_eligible_count = len(df_master[df_master["is_text"] & (df_master["clean_text"] != "")])
    st.sidebar.caption(f"Eligible Text Messages: **{nlp_eligible_count:,}**")

    col_nlp1, col_nlp2 = st.sidebar.columns(2)
    run_sentiment_btn = col_nlp1.button("Run Sentiment", use_container_width=True, key="btn_run_sentiment")
    run_emotion_btn = col_nlp2.button("Run Emotion", use_container_width=True, key="btn_run_emotion")
    run_all_nlp_btn = st.sidebar.button("⚡ Run Full NLP Suite", use_container_width=True, key="btn_run_all_nlp")

    if run_sentiment_btn or run_all_nlp_btn:
        with st.spinner("Classifying sentiment across eligible messages..."):
            prog = st.progress(0.0)
            df_master = analyze_sentiment(df_master, progress_callback=lambda p: prog.progress(p))
            st.session_state.chat_df = df_master
            st.session_state.sentiment_ran = True
            prog.empty()
            st.sidebar.success("Sentiment analysis completed!")

    if run_emotion_btn or run_all_nlp_btn:
        with st.spinner("Detecting emotions across eligible messages..."):
            prog = st.progress(0.0)
            df_master = analyze_emotion(df_master, progress_callback=lambda p: prog.progress(p))
            st.session_state.chat_df = df_master
            st.session_state.emotion_ran = True
            prog.empty()
            st.sidebar.success("Emotion detection completed!")

    # Global Filters in Sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎯 Global Filters")

    all_senders = sorted(df_master[~df_master["is_system"]]["user"].unique().tolist())
    selected_senders = st.sidebar.multiselect(
        "Filter by Participant(s)",
        options=all_senders,
        default=all_senders,
        help="Select one or more participants to filter the charts and metrics.",
        key="filter_senders",
    )

    min_date = df_master["date"].min()
    max_date = df_master["date"].max()
    selected_dates = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="filter_date_range",
    )

    sentiment_filter = None
    if "sentiment" in df_master.columns and df_master["sentiment"].notna().any():
        sent_opts = ["Positive", "Neutral", "Negative"]
        sentiment_filter = st.sidebar.multiselect(
            "Filter by Sentiment",
            options=sent_opts,
            default=sent_opts,
            key="filter_sentiment",
        )

    emotion_filter = None
    if "emotion" in df_master.columns and df_master["emotion"].notna().any():
        emotion_filter = st.sidebar.multiselect(
            "Filter by Emotion",
            options=USER_FACING_EMOTIONS,
            default=USER_FACING_EMOTIONS,
            key="filter_emotion",
        )

    include_system = st.sidebar.checkbox("Include System Messages", value=False, key="filter_include_system")

    # Filtered DataFrame
    df_filtered = filter_chat(
        df_master,
        senders=selected_senders if selected_senders else None,
        date_range=selected_dates if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2 else None,
        sentiment=sentiment_filter,
        emotion=emotion_filter,
        include_system=include_system,
    )

    stats = compute_chat_statistics(df_filtered)
    user_activity_df = get_user_activity(df_filtered)

    # Main Title & KPI Row
    st.title("WhatsApp Chat Analytics & NLP")
    st.caption(f"Active Conversation: **{st.session_state.chat_source_name}** | Displaying **{len(df_filtered):,}** of **{len(df_master):,}** messages")

    # Executive Summary Cards
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Total Messages</div>
                <div class="metric-value">{stats['total_messages']:,}</div>
                <div class="metric-sub">{stats['total_human_messages']:,} by participants</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Participants</div>
                <div class="metric-value">{stats['total_participants']}</div>
                <div class="metric-sub">{stats['most_active_user']} (top)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Total Words</div>
                <div class="metric-value">{stats['total_words']:,}</div>
                <div class="metric-sub">{stats['avg_words_per_message']} avg words/msg</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Media Items</div>
                <div class="metric-value">{stats['total_media']:,}</div>
                <div class="metric-sub">{stats['total_deleted']:,} deleted msgs</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Shared Links</div>
                <div class="metric-value">{stats['total_links']:,}</div>
                <div class="metric-sub">URLs detected</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c6:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Timespan</div>
                <div class="metric-value">{stats['total_days']} <span style="font-size:0.9rem">days</span></div>
                <div class="metric-sub">{stats['avg_messages_per_day']} msgs/day</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # Main Tabs Navigation
    tabs = st.tabs([
        "🏠 Overview",
        "📊 Chat Statistics",
        "📈 Activity Timelines",
        "🔤 Words & Emojis",
        "🎭 Sentiment Analysis",
        "💖 Emotion Detection",
        "🔍 Message Explorer",
        "📑 Report & Export",
    ])

    # Tab 1: Overview
    with tabs[0]:
        st.subheader("Conversation Overview")
        col_ov1, col_ov2 = st.columns([3, 2])

        with col_ov1:
            daily_df = get_daily_activity(df_filtered)
            if not daily_df.empty:
                st.plotly_chart(plot_daily_timeline(daily_df), use_container_width=True, key="overview_daily_timeline")
            else:
                st.info("No daily activity data available for the active filters.")

        with col_ov2:
            if not user_activity_df.empty:
                st.plotly_chart(plot_user_message_counts(user_activity_df), use_container_width=True, key="overview_user_counts")
            else:
                st.info("No participant data available.")

        st.markdown("---")
        col_q1, col_q2, col_q3 = st.columns(3)
        with col_q1:
            st.markdown(f"**First Recorded Message:** `{stats['first_timestamp']}`")
            st.markdown(f"**Last Recorded Message:** `{stats['last_timestamp']}`")
        with col_q2:
            st.markdown(f"**Most Active Date:** `{stats['most_active_date']}` ({stats['most_active_date_msg_count']} msgs)")
            st.markdown(f"**Peak Activity Day:** `{stats['most_active_weekday']}`")
        with col_q3:
            st.markdown(f"**Peak Activity Hour:** `{stats['most_active_hour']}:00 - {stats['most_active_hour']}:59`")
            st.markdown(f"**Active Days Ratio:** `{stats['active_days_count']} / {stats['total_days']} days`")

    # Tab 2: Chat Statistics
    with tabs[1]:
        st.subheader("Detailed Participation & Chat Metrics")

        if not user_activity_df.empty:
            col_st1, col_st2 = st.columns([3, 2])
            with col_st1:
                st.dataframe(
                    user_activity_df.style.format({
                        "message_count": "{:,}",
                        "percentage": "{:.2f}%",
                        "word_count": "{:,}",
                        "avg_words_per_message": "{:.2f}",
                        "media_count": "{:,}",
                        "link_count": "{:,}",
                    }),
                    use_container_width=True,
                    height=350,
                )
            with col_st2:
                st.plotly_chart(plot_user_message_counts(user_activity_df), use_container_width=True, key="stats_user_counts")
        else:
            st.warning("No participant statistics available for current filters.")

    # Tab 3: Activity Timelines
    with tabs[2]:
        st.subheader("Temporal Activity Patterns")
        daily_df = get_daily_activity(df_filtered)
        monthly_df = get_monthly_activity(df_filtered)
        hourly_df = get_hourly_activity(df_filtered)
        weekday_df = get_weekday_activity(df_filtered)
        heatmap_matrix = get_activity_heatmap_matrix(df_filtered)

        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.plotly_chart(plot_daily_timeline(daily_df), use_container_width=True, key="activity_daily_timeline")
        with t_col2:
            st.plotly_chart(plot_monthly_timeline(monthly_df), use_container_width=True, key="activity_monthly_timeline")

        t_col3, t_col4 = st.columns(2)
        with t_col3:
            st.plotly_chart(plot_hourly_activity(hourly_df), use_container_width=True, key="activity_hourly_chart")
        with t_col4:
            st.plotly_chart(plot_weekday_activity(weekday_df), use_container_width=True, key="activity_weekday_chart")

        st.plotly_chart(plot_activity_heatmap(heatmap_matrix), use_container_width=True, key="activity_heatmap_chart")

    # Tab 4: Words & Emojis
    with tabs[3]:
        st.subheader("Linguistic & Emoji Analytics")

        col_ctrl1, col_ctrl2 = st.columns([1, 2])
        with col_ctrl1:
            user_list = ["All"] + all_senders
            selected_user = st.selectbox("Select Participant for Word & Emoji Analysis", options=user_list, key="words_user_select")
        with col_ctrl2:
            custom_sw_input = st.text_input(
                "Add Custom Stopwords (comma-separated)",
                value="",
                help="Enter extra words to exclude from word frequency and word cloud.",
                key="words_custom_stopwords",
            )
            custom_stopwords = (
                {w.strip().lower() for w in custom_sw_input.split(",") if w.strip()}
                if custom_sw_input
                else None
            )

        w_col1, w_col2 = st.columns(2)
        with w_col1:
            st.markdown("#### Ranked Word Frequency")
            word_freq_df = get_word_frequency(df_filtered, user=selected_user, top_n=20, custom_stopwords=custom_stopwords)
            if not word_freq_df.empty:
                st.plotly_chart(plot_word_frequency(word_freq_df), use_container_width=True, key="words_freq_chart")
            else:
                st.info("No words available after stopword filtering.")

        with w_col2:
            st.markdown("#### Conversation Word Cloud")
            wc_image = get_wordcloud_image(df_filtered, user=selected_user, custom_stopwords=custom_stopwords)
            if wc_image is not None:
                st.image(wc_image, use_container_width=True)
            else:
                st.info("Word cloud generation requires valid text messages.")

    st.markdown("---")
    st.subheader("Emoji Intelligence")

    emoji_summary = get_emoji_summary(df_filtered, user=selected_user, top_n=15)
    e_col1, e_col2 = st.columns([3, 2])

    with e_col1:
        if not emoji_summary["top_emojis_df"].empty:
            st.plotly_chart(plot_emoji_frequency(emoji_summary["top_emojis_df"]), use_container_width=True, key="emojis_freq_chart")
        else:
            st.info("No emojis detected in this conversation subset.")

    with e_col2:
        st.markdown(f"**Total Emojis Sent:** `{emoji_summary['total_emojis']:,}`")
        st.markdown(f"**Distinct Emojis Used:** `{emoji_summary['distinct_emojis']:,}`")
        if not emoji_summary["top_emojis_df"].empty:
            st.dataframe(
                emoji_summary["top_emojis_df"][["emoji", "description", "count", "percentage"]],
                use_container_width=True,
                height=280,
            )

    st.markdown("#### Participant Emoji Usage")
    user_emoji_df = get_emojis_by_user(df_filtered)
    if not user_emoji_df.empty:
        st.dataframe(user_emoji_df, use_container_width=True)

    # Tab 5: Sentiment Analysis
    with tabs[4]:
        st.subheader("Sentiment Analysis (Positive / Neutral / Negative)")

        has_sentiment = "sentiment" in df_filtered.columns and df_filtered["sentiment"].notna().any()

        if not has_sentiment:
            st.info("Sentiment analysis has not been executed yet. Click **Run Sentiment** in the sidebar to start inference.")
        else:
            sent_summary = get_sentiment_summary(df_filtered)

            sk1, sk2, sk3, sk4 = st.columns(4)
            sk1.metric("Messages Analyzed", f"{sent_summary['total_analyzed']:,}")
            sk2.metric("Positive Share", f"{sent_summary['percentages']['Positive']}%")
            sk3.metric("Neutral Share", f"{sent_summary['percentages']['Neutral']}%")
            sk4.metric("Negative Share", f"{sent_summary['percentages']['Negative']}%")

            st.caption(f"Engine: `{sent_summary['model_used']}` | Average Model Confidence: `{sent_summary['avg_confidence']}%`")

            s_col1, s_col2 = st.columns(2)
            with s_col1:
                st.plotly_chart(plot_sentiment_donut(sent_summary["counts"]), use_container_width=True, key="sent_donut_chart")
            with s_col2:
                user_sent_df = get_sentiment_by_user(df_filtered)
                st.plotly_chart(plot_sentiment_by_user(user_sent_df), use_container_width=True, key="sent_by_user_chart")

            sent_timeline_df = get_sentiment_timeline(df_filtered)
            st.plotly_chart(plot_sentiment_timeline(sent_timeline_df), use_container_width=True, key="sent_timeline_chart")

            st.markdown("#### High-Confidence Exemplar Messages")
            ex_col1, ex_col2, ex_col3 = st.columns(3)
            with ex_col1:
                st.markdown("**Top Positive Messages**")
                pos_msgs = df_filtered[df_filtered["sentiment"] == "Positive"].sort_values("sentiment_score", ascending=False).head(3)
                for _, r in pos_msgs.iterrows():
                    st.success(f"\"{r['clean_text']}\"\n\n— *{r['user']} ({r['sentiment_score']:.2f})*")
            with ex_col2:
                st.markdown("**Neutral Messages**")
                neu_msgs = df_filtered[df_filtered["sentiment"] == "Neutral"].sort_values("sentiment_score", ascending=False).head(3)
                for _, r in neu_msgs.iterrows():
                    st.info(f"\"{r['clean_text']}\"\n\n— *{r['user']} ({r['sentiment_score']:.2f})*")
            with ex_col3:
                st.markdown("**Top Negative Messages**")
                neg_msgs = df_filtered[df_filtered["sentiment"] == "Negative"].sort_values("sentiment_score", ascending=False).head(3)
                for _, r in neg_msgs.iterrows():
                    st.error(f"\"{r['clean_text']}\"\n\n— *{r['user']} ({r['sentiment_score']:.2f})*")

    # Tab 6: Emotion Detection
    with tabs[5]:
        st.subheader("Emotion Detection (Joy, Sadness, Anger, Fear, Surprise, Love, Gratitude, Neutral)")

        has_emotion = "emotion" in df_filtered.columns and df_filtered["emotion"].notna().any()

        if not has_emotion:
            st.info("Emotion detection has not been executed yet. Click **Run Emotion** in the sidebar to start inference.")
        else:
            emo_summary = get_emotion_summary(df_filtered)

            ek1, ek2, ek3 = st.columns(3)
            ek1.metric("Messages Analyzed", f"{emo_summary['total_analyzed']:,}")
            ek2.metric("Predominant Emotion", f"{emo_summary['most_common_emotion']}")
            ek3.metric("Average Confidence", f"{emo_summary['avg_confidence']}%")

            st.caption(f"Engine: `{emo_summary['model_used']}`")

            e_col1, e_col2 = st.columns(2)
            with e_col1:
                st.plotly_chart(plot_emotion_bar(emo_summary["counts"]), use_container_width=True, key="emotion_bar_chart")
            with e_col2:
                user_emo_df = get_emotion_by_user(df_filtered)
                st.plotly_chart(plot_emotion_by_user(user_emo_df), use_container_width=True, key="emotion_by_user_chart")

            st.markdown("#### Sample Messages by Emotion")
            selected_emo_tab = st.selectbox("Inspect Emotion Category", options=USER_FACING_EMOTIONS, key="emotion_category_select")
            emo_samples = (
                df_filtered[df_filtered["emotion"] == selected_emo_tab]
                .sort_values("emotion_score", ascending=False)
                .head(5)
            )
            if not emo_samples.empty:
                for _, r in emo_samples.iterrows():
                    st.markdown(f"> **\"{r['clean_text']}\"**  \n*— {r['user']} | Score: {r['emotion_score']:.2f} | {r['date']} {r['time']}*")
            else:
                st.write(f"No messages currently classified as '{selected_emo_tab}'.")

    # Tab 7: Message Explorer
    with tabs[6]:
        st.subheader("Interactive Message Explorer")

        search_query = st.text_input("🔍 Search Messages by Keyword", value="", key="search_keyword")
        display_df = df_filtered.copy()
        if search_query:
            display_df = display_df[display_df["message"].str.contains(search_query, case=False, na=False)]

        cols_to_show = ["datetime", "user", "message"]
        if "sentiment" in display_df.columns:
            cols_to_show.extend(["sentiment", "sentiment_score"])
        if "emotion" in display_df.columns:
            cols_to_show.extend(["emotion", "emotion_score"])
        cols_to_show.extend(["is_media", "has_link", "is_deleted"])

        st.dataframe(
            display_df[cols_to_show].sort_values("datetime", ascending=False).reset_index(drop=True),
            use_container_width=True,
            height=500,
        )

        st.download_button(
            "📥 Download Filtered Messages (CSV)",
            export_dataframe_to_csv_bytes(display_df[cols_to_show]),
            file_name="filtered_messages.csv",
            mime="text/csv",
            key="btn_dl_filtered_msgs",
        )

    # Tab 8: Report & Export
    with tabs[7]:
        st.subheader("Analytical Reporting & Data Export")

        exp_col1, exp_col2 = st.columns(2)

        with exp_col1:
            st.markdown("#### 📄 Data Table Exports")
            st.download_button(
                "Download Complete Processed Dataset (CSV)",
                export_dataframe_to_csv_bytes(df_filtered),
                file_name="whatsapp_analysis_dataset.csv",
                mime="text/csv",
                use_container_width=True,
                key="btn_dl_full_csv",
            )
            st.download_button(
                "Download Participant Statistics (CSV)",
                export_dataframe_to_csv_bytes(user_activity_df),
                file_name="participant_statistics.csv",
                mime="text/csv",
                use_container_width=True,
                key="btn_dl_user_csv",
            )
            st.download_button(
                "Download Summary KPI Metrics (CSV)",
                export_metrics_to_csv_bytes(stats),
                file_name="kpi_metrics_summary.csv",
                mime="text/csv",
                use_container_width=True,
                key="btn_dl_kpi_csv",
            )

        with exp_col2:
            st.markdown("#### 📑 Executive PDF Report")
            st.write("Generate a formal, publication-ready analytical report containing key performance indicators, participant breakdowns, and NLP findings.")

            sent_summary = get_sentiment_summary(df_filtered) if "sentiment" in df_filtered.columns else None
            emo_summary = get_emotion_summary(df_filtered) if "emotion" in df_filtered.columns else None

            pdf_bytes = generate_pdf_report(
                stats=stats,
                user_activity_df=user_activity_df,
                sentiment_summary=sent_summary,
                emotion_summary=emo_summary,
            )

            st.download_button(
                "📥 Generate & Download PDF Report",
                pdf_bytes,
                file_name="whatsapp_chat_analysis_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="btn_dl_pdf_report",
            )


# Main Execution Entry Point
def main():
    # Sidebar Header
    st.sidebar.title("💬 WhatsApp Analyzer")
    st.sidebar.caption("Statistical, Sentiment & Emotion Intelligence")

    # Session state initialization
    if "chat_df" not in st.session_state:
        st.session_state.chat_df = None
    if "chat_source_name" not in st.session_state:
        st.session_state.chat_source_name = "None"
    if "sentiment_ran" not in st.session_state:
        st.session_state.sentiment_ran = False
    if "emotion_ran" not in st.session_state:
        st.session_state.emotion_ran = False

    # File Uploader
    uploaded_file = st.sidebar.file_uploader(
        "Upload WhatsApp Chat (.txt or .zip)",
        type=["txt", "zip"],
        help="Export chat from WhatsApp (Without Media) and upload here.",
        key="uploader_main",
    )

    col_load1, col_load2 = st.sidebar.columns(2)
    load_sample = col_load1.button("🧪 Sample Chat", help="Load demo conversation for instant testing", key="btn_sample")
    clear_data = col_load2.button("🗑️ Clear", help="Reset uploaded dataset", key="btn_clear")

    if clear_data:
        st.session_state.chat_df = None
        st.session_state.chat_source_name = "None"
        st.session_state.sentiment_ran = False
        st.session_state.emotion_ran = False
        st.rerun()

    if load_sample:
        try:
            parsed = parse_raw_text(SAMPLE_CHAT_TEXT)
            st.session_state.chat_df = parsed
            st.session_state.chat_source_name = "sample_chat.txt"
            st.session_state.sentiment_ran = False
            st.session_state.emotion_ran = False
            st.sidebar.success("Loaded sample conversation!")
        except Exception as e:
            st.sidebar.error(f"Failed to load sample: {e}")

    if uploaded_file is not None and st.session_state.chat_source_name != uploaded_file.name:
        try:
            raw_text = load_chat_text(uploaded_file.getvalue())
            parsed = parse_raw_text(raw_text)
            st.session_state.chat_df = parsed
            st.session_state.chat_source_name = uploaded_file.name
            st.session_state.sentiment_ran = False
            st.session_state.emotion_ran = False
            st.sidebar.success(f"Parsed {len(parsed):,} records!")
        except Exception as e:
            st.sidebar.error(f"Error parsing file: {e}")

    # Landing page if no chat is loaded
    if st.session_state.chat_df is None or st.session_state.chat_df.empty:
        st.title("WhatsApp Chat Analytics & NLP Dashboard")
        st.markdown(
            """
            Welcome to the **WhatsApp Chat Analysis with Sentiment Analysis and Emotion Detection** platform.
            
            This tool extracts linguistic, temporal, statistical, and psychological insights from WhatsApp chats:
            
            * 📊 **Comprehensive Descriptive Statistics:** Message volumes, participant shares, word counts, and peak time periods.
            * ⏱️ **Interactive Activity Timelines:** Daily and monthly trends, 24-hour activity curves, and weekday heatmaps.
            * 🔤 **Linguistic & Emoji Intelligence:** Stopword-filtered word frequency rankings, WordClouds, and Unicode-aware emoji tracking.
            * 🎭 **Sentiment Analysis:** Message-level Positive, Negative, and Neutral classification with model confidence scores.
            * 💖 **Emotion Detection:** Classification into 8 distinct emotional states (*Joy, Sadness, Anger, Fear, Surprise, Love, Gratitude, Neutral*).
            * 🔍 **Interactive Message Explorer:** Real-time multi-criteria message searching and filtering.
            * 📑 **One-Click Export:** Download processed datasets as CSV and generate executive PDF analytical summaries.
            
            ---
            ### Getting Started
            1. Click **🧪 Sample Chat** in the sidebar to try a live demo immediately.
            2. Or export a real chat from your phone (**Without Media**) and upload the `.txt` or `.zip` file in the sidebar.
            """
        )
    else:
        render_dashboard(st.session_state.chat_df)


if __name__ == "__main__":
    main()
