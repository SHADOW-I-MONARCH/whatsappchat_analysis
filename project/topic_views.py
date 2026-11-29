"""
topic_views.py - The Topics and Review screens.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import ui
from modules import review
from modules.activity import get_daily_activity
from modules.reporting import export_dataframe_to_csv_bytes
from modules.sentiment import get_sentiment_summary, get_sentiment_timeline
from modules.topics import (
    PRESET_TOPICS, SENTIMENTS, compare_topics, discover_topics, is_sensitive,
    match_messages, parse_terms,
)
from modules.visualization import (
    SENTIMENT_COLORS, apply_clean_theme, plot_daily_timeline, plot_sentiment_timeline,
)

PLOT_CONFIG = {"displayModeBar": False}


def _chart(fig, key: str):
    st.plotly_chart(fig, key=key, config=PLOT_CONFIG, theme=None)


def _topics() -> dict:
    return {**PRESET_TOPICS, **st.session_state.custom_topics}


def _save_topic(name: str, terms: list[str]) -> str:
    """Save without replacing a built-in topic."""
    name = " ".join(name.split())[:60]
    if name in PRESET_TOPICS:
        name = f"{name} (mine)"
    st.session_state.custom_topics[name] = terms
    st.session_state.topic_pick = name
    return name


def _add_from_form():
    name = st.session_state.new_topic_name
    terms = parse_terms(st.session_state.new_topic_terms)
    if not name.strip() or not terms:
        st.session_state.topic_error = "Give the topic a name and at least one word."
        return
    saved = _save_topic(name, terms)
    st.session_state.new_topic_name = st.session_state.new_topic_terms = ""
    st.session_state.topic_error = None
    st.toast(f"Saved topic: {saved}")


def _use_suggestion(number: int, suggestion: dict):
    name = st.session_state.get(f"suggest_name_{number}", "").strip() or suggestion["label"]
    terms = parse_terms(st.session_state.get(f"suggest_terms_{number}", ""))
    if terms:
        st.toast(f"Saved topic: {_save_topic(name, terms)}")
        st.session_state.topic_mode = "One topic"


def _one_topic(df: pd.DataFrame):
    with st.expander("Add or change a topic"):
        st.text_input("Topic name", key="new_topic_name", placeholder="Hostel food")
        st.text_area("Words and phrases", key="new_topic_terms",
                     placeholder="mess, canteen, hostel food, khana")
        st.caption("Separate with commas. To merge topics, put all their words in one. "
                   "Saving with the same name replaces your topic. Topics last until you close the app tab.")
        st.button("Save topic", on_click=_add_from_form, type="primary", key="btn_add_topic")
        if st.session_state.get("topic_error"):
            st.error(st.session_state.topic_error)

    topics = _topics()
    if st.session_state.get("topic_pick") not in topics:
        st.session_state.topic_pick = next(iter(topics))
    name = st.selectbox("Topic", list(topics), key="topic_pick")
    terms = topics[name]
    st.caption("Matches these words: " + ", ".join(terms))
    if name in st.session_state.custom_topics:
        st.button("Delete this topic", key="btn_delete_topic",
                  on_click=lambda: st.session_state.custom_topics.pop(name, None))

    sensitive = is_sensitive(name, terms)
    if sensitive:
        st.warning("Sensitive topic. A match only shows that a word was used. It may be a joke, "
                   "news or something unrelated, and does not show that a crime happened or who did it. "
                   "Only group totals are shown here.")

    hits = match_messages(df, terms)
    if hits.empty:
        st.info("No messages use these words with the current filters. Try other words or spellings.")
        return

    scored = "sentiment" in hits.columns and hits["sentiment"].notna().any()
    cells = [(f"{len(hits):,}", "Matching messages", "")]
    if scored:
        summary = get_sentiment_summary(hits)
        cells += [(f"{summary['percentages'][s]}%", s, "") for s in SENTIMENTS]
    ui.stat_strip(cells)
    if scored:
        st.caption(f"Sentiment engine: {summary['model_used']}. Each score is for the whole message, "
                   "not only its words about this topic.")
        if len(hits) < 20:
            st.caption("There are fewer than 20 matches, so percentages can change a lot with one message.")
    _chart(plot_daily_timeline(get_daily_activity(hits)), "topic_volume")
    if scored:
        _chart(plot_sentiment_timeline(get_sentiment_timeline(hits)), "topic_sentiment_time")

    # Message text and names are left out for sensitive topics; use Review for case work.
    if not sensitive:
        st.subheader("Latest matching messages")
        ui.thread(hits.sort_values("datetime", ascending=False).head(10))
        columns = [c for c in ["datetime", "user", "message", "sentiment", "sentiment_score"] if c in hits]
        st.download_button("Download matches (CSV)", export_dataframe_to_csv_bytes(review.safe_cells(hits[columns])),
                           file_name="topic_matches.csv", mime="text/csv", key="btn_topic_csv")
    else:
        st.caption("To read individual matches in context, use the Review view.")


def _compare(df: pd.DataFrame):
    topics = _topics()
    chosen = st.multiselect("Topics to compare", list(topics), default=list(PRESET_TOPICS)[:4],
                            key="compare_pick")
    if not chosen:
        st.info("Choose at least one topic.")
        return
    table = compare_topics(df, {n: topics[n] for n in chosen if n in topics})
    st.dataframe(table.dropna(axis=1, how="all"), hide_index=True, column_config={
        "topic": "Topic", "messages": "Messages",
        "share": st.column_config.NumberColumn("Share of text messages", format="%.1f%%"),
        "positive": st.column_config.NumberColumn("Positive", format="%.1f%%"),
        "neutral": st.column_config.NumberColumn("Neutral", format="%.1f%%"),
        "negative": st.column_config.NumberColumn("Negative", format="%.1f%%"),
    })
    st.caption("One message can count towards several topics.")
    scored = table[(table["messages"] > 0) & table["negative"].notna()]
    if not scored.empty:
        long = scored.melt(id_vars="topic", value_vars=["negative", "neutral", "positive"],
                           var_name="sentiment", value_name="percent")
        long["sentiment"] = long["sentiment"].str.title()
        fig = px.bar(long, x="percent", y="topic", color="sentiment", orientation="h",
                     color_discrete_map=SENTIMENT_COLORS, labels={"percent": "% of matches", "topic": ""})
        apply_clean_theme(fig, "Sentiment by topic")
        fig.update_layout(barmode="stack", legend={"orientation": "h", "y": -0.25, "x": 0, "title": {"text": ""}},
                          height=140 + 48 * len(scored))
        _chart(fig, "topic_compare")


def _discover(df: pd.DataFrame):
    st.caption("Groups nearby messages and suggests words that often appear together. "
               "It runs on this machine. Suggestions can be mixed or meaningless, so check them.")
    how_many = st.slider("Most suggestions to show", 2, 10, 5, key="discover_count")
    suggestions = discover_topics(df, n_topics=how_many)
    if not suggestions:
        st.info("There is not enough varied text to suggest topics. Use a longer chat or widen the filters.")
        return
    for number, suggestion in enumerate(suggestions):
        # Keys include the words, so edits never carry over to a different suggestion.
        key = f"{number}_{'_'.join(suggestion['terms'])}"
        with st.expander(f"{suggestion['label']} ({suggestion['messages']:,} messages)"):
            st.text_input("Name", value=suggestion["label"], key=f"suggest_name_{key}")
            st.text_input("Words", value=", ".join(suggestion["terms"]), key=f"suggest_terms_{key}")
            st.button("Save and open", key=f"btn_suggest_{key}", on_click=_use_suggestion, args=(key, suggestion))


def topics_view(df: pd.DataFrame, has_sentiment: bool, analyse):
    st.session_state.setdefault("custom_topics", {})
    st.session_state.setdefault("topic_mode", "One topic")
    mode = st.segmented_control("Mode", ["One topic", "Compare", "Find topics"], required=True, key="topic_mode", label_visibility="collapsed")
    if not has_sentiment and mode != "Find topics":
        analyse()
    {"One topic": _one_topic, "Compare": _compare, "Find topics": _discover}[mode](df)


def review_view(df_filtered: pd.DataFrame, df_master: pd.DataFrame, file_hash: str):
    """Human review of exact word matches. No scores and no ranking of people."""
    state = st.session_state
    state.setdefault("review_log", [])
    state.setdefault("review_labels", {})
    state.setdefault("review_query", "")

    st.warning(f"{review.NOTICE} Use it with made-up data unless you have the authority to examine a chat.")
    st.markdown("**SHA-256 of the loaded file**")
    st.code(file_hash, language=None)
    st.caption("This identifies the file given to the app. It does not prove where the file came from "
               "or that it was unchanged before then.")

    with st.form("review_search"):
        text = st.text_input("Words or phrases to find", placeholder="Separate with commas", key="review_text")
        submitted = st.form_submit_button("Search and record", type="primary")
    if submitted:
        state.review_query = ", ".join(parse_terms(text))
        if state.review_query:
            found = len(match_messages(df_filtered, parse_terms(state.review_query)))
            dates = (f"{df_filtered['date'].min()} to {df_filtered['date'].max()}"
                     if not df_filtered.empty else "none")
            review.log_event(
                state.review_log, "Search",
                f"terms: {state.review_query}; matches: {found}; messages searched: {len(df_filtered)}; "
                f"dates searched: {dates}", file_hash)

    if not state.review_query:
        st.info("Enter words to search. The filters above limit what is searched.")
    else:
        hits = match_messages(df_filtered, parse_terms(state.review_query)).sort_values("msg_no")
        st.markdown(f"**{len(hits):,} matches** with the current filters")
        st.caption("Showing results for: " + state.review_query)
        if not hits.empty:
            _chart(plot_daily_timeline(get_daily_activity(hits)), "review_timeline")
            by_number = hits.set_index("msg_no")

            def describe(n):
                row = by_number.loc[n]
                return f"#{n}  {row['datetime']:%d %b %Y %H:%M}  {state.review_labels.get(n, review.LABELS[0])}"

            number = st.selectbox("Match to review", [int(n) for n in hits["msg_no"]],
                                  format_func=describe, key="review_pick")
            st.caption("Up to 3 messages before and after, from the whole chat (filters do not apply).")
            context = review.surrounding_messages(df_master, number).copy()
            context["shown"] = [
                f"{'Selected match: ' if n == number else ''}{m}"
                for n, m in zip(context["msg_no"], context["message"])
            ]
            ui.thread(context, "shown")
            current = state.review_labels.get(number, review.LABELS[0])
            label = st.radio("Reviewer label", review.LABELS, index=review.LABELS.index(current),
                             horizontal=True, key=f"review_label_{number}")
            if st.button("Record label", key="btn_record_label"):
                state.review_labels[number] = label
                review.log_event(state.review_log, "Label", f"message #{number}: {label}", file_hash)
                st.rerun()
            st.download_button(
                "Download matches and labels (CSV)",
                review.review_export(hits, state.review_labels, state.review_query, file_hash),
                file_name="review_matches_unverified.csv", mime="text/csv", key="btn_review_csv")

    st.subheader("Session log")
    st.caption("Records searches and saved labels, not every message viewed. It is not tamper-proof and is "
               "lost when the session ends or another chat is loaded, so download it first.")
    if state.review_log:
        st.dataframe(pd.DataFrame(state.review_log)[["time_utc", "action", "detail"]], hide_index=True)
        st.download_button("Download log (CSV)", review.log_export(state.review_log),
                           file_name="review_log_unverified.csv", mime="text/csv", key="btn_log_csv")
    else:
        st.write("Nothing recorded yet.")
