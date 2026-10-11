"""
app.py  -  Streamlit front end for Steps 1-4.

Run it with:   streamlit run app.py
Then upload your exported WhatsApp chat (.txt) in the sidebar.
"""
import streamlit as st

from modules.chat_parser import process_chat

st.set_page_config(page_title="WhatsApp Chat Analyzer", layout="wide")
st.title("WhatsApp Chat Analyzer")
st.caption("Steps 1-4: upload, parse, preprocess, structure")


# st.cache_data so the chat is not re-parsed every time you click a widget
@st.cache_data(show_spinner="Parsing chat...")
def load(raw_bytes: bytes):
    return process_chat(raw_bytes)


# ---- Step 1: get the file ----
uploaded = st.sidebar.file_uploader("Upload your exported chat (.txt)", type=["txt"])

if uploaded is None:
    st.info("Export a chat from WhatsApp (Export chat > Without media), then upload the .txt file in the sidebar.")
    st.stop()

try:
    df = load(uploaded.getvalue())
except ValueError as err:
    # this is what you get when the file is not a whatsapp export
    st.error(str(err))
    st.stop()

if df.empty:
    st.warning("The file was read but no messages were found.")
    st.stop()

# ---- sidebar filter: hide system messages by default ----
include_system = st.sidebar.checkbox("Include system messages", value=False)
view = df if include_system else df[df["user"] != "System"]

# ---- quick numbers (this is what the statistics module will build on later) ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Messages", len(view))
c2.metric("Participants", view.loc[view["user"] != "System", "user"].nunique())
c3.metric("Media messages", int(view["is_media"].sum()))
c4.metric("Messages with links", int(view["has_link"].sum()))

st.subheader("Messages per user")
st.bar_chart(view["user"].value_counts())

st.subheader("Activity by weekday and hour")
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
heat = (
    view.groupby(["day_name", "hour"]).size().unstack(fill_value=0)
    .reindex(order).fillna(0).astype(int)
)
st.dataframe(heat, use_container_width=True)

# ---- Step 4 output: the structured table ----
st.subheader("Structured data")
st.dataframe(view, use_container_width=True)

st.download_button(
    "Download as CSV",
    view.to_csv(index=False).encode("utf-8"),
    file_name="processed_chat.csv",
    mime="text/csv",
)
