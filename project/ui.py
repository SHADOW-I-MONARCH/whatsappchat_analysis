"""
ui.py - Presentation helpers for the dashboard: styles and small HTML blocks.

Chat content is untrusted input, so every value placed into HTML is escaped here.
"""
from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

CSS = """
<style>
:root {
  --ink: #1e1e1e; --muted: #666666; --line: #d9d9d9; --wash: #f5f5f5;
  --green: #02542d; --mint: #cff7d3; --ease: cubic-bezier(.2, .8, .2, 1);
}
.block-container { max-width: 1240px; padding-top: 3.5rem; }
h1, h2, h3 { letter-spacing: -.015em; }

.chat-head h1 { font-size: 2rem; line-height: 1.15; padding: 0; margin: 0; overflow-wrap: anywhere; }
.chat-head p { color: var(--muted); margin: .35rem 0 0; }

.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  border-block: 1px solid var(--line); margin: .5rem 0 .25rem; }
.stat { padding: .85rem 1rem .85rem 0; }
.stat b { display: block; font-size: 1.75rem; line-height: 1.2; font-weight: 650;
  font-variant-numeric: tabular-nums; }
.stat span { display: block; font-size: .9rem; }
.stat small { display: block; color: var(--muted); font-size: .8rem; overflow-wrap: anywhere; }

.share { display: grid; grid-template-columns: minmax(0, 7rem) minmax(60px, 1fr) auto; gap: .75rem;
  align-items: center; padding: .4rem 0; font-size: .92rem; }
.share .who { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.share .track { height: 10px; border-radius: 5px; background: var(--wash); overflow: hidden; }
.share .fill { height: 100%; border-radius: 5px; background: var(--green);
  transform-origin: left; animation: grow .6s var(--ease) both; transition: width .35s var(--ease); }
.share .num { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }

.thread { display: flex; flex-direction: column; gap: .5rem; padding: .25rem 0; }
.bubble { align-self: flex-start; max-width: min(100%, 62ch); background: var(--wash);
  border-radius: 4px 14px 14px 14px; padding: .55rem .85rem; animation: arrive .25s var(--ease) both; }
.bubble strong { color: var(--green); font-size: .85rem; }
.bubble p { margin: .1rem 0; white-space: pre-wrap; overflow-wrap: anywhere; }
.bubble time { display: block; color: var(--muted); font-size: .75rem; text-align: right; }

.facts { margin: 0; }
.facts div { display: flex; justify-content: space-between; gap: 1rem; padding: .55rem 0;
  border-bottom: 1px solid var(--line); }
.facts dt { color: var(--muted); } .facts dd { margin: 0; text-align: right; font-weight: 600; }

.stButton button, .stDownloadButton button { transition: transform .15s var(--ease), background-color .15s; }
.stButton button:active, .stDownloadButton button:active { transform: scale(.98); }
button:focus-visible { outline: 2px solid var(--green); outline-offset: 2px; }

/* The 24-hour grid keeps its cell size and scrolls sideways on small screens. */
.st-key-rhythm { overflow-x: auto; }
.st-key-rhythm [data-testid="stPlotlyChart"] { min-width: 680px; }

@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes arrive { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) {
  .share .fill, .bubble { animation: none; transition: none; }
  .stButton button, .stDownloadButton button { transition: none; }
}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _text(value) -> str:
    # "$" is encoded so Streamlit's Markdown does not read it as math.
    return escape(str(value)).replace("$", "&#36;").replace("\n", "&#10;")


def header(title: str, subtitle: str) -> None:
    _html(f'<div class="chat-head"><h1>{_text(title)}</h1><p>{_text(subtitle)}</p></div>')


def stat_strip(items: list[tuple[str, str, str]]) -> None:
    """items: (value, label, detail)."""
    cells = "".join(
        f'<div class="stat"><b>{_text(v)}</b><span>{_text(k)}</span><small>{_text(d)}</small></div>'
        for v, k, d in items
    )
    _html(f'<div class="stats">{cells}</div>')


def share_bars(users: pd.DataFrame, limit: int = 10) -> None:
    if users.empty:
        st.info("No participant messages match these filters.")
        return
    top = users.head(limit)
    peak = max(int(top["message_count"].max()), 1)
    rows = "".join(
        f'<div class="share"><span class="who" title="{_text(r.user)}">{_text(r.user)}</span>'
        f'<div class="track"><div class="fill" style="width:{r.message_count / peak * 100:.1f}%"></div></div>'
        f'<span class="num">{r.message_count:,} &middot; {r.percentage:.0f}%</span></div>'
        for r in top.itertuples()
    )
    _html(rows)


def thread(messages: pd.DataFrame, text_col: str = "message") -> None:
    bubbles = ""
    for _, r in messages.iterrows():
        when = r["datetime"].strftime("%d %b %Y, %H:%M") if pd.notna(r["datetime"]) else ""
        bubbles += (
            f'<div class="bubble"><strong>{_text(r["user"])}</strong>'
            f'<p>{_text(r[text_col])}</p><time>{when}</time></div>'
        )
    _html(f'<div class="thread">{bubbles}</div>')


def facts(rows: list[tuple[str, str]]) -> None:
    body = "".join(f"<div><dt>{_text(k)}</dt><dd>{_text(v)}</dd></div>" for k, v in rows)
    _html(f'<dl class="facts">{body}</dl>')
