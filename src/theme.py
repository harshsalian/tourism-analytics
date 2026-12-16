"""Visual identity + small UI helpers.

Palette is taken from Indonesian ikat / batik dyes (indigo, turmeric, lagoon, clove) because every
attraction in the dataset is in Bali, Malang or Yogyakarta. Type is Plus Jakarta Sans, which was
designed in Jakarta.
"""
import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

INDIGO, TURMERIC, LAGOON, CLOVE = "#27357F", "#E9A820", "#2A9D9F", "#C4513B"
LILAC, SAGE, INK, MUTED, LINE, PAPER = "#8F8CD6", "#86AE86", "#1A1F3D", "#6A7094", "#E3E6F0", "#F5F6FA"
SEQ = [INDIGO, TURMERIC, LAGOON, CLOVE, LILAC, SAGE]
MODE_COLORS = {"Business": SAGE, "Couples": CLOVE, "Family": TURMERIC, "Friends": LAGOON, "Solo": INDIGO}
SCALE = [[0, "#F1F2FA"], [0.5, "#8F8CD6"], [1, INDIGO]]
FONT = "Plus Jakarta Sans, Segoe UI, sans-serif"

pio.templates["tourism"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, color=INK, size=13), colorway=SEQ,
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=8, r=8, t=44, b=8),
    title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
    xaxis=dict(gridcolor="#ECEEF6", zeroline=False, linecolor=LINE, ticks="outside", tickcolor=LINE),
    yaxis=dict(gridcolor="#ECEEF6", zeroline=False, linecolor=LINE),
    legend=dict(orientation="h", y=-0.18, x=0, title_text=""),
    hoverlabel=dict(bgcolor="white", font_family=FONT),
))
pio.templates.default = "tourism"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea {{ font-family: {FONT} !important; }}
.stApp {{ background: {PAPER}; color: {INK}; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1280px; }}
h1, h2, h3 {{ letter-spacing: -0.02em; color: {INK}; }}

section[data-testid="stSidebar"] {{ background: {INDIGO}; }}
section[data-testid="stSidebar"] * {{ color: #E9EBFA; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.14); }}
section[data-testid="stSidebar"] [data-baseweb="select"] > div, section[data-testid="stSidebar"] input {{
    background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.18); }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: .5rem .75rem; border-radius: 10px; margin-bottom: 2px; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,.08); }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {TURMERIC}; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {{ color: {INK}; font-weight: 700; }}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
.brand {{ font-weight: 800; font-size: 1.25rem; line-height: 1.15; letter-spacing: -0.02em; margin: .25rem 0 .2rem; }}
.brand-sub {{ font-size: .8rem; opacity: .75; margin-bottom: 1rem; }}

.page-title {{ font-size: 2.1rem; font-weight: 800; letter-spacing: -0.03em; margin: 0; line-height: 1.1; }}
.page-sub {{ color: {MUTED}; font-size: 1rem; margin: .4rem 0 1.4rem; max-width: 70ch; }}
.sec {{ font-size: 1.05rem; font-weight: 700; margin: 1.6rem 0 .1rem; }}
.sec-sub {{ color: {MUTED}; font-size: .88rem; margin-bottom: .5rem; }}

.kpi {{ background: #fff; border: 1px solid {LINE}; border-top: 3px solid {INDIGO}; border-radius: 10px; padding: .9rem 1rem; height: 100%; }}
.kpi.gold {{ border-top-color: {TURMERIC}; }} .kpi.teal {{ border-top-color: {LAGOON}; }}
.kpi .v {{ font-size: 1.85rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; }}
.kpi .l {{ color: {MUTED}; font-size: .82rem; font-weight: 600; margin-top: .15rem; }}
.kpi .s {{ color: {MUTED}; font-size: .76rem; margin-top: .35rem; }}

.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: 1rem 1.15rem; margin-bottom: .75rem; }}
.rec {{ display: flex; gap: 1rem; align-items: center; }}
.rec .rank {{ font-size: 1.6rem; font-weight: 800; color: {INDIGO}; min-width: 2.2rem; }}
.rec.top {{ border-left: 5px solid {TURMERIC}; }}
.rec .name {{ font-weight: 700; font-size: 1.05rem; }}
.rec .why {{ color: {MUTED}; font-size: .85rem; margin-top: .15rem; }}
.rec .score {{ margin-left: auto; text-align: right; min-width: 7rem; }}
.rec .score b {{ font-size: 1.25rem; }}
.pill {{ display: inline-block; background: #EEF0FA; color: {INDIGO}; border-radius: 99px; padding: .1rem .6rem; font-size: .75rem; font-weight: 600; margin-right: .3rem; }}
.pill.gold {{ background: #FCF0D2; color: #8A5E00; }}
.note {{ background: #FFF8E6; border: 1px solid #F2DFA8; border-radius: 10px; padding: .75rem 1rem; font-size: .9rem; }}
.insight {{ background: #fff; border: 1px solid {LINE}; border-left: 4px solid {LAGOON}; border-radius: 10px; padding: .85rem 1.1rem; margin-bottom: .6rem; }}
.insight b.h {{ display: block; margin-bottom: .15rem; }}
.result {{ background: {INDIGO}; color: #fff; border-radius: 14px; padding: 1.3rem 1.5rem; }}
.result .k {{ font-size: .85rem; opacity: .8; }} .result .big {{ font-size: 2.4rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; }}

button[data-baseweb="tab"] {{ font-weight: 600; }}
div[data-testid="stForm"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button {{ background: {INDIGO}; border: none; color: #fff; font-weight: 700; border-radius: 10px; }}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {{ background: #1B2760; color: #fff; }}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def header(title, sub=""):
    st.markdown(f'<h1 class="page-title">{esc(title)}</h1><p class="page-sub">{esc(sub)}</p>', unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f'<div class="sec">{esc(title)}</div>' + (f'<div class="sec-sub">{esc(sub)}</div>' if sub else ""),
                unsafe_allow_html=True)


def kpi(col, label, value, sub="", tone=""):
    col.markdown(f'<div class="kpi {tone}"><div class="v">{esc(value)}</div><div class="l">{esc(label)}</div>'
                 f'<div class="s">{esc(sub)}</div></div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def insight(head, body):
    st.markdown(f'<div class="insight"><b class="h">{esc(head)}</b>{esc(body)}</div>', unsafe_allow_html=True)


def plot(fig, height=360, **kw):
    fig.update_layout(height=height)
    try:
        st.plotly_chart(fig, width="stretch", **kw)
    except TypeError:                      # older Streamlit versions
        st.plotly_chart(fig, use_container_width=True, **kw)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)
