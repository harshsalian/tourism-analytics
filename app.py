"""Tourism Experience Analytics - Streamlit dashboard.   Run:  streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🌴", layout="wide")

from src import ml, recsys, theme as T  # noqa: E402
from src.views import explore, insights, lab, overview, predict, recommend  # noqa: E402

PROC = Path(__file__).parent / "data" / "processed"
T.inject()


@st.cache_data(show_spinner="Loading data...")
def load_data():
    return {n: pd.read_parquet(PROC / f"{n}.parquet") for n in ["master", "items", "catalogue", "geo"]}


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    return ml.load_models()


@st.cache_resource(show_spinner="Preparing recommender...")
def load_rec(_m, _i):
    return recsys.Recommender(_m, _i)


D = load_data()
master = D["master"]
PAGES = ["Overview", "Explore", "Predict", "Recommend", "Insights", "Model lab"]

with st.sidebar:
    st.markdown('<div class="brand">Tourism Experience<br>Analytics</div><div class="brand-sub">Bali, Malang and Yogyakarta, 2013-2022</div>', unsafe_allow_html=True)
    page = st.radio("Page", PAGES, label_visibility="collapsed")
    st.divider()
    df = master
    if page in ("Overview", "Explore"):
        st.markdown("**Filters**")
        y0, y1 = int(master.VisitYear.min()), int(master.VisitYear.max())
        yrs = st.slider("Years", y0, y1, (y0, y1))
        modes = st.multiselect("Travel companion", sorted(master.VisitMode.unique()))
        conts = st.multiselect("Home continent", sorted(master.Continent.unique()))
        df = master[master.VisitYear.between(*yrs)]
        if modes:
            df = df[df.VisitMode.isin(modes)]
        if conts:
            df = df[df.Continent.isin(conts)]
        st.caption(f"{len(df):,} of {len(master):,} visits")

if page == "Overview":
    overview.render(df)
elif page == "Explore":
    explore.render(df)
elif page == "Predict":
    predict.render(D["geo"], D["items"], load_models())
elif page == "Recommend":
    recommend.render(master, D["items"], D["catalogue"], D["geo"], load_models(), load_rec(master, D["items"]))
elif page == "Insights":
    insights.render(master)
else:
    lab.render()
