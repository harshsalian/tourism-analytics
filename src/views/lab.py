import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src import ml, recsys
from src import theme as T

PROC = Path(__file__).resolve().parents[2] / "data" / "processed"


def _bar(df, col, title, hi=True):
    d = df.reset_index().rename(columns={"index": "Model"})
    d.columns = ["Model"] + list(d.columns[1:])
    fig = px.bar(d.sort_values(col, ascending=not hi), x=col, y="Model", orientation="h", color_discrete_sequence=[T.INDIGO],
                 text=d.sort_values(col, ascending=not hi)[col].round(3))
    fig.update_layout(title=title)
    fig.update_yaxes(title="")
    return fig


def _imp(d, title, n=8):
    s = pd.Series(d).head(n).iloc[::-1].reset_index()
    s.columns = ["Feature", "Importance"]
    fig = px.bar(s, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[T.TURMERIC])
    fig.update_layout(title=title)
    fig.update_yaxes(title="")
    return fig


def render():
    T.header("Model lab", "How the models were built, how they compare and how far to trust them. All scores are on travellers the models never saw.")
    mt, rs = ml.load_metrics(), recsys.load_eval()
    if not mt:
        st.warning("Run `python train_models.py` to generate the evaluation results.")
        return
    t1, t2, t3, t4 = st.tabs(["Rating prediction", "Visit mode prediction", "Recommender", "Data cleaning"])
    sp = mt["split"]

    with t1:
        st.caption(f"Regression. Trained on {sp['train_rows']:,} visits from {sp['train_users']:,} travellers, tested on {sp['test_rows']:,} visits from {sp['test_users']:,} other travellers.")
        r = pd.DataFrame(mt["regression"]).T
        T.table(r.reset_index().rename(columns={"index": "Model"}).round(3))
        l, rr = st.columns(2)
        with l:
            T.plot(_bar(r, "R2", "R² (higher is better)"), 280)
        with rr:
            T.plot(_imp(mt["regression_importance"], "What drives the prediction"), 280)
        b = mt["regression"][mt["best_regression"]]
        T.note(f"<b>Reading this:</b> {mt['best_regression']} is deployed. It beats the 'always predict the average' baseline "
               f"(RMSE {b['RMSE']:.2f} vs {mt['regression']['Mean baseline']['RMSE']:.2f}) but R² is only {b['R2']:.2f}. Most of what decides a rating, such as the weather that day or a "
               f"queue, is not in the data. The strongest signals are how well the attraction is rated overall and how generous the traveller has been before.")

    with t2:
        c = pd.DataFrame(mt["classification"]).T
        T.table(c.reset_index().rename(columns={"index": "Model"}).round(3))
        l, rr = st.columns(2)
        with l:
            T.plot(_bar(c, "F1", "Weighted F1 (higher is better)"), 300)
        with rr:
            T.plot(_imp(mt["classification_importance"], "What drives the prediction"), 300)
        l, rr = st.columns(2)
        with l:
            cm = mt["confusion"]
            fig = px.imshow(cm["matrix"], x=cm["labels"], y=cm["labels"], text_auto=".0%", color_continuous_scale=T.SCALE,
                            labels=dict(x="Predicted", y="Actual"), title="Confusion matrix (share of each actual mode)")
            fig.update_layout(coloraxis_showscale=False)
            T.plot(fig, 380)
        with rr:
            st.markdown("**Per-mode results**")
            T.table(pd.DataFrame(mt["per_class"]).T.reset_index().rename(columns={"index": "Mode"}).round(2))
            h = mt["history_split"]
            st.markdown("**Accuracy by what we know about the traveller**")
            T.table(pd.DataFrame(h).T.reset_index().rename(columns={"index": "Traveller"}).round(3))
        T.note(f"<b>Reading this:</b> {mt['best_classification']} is deployed. Guessing the most common mode would be right {mt['majority_share']:.0%} of the time. "
               "The model is clearly better, but almost all of the gain comes from the traveller's earlier trips; from location and month alone it is only modestly better. "
               "'Business' (about 1% of visits) is the hardest mode to find; the balanced variant trades overall accuracy for catching more of the small groups.")

    with t3:
        st.caption(f"Offline test: for {rs['test_users']:,} travellers one visit was hidden and the engines had to bring it back. Random guessing would place it in the top 5 "
                   f"{rs['random_hit5']:.0%} of the time.")
        l, rr = st.columns(2)
        with l:
            st.markdown("**Predicting the rating** (lower error is better)")
            T.table(pd.DataFrame(rs["rating"]).T.reset_index().rename(columns={"index": "Method"}).round(3))
        with rr:
            st.markdown("**Ranking what they visit** (higher is better)")
            T.table(pd.DataFrame(rs["ranking"]).T.reset_index().rename(columns={"index": "Method"}).round(3))
        T.note("<b>Reading this:</b> visits are concentrated on a few attractions, so plain popularity is a very strong baseline for 'what will they visit'. "
               "Collaborative filtering has little to work with: there are only 30 attractions and the typical traveller reviewed 1 or 2. "
               "The app therefore blends popularity, the traveller's interests and the rating model, which keeps suggestions relevant while still personal. "
               "With more attractions reviewed per traveller, collaborative filtering would improve.")

    with t4:
        lg = json.loads((PROC / "cleaning_log.json").read_text())
        s = lg["summary"]
        st.caption(f"{s['raw_transactions']:,} raw transactions became {s['clean_transactions']:,} clean rows: {s['users']:,} travellers, {s['attractions']} reviewed attractions, {s['catalogue']:,} catalogue attractions.")
        T.table(pd.DataFrame(lg["steps"]))
