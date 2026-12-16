import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src import ml
from src import theme as T

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PLAY = {
    "Business": "Short, weekday-friendly itineraries, fast booking and reliable transport.",
    "Couples": "Romantic, scenic experiences: sunset spots, private tours, spa and dining packages.",
    "Family": "Family bundles, child-friendly activities, flexible group tickets and rest stops.",
    "Friends": "Group discounts, adventure and nightlife add-ons, shareable photo spots.",
    "Solo": "Flexible, safe, social options: small-group tours, hostels, easy local transport.",
}


def render(geo, items, models):
    T.header("Predict a visit", "Enter what you know about a traveller and a plan. The models estimate which travel companion "
             "they are most likely to come with, and how much they will rate an attraction.")
    mt = ml.load_metrics()

    with st.container(border=True):
        a, b, c, d = st.columns(4)
        continent = a.selectbox("Home continent", sorted(geo.Continent.unique()), index=sorted(geo.Continent.unique()).index("Europe") if "Europe" in set(geo.Continent) else 0)
        countries = sorted(geo[geo.Continent == continent].Country)
        country = b.selectbox("Home country", countries)
        attraction = c.selectbox("Attraction", sorted(items.Attraction), index=sorted(items.Attraction).index("Sacred Monkey Forest Sanctuary"))
        month = d.selectbox("Travel month", MONTHS, index=6)
        e, f, g = st.columns([1, 1, 2])
        year = e.number_input("Travel year", 2013, 2035, 2023)
        mode = f.selectbox("Travel companion (rating model)", ml.MODES, index=1,
                           help="Used by the rating prediction. The visit-mode prediction works this out itself.")
        with g.expander("Past trips (optional, improves the prediction)"):
            cols = st.columns(5)
            counts = {m: cols[i].number_input(m, 0, 20, 0, key=f"pc_{m}") for i, m in enumerate(ml.MODES)}
            n_prior = sum(counts.values())
            avg_prior = st.slider("Average rating they gave on past trips", 1.0, 5.0, 4.0, 0.5, disabled=n_prior == 0)

    row = geo[geo.Country == country].iloc[0]
    prof = {"Continent": continent, "Region": row.Region, "Country": country, "Attraction": attraction,
            "VisitYear": int(year), "VisitMonth": MONTHS.index(month) + 1, "VisitMode": mode, "prior_visits": n_prior,
            "prior_avg_rating": avg_prior if n_prior else np.nan}
    for m in ml.MODES:
        prof[f"prior_share_{m}"] = counts[m] / n_prior if n_prior else 0.0

    t1, t2 = st.tabs(["Travel companion", "Rating"])
    with t1:
        p = ml.predict_mode(models, items, prof)
        l, r = st.columns([2, 3])
        with l:
            st.markdown(f'<div class="result"><div class="k">Most likely travelling as</div><div class="big">{T.esc(p.index[0])}</div>'
                        f'<div class="k" style="margin-top:.5rem">{p.iloc[0]:.0%} likelihood. Next: {T.esc(p.index[1])} ({p.iloc[1]:.0%})</div></div>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="card" style="margin-top:.75rem"><b>Marketing move</b><br>{PLAY[p.index[0]]}</div>', unsafe_allow_html=True)
        with r:
            d = p.reset_index()
            d.columns = ["Mode", "Likelihood"]
            fig = px.bar(d.sort_values("Likelihood"), x="Likelihood", y="Mode", orientation="h", color="Mode",
                         color_discrete_map=T.MODE_COLORS, text=d.sort_values("Likelihood").Likelihood.map("{:.0%}".format))
            fig.update_layout(showlegend=False)
            fig.update_xaxes(tickformat=".0%", title="")
            fig.update_yaxes(title="")
            T.plot(fig, 270)
        h = mt.get("history_split", {})
        if h:
            st.caption(f"How far to trust this: on unseen travellers the model is right {h['No past visits']['Accuracy']:.0%} of the time "
                       f"with no past trips and {h['With past visits']['Accuracy']:.0%} when past trips are known "
                       f"(always guessing 'Couples' would be right {mt['majority_share']:.0%}). Adding past trips above moves the result.")
    with t2:
        r_ = ml.predict_rating(models, items, prof)
        avg = float(models["att_stats"].loc[attraction, "att_mean"])
        l, r = st.columns([2, 3])
        with l:
            st.markdown(f'<div class="result"><div class="k">Expected rating</div><div class="big">{r_:.2f} / 5</div>'
                        f'<div class="k" style="margin-top:.5rem">{attraction} averages {avg:.2f} across all visitors '
                        f'({r_ - avg:+.2f} for this traveller)</div></div>', unsafe_allow_html=True)
        with r:
            allr = ml.predict_rating_all(models, items, prof).sort_values("Expected rating")
            allr["sel"] = np.where(allr.Attraction == attraction, "Selected", "Other")
            fig = px.bar(allr, x="Expected rating", y="Attraction", orientation="h", color="sel",
                         color_discrete_map={"Selected": T.TURMERIC, "Other": T.INDIGO})
            fig.update_xaxes(range=[3, 5])
            fig.update_yaxes(title="", tickfont=dict(size=10))
            fig.update_layout(showlegend=False, title="Expected rating at every attraction for this traveller")
            T.plot(fig, 560)
        if mt:
            m = mt["regression"][mt["best_regression"]]
            st.caption(f"Ratings are hard to predict: the model explains about {m['R2']:.0%} of the variation (R² {m['R2']:.2f}) and is typically "
                       f"{m['MAE']:.2f} stars off. Use it to compare attractions, not as an exact forecast.")
