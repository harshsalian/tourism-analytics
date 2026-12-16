import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

from src import theme as T

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    return chi2, p, float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))


def render(df: pd.DataFrame):
    T.header("Explore the data", "Slice the visits by traveller, attraction, travel companion and rating. Filters in the sidebar apply to every tab.")
    if df.empty:
        st.warning("No visits match the current filters.")
        return
    t1, t2, t3, t4 = st.tabs(["Travellers", "Attractions", "Travel companions", "Ratings"])

    with t1:
        l, r = st.columns(2)
        with l:
            T.section("Visits by continent, region and country", "Click a block to zoom in.")
            fig = px.treemap(df.assign(All="All visitors"), path=["All", "Continent", "Region", "Country"],
                             color="Continent", color_discrete_sequence=T.SEQ)
            fig.update_traces(root_color="#F5F6FA", hovertemplate="%{label}: %{value:,} visits<extra></extra>")
            T.plot(fig, 420)
        with r:
            T.section("Top source countries")
            c = df.groupby("Country").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).sort_values("Visits").tail(15).reset_index()
            fig = px.bar(c, x="Visits", y="Country", orientation="h", color="Rating",
                         color_continuous_scale=[[0, "#F2D58A"], [1, T.INDIGO]])
            fig.update_yaxes(title="")
            fig.update_layout(coloraxis_colorbar=dict(title="", thickness=10))
            T.plot(fig, 420)
        T.section("Repeat travellers", "How many attractions each traveller reviewed.")
        n = df.groupby("UserId").size().clip(upper=6).value_counts().sort_index().reset_index()
        n.columns = ["Attractions visited", "Travellers"]
        n["Attractions visited"] = n["Attractions visited"].astype(str).replace({"6": "6+"})
        T.plot(px.bar(n, x="Attractions visited", y="Travellers", color_discrete_sequence=[T.LAGOON]), 280)

    with t2:
        T.section("Popularity versus satisfaction by attraction type", "Bubble size = number of visits.")
        a = df.groupby("AttractionType").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reset_index()
        fig = px.scatter(a, x="Visits", y="Rating", size="Visits", text="AttractionType", size_max=46, color_discrete_sequence=[T.INDIGO])
        fig.update_traces(textposition="top center", marker=dict(opacity=.75))
        fig.update_xaxes(type="log", title="Visits (log scale)")
        T.plot(fig, 420)
        l, r = st.columns(2)
        with l:
            T.section("Rating distribution by destination")
            d = df.groupby(["Destination", "Rating"]).size().reset_index(name="n")
            d["Share"] = d.n / d.groupby("Destination").n.transform("sum")
            fig = px.bar(d, x="Destination", y="Share", color=d.Rating.astype(str),
                         color_discrete_sequence=["#C4513B", "#E58B6B", "#F2D58A", "#8DC4C5", T.INDIGO])
            fig.update_yaxes(tickformat=".0%", title="")
            T.plot(fig, 330)
        with r:
            T.section("Average rating by attraction", "Lowest to highest.")
            a = df.groupby("Attraction").agg(Rating=("Rating", "mean"), n=("Rating", "size")).reset_index()
            a = a[a.n >= 30].sort_values("Rating")
            fig = px.bar(a, x="Rating", y="Attraction", orientation="h", color_discrete_sequence=[T.LAGOON])
            fig.update_xaxes(range=[3, 5])
            fig.update_yaxes(title="")
            T.plot(fig, 330)
        st.caption("Attractions with fewer than 30 visits are left out of the ranking.")

    with t3:
        l, r = st.columns(2)
        with l:
            T.section("Travel companion by continent", "Share of each continent's visits.")
            ct = pd.crosstab(df.Continent, df.VisitMode, normalize="index")
            fig = px.imshow(ct.values, x=ct.columns, y=ct.index, color_continuous_scale=T.SCALE, text_auto=".0%", aspect="auto")
            fig.update_layout(coloraxis_showscale=False)
            T.plot(fig, 320)
        with r:
            T.section("Travel companion by attraction type", "Share of each type's visits.")
            ct = pd.crosstab(df.AttractionType, df.VisitMode, normalize="index")
            fig = px.imshow(ct.values, x=ct.columns, y=ct.index, color_continuous_scale=T.SCALE, text_auto=".0%", aspect="auto")
            fig.update_layout(coloraxis_showscale=False)
            T.plot(fig, 320)
        T.section("Travel companion through the year")
        m = pd.crosstab(df.VisitMonth, df.VisitMode, normalize="index").reset_index().melt("VisitMonth", value_name="Share")
        m["Month"] = m.VisitMonth.map(lambda x: MONTHS[x - 1])
        fig = px.area(m, x="Month", y="Share", color="VisitMode", color_discrete_map=T.MODE_COLORS)
        fig.update_yaxes(tickformat=".0%", title="")
        fig.update_xaxes(title="")
        T.plot(fig, 300)
        T.section("Is the pattern real?", "Chi-square test of independence between travel companion and each factor.")
        rows = []
        for f in ["Continent", "AttractionType", "VisitMonth"]:
            chi2, p, v = cramers_v(df[f], df["VisitMode"])
            rows.append({"Factor": f.replace("VisitMonth", "Month").replace("AttractionType", "Attraction type"),
                         "Chi-square": round(chi2, 1), "p-value": "< 0.001" if p < .001 else f"{p:.3f}",
                         "Strength (Cramér's V)": round(v, 3)})
        T.table(pd.DataFrame(rows))
        st.caption("Cramér's V runs from 0 (no link) to 1 (perfect link). Values under 0.1 are weak even when the p-value is tiny, "
                   "because with this many visits almost any difference is 'significant'.")

    with t4:
        l, r = st.columns(2)
        with l:
            T.section("Rating by travel companion")
            g = df.groupby("VisitMode").Rating.agg(["mean", "size"]).reset_index()
            fig = px.bar(g, x="VisitMode", y="mean", color="VisitMode", color_discrete_map=T.MODE_COLORS, text=g["mean"].round(2))
            fig.update_yaxes(range=[3, 5], title="Average rating")
            fig.update_xaxes(title="")
            fig.update_layout(showlegend=False)
            T.plot(fig, 320)
        with r:
            T.section("Average rating over time")
            y = df.groupby("VisitYear").Rating.mean().reset_index()
            fig = px.line(y, x="VisitYear", y="Rating", markers=True, color_discrete_sequence=[T.INDIGO])
            fig.update_yaxes(range=[3.5, 4.8])
            fig.update_xaxes(dtick=1, title="")
            T.plot(fig, 320)
        T.section("Do ratings differ between groups?", "Kruskal-Wallis test, which does not assume ratings are normally distributed.")
        rows = []
        for f in ["VisitMode", "Continent", "Attraction", "AttractionType"]:
            groups = [g.Rating.values for _, g in df.groupby(f) if len(g) >= 10]
            h, p = stats.kruskal(*groups)
            eps = (h - len(groups) + 1) / (len(df) - len(groups))
            rows.append({"Factor": f.replace("AttractionType", "Attraction type"), "H statistic": round(h, 1),
                         "p-value": "< 0.001" if p < .001 else f"{p:.3f}", "Effect size (epsilon²)": round(max(eps, 0), 3)})
        T.table(pd.DataFrame(rows))
        st.caption("Which attraction a traveller visits explains far more of the rating than who they are or where they come from.")
