import pandas as pd
import plotly.express as px
import streamlit as st

from src import theme as T

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def render(df: pd.DataFrame):
    T.header("Who visits Indonesia, and how much do they enjoy it?",
             "Visits to 30 attractions in Bali, Malang and Yogyakarta, 2013-2022. Use the filters in the sidebar to focus on a period, traveller type or source market.")
    if df.empty:
        st.warning("No visits match the current filters.")
        return

    c = st.columns(5)
    T.kpi(c[0], "Recorded visits", f"{len(df):,}", "one row per attraction review")
    T.kpi(c[1], "Travellers", f"{df.UserId.nunique():,}", f"{df.groupby('UserId').size().gt(1).mean():.0%} visited more than one attraction", "gold")
    T.kpi(c[2], "Average rating", f"{df.Rating.mean():.2f} / 5", f"{(df.Rating >= 4).mean():.0%} of visits rated 4 or 5", "teal")
    T.kpi(c[3], "Source countries", f"{df.Country.nunique()}", f"across {df.Continent.nunique()} continents")
    T.kpi(c[4], "Attractions", f"{df.Attraction.nunique()}", f"in {df.Destination.nunique()} destinations", "gold")

    T.section("Where visitors come from", "The map is the quickest way to see which markets matter most.")
    metric = st.segmented_control("Map shows", ["Visits", "Average rating"], default="Visits", label_visibility="collapsed")
    g = df.groupby("Country").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reset_index()
    g = g[g.Visits >= (1 if metric == "Visits" else 20)]
    col = "Visits" if metric == "Visits" else "Rating"
    fig = px.choropleth(g, locations="Country", locationmode="country names", color=col, hover_name="Country",
                        hover_data={"Visits": ":,", "Rating": ":.2f", "Country": False},
                        color_continuous_scale=T.SCALE if col == "Visits" else [[0, "#FBE9C4"], [1, T.INDIGO]],
                        range_color=None if col == "Visits" else (g.Rating.quantile(.02), g.Rating.max()))
    fig.update_geos(showframe=False, showcoastlines=False, bgcolor="rgba(0,0,0,0)", landcolor="#ECEEF6",
                    projection_type="natural earth", showcountries=True, countrycolor="#FFFFFF")
    fig.update_layout(coloraxis_colorbar=dict(title="", thickness=10, len=0.6), margin=dict(l=0, r=0, t=0, b=0))
    T.plot(fig, 430)
    if metric == "Average rating":
        st.caption("Only countries with at least 20 visits are shown, so a handful of reviews cannot distort the picture.")

    l, r = st.columns(2)
    with l:
        T.section("Visits per year, by travel companion")
        y = df.groupby(["VisitYear", "VisitMode"]).size().reset_index(name="Visits")
        fig = px.bar(y, x="VisitYear", y="Visits", color="VisitMode", color_discrete_map=T.MODE_COLORS)
        fig.update_xaxes(dtick=1, title="")
        T.plot(fig, 340)
    with r:
        T.section("Most visited attractions", "Bar colour shows the average rating.")
        a = df.groupby("Attraction").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reset_index()
        a = a.sort_values("Visits").tail(12)
        fig = px.bar(a, x="Visits", y="Attraction", orientation="h", color="Rating",
                     color_continuous_scale=[[0, "#F2D58A"], [1, T.INDIGO]], range_color=(3.4, 4.7))
        fig.update_yaxes(title="")
        fig.update_layout(coloraxis_colorbar=dict(title="", thickness=10))
        T.plot(fig, 340)

    l, r = st.columns([3, 2])
    with l:
        T.section("When people travel", "Visits by month and year. Darker means busier.")
        h = df.groupby(["VisitYear", "VisitMonth"]).size().unstack(fill_value=0).reindex(columns=range(1, 13), fill_value=0)
        fig = px.imshow(h.values, x=MONTHS, y=h.index.astype(str), color_continuous_scale=T.SCALE, aspect="auto")
        fig.update_layout(coloraxis_showscale=False)
        T.plot(fig, 340)
    with r:
        T.section("Travel companion mix")
        m = df.VisitMode.value_counts(normalize=True).rename_axis("Mode").reset_index(name="Share")
        fig = px.bar(m.sort_values("Share"), x="Share", y="Mode", orientation="h", color="Mode",
                     color_discrete_map=T.MODE_COLORS, text=m.sort_values("Share").Share.map("{:.0%}".format))
        fig.update_layout(showlegend=False)
        fig.update_xaxes(tickformat=".0%", title="")
        fig.update_yaxes(title="")
        T.plot(fig, 340)
