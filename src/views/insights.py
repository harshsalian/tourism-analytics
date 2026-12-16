import pandas as pd
import plotly.express as px
import streamlit as st

from src import theme as T

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def render(df: pd.DataFrame):
    T.header("What to do with this", "Findings and suggested actions, calculated from all visits (sidebar filters are not applied here).")

    m = df.groupby("VisitMonth").size()
    peak, low = m.idxmax(), m.idxmin()
    cont = df.Continent.value_counts(normalize=True)
    att = df.groupby("Attraction").agg(n=("Rating", "size"), r=("Rating", "mean"), low=("Rating", lambda x: (x <= 2).mean())).reset_index()
    big = att[att.n >= 300].sort_values("r")
    rep = df.groupby("UserId").agg(n=("Rating", "size"), r=("Rating", "mean"))
    mode_n = df.VisitMode.value_counts(normalize=True)
    yr = df.groupby("VisitYear").size()

    T.section("Headlines")
    T.insight(f"{cont.index[0]} and {cont.index[1]} supply {cont.iloc[:2].sum():.0%} of visits",
              f"Marketing spend and language support should follow these markets; {cont.index[-1]} contributes only {cont.iloc[-1]:.1%}, which makes it the largest untapped market if growth is the goal.")
    T.insight(f"{MONTHS[peak - 1]} is the busiest month, {MONTHS[low - 1]} the quietest",
              f"{MONTHS[peak - 1]} sees {m[peak] / m[low]:.1f} times the visits of {MONTHS[low - 1]}. Staff and cap crowding for the peak; use targeted offers to fill the low season.")
    T.insight(f"{big.iloc[0].Attraction} has the weakest rating among busy sites ({big.iloc[0].r:.2f})",
              f"{big.iloc[0].low:.0%} of its visitors rate it 1 or 2 stars, against {(df.Rating <= 2).mean():.0%} overall. With {int(big.iloc[0].n):,} visits, fixing the cause is the highest-impact quality action.")
    T.insight(f"Couples ({mode_n.get('Couples', 0):.0%}) and families ({mode_n.get('Family', 0):.0%}) are the core audience",
              f"Business travellers are just {mode_n.get('Business', 0):.1%} of visits, so there is little reason to build business-travel products here.")
    T.insight("Repeat travellers rate differently from one-time visitors",
              f"Travellers with two or more reviews average {rep[rep.n > 1].r.mean():.2f}, one-time reviewers {rep[rep.n == 1].r.mean():.2f}. "
              f"{(rep.n > 1).mean():.0%} of travellers reviewed more than one attraction, which is the base for cross-selling a second visit.")
    if {2019, 2020, 2021, 2022} <= set(yr.index):
        T.insight("Recovery after 2020", f"Visits in 2022 are {yr[2022] / yr[2019]:.0%} of the 2019 level (2020: {yr[2020] / yr[2019]:.0%}, 2021: {yr[2021] / yr[2019]:.0%}).")

    T.section("Segment playbook", "What each travel companion group looks like.")
    rows = []
    for mode, g in df.groupby("VisitMode"):
        rows.append({"Segment": mode, "Share of visits": f"{len(g) / len(df):.1%}", "Avg rating": round(g.Rating.mean(), 2),
                     "Top source continent": g.Continent.value_counts().index[0],
                     "Favourite attraction type": g.AttractionType.value_counts().index[0],
                     "Peak month": MONTHS[g.VisitMonth.value_counts().index[0] - 1]})
    T.table(pd.DataFrame(rows))

    l, r = st.columns(2)
    with l:
        T.section("Attractions to protect and fix", "Attractions with 300+ visits, by average rating.")
        t = pd.concat([big.head(5), big.tail(5)]).drop_duplicates("Attraction")
        fig = px.bar(t, x="r", y="Attraction", orientation="h", color="r", color_continuous_scale=[[0, T.CLOVE], [.5, "#F2D58A"], [1, T.INDIGO]],
                     range_color=(3.4, 4.7))
        fig.update_xaxes(range=[3, 5], title="Average rating")
        fig.update_yaxes(title="")
        fig.update_layout(coloraxis_showscale=False)
        T.plot(fig, 380)
    with r:
        T.section("Source markets and their satisfaction")
        c = df.groupby("Continent").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reset_index()
        fig = px.scatter(c, x="Visits", y="Rating", size="Visits", text="Continent", size_max=50, color_discrete_sequence=[T.LAGOON])
        fig.update_traces(textposition="top center")
        fig.update_yaxes(range=[3.8, 4.5])
        T.plot(fig, 380)
    T.note("These are patterns in the data, not proven causes. A low rating tells you where to look; reviews or a site visit tell you why.")
