import numpy as np
import pandas as pd
import streamlit as st

from src import ml
from src import theme as T

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _z(a):
    a = np.asarray(a, float)
    return (a - a.mean()) / (a.std() or 1)


def _cards(res: pd.DataFrame, n=8):
    for i, (_, r) in enumerate(res.head(n).iterrows(), 1):
        st.markdown(
            f'<div class="card rec {"top" if i <= 3 else ""}"><div class="rank">{i}</div><div><div class="name">{T.esc(r["Attraction"])}</div>'
            f'<span class="pill">{T.esc(r["AttractionType"])}</span><span class="pill">{T.esc(r["Destination"])}</span>'
            f'<div class="why">{T.esc(r["Why"])}</div></div>'
            f'<div class="score"><b>{r["Match"]:.0f}%</b> match<br><span class="why">expected rating {r["Expected rating"]:.1f}</span></div></div>',
            unsafe_allow_html=True)


def _score(rec, comps: dict, weights: dict, why: dict, exclude, pred):
    w = {k: v for k, v in weights.items() if k in comps}
    tot = sum(w.values())
    z = sum(w[k] / tot * _z(comps[k]) for k in w)
    res = rec.items[["Attraction", "AttractionType", "Destination"]].copy()
    res["Match"] = 100 / (1 + np.exp(-1.3 * z))
    pr = pred.set_index("Attraction")["Expected rating"]
    res["Expected rating"] = res.Attraction.map(pr).values
    contrib = pd.DataFrame({k: w[k] / tot * _z(comps[k]) for k in w})
    best = contrib.idxmax(axis=1)
    res["Why"] = [why[k](res.iloc[i]) for i, k in enumerate(best)]
    res = res[~res.Attraction.isin(exclude)].sort_values("Match", ascending=False)
    return res


def render(master, items, catalogue, geo, models, rec):
    T.header("Where should this traveller go next?",
             "Ranked suggestions from visitor ratings, similar travellers and stated interests. Choose a new visitor or look up an existing traveller.")
    who = st.segmented_control("Traveller", ["New visitor", "Returning visitor"], default="New visitor", label_visibility="collapsed")
    interest_cats = []

    if who == "New visitor":
        with st.container(border=True):
            a, b, c, d = st.columns(4)
            conts = sorted(geo.Continent.unique())
            continent = a.selectbox("Home continent", conts, index=conts.index("Asia") if "Asia" in conts else 0)
            country = b.selectbox("Home country", sorted(geo[geo.Continent == continent].Country))
            mode = c.selectbox("Travelling as", ml.MODES, index=1)
            month = d.selectbox("Travel month", MONTHS, index=6)
            e, f = st.columns(2)
            types = sorted(items.AttractionType.unique())
            liked = e.multiselect("Interests", types, default=["Beaches"], help="Types of place they enjoy.")
            visited = f.multiselect("Already visited (optional)", sorted(items.Attraction))
            ratings = {}
            if visited:
                cols = st.columns(min(4, len(visited)))
                for i, v in enumerate(visited):
                    ratings[v] = cols[i % len(cols)].select_slider(v, [1, 2, 3, 4, 5], 4, key=f"rv_{v}")
        row = geo[geo.Country == country].iloc[0]
        prof = {"Continent": continent, "Region": row.Region, "Country": country, "Attraction": items.Attraction.iloc[0],
                "VisitYear": 2023, "VisitMonth": MONTHS.index(month) + 1, "VisitMode": mode}
        seg = rec.segment_table(continent, mode)
        vec = rec.vector_from_dict(ratings)[None, :]
        comps = {"rating": ml.predict_rating_all(models, items, prof).set_index("Attraction").loc[rec.names, "Expected rating"].values,
                 "seg": 0.5 * _z(seg.seg_rating.values) + 0.5 * _z(np.log1p(seg.seg_n.values))}
        weights = {"rating": .35, "seg": .30, "interest": .25, "cf": .10}
        type_match = rec.items["AttractionType"].isin(liked).astype(float).values
        if liked or ratings:
            comps["interest"] = type_match + (rec.content_scores(vec)[0] if ratings else 0)
        if ratings:
            comps["cf"] = rec.cf(vec)[0][0]
        why = {"rating": lambda r: f"Likely to be rated {r['Expected rating']:.1f} on a {mode.lower()} trip from {country}",
               "seg": lambda r: f"Popular with {mode.lower()} travellers from {continent}",
               "interest": lambda r: f"Matches the interest in {r['AttractionType'].lower()}" if r["AttractionType"] in liked else "Similar to places they rated highly",
               "cf": lambda r: "Liked by travellers who rated the same places similarly"}
        res = _score(rec, comps, weights, why, set(visited), ml.predict_rating_all(models, items, prof))
        interest_cats, home = liked, continent
    else:
        counts = master.groupby("UserId").size()
        multi = counts[counts >= 2].sort_values(ascending=False)
        uid = st.number_input("User ID", min_value=0, value=int(multi.index[0]), step=1,
                              help=f"{len(multi):,} travellers have two or more visits. Example IDs: " + ", ".join(map(str, multi.index[:5])))
        h = master[master.UserId == uid].sort_values(["VisitYear", "VisitMonth"])
        if h.empty:
            st.warning("No traveller with that ID. Try one of the example IDs above.")
            return
        T.section("Visit history")
        T.table(h[["VisitYear", "MonthName", "Attraction", "AttractionType", "VisitMode", "Rating"]].rename(
            columns={"VisitYear": "Year", "MonthName": "Month", "AttractionType": "Type", "VisitMode": "Travelled as"}))
        last, shares = h.iloc[-1], h.VisitMode.value_counts(normalize=True)
        prof = {"Continent": last.Continent, "Region": last.Region, "Country": last.Country, "Attraction": last.Attraction,
                "VisitYear": int(last.VisitYear), "VisitMonth": int(last.VisitMonth), "VisitMode": shares.index[0],
                "prior_visits": len(h), "prior_avg_rating": h.Rating.mean()}
        for m in ml.MODES:
            prof[f"prior_share_{m}"] = float(shares.get(m, 0))
        vec = rec.user_vector(uid)[None, :]
        dev = rec.cf(vec)[0][0]
        comps = {"rating": ml.predict_rating_all(models, items, prof).set_index("Attraction").loc[rec.names, "Expected rating"].values,
                 "pop": 0.5 * _z(rec.pop_cnt) + 0.5 * _z(rec.pop), "cf": dev, "interest": rec.content_scores(vec)[0]}
        weights = {"rating": .30, "pop": .30, "interest": .25, "cf": .15}
        why = {"rating": lambda r: f"Expected to suit this traveller (about {r['Expected rating']:.1f} stars)",
               "pop": lambda r: "One of the most visited and best rated attractions overall",
               "interest": lambda r: "Similar to places this traveller already rated highly",
               "cf": lambda r: "Liked by travellers with a similar rating history"}
        res = _score(rec, comps, weights, why, set(h.Attraction), ml.predict_rating_all(models, items, prof))
        home = last.Continent
        top_types = h.sort_values("Rating", ascending=False).AttractionType.head(2).tolist()
        interest_cats = top_types

    T.section("Recommended for them")
    if res.empty:
        st.info("This traveller has already visited every attraction we have reviews for.")
    else:
        _cards(res)
    T.note("Match is a blend of the traveller's expected rating (regression model), what similar travellers visit and enjoy, and the "
           "traveller's own interests or history. It ranks attractions against each other; it is not a probability.")

    with st.expander("Explore beyond the 30 reviewed attractions"):
        st.caption("The additional catalogue has 1,698 attractions worldwide. None of the new ones have visitor reviews yet, so these are matched on type and place only.")
        tcat = dict(zip(items.AttractionType, items.Category))
        a, b = st.columns(2)
        cont = b.selectbox("Continent", ["All"] + sorted(catalogue.Continent.unique()))
        cats = a.multiselect("Category", sorted(catalogue.Category.unique()),
                             default=sorted({tcat[t] for t in interest_cats if t in tcat}))
        c = catalogue[~catalogue.HasReviews]
        if cont != "All":
            c = c[c.Continent == cont]
        if cats:
            c = c[c.Category.isin(cats)]
        T.table(c[["Attraction", "Category", "Destination", "Country", "Continent"]].head(300))
        st.caption(f"{len(c):,} matching attractions" + (" (first 300 shown)." if len(c) > 300 else "."))
