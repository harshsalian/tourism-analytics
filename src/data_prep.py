"""Data cleaning + preprocessing pipeline.

Reads the raw Excel files in data/raw, cleans them, joins them into one analysis-ready
dataset and writes the result to data/processed. Every cleaning step is logged so it can be
shown in the app (Model Lab -> Data cleaning).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Item.xlsx stores AttractionCityId 1/2/3 but these ids do NOT match City.xlsx (which lists
# Douala / South Region / N'Djamena for them). The attraction names and addresses make the
# real places obvious, so they are mapped explicitly.
DESTINATION = {1: "Bali", 2: "Malang", 3: "Yogyakarta"}

# Approximate grouping of the 17 detailed attraction types into the 5 broad categories used
# by the additional catalogue (Updated_Item.xlsx). Used for content-based matching.
TYPE_GROUP = {
    "Beaches": "Beach",
    "Ancient Ruins": "Temple", "Religious Sites": "Temple",
    "Historic Sites": "Museum", "History Museums": "Museum",
    "Speciality Museums": "Museum", "Ballets": "Museum",
    "Flea & Street Markets": "Market", "Neighborhoods": "Market",
    "Points of Interest & Landmarks": "Market",
    "National Parks": "Park", "Nature & Wildlife Areas": "Park", "Waterfalls": "Park",
    "Volcanos": "Park", "Caverns & Caves": "Park", "Water Parks": "Park", "Spas": "Park",
}


def _clean_text(s: pd.Series) -> pd.Series:
    s = s.astype(object).where(s.notna(), None)
    return s.map(lambda v: " ".join(str(v).split()) if v is not None else None)


def run() -> dict:
    PROC.mkdir(parents=True, exist_ok=True)
    log = []

    def note(step, detail, n=None):
        log.append({"Step": step, "What was done": detail, "Rows / values affected": n})

    tx = pd.read_excel(RAW / "Transaction.xlsx")
    us = pd.read_excel(RAW / "User.xlsx")
    city = pd.read_excel(RAW / "City.xlsx")
    country = pd.read_excel(RAW / "Country.xlsx")
    region = pd.read_excel(RAW / "Region.xlsx")
    continent = pd.read_excel(RAW / "Continent.xlsx")
    mode = pd.read_excel(RAW / "Mode.xlsx")
    item = pd.read_excel(RAW / "Item.xlsx")
    types = pd.read_excel(RAW / "Type.xlsx")
    cat = pd.read_excel(RAW / "Updated_Item.xlsx")

    # ---------------- transactions ----------------
    n0 = len(tx)
    tx = tx.drop_duplicates().drop_duplicates("TransactionId")
    note("Transactions: duplicates", "Removed exact duplicate rows and repeated TransactionIds.", n0 - len(tx))

    bad = ~(
        tx["Rating"].between(1, 5)
        & tx["VisitMonth"].between(1, 12)
        & tx["VisitMode"].isin(mode.loc[mode["VisitModeId"] > 0, "VisitModeId"])
        & tx["VisitYear"].between(2000, 2030)
    )
    note("Transactions: invalid values",
         "Checked Rating (1-5), VisitMonth (1-12), VisitMode (valid id) and VisitYear. Invalid rows are dropped.",
         int(bad.sum()))
    tx = tx[~bad].copy()
    tx["Period"] = pd.to_datetime(dict(year=tx["VisitYear"], month=tx["VisitMonth"], day=1))
    tx["MonthName"] = tx["VisitMonth"].map(lambda m: MONTHS[m - 1])
    note("Transactions: dates", "Combined VisitYear + VisitMonth into one standard Period date (first of month).", len(tx))

    # ---------------- geography ----------------
    country["Country"] = _clean_text(country["Country"])
    region["Region"] = _clean_text(region["Region"])
    geo = (country.merge(region, on="RegionId", how="left")
                  .merge(continent, on="ContinentId", how="left"))
    geo = geo.rename(columns={"RegionId": "RegionId_fix", "ContinentId": "ContinentId_fix"})

    us["CityId"] = us["CityId"]
    n_city_na = int(us["CityId"].isna().sum())
    us["CityId"] = us["CityId"].fillna(0).astype(int)
    note("Users: missing city", "CityId missing -> set to 0 ('Unknown').", n_city_na)

    us = us.merge(geo[["CountryId", "Country", "Region", "Continent", "RegionId_fix", "ContinentId_fix"]],
                  on="CountryId", how="left")
    n_region_fix = int((us["RegionId"] != us["RegionId_fix"]).sum())
    n_cont_fix = int((us["ContinentId"] != us["ContinentId_fix"]).sum())
    note("Users: region / continent",
         "Region and continent are rebuilt from the user's country (Country -> Region -> Continent) so the "
         "hierarchy is consistent. Includes users whose RegionId was 0 ('-').", n_region_fix + n_cont_fix)

    city["CityName"] = _clean_text(city["CityName"]).where(lambda s: s.notna() & (s != "-"), "Unknown")
    us = us.merge(city[["CityId", "CityName"]], on="CityId", how="left").rename(columns={"CityName": "City"})
    us["City"] = us["City"].fillna("Unknown")
    c_mis = us.merge(city[["CityId", "CountryId"]], on="CityId", how="left", suffixes=("", "_c"))
    n_city_mis = int(((c_mis["CountryId"] != c_mis["CountryId_c"]) & c_mis["CountryId_c"].notna()).sum())
    note("Users: city vs country",
         "City.xlsx has a CountryId that disagrees with the user's own CountryId. The user's country is "
         "treated as the source of truth; City.xlsx is only used for the city name.", n_city_mis)
    note("Cities: names", "Trimmed whitespace; blank or '-' city names -> 'Unknown'.", int((city["CityName"] == "Unknown").sum()))

    # ---------------- attractions ----------------
    items = item.merge(types, on="AttractionTypeId", how="left")
    items["Destination"] = items["AttractionCityId"].map(DESTINATION)
    items["Category"] = items["AttractionType"].map(TYPE_GROUP)
    items["Attraction"] = _clean_text(items["Attraction"])
    items = items[["AttractionId", "Attraction", "AttractionType", "Category", "Destination", "AttractionAddress"]]
    note("Attractions: city ids", "Item.xlsx city ids 1/2/3 do not match City.xlsx; mapped to Bali / Malang / Yogyakarta "
         "from the attraction names and addresses.", len(items))

    # ---------------- master table ----------------
    m = (tx.merge(us[["UserId", "Continent", "Region", "Country", "City"]], on="UserId", how="left")
           .merge(items[["AttractionId", "Attraction", "AttractionType", "Category", "Destination"]],
                  on="AttractionId", how="left")
           .merge(mode.rename(columns={"VisitModeId": "VisitMode_id", "VisitMode": "VisitModeName"}),
                  left_on="VisitMode", right_on="VisitMode_id", how="left"))
    m = m.rename(columns={"VisitMode": "VisitModeId", "VisitModeName": "VisitMode"}).drop(columns="VisitMode_id")
    missing = int(m[["Continent", "Country", "Attraction", "VisitMode"]].isna().any(axis=1).sum())
    note("Join check", "Transactions joined to users, attractions and visit modes. Rows with a missing key after the join.", missing)
    m = m.dropna(subset=["Continent", "Country", "Attraction", "VisitMode"])
    note("Ratings", "Ratings are already on a clean 1-5 scale, so no outliers were removed. They are standardised "
         "inside the model pipelines (linear models) rather than rewritten in the data.", len(m))

    m = m[["TransactionId", "UserId", "VisitYear", "VisitMonth", "MonthName", "Period", "VisitModeId", "VisitMode",
           "AttractionId", "Attraction", "AttractionType", "Category", "Destination", "Rating",
           "Continent", "Region", "Country", "City"]].sort_values("TransactionId").reset_index(drop=True)

    # ---------------- catalogue (additional data) ----------------
    num = pd.to_numeric(cat["AttractionTypeId"], errors="coerce")
    type_name = num.map(types.set_index("AttractionTypeId")["AttractionType"])
    cat["AttractionType"] = type_name.where(num.notna(), cat["AttractionTypeId"].astype(str))
    cat["Category"] = cat["AttractionType"].map(TYPE_GROUP).fillna(cat["AttractionType"])
    note("Catalogue: mixed types", "Updated_Item.xlsx mixes numeric type ids and text labels in AttractionTypeId; "
         "unified into one AttractionType / Category column.", int(num.isna().sum()))
    cat["Country"] = cat["AttractionAddress"].astype(str).str.split(",").str[-1].str.strip()
    cat.loc[cat["AttractionId"].isin(items["AttractionId"]), "Country"] = "Indonesia"
    cat.loc[cat["Country"].isin(["-", "", "nan"]), "Country"] = "Unknown"
    cname = city.set_index("CityId")["CityName"]
    cat["Destination"] = cat["AttractionCityId"].map(cname).fillna("Unknown")
    cat.loc[cat["AttractionId"].isin(items["AttractionId"]), "Destination"] = (
        cat["AttractionCityId"].map(DESTINATION))
    geo_by_name = geo.drop_duplicates("Country").set_index("Country")
    cat["Region"] = cat["Country"].map(geo_by_name["Region"]).fillna("Unknown")
    cat["Continent"] = cat["Country"].map(geo_by_name["Continent"]).fillna("Unknown")
    cat[["Region", "Continent"]] = cat[["Region", "Continent"]].replace("-", "Unknown")
    cat["Attraction"] = _clean_text(cat["Attraction"])
    cat["HasReviews"] = cat["AttractionId"].isin(m["AttractionId"])
    cat = cat[["AttractionId", "Attraction", "AttractionType", "Category", "Destination", "Country", "Region",
               "Continent", "HasReviews"]]
    note("Catalogue: location", "Country parsed from the address; continent / region looked up from Country.xlsx. "
         "Only 30 catalogue attractions have visitor reviews; the rest are used for discovery.", len(cat))

    items["Country"] = "Indonesia"
    geo_out = geo[["Country", "Region", "Continent"]].dropna().drop_duplicates("Country")
    geo_out = geo_out[geo_out["Country"] != "-"].sort_values(["Continent", "Country"])

    def _save(df, name):
        df = df.copy()
        for c in df.columns:
            if df[c].dtype == object or str(df[c].dtype).startswith(("str", "string")):
                df[c] = df[c].astype(object)
        df.to_parquet(PROC / f"{name}.parquet", index=False)

    _save(m, "master")
    _save(items, "items")
    _save(cat, "catalogue")
    _save(geo_out, "geo")
    summary = {
        "raw_transactions": int(n0), "clean_transactions": int(len(m)),
        "users": int(m["UserId"].nunique()), "attractions": int(m["AttractionId"].nunique()),
        "catalogue": int(len(cat)),
    }
    (PROC / "cleaning_log.json").write_text(json.dumps({"summary": summary, "steps": log}, indent=2, default=str))
    return summary


if __name__ == "__main__":
    print(run())
