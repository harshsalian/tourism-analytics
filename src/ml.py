"""Regression (rating) and classification (visit mode) models.

Design notes
- Train / test split is grouped by UserId, so a traveller never appears in both sets.
- Attraction statistics (mean rating, review count) come from the TRAINING rows only.
- "Prior visit" features describe the traveller's OTHER recorded visits (never the row's own label).
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support, r2_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
PROC = ROOT / "data" / "processed"

MODES = ["Business", "Couples", "Family", "Friends", "Solo"]
SHARE_COLS = [f"prior_share_{m}" for m in MODES]
CAT_BASE = ["Continent", "Region", "Country", "Attraction", "AttractionType", "Destination"]
NUM_BASE = ["VisitYear", "VisitMonth", "prior_visits"] + SHARE_COLS
CLF_CAT, CLF_NUM = CAT_BASE, NUM_BASE
REG_CAT, REG_NUM = CAT_BASE + ["VisitMode"], NUM_BASE + ["prior_avg_rating", "att_mean", "att_n"]


# ------------------------------------------------------------------ features
def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Traveller history from the traveller's OTHER visits (leave-own-row-out)."""
    df = df.copy()
    g = df.groupby("UserId")
    df["prior_visits"] = g["UserId"].transform("size") - 1
    other = df["prior_visits"].replace(0, np.nan)
    df["prior_avg_rating"] = (g["Rating"].transform("sum") - df["Rating"]) / other
    for m in MODES:
        is_m = (df["VisitMode"] == m).astype(float)
        df[f"prior_share_{m}"] = ((is_m.groupby(df["UserId"]).transform("sum") - is_m) / other).fillna(0.0)
    return df


def attraction_stats(train: pd.DataFrame) -> pd.DataFrame:
    return train.groupby("Attraction")["Rating"].agg(att_mean="mean", att_n="size")


def _prep(cat, num, scale):
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("num", Pipeline(num_steps), num),
    ])


def _reg_models():
    return {
        "Mean baseline": (DummyRegressor(), False),
        "Ridge regression": (Ridge(alpha=5.0), True),
        "Random forest": (RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=25,
                                                n_jobs=-1, random_state=0), False),
        "Gradient boosting": (HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                                                            l2_regularization=1.0, random_state=0), False),
    }


def _clf_models():
    return {
        "Majority baseline": (DummyClassifier(strategy="most_frequent"), False),
        "Logistic regression": (LogisticRegression(max_iter=600, C=0.5), True),
        "Random forest": (RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=15,
                                                 n_jobs=-1, random_state=0), False),
        "Gradient boosting": (HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=15,
                                                             l2_regularization=1.0, random_state=0), False),
        "Gradient boosting (balanced)": (HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06,
                                                                        max_leaf_nodes=15, l2_regularization=1.0,
                                                                        class_weight="balanced", random_state=0), False),
    }


def _pipe(model, cat, num, scale):
    return Pipeline([("prep", _prep(cat, num, scale)), ("model", model)])


def _importance(pipe, X, y, scoring, cols):
    idx = np.random.RandomState(0).choice(len(X), size=min(4000, len(X)), replace=False)
    r = permutation_importance(pipe, X.iloc[idx], y.iloc[idx], scoring=scoring, n_repeats=3, random_state=0, n_jobs=1)
    out = pd.Series(r.importances_mean, index=cols).sort_values(ascending=False)
    return {k: float(v) for k, v in out.items()}


# ------------------------------------------------------------------ training
def train_all(compare: bool = True, save: bool = True) -> dict:
    """compare=True trains every candidate (used by train_models.py).
    compare=False fits only the two deployed models (fast fallback used by the app)."""
    ART.mkdir(exist_ok=True)
    master = pd.read_parquet(PROC / "master.parquet")
    df = add_history(master)

    tr_i, te_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(df, groups=df["UserId"]))
    tr, te = df.iloc[tr_i].copy(), df.iloc[te_i].copy()
    stats = attraction_stats(tr)
    tr, te = tr.join(stats, on="Attraction"), te.join(stats, on="Attraction")

    metrics = {"split": {"train_rows": len(tr), "test_rows": len(te), "train_users": int(tr.UserId.nunique()),
                         "test_users": int(te.UserId.nunique())}, "regression": {}, "classification": {}}

    # ---------------- regression ----------------
    Xtr, Xte = tr[REG_CAT + REG_NUM], te[REG_CAT + REG_NUM]
    fitted_reg = {}
    for name, (est, scale) in _reg_models().items():
        if not compare and name != "Gradient boosting":
            continue
        p = _pipe(est, REG_CAT, REG_NUM, scale).fit(Xtr, tr["Rating"])
        pred = np.clip(p.predict(Xte), 1, 5)
        fitted_reg[name] = p
        metrics["regression"][name] = {
            "R2": r2_score(te["Rating"], pred),
            "RMSE": mean_squared_error(te["Rating"], pred) ** 0.5,
            "MAE": mean_absolute_error(te["Rating"], pred),
            "Within 1 star": float((np.abs(pred - te["Rating"]) <= 1).mean()),
        }
    best_reg = "Gradient boosting" if not compare else max(
        (k for k in metrics["regression"] if k != "Mean baseline"), key=lambda k: metrics["regression"][k]["R2"])
    reg = fitted_reg[best_reg]
    metrics["best_regression"] = best_reg
    if compare:
        metrics["regression_importance"] = _importance(reg, Xte, te["Rating"], "r2", REG_CAT + REG_NUM)

    # ---------------- classification ----------------
    Xtr, Xte = tr[CLF_CAT + CLF_NUM], te[CLF_CAT + CLF_NUM]
    fitted_clf = {}
    for name, (est, scale) in _clf_models().items():
        if not compare and name != "Gradient boosting":
            continue
        p = _pipe(est, CLF_CAT, CLF_NUM, scale).fit(Xtr, tr["VisitMode"])
        pred = p.predict(Xte)
        fitted_clf[name] = (p, pred)
        pw, rw, fw, _ = precision_recall_fscore_support(te["VisitMode"], pred, average="weighted", zero_division=0)
        metrics["classification"][name] = {
            "Accuracy": accuracy_score(te["VisitMode"], pred), "Precision": pw, "Recall": rw, "F1": fw,
            "Macro F1": f1_score(te["VisitMode"], pred, average="macro", zero_division=0),
        }
    deployable = [k for k in metrics["classification"] if "baseline" not in k and "balanced" not in k]
    best_clf = "Gradient boosting" if not compare else max(deployable, key=lambda k: metrics["classification"][k]["F1"])
    clf, pred = fitted_clf[best_clf]
    metrics["best_classification"] = best_clf

    if compare:
        labels = clf.classes_.tolist()
        cm = confusion_matrix(te["VisitMode"], pred, labels=labels, normalize="true")
        p_, r_, f_, s_ = precision_recall_fscore_support(te["VisitMode"], pred, labels=labels, zero_division=0)
        metrics["confusion"] = {"labels": labels, "matrix": cm.tolist()}
        metrics["per_class"] = {l: {"Precision": float(a), "Recall": float(b), "F1": float(c), "Support": int(d)}
                                for l, a, b, c, d in zip(labels, p_, r_, f_, s_)}
        has_hist = (te["prior_visits"] > 0).to_numpy()
        metrics["history_split"] = {
            "With past visits": {"Accuracy": accuracy_score(te["VisitMode"][has_hist], pred[has_hist]),
                                 "Share of test rows": float(has_hist.mean())},
            "No past visits": {"Accuracy": accuracy_score(te["VisitMode"][~has_hist], pred[~has_hist]),
                               "Share of test rows": float((~has_hist).mean())},
        }
        metrics["majority_share"] = float((te["VisitMode"] == te["VisitMode"].mode()[0]).mean())
        metrics["classification_importance"] = _importance(clf, Xte, te["VisitMode"], "accuracy", CLF_CAT + CLF_NUM)

    # refit deployed models on ALL data for the app (attraction stats from all rows)
    full_stats = attraction_stats(df)
    full = df.join(full_stats, on="Attraction")
    reg_final = _pipe(_reg_models()[best_reg][0], REG_CAT, REG_NUM, _reg_models()[best_reg][1]).fit(
        full[REG_CAT + REG_NUM], full["Rating"])
    clf_final = _pipe(_clf_models()[best_clf][0], CLF_CAT, CLF_NUM, _clf_models()[best_clf][1]).fit(
        full[CLF_CAT + CLF_NUM], full["VisitMode"])
    bundle = {"reg": reg_final, "clf": clf_final, "att_stats": full_stats}

    if save:
        joblib.dump(bundle, ART / "models.joblib", compress=3)
        if compare:
            (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return bundle


def load_models() -> dict:
    """Load saved models; if the file is missing or was made with an incompatible scikit-learn,
    quickly re-train the two deployed models instead."""
    try:
        return joblib.load(ART / "models.joblib")
    except Exception:
        return train_all(compare=False, save=False)


def load_metrics() -> dict:
    p = ART / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ------------------------------------------------------------------ inference
def _row(bundle, items, profile: dict) -> pd.DataFrame:
    it = items.set_index("Attraction").loc[profile["Attraction"]]
    st = bundle["att_stats"].loc[profile["Attraction"]]
    row = {
        "Continent": profile["Continent"], "Region": profile["Region"], "Country": profile["Country"],
        "Attraction": profile["Attraction"], "AttractionType": it["AttractionType"], "Destination": it["Destination"],
        "VisitYear": profile["VisitYear"], "VisitMonth": profile["VisitMonth"],
        "VisitMode": profile.get("VisitMode", "Couples"),
        "prior_visits": profile.get("prior_visits", 0),
        "prior_avg_rating": profile.get("prior_avg_rating", np.nan),
        "att_mean": st["att_mean"], "att_n": st["att_n"],
    }
    for m in MODES:
        row[f"prior_share_{m}"] = profile.get(f"prior_share_{m}", 0.0)
    return pd.DataFrame([row])


def predict_mode(bundle, items, profile) -> pd.Series:
    X = _row(bundle, items, profile)[CLF_CAT + CLF_NUM]
    proba = bundle["clf"].predict_proba(X)[0]
    return pd.Series(proba, index=bundle["clf"].classes_).sort_values(ascending=False)


def predict_rating(bundle, items, profile) -> float:
    X = _row(bundle, items, profile)[REG_CAT + REG_NUM]
    return float(np.clip(bundle["reg"].predict(X)[0], 1, 5))


def predict_rating_all(bundle, items, profile) -> pd.DataFrame:
    """Expected rating of every attraction for one traveller profile (one batch call)."""
    rows = pd.concat([_row(bundle, items, {**profile, "Attraction": a}) for a in items["Attraction"]],
                     ignore_index=True)
    pred = np.clip(bundle["reg"].predict(rows[REG_CAT + REG_NUM]), 1, 5)
    return pd.DataFrame({"Attraction": rows["Attraction"], "Expected rating": pred})
