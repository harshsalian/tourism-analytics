"""Recommendation engine: popularity, content-based, item-based collaborative filtering,
matrix factorisation (SVD) and a hybrid blend, plus an offline evaluation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
HYBRID_W = {"cf": 0.2, "pop": 0.6, "content": 0.2}


def zrow(a: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(a.astype(float))
    sd = a.std(axis=-1, keepdims=True)
    return (a - a.mean(axis=-1, keepdims=True)) / np.where(sd == 0, 1, sd)


class Recommender:
    def __init__(self, master: pd.DataFrame, items: pd.DataFrame):
        self.items = items.sort_values("AttractionId").reset_index(drop=True)
        self.names = self.items["Attraction"].tolist()
        self.aid = {a: i for i, a in enumerate(self.items["AttractionId"])}
        self.n_items = len(self.items)
        self.master = master
        users = master.groupby(["UserId", "AttractionId"])["Rating"].mean().reset_index()
        self.uids = np.sort(users["UserId"].unique())
        self.uix = {u: i for i, u in enumerate(self.uids)}
        R = np.full((len(self.uids), self.n_items), np.nan)
        R[users["UserId"].map(self.uix), users["AttractionId"].map(self.aid)] = users["Rating"]
        self.R = R
        self.content = self._content_matrix()
        self._fit(R)

    # ---------- fitting ----------
    def _content_matrix(self):
        f = pd.concat([pd.get_dummies(self.items["AttractionType"]), pd.get_dummies(self.items["Destination"]) * 0.6],
                      axis=1).astype(float).to_numpy()
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    def _fit(self, R):
        M = ~np.isnan(R)
        self.glob = np.nanmean(R)
        cnt = M.sum(0)
        self.item_mean = np.where(cnt > 0, np.nansum(R, 0) / np.maximum(cnt, 1), self.glob)
        self.pop = (50 * self.glob + np.nansum(R, 0)) / (50 + cnt)            # Bayesian mean rating
        self.pop_cnt = np.log1p(cnt)                                          # how often it is visited
        um = np.nansum(R, 1) / np.maximum(M.sum(1), 1)
        Rc = np.where(M, R - um[:, None], 0.0)
        num = Rc.T @ Rc
        nrm = np.sqrt(np.diag(num))
        S = num / np.outer(nrm, nrm)
        np.fill_diagonal(S, 0)
        self.S = np.nan_to_num(S)
        self.svd = TruncatedSVD(n_components=6, random_state=0).fit(np.where(M, R - self.item_mean, 0.0))

    # ---------- scoring for arbitrary rating vectors (n_users x n_items, NaN = unrated) ----------
    def cf(self, R):
        M = ~np.isnan(R)
        um = np.nansum(R, 1) / np.maximum(M.sum(1), 1)
        Rc = np.where(M, R - um[:, None], 0.0)
        num, den = Rc @ self.S, M.astype(float) @ np.abs(self.S)
        dev = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
        return dev, um

    def mf(self, R):
        M = ~np.isnan(R)
        X = np.where(M, R - self.item_mean, 0.0)
        return self.svd.inverse_transform(self.svd.transform(X))

    def content_scores(self, R):
        W = np.where(np.isnan(R), 0.0, R - 3.0)
        prof = W @ self.content
        n = np.linalg.norm(prof, axis=1, keepdims=True)
        return (prof / np.where(n == 0, 1, n)) @ self.content.T

    def hybrid(self, R, w=HYBRID_W):
        dev, _ = self.cf(R)
        pop = np.tile(0.5 * zrow(self.pop_cnt) + 0.5 * zrow(self.pop), (len(R), 1))
        return w["cf"] * zrow(dev) + w["pop"] * zrow(pop) + w["content"] * zrow(self.content_scores(R))

    # ---------- app-facing helpers ----------
    def user_vector(self, user_id):
        return self.R[self.uix[user_id]].copy()

    def vector_from_dict(self, ratings: dict) -> np.ndarray:
        v = np.full(self.n_items, np.nan)
        for name, r in ratings.items():
            v[self.names.index(name)] = r
        return v

    def segment_table(self, continent=None, mode=None, k=25):
        d = self.master
        if continent:
            d = d[d["Continent"] == continent]
        if mode:
            d = d[d["VisitMode"] == mode]
        g = d.groupby("Attraction")["Rating"].agg(["sum", "size"]).reindex(self.names).fillna(0)
        base = pd.Series(self.item_mean, index=self.names)
        shrunk = (g["sum"] + k * base) / (g["size"] + k)
        share = g["size"] / max(g["size"].sum(), 1)
        return pd.DataFrame({"seg_rating": shrunk, "seg_share": share, "seg_n": g["size"]})

    # ---------- evaluation ----------
    def evaluate(self, seed=7):
        rng = np.random.RandomState(seed)
        R = self.R
        M = ~np.isnan(R)
        multi = np.where(M.sum(1) >= 2)[0]
        held_item = np.array([rng.choice(np.where(M[u])[0]) for u in multi])
        Rtr = R.copy()
        truth = R[multi, held_item].copy()
        Rtr[multi, held_item] = np.nan
        ev = Recommender.__new__(Recommender)
        ev.__dict__.update({k: v for k, v in self.__dict__.items() if k in ("items", "names", "aid", "n_items", "content")})
        ev._fit(Rtr)
        Rt = Rtr[multi]
        rows = np.arange(len(multi))

        # --- rating prediction ---
        dev, um = ev.cf(Rt)
        mf = ev.mf(Rt)
        n_u = (~np.isnan(Rt)).sum(1)
        bias_u = np.nansum(Rt - ev.item_mean, 1) / (n_u + 5)                 # damped user bias
        preds = {
            "Global mean": np.full(len(multi), ev.glob),
            "Item mean": ev.item_mean[held_item],
            "User + item bias": ev.item_mean[held_item] + bias_u,
            "Item-based CF": um + dev[rows, held_item],
            "Matrix factorisation (SVD)": ev.item_mean[held_item] + mf[rows, held_item],
        }
        rating = {}
        for k, p in preds.items():
            p = np.clip(p, 1, 5)
            rating[k] = {"RMSE": float(np.sqrt(np.mean((p - truth) ** 2))), "MAE": float(np.mean(np.abs(p - truth)))}

        # --- ranking: can we put the held-out LIKED item (rating >= 4) near the top? ---
        liked = truth >= 4
        scores = {
            "Popularity (visit count)": np.tile(ev.pop_cnt, (len(multi), 1)),
            "Content-based": ev.content_scores(Rt),
            "Item-based CF": dev,
            "Matrix factorisation (SVD)": mf + ev.item_mean,
            "Hybrid (CF + popularity + content)": ev.hybrid(Rt),
        }
        ranking = {}
        jitter = rng.rand(len(multi), self.n_items) * 1e-6
        seen = ~np.isnan(Rt)
        for k, s in scores.items():
            s = np.where(seen, -np.inf, s + jitter)[liked]
            hi = held_item[liked]
            rank = 1 + (s > s[np.arange(len(hi)), hi][:, None]).sum(1)
            top = rank <= 5
            ranking[k] = {"HitRate@5": float(top.mean()), "MAP@5": float(np.where(top, 1 / rank, 0).mean()),
                          "NDCG@5": float(np.where(top, 1 / np.log2(rank + 1), 0).mean()), "MRR": float((1 / rank).mean())}
        return {"rating": rating, "ranking": ranking, "test_users": int(len(multi)), "liked_cases": int(liked.sum()),
                "random_hit5": float(np.mean([min(5, self.n_items - seen[i].sum()) / (self.n_items - seen[i].sum())
                                              for i in np.where(liked)[0]]))}


def save_eval(rec: Recommender):
    ART.mkdir(exist_ok=True)
    out = rec.evaluate()
    (ART / "recsys_metrics.json").write_text(json.dumps(out, indent=2))
    return out


def load_eval() -> dict:
    p = ART / "recsys_metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}
