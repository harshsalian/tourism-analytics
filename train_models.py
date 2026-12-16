"""Run once locally (or in CI) to clean data, train + compare models and save artifacts.
    python train_models.py
"""
import pandas as pd
from src import data_prep, ml, recsys

if __name__ == "__main__":
    print("1/3 cleaning data ...", data_prep.run())
    print("2/3 training regression + classification models ...")
    ml.train_all(compare=True, save=True)
    print("3/3 evaluating recommenders ...")
    master = pd.read_parquet("data/processed/master.parquet")
    items = pd.read_parquet("data/processed/items.parquet")
    recsys.save_eval(recsys.Recommender(master, items))
    print("done -> artifacts/")
