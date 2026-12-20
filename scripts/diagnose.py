import sys; sys.path.insert(0, "src")
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from adsb.detect import make_features, FEATURES

train = pd.read_csv("data/processed/train_clean.csv")
test = pd.read_csv("data/processed/test_attacked.csv")
test["attack"] = test["attack"].fillna("none")
Xtr, Xte = make_features(train).dropna(), make_features(test).dropna()
attack = test.loc[Xte.index, "attack"]

for label, mask in [("clean", attack == "none"), ("ghost", attack == "ghost")]:
    print(f"\n{label} rows: feature percentiles (5% / 50% / 95%)")
    print(Xte.loc[mask, FEATURES].quantile([0.05, 0.5, 0.95]).round(4).T.to_string())

model = IsolationForest(n_estimators=200, random_state=0).fit(Xtr[FEATURES])
score = pd.Series(-model.score_samples(Xte[FEATURES]), index=Xte.index)
thr = np.quantile(-model.score_samples(Xtr[FEATURES]), 0.99)
print("\nIsolation Forest anomaly score (higher = more anomalous). Threshold:", round(thr, 3))
print(score.groupby(attack).describe(percentiles=[0.05, 0.5, 0.95]).round(3).to_string())