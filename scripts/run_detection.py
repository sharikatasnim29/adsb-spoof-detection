import sys; sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from adsb.detect import make_features, evaluate, PHYSICS, FEATURES

train = pd.read_csv("data/processed/train_clean.csv")
test = pd.read_csv("data/processed/test_attacked.csv")
test["attack"] = test["attack"].fillna("none")

Xtr = make_features(train).dropna()      # rows with a full set of features
Xte = make_features(test).dropna()
attack = test.loc[Xte.index, "attack"]
print(f"rows used: train {len(Xtr)}, test {len(Xte)}")

# Detector 1: physics rules - thresholds = 99.9th percentile of CLEAN training data
thr = Xtr[PHYSICS].quantile(0.999)
phys = (Xte[PHYSICS] > thr).any(axis=1)

# Detector 2: Isolation Forest trained on clean data only
model = IsolationForest(n_estimators=200, random_state=0).fit(Xtr[FEATURES])
thr_if = np.quantile(-model.score_samples(Xtr[FEATURES]), 0.99)   # 1% of training rows flagged
iso = pd.Series(-model.score_samples(Xte[FEATURES]) > thr_if, index=Xte.index)

combined = phys | iso

results = pd.DataFrame(
    evaluate(attack, phys, "physics")
    + evaluate(attack, iso, "isolation_forest")
    + evaluate(attack, combined, "combined"))
print(results.round(3).to_string(index=False))
results.to_csv("results.csv", index=False)

results.pivot(index="attack", columns="detector", values="recall")[
    ["physics", "isolation_forest", "combined"]].plot.bar(figsize=(7, 4))
plt.ylabel("recall (fraction of attack rows caught)"); plt.ylim(0, 1.05)
plt.xticks(rotation=0); plt.title("Detection by attack type"); plt.tight_layout()
plt.savefig("results_recall.png", dpi=150); plt.show()