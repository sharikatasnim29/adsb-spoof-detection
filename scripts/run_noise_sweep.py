import sys; sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from adsb.tracks import load_states, split_tracks
from adsb.attacks import make_attacked_dataset
from adsb.detect import make_features, evaluate, PHYSICS, FEATURES

# detectors are trained once, on the clean training set
train = pd.read_csv("data/processed/train_clean.csv")
Xtr = make_features(train).dropna()
thr = Xtr[PHYSICS].quantile(0.999)
model = IsolationForest(n_estimators=200, random_state=0).fit(Xtr[FEATURES])
thr_if = np.quantile(-model.score_samples(Xtr[FEATURES]), 0.99)

# same aircraft split as make_dataset.py
tracks = split_tracks(load_states())
rng = np.random.default_rng(42)
aircraft = rng.permutation(tracks["icao24"].unique())
train_ids = set(aircraft[: int(0.7 * len(aircraft))])
test_tracks = tracks[~tracks["icao24"].isin(train_ids)]

rows = []
for noise in [0, 0.1, 0.25, 0.5, 1, 2]:
    test = make_attacked_dataset(test_tracks, seed=7, ghost_noise=noise)
    Xte = make_features(test).dropna()
    attack = test.loc[Xte.index, "attack"]
    phys = (Xte[PHYSICS] > thr).any(axis=1)
    iso = pd.Series(-model.score_samples(Xte[FEATURES]) > thr_if, index=Xte.index)
    for name, flags in [("physics", phys), ("isolation_forest", iso), ("combined", phys | iso)]:
        r = [x for x in evaluate(attack, flags, name) if x["attack"] == "ghost"][0]
        rows.append({"ghost_noise": noise, "detector": name, "ghost_recall": r["recall"]})

res = pd.DataFrame(rows).pivot(index="ghost_noise", columns="detector", values="ghost_recall")
res = res[["physics", "isolation_forest", "combined"]]
print(res.round(3))
res.to_csv("ghost_noise_sweep.csv")

res.plot(marker="o", figsize=(6, 4))
plt.xlabel("ghost noise level (1 = ~10 m position jitter, 0.5 m/s speed jitter)")
plt.ylabel("ghost recall"); plt.ylim(-0.05, 1.05); plt.title("Detection vs attacker sophistication")
plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig("ghost_noise_sweep.png", dpi=150); plt.show()