import sys; sys.path.insert(0, "src")
import numpy as np
from adsb.tracks import load_states, split_tracks, add_features
from adsb.attacks import make_attacked_dataset

tracks = split_tracks(load_states())

# split by AIRCRAFT, not by row, so no flight appears in both sets
rng = np.random.default_rng(42)
aircraft = rng.permutation(tracks["icao24"].unique())
train_ids = set(aircraft[: int(0.7 * len(aircraft))])
is_train = tracks["icao24"].isin(train_ids)

train = add_features(tracks[is_train])
train["label"], train["attack"] = 0, "none"
test = make_attacked_dataset(tracks[~is_train], seed=7)

train.to_csv("data/processed/train_clean.csv", index=False)
test.to_csv("data/processed/test_attacked.csv", index=False)

print(f"train: {len(train)} rows, {train['track_id'].nunique()} tracks (all clean)")
print(f"test:  {len(test)} rows, {test['track_id'].nunique()} tracks")
print(test.groupby("attack").agg(rows=("label", "size"), tracks=("track_id", "nunique")))