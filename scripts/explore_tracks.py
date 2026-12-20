import sys; sys.path.insert(0, "src")
import numpy as np
import matplotlib.pyplot as plt
from adsb.tracks import load_states, build_tracks

raw = load_states()
df = build_tracks(raw)
df.to_csv("data/processed/tracks.csv", index=False)

print("rows after cleaning:", len(raw))
print("aircraft:", df["icao24"].nunique(), "| tracks:", df["track_id"].nunique(),
      "| rows kept:", len(df))
print("points per track (median):", df.groupby("track_id").size().median())
print()
df["speed_error"] = df["implied_speed"] - df["velocity"]
cols = ["dt", "velocity", "implied_speed", "speed_error", "accel", "turn_rate"]
print(df[cols].describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999]).round(2).to_string())

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(df["lon"], df["lat"], s=1, alpha=0.3)
ax[0].set_title("All positions"); ax[0].set_xlabel("lon"); ax[0].set_ylabel("lat")
ax[1].hist((df["implied_speed"] - df["velocity"]).dropna().clip(-100, 100), bins=100)
ax[1].set_title("implied speed - reported speed (m/s)")
ax[2].hist(df["accel"].dropna().clip(-5, 5), bins=100)
ax[2].set_title("acceleration (m/s²)")
plt.tight_layout(); plt.savefig("eda_overview.png", dpi=150); plt.show()