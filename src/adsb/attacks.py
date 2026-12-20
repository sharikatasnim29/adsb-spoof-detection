import numpy as np
import pandas as pd
from .tracks import add_features

R_EARTH = 6_371_000.0

def _destination(lat, lon, bearing_deg, dist_m):
    """Point reached from (lat, lon) after moving dist_m along a compass bearing."""
    d = dist_m / R_EARTH
    b, p1, l1 = np.radians(bearing_deg), np.radians(lat), np.radians(lon)
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(b))
    l2 = l1 + np.arctan2(np.sin(b) * np.sin(d) * np.cos(p1),
                         np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), np.degrees(l2)

def _inject_jumps(df, track_ids, rng):
    """Displace one position by 5-50 km. Label that row and the next one."""
    for tid in track_ids:
        idx = df.index[df["track_id"] == tid]
        k = int(rng.integers(2, len(idx) - 2))
        i, j = idx[k], idx[k + 1]
        lat, lon = _destination(df.at[i, "lat"], df.at[i, "lon"],
                                rng.uniform(0, 360), rng.uniform(5_000, 50_000))
        df.at[i, "lat"], df.at[i, "lon"] = lat, lon
        df.loc[[i, j], "label"] = 1
        df.loc[[i, j], "attack"] = "jump"

def _inject_velocity(df, track_ids, rng):
    """Tamper with reported speed and heading for 6-15 consecutive rows."""
    for tid in track_ids:
        idx = df.index[df["track_id"] == tid]
        length = int(rng.integers(6, 16))
        start = int(rng.integers(1, max(2, len(idx) - length)))
        seg = idx[start:start + length]
        scale = rng.uniform(1.3, 2.0)
        if rng.random() < 0.5:
            scale = 1 / scale
        offset = rng.uniform(30, 120) * rng.choice([-1, 1])
        df.loc[seg, "velocity"] = df.loc[seg, "velocity"] * scale
        df.loc[seg, "true_track"] = (df.loc[seg, "true_track"] + offset) % 360
        df.loc[seg, "label"] = 1
        df.loc[seg, "attack"] = "velocity"

def _make_ghosts(df, n, rng, n_points=40, dt=10, noise=0.0):
    """Fake aircraft on a straight line at constant speed.
    noise=0 is perfectly clean; noise=1 adds position jitter ~10 m, speed jitter
    ~0.5 m/s, heading jitter ~0.2 deg and timing jitter +-3 s. Larger = noisier."""
    first_id = df["track_id"].max() + 1
    ghosts = []
    for g in range(n):
        lat0 = rng.uniform(df["lat"].min(), df["lat"].max())
        lon0 = rng.uniform(df["lon"].min(), df["lon"].max())
        heading = rng.uniform(0, 360)
        speed = rng.uniform(180, 250)
        t0 = rng.uniform(df["t"].min(), df["t"].max())
        alt = rng.uniform(8000, 11000)

        steps = np.full(n_points, float(dt))
        steps[0] = 0.0
        if noise > 0:
            steps[1:] += rng.uniform(-3, 3, n_points - 1) * noise
        t = t0 + np.cumsum(steps)
        lat, lon = _destination(lat0, lon0, heading, speed * (t - t0))
        vel, trk = np.full(n_points, speed), np.full(n_points, heading)
        if noise > 0:
            lat, lon = _destination(lat, lon, rng.uniform(0, 360, n_points),
                                    np.abs(rng.normal(0, 10 * noise, n_points)))
            vel = vel + rng.normal(0, 0.5 * noise, n_points)
            trk = (trk + rng.normal(0, 0.2 * noise, n_points)) % 360

        ghosts.append(pd.DataFrame({
            "icao24": f"ghost{g:02d}", "callsign": f"GHST{g:02d}",
            "t": t, "lat": lat, "lon": lon, "baro_alt": alt,
            "velocity": vel, "true_track": trk, "vertical_rate": 0.0,
            "track_id": first_id + g, "label": 1, "attack": "ghost"}))
    return pd.concat(ghosts, ignore_index=True)

def make_attacked_dataset(clean_tracks, seed=0, n_jump=25, n_velocity=20, n_ghost=20, ghost_noise=0.0):
    """Return clean tracks + injected attacks, with label/attack columns and features."""
    rng = np.random.default_rng(seed)
    df = clean_tracks.copy()
    df["label"] = 0
    df["attack"] = "none"

    ids = rng.permutation(df["track_id"].unique())
    if n_jump + n_velocity > len(ids):
        raise ValueError(f"need {n_jump + n_velocity} tracks, only have {len(ids)}")
    _inject_jumps(df, ids[:n_jump], rng)
    _inject_velocity(df, ids[n_jump:n_jump + n_velocity], rng)

    df = pd.concat([df, _make_ghosts(df, n_ghost, rng, noise=ghost_noise)], ignore_index=True)
    return add_features(df)