import numpy as np
import pandas as pd

R_EARTH = 6_371_000.0   # metres

def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between points given in degrees."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))

def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial compass bearing (0-360, 0 = north) from point 1 to point 2."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360

def load_states(path="data/raw/opensky_states.csv", min_speed=30.0) -> pd.DataFrame:
    """Read the raw OpenSky CSV and keep only usable airborne rows."""
    df = pd.read_csv(path)
    df = df[df["on_ground"].astype(str) == "False"]
    df = df.rename(columns={"time_position": "t"})
    keep = ["icao24", "callsign", "t", "lat", "lon", "baro_alt",
            "velocity", "true_track", "vertical_rate"]
    df = df[keep].dropna(subset=["t", "lat", "lon", "velocity", "true_track"])
    df = df[df["velocity"] >= min_speed]          # drop very slow rows (noisy heading)
    df = df.drop_duplicates(subset=["icao24", "t"])
    return df.reset_index(drop=True)

def split_tracks(df: pd.DataFrame, max_gap: float = 60, min_points: int = 10) -> pd.DataFrame:
    """Give every row a track_id; a new track starts after a gap > max_gap seconds."""
    df = df.sort_values(["icao24", "t"]).reset_index(drop=True)
    step = df.groupby("icao24")["t"].diff()
    df["track_id"] = (step.isna() | (step > max_gap)).cumsum()
    keep = df.groupby("track_id")["t"].transform("size") >= min_points
    return df[keep].reset_index(drop=True)

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute motion features per track from the raw columns."""
    df = df.sort_values(["track_id", "t"]).reset_index(drop=True)
    g = df.groupby("track_id")
    df["dt"] = g["t"].diff()
    prev_lat, prev_lon = g["lat"].shift(), g["lon"].shift()
    df["dist_m"] = haversine_m(prev_lat, prev_lon, df["lat"], df["lon"])
    df["implied_speed"] = df["dist_m"] / df["dt"]
    df["speed_error"] = df["implied_speed"] - df["velocity"]
    df["accel"] = g["velocity"].diff() / df["dt"]
    dheading = (g["true_track"].diff() + 180) % 360 - 180
    df["turn_rate"] = dheading / df["dt"]
    course = bearing_deg(prev_lat, prev_lon, df["lat"], df["lon"])
    df["course_error"] = (course - df["true_track"] + 180) % 360 - 180
    return df

def build_tracks(df: pd.DataFrame, max_gap: float = 60, min_points: int = 10) -> pd.DataFrame:
    return add_features(split_tracks(df, max_gap, min_points))