import pandas as pd
import pytest
from adsb.tracks import haversine_m, build_tracks

def test_haversine_one_degree_latitude():
    assert haversine_m(0, 0, 1, 0) == pytest.approx(111_195, abs=200)

def _df(times, lats, tracks=None):
    n = len(times)
    return pd.DataFrame({
        "icao24": ["a"] * n, "t": times, "lat": lats, "lon": [4.0] * n,
        "velocity": [200.0] * n, "true_track": tracks or [0.0] * n,
    })

def test_implied_speed():
    df = build_tracks(_df([0, 10, 20], [52.0, 52.001, 52.002]), min_points=1)
    assert df["implied_speed"].iloc[1] == pytest.approx(11.12, abs=0.1)

def test_gap_splits_track():
    df = build_tracks(_df([0, 10, 20, 200, 210, 220], [52 + i * 0.001 for i in range(6)]),
                      max_gap=60, min_points=3)
    assert df["track_id"].nunique() == 2

def test_heading_wraparound():
    df = build_tracks(_df([0, 10, 20], [52.0, 52.001, 52.002], tracks=[359.0, 1.0, 3.0]),
                      min_points=1)
    assert df["turn_rate"].iloc[1] == pytest.approx(0.2, abs=1e-6)

from adsb.tracks import bearing_deg

def test_bearing_cardinal():
    assert bearing_deg(0, 0, 1, 0) == pytest.approx(0, abs=1e-6)    # due north
    assert bearing_deg(0, 0, 0, 1) == pytest.approx(90, abs=1e-6)   # due east