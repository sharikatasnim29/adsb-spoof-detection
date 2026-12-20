import numpy as np
import pandas as pd
from adsb.tracks import split_tracks
from adsb.attacks import make_attacked_dataset

def _clean_tracks(n_aircraft=12, n_points=20):
    rows = []
    for a in range(n_aircraft):
        for k in range(n_points):
            rows.append({"icao24": f"ac{a:02d}", "callsign": f"TEST{a}",
                         "t": 1000 + 10 * k, "lat": 52.0 + a * 0.1 + k * 0.018,
                         "lon": 4.0, "baro_alt": 10000.0, "velocity": 200.0,
                         "true_track": 0.0, "vertical_rate": 0.0})
    return split_tracks(pd.DataFrame(rows), min_points=10)

def _attacked(seed=0):
    return make_attacked_dataset(_clean_tracks(), seed=seed, n_jump=2, n_velocity=2, n_ghost=2)

def test_counts_and_labels():
    df = _attacked()
    assert (df["attack"] == "ghost").sum() == 2 * 40
    assert (df["attack"] == "jump").sum() == 2 * 2          # two rows per jump event
    assert df["attack"].isin(["none", "jump", "velocity", "ghost"]).all()
    assert (df["label"] == (df["attack"] != "none").astype(int)).all()

def test_jump_rows_break_physics():
    jump = _attacked()
    jump = jump[jump["attack"] == "jump"]
    assert jump["speed_error"].abs().max() > 50

def test_velocity_rows_are_inconsistent():
    vel = _attacked()
    vel = vel[vel["attack"] == "velocity"]
    assert vel["speed_error"].abs().mean() > 30

def test_ghosts_are_too_perfect():
    ghost = _attacked()
    ghost = ghost[ghost["attack"] == "ghost"].dropna(subset=["speed_error"])
    assert ghost["speed_error"].abs().max() < 1e-3
    assert np.allclose(ghost["dt"], 10)

def test_reproducible():
    assert _attacked(seed=3).equals(_attacked(seed=3))

def test_noisy_ghosts_look_less_perfect():
    df = make_attacked_dataset(_clean_tracks(), seed=0, n_jump=2, n_velocity=2,
                               n_ghost=2, ghost_noise=1.0)
    ghost = df[df["attack"] == "ghost"].dropna(subset=["speed_error"])
    assert ghost["speed_error"].abs().mean() > 0.5
    assert ghost["dt"].std() > 0.5