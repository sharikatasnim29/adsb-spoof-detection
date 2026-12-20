import numpy as np
import pandas as pd

PHYSICS = ["abs_speed_error", "abs_course_error", "abs_accel", "abs_turn_rate"]
FEATURES = PHYSICS + ["std_accel", "std_turn", "std_speed_error", "std_course_error"]

def make_features(df: pd.DataFrame, window: int = 8) -> pd.DataFrame:
    """Per-row features: size of each physical error + how much it wobbles recently."""
    out = pd.DataFrame(index=df.index)
    out["abs_speed_error"] = df["speed_error"].abs()
    out["abs_course_error"] = df["course_error"].abs()
    out["abs_accel"] = df["accel"].abs()
    out["abs_turn_rate"] = df["turn_rate"].abs()
    g = df.groupby("track_id")
    for name, col in [("std_accel", "accel"), ("std_turn", "turn_rate"),
                      ("std_speed_error", "speed_error"),
                      ("std_course_error", "course_error")]:
        out[name] = g[col].rolling(window, min_periods=3).std().reset_index(level=0, drop=True)
    return np.log10(out + 1e-3)

def evaluate(attack: pd.Series, flags: pd.Series, name: str) -> list:
    """Per-attack recall and precision, plus the false alarm rate on clean rows."""
    clean = attack == "none"
    n_clean = int(clean.sum())
    fp = int(flags[clean].sum())
    out = []
    for atk in ["jump", "velocity", "ghost"]:
        m = attack == atk
        n = int(m.sum())
        tp = int(flags[m].sum())
        out.append({"detector": name, "attack": atk, "rows": n,
                    "recall": tp / n if n else np.nan,
                    "precision": tp / (tp + fp) if tp + fp else 0.0,
                    "false_alarm_rate": fp / n_clean})
    return out