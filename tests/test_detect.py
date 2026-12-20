import pandas as pd
import pytest
from adsb.detect import evaluate

def test_evaluate_counts():
    attack = pd.Series(["none"] * 8 + ["jump"] * 2)
    flags = pd.Series([True] + [False] * 7 + [True, False])
    jump = [r for r in evaluate(attack, flags, "x") if r["attack"] == "jump"][0]
    assert jump["recall"] == 0.5                              # 1 of 2 attack rows caught
    assert jump["precision"] == pytest.approx(0.5)            # 1 true hit, 1 false alarm
    assert jump["false_alarm_rate"] == pytest.approx(1 / 8)