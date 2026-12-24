import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zones import Scene, SurgeRule, Zone  # noqa: E402


def uniform_map(total: float, h: int = 68, w: int = 120) -> np.ndarray:
    return np.full((h, w), total / (h * w), np.float32)


def test_zone_count_is_area_share():
    left = Zone("left", "Left half", [[0, 0], [0.5, 0], [0.5, 1], [0, 1]], limit=10)
    assert abs(left.count(uniform_map(100)) - 50) < 0.5


def test_high_needs_hold_and_clears_with_hysteresis():
    z = Zone("all", "All", [[0, 0], [1, 0], [1, 1], [0, 1]], limit=50, hold_s=2.0)
    rule = SurgeRule(Scene("t", "t", "CAM", [z], smooth_s=0.01))
    ev = []
    for i in range(50):  # 10 fps: 1 s at 40, 3 s at 60, 1 s at 48 (above clear), then 30
        t = i / 10
        n = 40 if t < 1 else 60 if t < 4 else 48 if t < 4.5 else 30
        ev += rule.update(t, uniform_map(n))
    kinds = [(e["event"], e["t"]) for e in ev]
    assert kinds[0][0] == "high_start" and 2.9 <= kinds[0][1] <= 3.1
    assert kinds[1][0] == "high_end" and kinds[1][1] >= 4.5
    assert len(kinds) == 2


def test_surge_fires_below_limit():
    z = Zone("all", "All", [[0, 0], [1, 0], [1, 1], [0, 1]], limit=100, rise=20, window_s=5)
    rule = SurgeRule(Scene("t", "t", "CAM", [z], smooth_s=0.01))
    ev = []
    for i in range(60):  # +5 people a second from 30
        ev += rule.update(i / 10, uniform_map(30 + 5 * i / 10))
    assert ev and ev[0]["event"] == "surge_start"
    assert ev[0]["count"] < 100


def test_short_spike_does_not_alert():
    z = Zone("all", "All", [[0, 0], [1, 0], [1, 1], [0, 1]], limit=50, hold_s=2.0)
    rule = SurgeRule(Scene("t", "t", "CAM", [z], smooth_s=0.01))
    ev = []
    for i in range(40):
        t = i / 10
        ev += rule.update(t, uniform_map(80 if 1 <= t < 2 else 20))
    assert ev == []


def test_surge_escalates_to_high_with_an_event():
    z = Zone("all", "All", [[0, 0], [1, 0], [1, 1], [0, 1]], limit=50, hold_s=1.0,
             rise=15, window_s=5)
    rule = SurgeRule(Scene("t", "t", "CAM", [z], smooth_s=0.01))
    ev = []
    for i in range(100):  # 10 fps: 20 people, a fast rise to 70 from 1 s, held, then 20
        t = i / 10
        n = 20 if t < 1 else min(70, 20 + (t - 1) * 25) if t < 6 else 20
        ev += rule.update(t, uniform_map(n))
    kinds = [e["event"] for e in ev]
    assert kinds == ["surge_start", "high_start", "high_end"], kinds
